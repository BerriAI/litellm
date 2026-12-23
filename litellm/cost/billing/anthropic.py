"""Anthropic's Usage and Cost Analytics API: the USD the organization was billed per UTC day, read with an admin key."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final, Literal

from pydantic import ConfigDict, ValidationError

from litellm.constants import (
    ANTHROPIC_ADMIN_API_DEFAULT_BASE,
    ANTHROPIC_ADMIN_API_VERSION,
    ANTHROPIC_ANALYTICS_COST_BETA_HEADER,
    ANTHROPIC_ANALYTICS_COST_MAX_QUERY_DAYS,
    ANTHROPIC_ANALYTICS_COST_PAGE_LIMIT,
)
from litellm.cost.billing.openai import BillingHttpGet, provider_billing_get
from litellm.llms.custom_httpx.provider_billing import PROVIDER_BILLING_TRANSPORT_ERRORS
from litellm.types.llms.base import LiteLLMBaseModel

ANTHROPIC_ADMIN_KEY_ENV_VAR: Final = "ANTHROPIC_ADMIN_KEY"
ANTHROPIC_ADMIN_API_BASE_ENV_VAR: Final = "ANTHROPIC_ADMIN_API_BASE"

_CENTS_PER_USD: Final = 100


def anthropic_analytics_cost_url(admin_api_base: str | None) -> str:
    return f"{(admin_api_base or ANTHROPIC_ADMIN_API_DEFAULT_BASE).rstrip('/')}/organizations/analytics/cost"


@dataclass(frozen=True, slots=True)
class AnthropicCostRequestFailed:
    detail: str


class _AnthropicCost(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    amount: float
    currency: Literal["USD"]


class _AnthropicCostRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    starting_at: datetime
    cost: _AnthropicCost


class _AnthropicCostPage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    data: tuple[_AnthropicCostRow, ...]
    has_more: bool = False
    next_page: str | None = None


def _utc_midnight(day: date) -> str:
    return f"{day.isoformat()}T00:00:00Z"


def _row_day(row: _AnthropicCostRow) -> str:
    return row.starting_at.astimezone(timezone.utc).date().isoformat()


def _query_windows(start_date: date, end_date: date) -> tuple[tuple[date, date], ...]:
    """The cost endpoint rejects a request spanning more than 31 days, so a longer range is read in windows."""
    starts: Final = range(0, (end_date - start_date).days + 1, ANTHROPIC_ANALYTICS_COST_MAX_QUERY_DAYS)
    return tuple(
        (
            start_date + timedelta(days=offset),
            min(end_date, start_date + timedelta(days=offset + ANTHROPIC_ANALYTICS_COST_MAX_QUERY_DAYS - 1)),
        )
        for offset in starts
    )


async def fetch_anthropic_daily_costs(
    start_date: date,
    end_date: date,
    *,
    admin_key: str,
    admin_api_base: str | None = None,
    workspace_ids: Sequence[str] = (),
    http_get: BillingHttpGet = provider_billing_get,
) -> Mapping[str, float] | AnthropicCostRequestFailed:
    """USD billed by Anthropic per UTC day (ISO date) over the closed range, following pagination to the end."""
    scope: Final = (("workspace_ids[]", tuple(workspace_ids)),) if workspace_ids else ()
    headers: Final[Mapping[str, str]] = MappingProxyType(
        {
            "x-api-key": admin_key,
            "anthropic-version": ANTHROPIC_ADMIN_API_VERSION,
            "anthropic-beta": ANTHROPIC_ANALYTICS_COST_BETA_HEADER,
        }
    )
    cost_url: Final = anthropic_analytics_cost_url(admin_api_base)

    async def fetch_from(
        window: Mapping[str, object], page: str | None
    ) -> tuple[_AnthropicCostRow, ...] | AnthropicCostRequestFailed:
        params: Final[Mapping[str, object]] = MappingProxyType(
            {key: value for key, value in (*window.items(), ("page", page)) if value is not None}
        )
        try:
            response: Final = await http_get(cost_url, params, headers)
        except PROVIDER_BILLING_TRANSPORT_ERRORS as exc:
            return AnthropicCostRequestFailed(f"request failed: could not reach {cost_url} ({type(exc).__name__})")
        if response.status_code != 200:
            return AnthropicCostRequestFailed(f"HTTP {response.status_code}: {response.text[:300]}")
        try:
            parsed: Final = _AnthropicCostPage.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            return AnthropicCostRequestFailed(f"unexpected response shape: {exc}")
        if not parsed.has_more or parsed.next_page is None:
            return parsed.data
        rest: Final = await fetch_from(window, parsed.next_page)
        return rest if isinstance(rest, AnthropicCostRequestFailed) else parsed.data + rest

    async def fetch_windows(
        windows: Sequence[tuple[date, date]],
    ) -> tuple[_AnthropicCostRow, ...] | AnthropicCostRequestFailed:
        if not windows:
            return ()
        first, last = windows[0]
        rows: Final = await fetch_from(
            MappingProxyType(
                {
                    "starting_at": _utc_midnight(first),
                    "ending_at": _utc_midnight(last + timedelta(days=1)),
                    "time_bucket_width": "1d",
                    "limit": ANTHROPIC_ANALYTICS_COST_PAGE_LIMIT,
                    **dict(scope),
                }
            ),
            None,
        )
        if isinstance(rows, AnthropicCostRequestFailed):
            return rows
        rest: Final = await fetch_windows(windows[1:])
        return rest if isinstance(rest, AnthropicCostRequestFailed) else rows + rest

    rows: Final = await fetch_windows(_query_windows(start_date, end_date))
    if isinstance(rows, AnthropicCostRequestFailed):
        return rows
    days: Final = frozenset(_row_day(row) for row in rows)
    return MappingProxyType(
        {day: sum(row.cost.amount for row in rows if _row_day(row) == day) / _CENTS_PER_USD for day in days}
    )
