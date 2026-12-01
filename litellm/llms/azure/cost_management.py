"""Azure Cost Management ``Query - Usage``: the USD an Azure scope was billed per UTC day.

A scope is an ARM path such as ``/subscriptions/<id>`` or ``/subscriptions/<id>/resourceGroups/<name>``. It is read
with the proxy's Azure identity, which needs the Cost Management Reader role on each scope.
https://learn.microsoft.com/en-us/rest/api/cost-management/query/usage
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import chain, permutations, product
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx
from pydantic import ConfigDict, Field, ValidationError

from litellm.constants import (
    AZURE_COST_MANAGEMENT_API_VERSION,
    AZURE_COST_MANAGEMENT_DEFAULT_ENDPOINT,
    AZURE_COST_MANAGEMENT_MAX_DAILY_QUERY_DAYS,
    PROVIDER_BILLING_TIMEOUT_SECONDS,
)
from litellm.llms.custom_httpx.provider_billing import PROVIDER_BILLING_TRANSPORT_ERRORS, provider_billing_client
from litellm.types.llms.base import LiteLLMBaseModel

AZURE_COST_MANAGEMENT_ENDPOINT_ENV_VAR: Final = "AZURE_COST_MANAGEMENT_ENDPOINT"
_COST_COLUMN: Final = "CostUSD"
_DATE_COLUMN: Final = "UsageDate"

AzureTokenProvider: TypeAlias = Callable[[str], Awaitable[str]]
BillingHttpPostJson: TypeAlias = Callable[[str, Mapping[str, object], Mapping[str, str]], Awaitable[httpx.Response]]


@dataclass(frozen=True, slots=True)
class AzureCostManagementRequestFailed:
    detail: str


class _Column(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str


class _QueryProperties(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    columns: tuple[_Column, ...]
    rows: tuple[tuple[float | int | str | None, ...], ...]
    next_link: str | None = Field(None, alias="nextLink")


class _QueryPage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    properties: _QueryProperties


async def azure_management_token(endpoint: str) -> str:
    """A bearer token for ``endpoint`` from the proxy's Azure identity; the lookup can block, so it runs in a thread."""
    from litellm.secret_managers.get_azure_ad_token_provider import get_azure_ad_token_provider

    return await asyncio.to_thread(lambda: get_azure_ad_token_provider(azure_scope=f"{endpoint}/.default")())


async def provider_billing_post_json(
    url: str, body: Mapping[str, object], headers: Mapping[str, str]
) -> httpx.Response:
    client: Final = provider_billing_client()
    return await client.post(url, json=dict(body), headers=dict(headers), timeout=PROVIDER_BILLING_TIMEOUT_SECONDS)


def _http_failure(response: httpx.Response) -> AzureCostManagementRequestFailed:
    return AzureCostManagementRequestFailed(f"HTTP {response.status_code}: {response.text[:300]}")


def _usage_date(value: str) -> date:
    """Cost Management returns UsageDate as the number YYYYMMDD."""
    if len(value) != 8 or not value.isdigit():
        raise ValueError(f"UsageDate {value!r} is not YYYYMMDD")
    return date(int(value[:4]), int(value[4:6]), int(value[6:]))


def _daily_costs(page: _QueryProperties) -> tuple[tuple[str, float], ...] | AzureCostManagementRequestFailed:
    names: Final = tuple(column.name for column in page.columns)
    if _COST_COLUMN not in names or _DATE_COLUMN not in names:
        return AzureCostManagementRequestFailed(f"unexpected response shape: columns {names}")
    cost_at: Final = names.index(_COST_COLUMN)
    date_at: Final = names.index(_DATE_COLUMN)
    try:
        return tuple((_usage_date(str(row[date_at])).isoformat(), float(row[cost_at] or 0)) for row in page.rows)
    except (ValueError, IndexError) as exc:
        return AzureCostManagementRequestFailed(f"unexpected response shape: {exc}")


def _covers(outer: str, inner: str) -> bool:
    """Azure scope paths ignore case; a scope covers itself and every scope below it."""
    outer_path: Final = outer.strip("/").lower()
    inner_path: Final = inner.strip("/").lower()
    return inner_path == outer_path or inner_path.startswith(f"{outer_path}/")


def _nested_scopes(scopes: Sequence[str]) -> tuple[str, str] | None:
    """The first (outer, inner) pair of configured scopes where one covers the other."""
    return next(((outer, inner) for outer, inner in permutations(scopes, 2) if _covers(outer, inner)), None)


def _daily_query_windows(start_date: date, end_date: date) -> tuple[tuple[date, date], ...]:
    """Cost Management shortens a daily query that spans more than a month, so a longer range is read in windows."""
    starts: Final = range(0, (end_date - start_date).days + 1, AZURE_COST_MANAGEMENT_MAX_DAILY_QUERY_DAYS)
    return tuple(
        (
            start_date + timedelta(days=offset),
            min(end_date, start_date + timedelta(days=offset + AZURE_COST_MANAGEMENT_MAX_DAILY_QUERY_DAYS - 1)),
        )
        for offset in starts
    )


async def fetch_azure_daily_costs(
    start_date: date,
    end_date: date,
    *,
    scopes: Sequence[str],
    service_names: Sequence[str] = (),
    endpoint: str | None = None,
    token: AzureTokenProvider = azure_management_token,
    http_post: BillingHttpPostJson = provider_billing_post_json,
) -> Mapping[str, float] | AzureCostManagementRequestFailed:
    """Actual cost in USD per UTC day (ISO date) summed over ``scopes`` for the closed range, following ``nextLink``."""
    overlap: Final = _nested_scopes(scopes)
    if overlap is not None:
        return AzureCostManagementRequestFailed(
            f"scope {overlap[1]!r} is inside scope {overlap[0]!r}, so its charges would be counted twice"
        )
    base: Final = (endpoint or AZURE_COST_MANAGEMENT_DEFAULT_ENDPOINT).rstrip("/")
    by_service: Final = {
        "filter": {"dimensions": {"name": "ServiceName", "operator": "In", "values": [*service_names]}}
    }

    def query_for(window_start: date, window_end: date) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "type": "ActualCost",
                "timeframe": "Custom",
                "timePeriod": {
                    "from": f"{window_start.isoformat()}T00:00:00Z",
                    "to": f"{window_end.isoformat()}T23:59:59Z",
                },
                "dataset": {
                    "granularity": "Daily",
                    "aggregation": {"totalCost": {"name": _COST_COLUMN, "function": "Sum"}},
                    **(by_service if service_names else {}),
                },
            }
        )

    try:
        bearer: Final = await token(base)
    except Exception as exc:  # noqa: BLE001  # azure-identity raises many types; each means the bill is unreadable
        return AzureCostManagementRequestFailed(f"could not get an Azure token for {base}: {exc}")
    headers: Final = MappingProxyType({"Authorization": f"Bearer {bearer}"})

    async def fetch_from(
        url: str, query: Mapping[str, object]
    ) -> tuple[tuple[str, float], ...] | AzureCostManagementRequestFailed:
        try:
            response: Final = await http_post(url, query, headers)
        except httpx.HTTPStatusError as exc:
            return _http_failure(exc.response)
        except PROVIDER_BILLING_TRANSPORT_ERRORS as exc:
            return AzureCostManagementRequestFailed(f"request failed: could not reach {base} ({type(exc).__name__})")
        if response.status_code == 204:  # Query - Usage answers 204 No Content when the scope has no charges
            return ()
        if response.status_code != 200:
            return _http_failure(response)
        try:
            page: Final = _QueryPage.model_validate(response.json()).properties
        except (ValueError, ValidationError) as exc:
            return AzureCostManagementRequestFailed(f"unexpected response shape: {exc}")
        costs: Final = _daily_costs(page)
        if isinstance(costs, AzureCostManagementRequestFailed) or not page.next_link:
            return costs
        rest: Final = await fetch_from(page.next_link, query)
        return rest if isinstance(rest, AzureCostManagementRequestFailed) else costs + rest

    per_scope: Final = [
        await fetch_from(
            f"{base}/{scope.strip('/')}/providers/Microsoft.CostManagement/query"
            f"?api-version={AZURE_COST_MANAGEMENT_API_VERSION}",
            query_for(window_start, window_end),
        )
        for scope, (window_start, window_end) in product(scopes, _daily_query_windows(start_date, end_date))
    ]
    failed: Final = next((costs for costs in per_scope if isinstance(costs, AzureCostManagementRequestFailed)), None)
    if failed is not None:
        return failed
    rows: Final = tuple(
        chain.from_iterable(costs for costs in per_scope if not isinstance(costs, AzureCostManagementRequestFailed))
    )
    return MappingProxyType(
        {day: sum(cost for other, cost in rows if other == day) for day in {day for day, _ in rows}}
    )
