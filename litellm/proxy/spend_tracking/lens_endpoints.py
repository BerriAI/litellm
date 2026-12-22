from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from itertools import groupby
from operator import itemgetter
from types import MappingProxyType
from typing import Final, Literal, TypeVar, cast  # noqa: TID251  # the cost map is untyped JSON

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.proxy._types import CommonProxyErrors, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.common_daily_activity import (
    InvalidDateRange,
    parse_canonical_date_range,
    raise_public,
)
from litellm.proxy.spend_tracking.lens_roi import (
    GITHUB_NOT_CONNECTED,
    LensRoi,
    PullRequestReport,
    github_connected,
    load_report,
    merged_by_person,
)
from litellm.proxy.spend_tracking.spend_management_endpoints import is_admin_view_safe
from litellm.proxy.utils import PrismaClient, query_raw_within_statement_timeout

router: Final = APIRouter()

_K = TypeVar("_K")
_TASK_PREFIX: Final = "lens:task:"
_DIFFICULTY_PREFIX: Final = "lens:difficulty:"
_ROUTINE_DIFFICULTIES: Final = frozenset((f"{_DIFFICULTY_PREFIX}1", f"{_DIFFICULTY_PREFIX}2"))
_MIN_MONTHLY_SAVINGS: Final = 50.0
_LOW_CACHE_SHARE_RATIO: Final = 0.5

_KEY_JOIN: Final = """
LEFT JOIN "LiteLLM_VerificationToken" k ON k.token = d.api_key
LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = k.team_id
WHERE d.date >= $1 AND d.date <= $2
  AND ($3::text IS NULL OR COALESCE(k.organization_id, t.organization_id) = $3)"""

_LENS_ROWS_SQL: Final = f"""
SELECT d.tag, substr(d.date, 1, 7) AS month, d.model, d.custom_llm_provider,
       k.team_id, t.team_alias, SUM(d.spend) AS spend,
       SUM(d.prompt_tokens) AS prompt_tokens, SUM(d.cache_read_input_tokens) AS cache_read_tokens
FROM "LiteLLM_DailyTagSpend" d {_KEY_JOIN} AND d.tag LIKE 'lens:%'
GROUP BY 1, 2, 3, 4, 5, 6"""

_TOTALS_SQL: Final = f"""
SELECT substr(d.date, 1, 7) AS month, SUM(d.spend) AS spend,
       SUM(d.prompt_tokens + d.completion_tokens) AS tokens
FROM "LiteLLM_DailyUserSpend" d {_KEY_JOIN}
GROUP BY 1"""

_SESSIONS_SQL: Final = """
SELECT COUNT(DISTINCT s.session_id) AS sessions
FROM "LiteLLM_SpendLogs" s
WHERE s."startTime" >= $1::date AND s."startTime" < $2::date + 1
  AND ($3::text IS NULL OR s.organization_id = $3)
  AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(s.request_tags) tag WHERE tag LIKE 'lens:task:%')"""

_PEOPLE_SQL: Final = """
SELECT k.user_id, u.user_email, substr(d.tag, 11) AS task, SUM(d.spend) AS spend
FROM "LiteLLM_DailyTagSpend" d
JOIN "LiteLLM_VerificationToken" k ON k.token = d.api_key
LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = k.user_id
WHERE d.date >= $1 AND d.date <= $2 AND k.team_id = $3 AND d.tag LIKE 'lens:task:%'
GROUP BY 1, 2, 3"""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class LensRow(_Frozen):
    tag: str
    month: str
    model: str | None = None
    custom_llm_provider: str | None = None
    team_id: str | None = None
    team_alias: str | None = None
    spend: float = 0.0
    prompt_tokens: float = 0.0
    cache_read_tokens: float = 0.0


class _TotalsRow(_Frozen):
    month: str
    spend: float | None = None
    tokens: float | None = None


class _SessionsRow(_Frozen):
    sessions: int = 0


class _PersonRow(_Frozen):
    user_id: str | None = None
    user_email: str | None = None
    task: str
    spend: float = 0.0


class TaskSpend(_Frozen):
    task: str
    spend: float


class TeamSpend(_Frozen):
    team_id: str | None
    team_alias: str | None
    spend: float
    merged_prs: int | None = None
    by_task: Mapping[str, float]


class MonthSpend(_Frozen):
    month: str
    spend: float
    merged_prs: int | None = None


class Optimization(_Frozen):
    kind: Literal["routine_on_expensive_model", "low_cache_hit_rate"]
    title: str
    detail: str
    monthly_savings: float


class SpendInsights(_Frozen):
    total_spend: float
    labeled_spend: float
    total_tokens: int
    sessions: int
    by_task: Sequence[TaskSpend]
    by_team: Sequence[TeamSpend]
    by_month: Sequence[MonthSpend]
    roi: LensRoi
    optimize: Sequence[Optimization]


class PersonSpend(_Frozen):
    user_id: str | None
    user_email: str | None
    spend: float
    merged_prs: int | None = None
    by_task: Mapping[str, float]


class Price(_Frozen):
    model: str
    provider: str
    per_token: float
    input: float
    cache_read: float


PriceLookup = Callable[[str, str | None], Price | None]


def _sum_by(pairs: Iterable[tuple[_K, float]]) -> Mapping[_K, float]:
    ordered: Final = sorted(pairs, key=lambda pair: repr(pair[0]))
    return MappingProxyType(
        {key: sum(value for _, value in group) for key, group in groupby(ordered, lambda pair: pair[0])}
    )


class _CostEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    input_cost_per_token: float | None = None
    output_cost_per_token: float | None = None
    cache_read_input_token_cost: float | None = None
    litellm_provider: str | None = None
    mode: str | None = None
    supports_function_calling: bool | None = None
    deprecation_date: str | None = None


def _cost_entry(entry: object) -> _CostEntry | None:
    try:
        return _CostEntry.model_validate(entry)
    except ValidationError:
        return None


def _cost_map() -> Mapping[str, object]:
    return cast(Mapping[str, object], litellm.model_cost)  # cast-ok: the cost map is a JSON object keyed by model


def _price(model: str, entry: _CostEntry | None) -> Price | None:
    if entry is None or entry.input_cost_per_token is None or entry.output_cost_per_token is None:
        return None
    if entry.litellm_provider is None:
        return None
    return Price(
        model=model,
        provider=entry.litellm_provider,
        per_token=entry.input_cost_per_token + entry.output_cost_per_token,
        input=entry.input_cost_per_token,
        cache_read=entry.cache_read_input_token_cost
        if entry.cache_read_input_token_cost is not None
        else entry.input_cost_per_token,
    )


def cost_map_price(model: str, provider: str | None) -> Price | None:
    costs: Final = _cost_map()
    return _price(model, _cost_entry(costs.get(model) or costs.get(f"{provider}/{model}")))


def _is_current_chat_model(entry: _CostEntry | None, provider: str, today: date) -> bool:
    return (
        entry is not None
        and entry.litellm_provider == provider
        and entry.mode == "chat"
        and entry.supports_function_calling is True
        and (entry.deprecation_date or "9999-12-31") > today.isoformat()
    )


def _cheaper_catalog_model(expensive: Price, today: date) -> Price | None:
    entries: Final = ((name, _cost_entry(raw)) for name, raw in _cost_map().items())
    candidates: Final = (
        _price(name, entry) for name, entry in entries if _is_current_chat_model(entry, expensive.provider, today)
    )
    cheaper: Final = tuple(
        price for price in candidates if price is not None and 0 < price.per_token < expensive.per_token
    )
    return min(cheaper, key=lambda price: price.per_token, default=None)


def _routine_on_expensive_model(
    rows: Sequence[LensRow], price_of: PriceLookup, monthly_factor: float, today: date
) -> tuple[Optimization, ...]:
    in_use: Final = {
        price.model: price
        for price in (price_of(row.model, row.custom_llm_provider) for row in rows if row.model and row.spend > 0)
        if price is not None and price.per_token > 0
    }
    expensive: Final = max(in_use.values(), key=lambda price: price.per_token, default=None)
    if expensive is None:
        return ()
    cheaper_in_use: Final = min(
        (
            price
            for price in in_use.values()
            if price.provider == expensive.provider and price.per_token < expensive.per_token
        ),
        key=lambda price: price.per_token,
        default=None,
    )
    cheaper: Final = cheaper_in_use or _cheaper_catalog_model(expensive, today)
    routine_spend: Final = sum(
        row.spend for row in rows if row.tag in _ROUTINE_DIFFICULTIES and row.model == expensive.model
    )
    if cheaper is None or routine_spend <= 0:
        return ()
    discount: Final = 1 - cheaper.per_token / expensive.per_token
    savings: Final = routine_spend * discount * monthly_factor
    if savings < _MIN_MONTHLY_SAVINGS:
        return ()
    return (
        Optimization(
            kind="routine_on_expensive_model",
            title=f"Move routine tasks from {expensive.model} to {cheaper.model}",
            detail=(
                f"${routine_spend:,.2f} of difficulty 1-2 work ran on {expensive.model}, the most expensive model in use. "
                f"{cheaper.model} costs {discount:.0%} less per token"
            ),
            monthly_savings=round(savings, 2),
        ),
    )


def _low_cache_hit_rate(
    rows: Sequence[LensRow], price_of: PriceLookup, monthly_factor: float
) -> tuple[Optimization, ...]:
    task_rows: Final = tuple(row for row in rows if row.tag.startswith(_TASK_PREFIX))
    org_prompt: Final = sum(row.prompt_tokens for row in task_rows)
    if org_prompt <= 0:
        return ()
    org_share: Final = sum(row.cache_read_tokens for row in task_rows) / org_prompt
    team_prompt: Final = _sum_by((row.team_id, row.prompt_tokens) for row in task_rows if row.team_id)
    team_cached: Final = _sum_by((row.team_id, row.cache_read_tokens) for row in task_rows if row.team_id)
    team_share: Final = {
        team: team_cached.get(team, 0.0) / prompt for team, prompt in team_prompt.items() if prompt > 0
    }
    lagging: Final = {team: share for team, share in team_share.items() if share < org_share * _LOW_CACHE_SHARE_RATIO}

    def read_discount(row: LensRow) -> float:
        price: Final = price_of(row.model, row.custom_llm_provider) if row.model else None
        return 0.0 if price is None else max(price.input - price.cache_read, 0.0)

    savings: Final = _sum_by(
        (row.team_id, (org_share - lagging[row.team_id]) * row.prompt_tokens * read_discount(row) * monthly_factor)
        for row in task_rows
        if row.team_id in lagging
    )
    aliases: Final = {row.team_id: row.team_alias for row in task_rows}
    return tuple(
        Optimization(
            kind="low_cache_hit_rate",
            title=f"Raise prompt cache hits for {aliases.get(team) or team}",
            detail=f"{lagging[team]:.0%} of input tokens were cache reads, against {org_share:.0%} across the org",
            monthly_savings=round(amount, 2),
        )
        for team, amount in sorted(savings.items(), key=itemgetter(1), reverse=True)
        if amount >= _MIN_MONTHLY_SAVINGS
    )


def optimizations(
    rows: Sequence[LensRow], days: int, price_of: PriceLookup = cost_map_price, today: date | None = None
) -> tuple[Optimization, ...]:
    monthly_factor: Final = 30 / max(days, 1)
    return (
        *_routine_on_expensive_model(rows, price_of, monthly_factor, today or date.today()),
        *_low_cache_hit_rate(rows, price_of, monthly_factor),
    )


def _by_task(rows: Iterable[tuple[str, float]]) -> Mapping[str, float]:
    return _sum_by(rows)


def build_insights(
    rows: Sequence[LensRow],
    totals: Sequence[_TotalsRow],
    sessions: int,
    days: int,
    today: date | None = None,
    prs: PullRequestReport = GITHUB_NOT_CONNECTED,
) -> SpendInsights:
    task_rows: Final = tuple(row for row in rows if row.tag.startswith(_TASK_PREFIX))
    team_keys: Final = sorted({(row.team_id, row.team_alias) for row in task_rows}, key=repr)
    team_tasks: Final = {
        team: _by_task((row.tag.removeprefix(_TASK_PREFIX), row.spend) for row in task_rows if row.team_id == team[0])
        for team in team_keys
    }
    month_spend: Final = {row.month: row.spend or 0.0 for row in totals}
    return SpendInsights(
        total_spend=sum(row.spend or 0.0 for row in totals),
        labeled_spend=sum(row.spend for row in task_rows),
        total_tokens=int(sum(row.tokens or 0.0 for row in totals)),
        sessions=sessions,
        by_task=sorted(
            (
                TaskSpend(task=task, spend=spend)
                for task, spend in _by_task(
                    (row.tag.removeprefix(_TASK_PREFIX), row.spend) for row in task_rows
                ).items()
            ),
            key=lambda item: item.spend,
            reverse=True,
        ),
        by_team=sorted(
            (
                TeamSpend(
                    team_id=team_id,
                    team_alias=alias,
                    spend=sum(tasks.values()),
                    merged_prs=prs.merged_by_team(team_id),
                    by_task=tasks,
                )
                for (team_id, alias), tasks in team_tasks.items()
            ),
            key=lambda item: item.spend,
            reverse=True,
        ),
        by_month=tuple(
            MonthSpend(month=month, spend=month_spend.get(month, 0.0), merged_prs=prs.merged_in_month(month))
            for month in sorted({*month_spend, *prs.by_month})
        ),
        roi=prs.roi,
        optimize=optimizations(rows, days, today=today),
    )


def _require_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    if not is_admin_view_safe(user_api_key_dict=user_api_key_dict):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail={"error": "Lens Spend Insights is admin only"}
        )


def _prisma() -> PrismaClient:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": CommonProxyErrors.db_not_connected_error.value})
    return prisma_client


def _date_range(start_date: str, end_date: str) -> tuple[date, date]:
    parsed: Final = parse_canonical_date_range(start_date, end_date)
    if isinstance(parsed, InvalidDateRange):
        raise_public(parsed)
    return parsed.start, parsed.end


@router.get(
    "/lens/spend-insights",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=SpendInsights,
)
async def lens_spend_insights(
    start_date: str,
    end_date: str,
    organization_id: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    connected: bool = Depends(github_connected),
) -> SpendInsights:
    """Where AI spend goes by task, team and month, cost per merged PR, and savings suggestions."""
    _require_admin(user_api_key_dict)
    start, end = _date_range(start_date, end_date)
    prisma_client: Final = _prisma()
    params: Final = (start.isoformat(), end.isoformat(), organization_id)

    async def read(sql: str) -> Sequence[Mapping[str, object]]:
        return await query_raw_within_statement_timeout(prisma_client, sql, *params, what="Lens spend insights")

    rows: Final = TypeAdapter(tuple[LensRow, ...]).validate_python(await read(_LENS_ROWS_SQL))
    totals: Final = TypeAdapter(tuple[_TotalsRow, ...]).validate_python(await read(_TOTALS_SQL))
    sessions: Final = TypeAdapter(tuple[_SessionsRow, ...]).validate_python(await read(_SESSIONS_SQL))
    prs: Final = await load_report(prisma_client, start, end, organization_id, connected)
    return build_insights(rows, totals, sessions[0].sessions if sessions else 0, (end - start).days + 1, prs=prs)


@router.get(
    "/lens/spend-insights/teams/{team_id}/people",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=list[PersonSpend],
)
async def lens_team_people(
    team_id: str,
    start_date: str,
    end_date: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    connected: bool = Depends(github_connected),
) -> list[PersonSpend]:
    """Lens spend for each person on one team, split by task."""
    _require_admin(user_api_key_dict)
    start, end = _date_range(start_date, end_date)
    prisma_client: Final = _prisma()
    raw: Final = await query_raw_within_statement_timeout(
        prisma_client, _PEOPLE_SQL, start.isoformat(), end.isoformat(), team_id, what="Lens spend insights"
    )
    rows: Final = TypeAdapter(tuple[_PersonRow, ...]).validate_python(raw)
    merged: Final = await merged_by_person(prisma_client, start, end, team_id, connected)
    people: Final = sorted({(row.user_id, row.user_email) for row in rows}, key=repr)
    return sorted(
        (_person(user_id, email, rows, merged) for user_id, email in people),
        key=lambda person: person.spend,
        reverse=True,
    )


def _person(
    user_id: str | None, email: str | None, rows: Sequence[_PersonRow], merged: Mapping[str, int] | None
) -> PersonSpend:
    tasks: Final = _by_task((row.task, row.spend) for row in rows if row.user_id == user_id)
    return PersonSpend(
        user_id=user_id,
        user_email=email,
        spend=sum(tasks.values()),
        merged_prs=None if merged is None else merged.get(user_id or "", 0),
        by_task=tasks,
    )
