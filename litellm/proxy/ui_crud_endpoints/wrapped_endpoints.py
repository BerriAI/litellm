from collections.abc import Sequence
from datetime import date, datetime, timezone
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import TypeAdapter

from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.utils import query_raw_rows
from litellm.types.llms.base import LiteLLMBaseModel

router: Final = APIRouter()

_YEARLY_USAGE: Final = """
    WITH usage AS (
        SELECT date, COALESCE(NULLIF(model_group, ''), NULLIF(model, '')) AS model_name,
            NULLIF(custom_llm_provider, '') AS provider, api_requests,
            prompt_tokens, completion_tokens, spend, prompt_caching_savings_spend
        FROM "LiteLLM_DailyUserSpend"
        WHERE date >= $1 AND date <= $2
    )
    SELECT CASE WHEN GROUPING(date) = 0 THEN 'day'
                WHEN GROUPING(model_name) = 0 THEN 'model' ELSE 'provider' END AS kind,
        COALESCE(date, model_name, provider) AS label,
        SUM(api_requests)::bigint AS requests,
        CASE WHEN GROUPING(date) = 0 THEN SUM(prompt_tokens + completion_tokens)::bigint ELSE 0 END AS tokens,
        CASE WHEN GROUPING(date) = 0 THEN SUM(spend) ELSE 0 END AS spend,
        CASE WHEN GROUPING(date) = 0 THEN SUM(prompt_caching_savings_spend) ELSE 0 END AS cache_savings
    FROM usage
    GROUP BY GROUPING SETS ((date), (model_name), (provider))
"""

_WEEKDAYS: Final = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class _UsageRow(LiteLLMBaseModel):
    kind: Literal["day", "model", "provider"]
    label: str | None
    requests: int
    tokens: int
    spend: float
    cache_savings: float


_USAGE_ROWS: Final = TypeAdapter(tuple[_UsageRow, ...])


class WrappedDay(LiteLLMBaseModel):
    date: date
    requests: int


class WrappedProvider(LiteLLMBaseModel):
    name: str | None
    percent: float


class WrappedSummary(LiteLLMBaseModel):
    year: int
    total_requests: int
    total_tokens: int
    total_spend: float
    cache_savings: float
    top_model: str | None
    models_used: int
    providers: tuple[WrappedProvider, ...]
    peak_day: WrappedDay
    busiest_weekday: str
    monthly_requests: tuple[int, ...]
    daily_requests: tuple[WrappedDay, ...]
    gateway_level: Literal["active", "single_model", "multi_model", "multi_provider"]

    @classmethod
    def from_usage(cls, year: int, rows: Sequence[_UsageRow]) -> "WrappedSummary | None":
        date_rows: Final = tuple(row for row in rows if row.kind == "day" and row.label is not None)
        total_requests: Final = sum(row.requests for row in date_rows)
        if total_requests == 0:
            return None
        days: Final = tuple(
            sorted(
                (
                    WrappedDay(date=date.fromisoformat(row.label), requests=row.requests)
                    for row in date_rows
                    if row.label is not None and row.requests > 0
                ),
                key=lambda day: day.date,
            )
        )
        models: Final = _ranked_usage(rows, "model")
        providers: Final = _ranked_usage(rows, "provider")
        provider_count: Final = sum(row.label is not None for row in providers)
        weekdays: Final = tuple(
            sum(day.requests for day in days if day.date.weekday() == weekday) for weekday in range(7)
        )
        return cls(
            year=year,
            total_requests=total_requests,
            total_tokens=sum(row.tokens for row in date_rows),
            total_spend=sum(row.spend for row in date_rows),
            cache_savings=sum(row.cache_savings for row in date_rows),
            top_model=next((row.label for row in models), None),
            models_used=len(models),
            providers=tuple(
                WrappedProvider(name=row.label, percent=100 * row.requests / total_requests) for row in providers
            ),
            peak_day=max(days, key=lambda day: day.requests),
            busiest_weekday=_WEEKDAYS[max(range(7), key=weekdays.__getitem__)],
            monthly_requests=tuple(
                sum(day.requests for day in days if day.date.month == month) for month in range(1, 13)
            ),
            daily_requests=days,
            gateway_level=(
                "multi_provider"
                if provider_count > 1
                else "multi_model"
                if len(models) > 1
                else "single_model"
                if models
                else "active"
            ),
        )


def _ranked_usage(rows: Sequence[_UsageRow], kind: Literal["model", "provider"]) -> tuple[_UsageRow, ...]:
    return tuple(
        sorted(
            (
                row
                for row in rows
                if row.kind == kind and row.requests > 0 and (kind == "provider" or row.label is not None)
            ),
            key=lambda row: (-row.requests, row.label or ""),
        )
    )


@router.get("/wrapped/summary", tags=["Budget & Spend Tracking"], response_model=WrappedSummary | None)
async def get_wrapped_summary(
    caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    response: Response,
    year: Annotated[
        int | None, Query(ge=1, le=9999, description="Calendar year, defaults to the current UTC year")
    ] = None,
) -> WrappedSummary | None:
    """Summarize one calendar year of usage across this gateway for a proxy admin."""
    from litellm.proxy.proxy_server import prisma_client

    if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can view LiteLLM Wrapped")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail=CommonProxyErrors.db_not_connected_error.value)

    selected_year: Final = year if year is not None else datetime.now(timezone.utc).year
    rows: Final = await query_raw_rows(
        prisma_client.db, _YEARLY_USAGE, date(selected_year, 1, 1).isoformat(), date(selected_year, 12, 31).isoformat()
    )
    response.headers["Cache-Control"] = "no-store"
    return WrappedSummary.from_usage(selected_year, _USAGE_ROWS.validate_python(rows))
