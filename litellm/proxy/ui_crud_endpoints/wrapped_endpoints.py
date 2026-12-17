import sys
from asyncio import Task, create_task, sleep
from calendar import monthrange
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from heapq import nsmallest
from itertools import groupby
from os import getenv
from statistics import median
from typing import Annotated, Final, Literal, Protocol, TypeAlias
from urllib.parse import parse_qs, urlsplit
from weakref import ReferenceType, ref

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import ConfigDict, TypeAdapter
from redis.exceptions import RedisError

from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError
from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.utils import PrismaClient, query_raw_within_statement_timeout
from litellm.types.llms.base import LiteLLMBaseModel

if sys.version_info >= (3, 11):
    from asyncio import timeout

    _AsyncTimeoutError: Final = TimeoutError
else:
    from asyncio import TimeoutError as _AsyncTimeoutError

    from async_timeout import timeout

router: Final = APIRouter()

_DAILY_USAGE: Final = """
    WITH daily AS (
        SELECT date AS label, SUM(api_requests)::bigint AS requests,
            SUM(prompt_tokens + completion_tokens)::bigint AS tokens,
            SUM(spend) AS spend, SUM(prompt_caching_savings_spend) AS cache_savings
        FROM "LiteLLM_DailyUserSpend"
        WHERE date BETWEEN $1 AND $2 {user_filter}
        GROUP BY date
    ), models AS (
        SELECT COALESCE(NULLIF(model_group, ''), NULLIF(model, '')) AS label, SUM(api_requests)::bigint AS requests
        FROM "LiteLLM_DailyUserSpend"
        WHERE date BETWEEN $1 AND $2 {user_filter}
        GROUP BY 1
        HAVING SUM(api_requests) > 0
    ), providers AS (
        SELECT NULLIF(custom_llm_provider, '') AS label, SUM(api_requests)::bigint AS requests
        FROM "LiteLLM_DailyUserSpend"
        WHERE date BETWEEN $1 AND $2 {user_filter}
        GROUP BY 1
        HAVING SUM(api_requests) > 0
    )
"""

_RANKED_USAGE: Final = """
    SELECT 'day' AS kind, daily.*, NULL::text AS display_name FROM daily
    UNION ALL SELECT 'model', label, requests, 0, 0, 0, NULL FROM models WHERE label IS NOT NULL
    UNION ALL SELECT 'provider', label, requests, 0, 0, 0, NULL FROM providers
"""

_CHUNK_USAGE: Final = (
    _DAILY_USAGE.format(user_filter="")
    + """
    , agents AS (
        SELECT agent_id, SUM(api_requests)::bigint AS requests
        FROM "LiteLLM_DailyAgentSpend"
        WHERE date BETWEEN $1 AND $2 AND agent_id IS NOT NULL AND agent_id <> ''
        GROUP BY agent_id
        HAVING SUM(api_requests) > 0
    ), clients AS (
        SELECT substr(tag, 13) AS label, SUM(api_requests)::bigint AS requests
        FROM "LiteLLM_DailyTagSpend"
        WHERE date BETWEEN $1 AND $2 AND tag LIKE 'User-Agent: _%' AND strpos(tag, '/') = 0
        GROUP BY tag
        HAVING SUM(api_requests) > 0
    )
"""
    + _RANKED_USAGE
    + """
    UNION ALL
    SELECT 'agent', agents.agent_id, requests, 0, 0, 0, a.agent_name
    FROM agents LEFT JOIN "LiteLLM_AgentsTable" a USING (agent_id)
    UNION ALL SELECT 'client', label, requests, 0, 0, 0, NULL FROM clients
    LIMIT $3
"""
)

_PERSONAL_CHUNK_USAGE: Final = _DAILY_USAGE.format(user_filter="AND user_id = $4") + _RANKED_USAGE + "LIMIT $3"


class _SummaryCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, *, ttl: int, replace_ttl: bool) -> None: ...


def _new_cache() -> _SummaryCache:
    return InMemoryCache(max_size_in_memory=8)


_SUMMARY_CACHE: Final = _new_cache()
_STATEMENT_TIMEOUT: Final = timedelta(seconds=2)
_CHUNK_ROWS: Final = 100_000
_YEAR_GROUPS: Final = 250_000
_REFRESH_SECONDS: Final = 240
_REDIS_SECONDS: Final = 0.5
_CACHE_RETRIES: Final = 3
_PREPARING: Final = '{"status":"preparing"}'
_PARTIAL: Final = '{"status":"partial"}'
_WRAPPED_SUMMARY_TARGET: Final = "wrapped_summary"
_WEEKDAYS: Final = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


_RankKind: TypeAlias = Literal["model", "provider", "agent", "client"]


class _UsageRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["day", "model", "provider", "agent", "client"]
    label: str | None
    requests: int
    tokens: int
    spend: float
    cache_savings: float
    display_name: str | None = None


_USAGE_ROWS: Final = TypeAdapter(tuple[_UsageRow, ...])


class WrappedDay(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    date: date
    requests: int


class WrappedProvider(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str | None
    percent: float


class WrappedRank(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    requests: int


class WrappedGrowth(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    first_month: int
    last_month: int
    multiple: float


class WrappedInsights(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    growth: WrappedGrowth | None
    breakout_multiple: float | None
    longest_streak_days: int
    top_model_share: float | None
    top_ai_tool: WrappedRank | None


_AI_TOOLS: Final = (
    ("Claude Code", ("claude code", "claude cli")),
    ("Codex", ("codex", "codex cli", "codex cli rs", "codex tui", "codex desktop", "codex vscode", "codex exec")),
    ("Cursor", ("cursor", "cursor agent", "cursor cli")),
    ("GitHub Copilot", ("github copilot", "copilot chat", "copilot cli")),
    ("Gemini CLI", ("gemini cli",)),
    ("OpenCode", ("opencode",)),
)


def _top_ai_tool(rows: Sequence[_UsageRow]) -> WrappedRank | None:
    clients: Final = tuple(
        (row.label.casefold().replace("-", " ").replace("_", " "), row.requests)
        for row in rows
        if row.kind == "client" and row.label is not None and row.requests > 0
    )
    ranked: Final = (
        WrappedRank(name=name, requests=sum(requests for label, requests in clients if label in aliases))
        for name, aliases in _AI_TOOLS
    )
    return max((tool for tool in ranked if tool.requests > 0), key=lambda tool: tool.requests, default=None)


def _growth(monthly_requests: tuple[int, ...]) -> WrappedGrowth | None:
    active: Final = tuple((month, requests) for month, requests in enumerate(monthly_requests, 1) if requests > 0)
    if len(active) < 2:
        return None
    first, last = active[0], active[-1]
    multiple: Final = last[1] / first[1]
    return WrappedGrowth(first_month=first[0], last_month=last[0], multiple=multiple) if multiple >= 2 else None


def _insights(
    days: tuple[WrappedDay, ...],
    peak: WrappedDay,
    monthly_requests: tuple[int, ...],
    model_share: float | None,
    top_ai_tool: WrappedRank | None,
) -> WrappedInsights:
    baseline: Final = tuple(day.requests for day in days if day.date != peak.date)
    multiple: Final = peak.requests / median(baseline) if len(baseline) >= 5 else 0
    streaks: Final = groupby(enumerate(days), key=lambda entry: entry[1].date.toordinal() - entry[0])
    return WrappedInsights(
        growth=_growth(monthly_requests),
        breakout_multiple=multiple if multiple >= 2 else None,
        longest_streak_days=max((sum(1 for _ in group) for _, group in streaks), default=0),
        top_model_share=model_share,
        top_ai_tool=top_ai_tool,
    )


class WrappedSummary(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    year: int
    partial: bool
    total_requests: int
    total_tokens: int
    total_spend: float
    cache_savings: float
    top_model: str | None
    top_models: tuple[WrappedRank, ...] = ()
    models_used: int
    providers: tuple[WrappedProvider, ...]
    top_agents: tuple[WrappedRank, ...]
    top_clients: tuple[WrappedRank, ...]
    peak_day: WrappedDay
    busiest_weekday: str
    monthly_requests: tuple[int, ...]
    daily_requests: tuple[WrappedDay, ...]
    gateway_level: Literal["active", "single_model", "multi_model", "multi_provider"]
    insights: WrappedInsights | None = None

    @classmethod
    def from_usage(cls, year: int, rows: Sequence[_UsageRow], partial: bool) -> "WrappedSummary | None":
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
        models: Final = _ranked_usage(rows, "model", limit=5)
        model: Final = next(iter(models), None)
        model_count: Final = sum(row.kind == "model" for row in rows)
        providers: Final = _ranked_usage(rows, "provider")
        provider_count: Final = sum(row.label is not None for row in providers)
        weekdays: Final = tuple(
            sum(day.requests for day in days if day.date.weekday() == weekday) for weekday in range(7)
        )
        peak: Final = max(days, key=lambda day: day.requests)
        monthly_requests: Final = tuple(
            sum(day.requests for day in days if day.date.month == month) for month in range(1, 13)
        )
        return cls(
            year=year,
            partial=partial,
            total_requests=total_requests,
            total_tokens=sum(row.tokens for row in date_rows),
            total_spend=sum(row.spend for row in date_rows),
            cache_savings=sum(row.cache_savings for row in date_rows),
            top_model=model.label if model else None,
            top_models=tuple(
                WrappedRank(name=row.label, requests=row.requests) for row in models if row.label is not None
            ),
            models_used=model_count,
            providers=tuple(
                WrappedProvider(name=row.label, percent=100 * row.requests / total_requests) for row in providers
            ),
            top_agents=_top_entries(rows, "agent"),
            top_clients=_top_entries(rows, "client"),
            peak_day=peak,
            busiest_weekday=_WEEKDAYS[max(range(7), key=weekdays.__getitem__)],
            monthly_requests=monthly_requests,
            daily_requests=days,
            gateway_level=(
                "multi_provider"
                if provider_count > 1
                else "multi_model"
                if model_count > 1
                else "single_model"
                if model_count
                else "active"
            ),
            insights=None
            if partial
            else _insights(
                days,
                peak,
                monthly_requests,
                model.requests / total_requests if model else None,
                _top_ai_tool(rows),
            ),
        )


def _ranked_usage(rows: Sequence[_UsageRow], kind: _RankKind, *, limit: int | None = None) -> Sequence[_UsageRow]:
    matching: Final = (row for row in rows if row.kind == kind and row.requests > 0)

    def order(row: _UsageRow) -> tuple[int, str]:
        return -row.requests, row.display_name or row.label or ""

    return sorted(matching, key=order) if limit is None else nsmallest(limit, matching, key=order)


def _top_entries(rows: Sequence[_UsageRow], kind: Literal["agent", "client"]) -> tuple[WrappedRank, ...]:
    return tuple(
        WrappedRank(name=row.display_name or row.label, requests=row.requests)
        for row in _ranked_usage(rows, kind, limit=3)
        if row.label is not None
    )


class _CachedSummary(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    database: ReferenceType[PrismaClient]
    json_body: str


class WrappedStatus(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["preparing", "partial"]


async def _read_chunk(database: PrismaClient, start: date, end: date, user_id: str | None) -> tuple[_UsageRow, ...]:
    await sleep(0.05)
    sql: Final = _CHUNK_USAGE if user_id is None else _PERSONAL_CHUNK_USAGE
    user_params: Final = () if user_id is None else (user_id,)
    rows: Final = await query_raw_within_statement_timeout(
        database,
        sql,
        start.isoformat(),
        end.isoformat(),
        _CHUNK_ROWS + 1,
        *user_params,
        what="LiteLLM Wrapped",
        timeout=_STATEMENT_TIMEOUT,
    )
    return _USAGE_ROWS.validate_python(rows)


class _UsageAccumulator:
    def __init__(self, user_id: str | None) -> None:
        self.rows: Final[dict[tuple[str, str | None], _UsageRow]] = {}  # mutable-ok: bounded incremental totals
        self.user_id: Final = user_id
        self.partial = False

    def add(self, rows: Sequence[_UsageRow]) -> None:
        for row in rows:
            key = (row.kind, row.label)
            previous = self.rows.get(key)
            if previous is not None:
                self.rows[key] = row.model_copy(update={"requests": previous.requests + row.requests})
            elif len(self.rows) < _YEAR_GROUPS or row.kind == "day":
                self.rows[key] = row
            else:
                self.partial = True


async def _merge_chunk(
    database: PrismaClient,
    start: date,
    end: date,
    merged: _UsageAccumulator,
) -> bool:
    try:
        rows: Final = await _read_chunk(database, start, end, merged.user_id)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        return await _split_chunk(database, start, end, merged)
    if len(rows) > _CHUNK_ROWS:
        return await _split_chunk(database, start, end, merged)

    merged.add(rows)
    return True


async def _split_chunk(
    database: PrismaClient,
    start: date,
    end: date,
    merged: _UsageAccumulator,
) -> bool:
    if start == end:
        return False
    midpoint: Final = start + (end - start) // 2
    left: Final = await _merge_chunk(database, start, midpoint, merged)
    right: Final = await _merge_chunk(database, midpoint + timedelta(days=1), end, merged)
    return left and right


async def _load_summary(database: PrismaClient, year: int, user_id: str | None) -> tuple[str, int]:
    merged: Final = _UsageAccumulator(user_id)
    try:
        async with timeout(_REFRESH_SECONDS):
            for month in range(1, 13):
                start = date(year, month, 1)
                end = date(year, month, monthrange(year, month)[1])
                if not await _merge_chunk(database, start, end, merged):
                    merged.partial = True
    except _AsyncTimeoutError:
        merged.partial = True
    summary: Final = WrappedSummary.from_usage(year, tuple(merged.rows.values()), merged.partial)
    body: Final = summary.model_dump_json() if summary is not None else _PARTIAL if merged.partial else "null"
    return body, 300 if summary is None or merged.partial else 86400


class _RedisSummaryCache(Protocol):
    async def async_get_cache(self, key: str, *, raise_on_error: bool) -> object: ...

    async def async_set_cache(self, key: str, value: object, *, ttl: int) -> object: ...


def _redis_store(cache: RedisCache) -> _RedisSummaryCache:
    return cache


def _cache_scope() -> str:
    url: Final = urlsplit(getenv("DATABASE_URL", ""))
    schema: Final = parse_qs(url.query).get("schema", ["public"])[0]
    identity: Final = f"{url.hostname}:{url.port or 5432}{url.path}:{schema}"
    return sha256(identity.encode()).hexdigest()


async def _cached_summary(database: PrismaClient, key: str, redis: RedisCache | None) -> str | None:
    if redis is not None:
        with service_target(_WRAPPED_SUMMARY_TARGET):
            async with timeout(_REDIS_SECONDS):
                body: Final = await _redis_store(redis).async_get_cache(key, raise_on_error=True)
        return body if isinstance(body, str) else None
    value: Final = _SUMMARY_CACHE.get_cache(key)
    return value.json_body if isinstance(value, _CachedSummary) and value.database() is database else None


async def _refresh_summary(
    database: PrismaClient, year: int, key: str, lock_key: str, redis: RedisCache | None, user_id: str | None
) -> None:
    if redis is None:
        await _publish_summary(database, year, key, redis, user_id)
        return
    lock: Final = PodLockManager(redis)
    async with timeout(_REDIS_SECONDS):
        acquired: Final = await lock.acquire_lock(lock_key, ttl=_REFRESH_SECONDS + 30, allow_reentrant=False)
    if acquired is not True:
        return
    try:
        await _publish_summary(database, year, key, redis, user_id)
    finally:
        try:
            async with timeout(_REDIS_SECONDS):
                await lock.release_lock(lock_key)
        except _AsyncTimeoutError:
            verbose_proxy_logger.warning("LiteLLM Wrapped lock will expire in Redis")


async def _publish_summary(
    database: PrismaClient, year: int, key: str, redis: RedisCache | None, user_id: str | None
) -> None:
    if await _cached_summary(database, key, redis) is not None:
        return
    result: Final = await _load_summary(database, year, user_id)
    body: Final = result[0]
    ttl: Final = result[1]
    if redis is None:
        _SUMMARY_CACHE.set_cache(key, _CachedSummary(database=ref(database), json_body=body), ttl=ttl, replace_ttl=True)
    else:
        with service_target(_WRAPPED_SUMMARY_TARGET):
            async with timeout(_REDIS_SECONDS):
                await _redis_store(redis).async_set_cache(key, body, ttl=ttl)


def _log_failed_refresh(task: Task[None]) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        verbose_proxy_logger.error("Could not prepare LiteLLM Wrapped", exc_info=error)


def _refresh_failed(task: Task[None]) -> bool:
    return task.done() and (task.cancelled() or task.exception() is not None)


class _WrappedRefresh:
    task: Task[None] | None = None
    key: str | None = None
    cache_failures = 0

    async def get_summary(
        self, database: PrismaClient, year: int, redis: RedisCache | None, user_id: str | None
    ) -> str:
        gateway_scope: Final = f"litellm:wrapped:v4:{_cache_scope()}"
        scope: Final = gateway_scope if user_id is None else f"{gateway_scope}:personal"
        key: Final = f"{scope}:{year}" if user_id is None else f"{scope}:{year}:{sha256(user_id.encode()).hexdigest()}"
        try:
            cached: Final = await _cached_summary(database, key, redis)
        except (RedisCircuitBreakerOpenError, RedisError, OSError, _AsyncTimeoutError):
            verbose_proxy_logger.warning("LiteLLM Wrapped shared cache is unavailable")
            self.cache_failures += 1
            return _PREPARING if self.cache_failures < _CACHE_RETRIES else _PARTIAL
        self.cache_failures = 0
        if cached is not None:
            return cached
        previous: Final = self.task
        if previous is not None and self.key == key and _refresh_failed(previous):
            self.task = None
            return _PARTIAL
        if previous is None or previous.done():
            task: Final = create_task(_refresh_summary(database, year, key, scope, redis, user_id))
            task.add_done_callback(_log_failed_refresh)
            self.task = task
            self.key = key
        return _PREPARING


_REFRESH: Final = _WrappedRefresh()
_PERSONAL_REFRESH: Final = _WrappedRefresh()


@router.get("/wrapped/summary", tags=["Budget & Spend Tracking"], response_model=WrappedSummary | WrappedStatus | None)
async def get_wrapped_summary(
    caller: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
    year: Annotated[
        int | None, Query(ge=1, le=9999, description="Calendar year, defaults to the current UTC year")
    ] = None,
    scope: Annotated[
        Literal["gateway", "personal"], Query(description="Gateway totals (proxy admins) or the caller's own usage")
    ] = "gateway",
) -> Response:
    """Summarize one calendar year of gateway or personal usage."""
    from litellm.proxy.proxy_server import prisma_client, redis_usage_cache

    if scope == "gateway" and caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can view LiteLLM Wrapped")
    user_id: Final = caller.user_id if scope == "personal" else None
    if scope == "personal" and not user_id:
        raise HTTPException(status_code=403, detail="Personal LiteLLM Wrapped requires an authenticated user")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail=CommonProxyErrors.db_not_connected_error.value)

    selected_year: Final = year if year is not None else datetime.now(timezone.utc).year
    refresh: Final = _PERSONAL_REFRESH if scope == "personal" else _REFRESH
    return Response(
        content=await refresh.get_summary(prisma_client, selected_year, redis_usage_cache, user_id),
        media_type="application/json",
        headers={"Cache-Control": "no-store"},
    )
