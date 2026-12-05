from asyncio import Event, wait
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.ui_crud_endpoints import wrapped_endpoints
from litellm.proxy.ui_crud_endpoints.wrapped_endpoints import _REFRESH, router


class _Gateway(SimpleNamespace):
    pass


def _row(
    kind: str,
    label: str | None,
    requests: int,
    tokens: int = 0,
    spend: float = 0,
    cache_savings: float = 0,
) -> dict[str, object]:
    return dict(
        kind=kind,
        label=label,
        requests=requests,
        tokens=tokens,
        spend=spend,
        cache_savings=cache_savings,
    )


class _UsageDatabase:
    def __init__(self, rows: tuple[dict[str, object], ...]) -> None:
        self.rows = rows
        self.reads = 0
        self.allow_read = Event()
        self.allow_read.set()

    @asynccontextmanager
    async def tx(self, **_kwargs: object):
        yield self

    async def execute_raw(self, _sql: str) -> None:
        pass

    async def query_raw(self, _sql: str, start: str, end: str, _limit: int) -> tuple[dict[str, object], ...]:
        await self.allow_read.wait()
        self.reads += 1
        return tuple(
            row
            for row in self.rows
            if start[5:] == "01-01"
            and row.get("kind") != "day"
            or row.get("kind") == "day"
            and start[5:] <= str(row.get("label"))[5:] <= end[5:]
        )


async def _request(
    role: LitellmUserRoles, query: str = "2026", *, caller_id: str | None = None, **params: str
) -> httpx.Response:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role, user_id=caller_id)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get("/wrapped/summary", params={"year": query, **params})


async def _prepared(year: str = "2026") -> httpx.Response:
    first: Final = await _request(LitellmUserRoles.PROXY_ADMIN, query=year)
    assert (first.status_code, first.json()) == (200, {"status": "preparing"})
    task: Final = _REFRESH.task
    assert task is not None
    await task
    return await _request(LitellmUserRoles.PROXY_ADMIN, query=year)


@pytest.mark.asyncio
async def test_wrapped_summarizes_one_gateway_and_ranks_by_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: Final = (
        _row("day", "2026-01-05", 8, 100, 1.25, 0.25),
        _row("day", "2026-03-02", 8, 80, 0.25),
        _row("day", "2026-03-03", 9, 220, 2, 0.5),
        _row("day", "2026-03-04", 0, 10, 0.5),
        _row("model", "large", 16),
        _row("model", "small", 9),
        _row("provider", "first", 10),
        _row("provider", "second", 12),
        _row("provider", None, 3),
        _row("agent", "Support", 4),
        _row("agent", "Triage", 8),
        _row("client", "Claude Code", 12),
        _row("client", "Cursor", 10),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=_UsageDatabase(rows)))

    response: Final = await _prepared()

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "year": 2026,
        "partial": False,
        "total_requests": 25,
        "total_tokens": 410,
        "total_spend": 4,
        "cache_savings": 0.75,
        "top_model": "large",
        "top_models": [{"name": "large", "requests": 16}, {"name": "small", "requests": 9}],
        "models_used": 2,
        "providers": [
            {"name": "second", "percent": 48},
            {"name": "first", "percent": 40},
            {"name": None, "percent": 12},
        ],
        "top_agents": [{"name": "Triage", "requests": 8}, {"name": "Support", "requests": 4}],
        "top_clients": [{"name": "Claude Code", "requests": 12}, {"name": "Cursor", "requests": 10}],
        "peak_day": {"date": "2026-03-03", "requests": 9},
        "busiest_weekday": "Monday",
        "monthly_requests": [8, 0, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "daily_requests": [
            {"date": "2026-01-05", "requests": 8},
            {"date": "2026-03-02", "requests": 8},
            {"date": "2026-03-03", "requests": 9},
        ],
        "gateway_level": "multi_provider",
        "insights": {
            "growth": {"first_month": 1, "last_month": 3, "multiple": 2.125},
            "breakout_multiple": None,
            "longest_streak_days": 2,
            "top_model_share": 0.64,
            "top_ai_tool": {"name": "Claude Code", "requests": 12},
        },
    }


@pytest.mark.asyncio
async def test_wrapped_compares_peak_to_other_active_days_and_tracks_streak_across_months(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows: Final = (
        _row("day", "2026-01-28", 20),
        _row("day", "2026-01-30", 10),
        _row("day", "2026-01-31", 10),
        _row("day", "2026-02-01", 100),
        _row("day", "2026-02-02", 0),
        _row("day", "2026-02-03", 10),
        _row("day", "2026-02-04", 20),
        _row("day", "2026-03-12", 20),
        _row("client", "curl", 90),
        _row("client", "codex_cli", 35),
        _row("client", "Codex", 15),
        _row("client", "cursor-agent", 45),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=_UsageDatabase(rows)))

    response: Final = await _prepared()

    assert response.status_code == 200, response.text
    assert response.json()["insights"] == {
        "growth": None,
        "breakout_multiple": 100 / 15,
        "longest_streak_days": 3,
        "top_model_share": None,
        "top_ai_tool": {"name": "Codex", "requests": 50},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claude_cli_requests", "expected"),
    (
        (35, {"name": "Claude Code", "requests": 60}),
        (20, {"name": "Codex", "requests": 50}),
    ),
)
async def test_wrapped_ranks_cli_user_agent_products_without_counting_other_clients(
    monkeypatch: pytest.MonkeyPatch,
    claude_cli_requests: int,
    expected: dict[str, str | int],
) -> None:
    rows: Final = (
        _row("day", "2026-01-01", 200),
        _row("client", "claude-cli", claude_cli_requests),
        _row("client", "claude-code", 25),
        _row("client", "codex_cli_rs", 50),
        _row("client", "claude-cli-wrapper", 90),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=_UsageDatabase(rows)))

    response: Final = await _prepared()

    assert response.status_code == 200, response.text
    assert response.json()["insights"]["top_ai_tool"] == expected


@pytest.mark.asyncio
async def test_wrapped_is_empty_without_recorded_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=_UsageDatabase(())))

    response: Final = await _prepared()

    assert (response.status_code, response.json()) == (200, None)


@pytest.mark.asyncio
async def test_wrapped_reuses_a_summary_only_for_the_same_year(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = _UsageDatabase((_row("day", "2026-01-05", 8),))
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=database))

    database.allow_read.clear()
    try:
        first: Final = await _request(LitellmUserRoles.PROXY_ADMIN)
        repeat: Final = await _request(LitellmUserRoles.PROXY_ADMIN)
        assert (first.json(), repeat.json()) == ({"status": "preparing"}, {"status": "preparing"})
        assert database.reads == 0
    finally:
        database.allow_read.set()
    task: Final = _REFRESH.task
    assert task is not None
    await task

    ready: Final = await _request(LitellmUserRoles.PROXY_ADMIN)
    cached: Final = await _request(LitellmUserRoles.PROXY_ADMIN)
    assert ready.is_success and cached.json() == ready.json() and ready.json()["total_requests"] == 8
    assert database.reads == 12
    assert (await _request(LitellmUserRoles.PROXY_ADMIN, query="2027")).json() == {"status": "preparing"}
    other_task: Final = _REFRESH.task
    assert other_task is not None
    await other_task


class _PartlyUnavailableUsage(_UsageDatabase):
    async def query_raw(self, sql: str, start: str, end: str, limit: int) -> tuple[dict[str, object], ...]:
        if start <= "2026-01-02" <= end:
            raise HTTPException(status_code=503)
        if start in ("2026-01-03", "2026-02-01"):
            return (_row("client", "Editor", 6),)
        if start == "2026-01-01":
            return (_row("day", "2026-01-01", 8), _row("client", "Other", 10))
        return await super().query_raw(sql, start, end, limit)


@pytest.mark.asyncio
async def test_wrapped_splits_timed_out_chunks_and_keeps_a_partial_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = _PartlyUnavailableUsage(())
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=database))

    response: Final = await _prepared()

    assert response.status_code == 200, response.text
    payload: Final = response.json()
    assert payload["partial"] is True and payload["total_requests"] == 8
    assert payload["insights"] is None
    assert payload["top_clients"] == [{"name": "Editor", "requests": 12}, {"name": "Other", "requests": 10}]


@pytest.mark.asyncio
async def test_wrapped_reports_partial_when_refresh_expires_before_first_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = _UsageDatabase(())
    database.allow_read.clear()
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=database))
    monkeypatch.setattr(wrapped_endpoints, "_REFRESH_SECONDS", 0)

    response: Final = await _prepared()

    assert (response.status_code, response.json()) == (200, {"status": "partial"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.ORG_ADMIN),
)
async def test_wrapped_denies_non_proxy_admins(role: LitellmUserRoles, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    response: Final = await _request(role)

    assert (response.status_code, response.json()) == (
        403,
        {"detail": "Only proxy admins can view LiteLLM Wrapped"},
    )


class _PersonalUsageDatabase(_UsageDatabase):
    async def query_raw(
        self, sql: str, start: str, end: str, limit: int, *user_ids: str
    ) -> tuple[dict[str, object], ...]:
        if not user_ids:
            return await super().query_raw(sql, start, end, limit)
        if start == "2026-01-01" and user_ids == ("ada",):
            return (_row("day", "2026-01-23", 11), _row("model", "ada-model", 11))
        if start == "2026-01-01" and user_ids == ("sam",):
            return (_row("day", "2026-01-23", 4), _row("model", "sam-model", 4))
        return ()


@pytest.mark.asyncio
async def test_wrapped_personal_cache_is_separate_for_each_caller_and_from_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database: Final = _PersonalUsageDatabase((_row("day", "2026-01-23", 15), _row("client", "Codex", 12)))
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=database))
    gateway: Final = await _prepared()
    refresh: Final = wrapped_endpoints._PERSONAL_REFRESH

    for role, owner, other, model, requests in (
        (LitellmUserRoles.INTERNAL_USER, "ada", "sam", "ada-model", 11),
        (LitellmUserRoles.PROXY_ADMIN, "sam", "ada", "sam-model", 4),
    ):
        first = await _request(role, caller_id=owner, scope="personal", user_id=other)
        assert (first.status_code, first.json()) == (200, {"status": "preparing"})
        task = refresh.task
        assert task is not None
        await task
        result = await _request(role, caller_id=owner, scope="personal", user_id=other)
        assert result.status_code == 200, result.text
        assert (result.json()["top_model"], result.json()["total_requests"], result.json()["top_clients"]) == (
            model,
            requests,
            [],
        )

    assert gateway.json()["total_requests"] == 15
    cached: Final = await _request(LitellmUserRoles.INTERNAL_USER, caller_id="ada", scope="personal")
    assert cached.json()["top_model"] == "ada-model"


@pytest.mark.asyncio
async def test_wrapped_requires_a_user_identity_for_personal_usage() -> None:
    response: Final = await _request(LitellmUserRoles.PROXY_ADMIN, scope="personal")

    assert (response.status_code, response.json()) == (
        403,
        {"detail": "Personal LiteLLM Wrapped requires an authenticated user"},
    )


@pytest.mark.asyncio
async def test_wrapped_rejects_an_invalid_calendar_year() -> None:
    response: Final = await _request(LitellmUserRoles.PROXY_ADMIN, query="0")

    assert response.status_code == 422, response.text


class _BrokenOnceUsage(_UsageDatabase):
    broken = True

    async def query_raw(self, sql: str, start: str, end: str, limit: int) -> tuple[dict[str, object], ...]:
        if self.broken:
            raise RuntimeError("database driver crashed")
        return await super().query_raw(sql, start, end, limit)


@pytest.mark.asyncio
async def test_wrapped_reports_a_crashed_refresh_as_unavailable_and_retries_on_the_next_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database: Final = _BrokenOnceUsage((_row("day", "2026-01-05", 8),))
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=database))

    assert (await _request(LitellmUserRoles.PROXY_ADMIN)).json() == {"status": "preparing"}
    crashed: Final = _REFRESH.task
    assert crashed is not None
    await wait((crashed,))
    assert (await _request(LitellmUserRoles.PROXY_ADMIN)).json() == {"status": "partial"}

    database.broken = False
    assert (await _prepared()).json()["total_requests"] == 8


@pytest.mark.asyncio
async def test_wrapped_starts_another_year_after_a_crashed_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = _BrokenOnceUsage((_row("day", "2027-01-05", 8),))
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=database))

    assert (await _request(LitellmUserRoles.PROXY_ADMIN)).json() == {"status": "preparing"}
    crashed: Final = _REFRESH.task
    assert crashed is not None
    await wait((crashed,))

    database.broken = False
    assert (await _prepared("2027")).json()["total_requests"] == 8


class _UnreachableRedis:
    reachable = False

    async def async_get_cache(self, _key: str, *, raise_on_error: bool) -> object:
        if not self.reachable:
            raise OSError("redis is unreachable")
        return "null"


@pytest.mark.asyncio
async def test_wrapped_keeps_polling_through_a_short_redis_outage_and_gives_up_on_a_long_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis: Final = _UnreachableRedis()
    monkeypatch.setattr(proxy_server, "prisma_client", _Gateway(read_db=_UsageDatabase(())))
    monkeypatch.setattr(proxy_server, "redis_usage_cache", redis)
    monkeypatch.setattr(_REFRESH, "cache_failures", 0)

    statuses: Final = tuple([(await _request(LitellmUserRoles.PROXY_ADMIN)).json() for _ in range(3)])
    assert statuses == ({"status": "preparing"}, {"status": "preparing"}, {"status": "partial"})

    redis.reachable = True
    assert (await _request(LitellmUserRoles.PROXY_ADMIN)).json() is None
    redis.reachable = False
    assert (await _request(LitellmUserRoles.PROXY_ADMIN)).json() == {"status": "preparing"}
