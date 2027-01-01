import asyncio
from typing import Any, Final

import pytest

from litellm.proxy.spend_tracking.session_spend_total import (
    SessionSpendTotals,
    _key,
    _session_spend_ttl_seconds,
    _user_key,
)


class _Redis:
    """The two RedisCache calls the session total makes, over a dict with Redis expiry on a test clock."""

    def __init__(self, failing: bool = False) -> None:
        self.failing = failing
        self.now = 0.0
        self.values: dict[str, tuple[float, float]] = {}  # mutable-ok: stands in for Redis state
        self.ttls: dict[str, int | None] = {}

    def _live(self, key: str) -> tuple[float, float] | None:
        entry: Final = self.values.get(key)
        return entry if entry is not None and entry[1] > self.now else None

    async def async_increment(
        self, key: str, value: float, *, ttl: int | None = None, refresh_ttl: bool = False
    ) -> float:
        if self.failing:
            raise ConnectionError("Redis dropped the write")
        live: Final = self._live(key)
        expires_at: Final = self.now + (ttl or 0) if live is None or refresh_ttl else live[1]
        total: Final = (live[0] if live is not None else 0.0) + value
        self.values[key] = (total, expires_at)
        self.ttls[key] = ttl
        return total

    async def async_get_cache(self, key: str) -> str | None:
        if self.failing:
            raise ConnectionError("Redis dropped the read")
        live: Final = self._live(key)
        return str(live[0]) if live is not None else None

    async def async_set_cache(self, key: str, value: Any, *, ttl: int | None = None) -> None:
        if self.failing:
            raise ConnectionError("Redis dropped the write")
        self.values[key] = (float(value), self.now + (ttl or 0))
        self.ttls[key] = ttl


class _FakePrismaDB:
    def __init__(self, rows_by_scope: dict[tuple[str, ...], list[dict[str, Any]]]) -> None:
        self.rows_by_scope = rows_by_scope
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def query_raw(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, params))
        return self.rows_by_scope.get(tuple(str(p) for p in params), [])


class _FakePrismaClient:
    def __init__(self, db: _FakePrismaDB) -> None:
        self.db = db


def _totals(redis: _Redis) -> SessionSpendTotals:
    return SessionSpendTotals(lambda: redis)


@pytest.mark.asyncio
async def test_a_session_total_sums_its_own_keys_rows_only() -> None:
    totals: Final = _totals(_Redis())

    await totals.record("key-a", "session-1", 0.5)
    await totals.record("key-a", "session-1", 0.25)
    await totals.record("key-b", "session-1", 4.0)
    await totals.record("key-a", "session-2", 8.0)

    assert await totals.read("key-a", "session-1") == 0.75
    assert await totals.read("key-b", "session-1") == 4.0
    assert await totals.read("key-a", "session-3") is None


@pytest.mark.asyncio
async def test_a_redis_outage_never_fails_the_spend_write_and_reads_as_no_total() -> None:
    totals: Final = _totals(_Redis(failing=True))

    await totals.record("key", "session", 0.5)

    assert await totals.read("key", "session") is None


@pytest.mark.asyncio
async def test_without_a_shared_redis_there_is_no_total() -> None:
    totals: Final = SessionSpendTotals(lambda: None)

    await totals.record("key", "session", 0.5)

    assert await totals.read("key", "session") is None


@pytest.mark.asyncio
async def test_an_active_session_keeps_its_total_and_an_idle_one_restarts() -> None:
    redis: Final = _Redis()
    totals: Final = _totals(redis)

    await totals.record("key", "session", 0.5)
    redis.now = 3000.0
    await totals.record("key", "session", 0.25)
    redis.now = 6000.0
    active: Final = await totals.read("key", "session")
    redis.now = 6000.0 + 3601.0
    idle: Final = await totals.read("key", "session")
    await totals.record("key", "session", 0.125)

    assert active == 0.75
    assert idle is None
    assert await totals.read("key", "session") == 0.125


@pytest.mark.asyncio
async def test_record_and_read_survives_key_rotation_and_isolates_users() -> None:
    store: Final = _Redis()
    totals: Final = _totals(store)

    await totals.record(api_key="key-hash-1", session_id="sess-a", spend=0.12, user_id="user-1")
    await totals.record(api_key="key-hash-2", session_id="sess-a", spend=0.08, user_id="user-1")

    # Second (rotated) key of the same user sees the full combined user session total
    rotated: Final = await totals.read_with_source(api_key="key-hash-2", session_id="sess-a", user_id="user-1")
    assert rotated is not None
    assert rotated[0] == pytest.approx(0.20)
    assert rotated[1] == "redis"

    # A different user cannot read user-1's session
    other_user: Final = await totals.read_with_source(api_key="key-hash-other", session_id="sess-a", user_id="user-2")
    assert other_user is None

    # Key-only callers (no user_id) remain isolated to their own key hash
    await totals.record(api_key="key-only-1", session_id="sess-b", spend=0.05)
    key_only: Final = await totals.read_with_source(api_key="key-only-1", session_id="sess-b")
    assert key_only == (pytest.approx(0.05), "redis")
    assert await totals.read_with_source(api_key="key-only-2", session_id="sess-b") is None


@pytest.mark.asyncio
async def test_db_fallback_on_redis_expiry_warms_cache_and_uses_exact_session_id() -> None:
    store: Final = _Redis()
    totals: Final = _totals(store)
    db: Final = _FakePrismaDB(
        {
            ("sess-idle", "user-1", "key-hash-2"): [{"total_spend": 1.45, "turns": 7}],
            ("sess-empty", "user-1", "key-hash-2"): [{"total_spend": 0.0, "turns": 0}],
        }
    )
    prisma: Final = _FakePrismaClient(db)

    # Redis is empty (expired after idle gap); falls back to DB
    first: Final = await totals.read_with_source(
        api_key="key-hash-2", session_id="sess-idle", user_id="user-1", prisma_client=prisma
    )
    assert first == (pytest.approx(1.45), "database")
    assert len(db.calls) == 1
    assert 'WHERE "session_id" = $1' in db.calls[0][0]

    # Cache was warmed under user key, so second read hits Redis without querying DB
    assert store.values[_user_key("user-1", "sess-idle")][0] == pytest.approx(1.45)
    second: Final = await totals.read_with_source(
        api_key="key-hash-2", session_id="sess-idle", user_id="user-1", prisma_client=prisma
    )
    assert second == (pytest.approx(1.45), "redis")
    assert len(db.calls) == 1

    # Zero turns in DB returns None (404 at endpoint layer)
    missing: Final = await totals.read_with_source(
        api_key="key-hash-2", session_id="sess-empty", user_id="user-1", prisma_client=prisma
    )
    assert missing is None


def test_configurable_ttl_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_SESSION_SPEND_TOTAL_TTL_SECONDS", raising=False)
    assert _session_spend_ttl_seconds() == 3600

    monkeypatch.setenv("LITELLM_SESSION_SPEND_TOTAL_TTL_SECONDS", "604800")
    assert _session_spend_ttl_seconds() == 604800

    store: Final = _Redis()
    totals: Final = _totals(store)
    asyncio.run(totals.record(api_key="k1", session_id="s1", spend=0.1, user_id="u1"))
    assert store.ttls[_key("k1", "s1")] == 604800
    assert store.ttls[_user_key("u1", "s1")] == 604800

    # Invalid env var safely falls back to default
    monkeypatch.setenv("LITELLM_SESSION_SPEND_TOTAL_TTL_SECONDS", "not-a-number")
    assert _session_spend_ttl_seconds() == 3600
