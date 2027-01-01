import hashlib
import logging
import os
from collections.abc import Callable, Mapping
from typing import Any, Final, Protocol

from pydantic import TypeAdapter

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import log_redis_failure
from litellm.constants import SESSION_SPEND_TOTAL_TTL_SECONDS

_STORED_SPEND: Final[TypeAdapter[float | str | bytes | None]] = TypeAdapter(float | str | bytes | None)
_ENV_SESSION_SPEND_TTL_SECONDS: Final = "LITELLM_SESSION_SPEND_TOTAL_TTL_SECONDS"


class SharedCounterStore(Protocol):
    async def async_increment(
        self, key: str, value: float, *, ttl: int | None = None, refresh_ttl: bool = False
    ) -> float: ...

    async def async_get_cache(self, key: str) -> object: ...


def _session_spend_ttl_seconds() -> int:
    raw: Final = os.getenv(_ENV_SESSION_SPEND_TTL_SECONDS)
    if raw is not None:
        try:
            parsed: Final = int(raw.strip())
            if parsed > 0:
                return parsed
        except ValueError:
            verbose_proxy_logger.warning(
                "Invalid %s=%r; falling back to default %s seconds.",
                _ENV_SESSION_SPEND_TTL_SECONDS,
                raw,
                SESSION_SPEND_TOTAL_TTL_SECONDS,
            )
    return SESSION_SPEND_TOTAL_TTL_SECONDS


def _session_digest(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8", errors="surrogatepass")).hexdigest()


def _key(api_key: str, session_id: str) -> str:
    return f"session_spend_total:{api_key}:{_session_digest(session_id)}"


def _user_key(user_id: str, session_id: str) -> str:
    return f"session_spend_total:user:{user_id}:{_session_digest(session_id)}"


async def _read_spend_total_from_db(
    *,
    prisma_client: Any,
    session_id: str,
    api_key: str | None,
    user_id: str | None,
) -> float | None:
    """Aggregate exact-match ``session_id`` spend from ``LiteLLM_SpendLogs`` (uses ``@@index([session_id])``).

    Scoped strictly to the caller's ``user_id`` (allowing key rotation for the same user)
    or, when no ``user_id`` is attached to the key, to the caller's ``api_key``.
    """
    if prisma_client is None or getattr(prisma_client, "db", None) is None:
        return None
    if user_id and api_key:
        sql = (
            'SELECT COALESCE(SUM("spend"), 0) AS total_spend, COUNT(*) AS turns '
            'FROM "LiteLLM_SpendLogs" '
            'WHERE "session_id" = $1 AND ("user" = $2 OR "api_key" = $3)'
        )
        params: tuple[str, ...] = (session_id, user_id, api_key)
    elif user_id:
        sql = (
            'SELECT COALESCE(SUM("spend"), 0) AS total_spend, COUNT(*) AS turns '
            'FROM "LiteLLM_SpendLogs" '
            'WHERE "session_id" = $1 AND "user" = $2'
        )
        params = (session_id, user_id)
    elif api_key:
        sql = (
            'SELECT COALESCE(SUM("spend"), 0) AS total_spend, COUNT(*) AS turns '
            'FROM "LiteLLM_SpendLogs" '
            'WHERE "session_id" = $1 AND "api_key" = $2'
        )
        params = (session_id, api_key)
    else:
        return None

    try:
        rows: Final = await prisma_client.db.query_raw(sql, *params)
    except Exception as db_error:  # noqa: BLE001
        verbose_proxy_logger.warning("Session spend total DB fallback query failed: %s", db_error)
        return None

    if not rows:
        return None
    row: Final = rows[0]
    if not isinstance(row, Mapping):
        return None
    turns: Final = int(row.get("turns") or 0)
    if turns <= 0:
        return None
    total_spend: Final = row.get("total_spend")
    return float(total_spend) if total_spend is not None else 0.0


class SessionSpendTotals:
    """Spend billed to a caller-supplied session, cached in shared Redis with an indexed DB fallback."""

    def __init__(self, shared_store: Callable[[], SharedCounterStore | None]) -> None:
        self.shared_store: Final = shared_store

    async def _read_redis_key(self, store: SharedCounterStore, redis_key: str) -> float | None:
        try:
            stored: Final = _STORED_SPEND.validate_python(await store.async_get_cache(redis_key))
        except Exception as read_error:  # noqa: BLE001  # an unreadable total is reported as no total
            log_redis_failure(verbose_proxy_logger, logging.WARNING, "Session spend total read failed", read_error)
            return None
        if stored is None:
            return None
        return float(stored.decode() if isinstance(stored, bytes) else stored)

    async def _warm_redis_key(self, store: SharedCounterStore | None, redis_key: str, total_spend: float) -> None:
        if store is None:
            return
        setter: Final = getattr(store, "async_set_cache", None)
        if setter is None:
            return
        try:
            await setter(redis_key, total_spend, ttl=_session_spend_ttl_seconds())
        except Exception as warm_error:  # noqa: BLE001
            log_redis_failure(verbose_proxy_logger, logging.WARNING, "Session spend total cache warm failed", warm_error)

    @with_service_target("session_spend_totals")
    async def record(
        self,
        api_key: str,
        session_id: str,
        spend: float,
        *,
        user_id: str | None = None,
    ) -> None:
        store: Final = self.shared_store()
        if store is None:
            return
        ttl: Final = _session_spend_ttl_seconds()
        try:
            await store.async_increment(_key(api_key, session_id), spend, ttl=ttl, refresh_ttl=True)
            if user_id:
                await store.async_increment(_user_key(user_id, session_id), spend, ttl=ttl, refresh_ttl=True)
        except Exception as record_error:  # noqa: BLE001  # a lost session total must never fail the spend write
            log_redis_failure(verbose_proxy_logger, logging.WARNING, "Session spend total write failed", record_error)

    @with_service_target("session_spend_totals")
    async def read_with_source(
        self,
        api_key: str | None,
        session_id: str,
        *,
        user_id: str | None = None,
        prisma_client: Any = None,
    ) -> tuple[float, str] | None:
        store: Final = self.shared_store()
        if store is not None:
            if user_id:
                user_total: Final = await self._read_redis_key(store, _user_key(user_id, session_id))
                if user_total is not None:
                    return user_total, "redis"
            if api_key:
                key_total: Final = await self._read_redis_key(store, _key(api_key, session_id))
                if key_total is not None:
                    return key_total, "redis"

        db_total: Final = await _read_spend_total_from_db(
            prisma_client=prisma_client,
            session_id=session_id,
            api_key=api_key,
            user_id=user_id,
        )
        if db_total is None:
            return None

        warm_key: Final = _user_key(user_id, session_id) if user_id else (_key(api_key, session_id) if api_key else None)
        if warm_key is not None:
            await self._warm_redis_key(store, warm_key, db_total)
        return db_total, "database"

    @with_service_target("session_spend_totals")
    async def read(
        self,
        api_key: str | None,
        session_id: str,
        *,
        user_id: str | None = None,
        prisma_client: Any = None,
    ) -> float | None:
        result: Final = await self.read_with_source(
            api_key=api_key,
            session_id=session_id,
            user_id=user_id,
            prisma_client=prisma_client,
        )
        return result[0] if result is not None else None
