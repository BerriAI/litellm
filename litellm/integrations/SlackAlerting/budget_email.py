"""Keep the SMTP Message-ID for a pending reminder across workers and retries."""

from collections.abc import Awaitable, Callable
from typing import Final, Protocol
from uuid import UUID, uuid4

from pydantic import TypeAdapter

from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache

_UUID: Final[TypeAdapter[UUID]] = TypeAdapter(UUID)
_OPTIONAL_UUID: Final[TypeAdapter[UUID | None]] = TypeAdapter(UUID | None)
_PENDING_SECONDS: Final = 5 * 24 * 3600
_CLAIM: Final = """
local id = redis.call('GET', KEYS[1]) or ARGV[1]
redis.call('SET', KEYS[1], id, 'EX', ARGV[2])
return id
"""
_ACCEPTED: Final = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""


class _LocalCacheReader(Protocol):
    async def async_get_cache(self, key: str, *, local_only: bool) -> object: ...


async def _pending_id(cache: DualCache, key: str, retention: int) -> UUID:
    redis: Final = cache.redis_cache
    if redis is not None:
        try:
            return _UUID.validate_python(
                await redis.async_register_script(_CLAIM)(keys=(key,), args=(str(uuid4()), retention))
            )
        except Exception:  # noqa: BLE001  # fall back to this worker's pending ID during an outage
            verbose_proxy_logger.warning("Budget email Message-ID storage unavailable")
    return await _local_pending_id(cache, key)


async def _local_pending_id(cache: _LocalCacheReader, key: str) -> UUID:
    return _OPTIONAL_UUID.validate_python(await cache.async_get_cache(key=key, local_only=True)) or uuid4()


async def send_budget_reminder(cache: DualCache, key: str, ttl: int, send: Callable[[str], Awaitable[bool]]) -> bool:
    key_id: Final = "budget_email_id:" + key
    retention: Final = max(ttl, _PENDING_SECONDS)
    with service_target("budget_alert_delivery"):
        identifier: Final = await _pending_id(cache, key_id, retention)
        await cache.async_set_cache(key=key_id, value=str(identifier), ttl=retention, replace_ttl=True, local_only=True)
    if not await send(f"<{identifier}@alerts.litellm.ai>"):
        return False
    with service_target("budget_alert_delivery"):
        cache.in_memory_cache.delete_cache(key_id)
        redis: Final = cache.redis_cache
        if redis is not None:
            try:
                await redis.async_register_script(_ACCEPTED)(keys=(key_id,), args=(str(identifier), max(ttl, 0) * 1000))
            except Exception:  # noqa: BLE001  # SMTP already accepted this message
                verbose_proxy_logger.warning("Budget email Message-ID expiry could not be updated")
    return True
