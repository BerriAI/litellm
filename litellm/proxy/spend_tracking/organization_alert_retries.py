"""Track organizations with outstanding budget emails. Redis stores IDs, never email addresses."""

import time
from collections.abc import Sequence
from itertools import islice
from typing import Final

from pydantic import TypeAdapter

from litellm._internal_context import with_service_target
from litellm.caching.dual_cache import DualCache

_QUEUE: Final = "email_budget_alerts:pending_organizations"
_BATCH: Final = 32
_IDS: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_ENQUEUE: Final = "return redis.call('ZADD', KEYS[1], ARGV[1], ARGV[2])"
_RESERVE: Final = """
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, ARGV[3])
for _, id in ipairs(ids) do redis.call('ZADD', KEYS[1], ARGV[2], id) end
return ids
"""
_ACK: Final = """
for i = 2, #ARGV do
    if tonumber(redis.call('ZSCORE', KEYS[1], ARGV[i])) == tonumber(ARGV[1]) then
        redis.call('ZREM', KEYS[1], ARGV[i])
    end
end
"""


class OrganizationAlertRetries:
    def __init__(self, cache: DualCache) -> None:
        self._cache: Final = cache
        self._local: Final[dict[str, float]] = {}  # mutable-ok: outstanding orgs on single-worker proxies without Redis

    @with_service_target("budget_alert_delivery")
    async def enqueue(self, organization_id: str) -> None:
        due: Final = time.time() + 2
        redis: Final = self._cache.redis_cache
        if redis is None:
            self._local[organization_id] = due
        else:
            await redis.async_register_script(_ENQUEUE)(keys=(_QUEUE,), args=(due, organization_id))

    @with_service_target("budget_alert_delivery")
    async def reserve(self) -> tuple[float, tuple[str, ...]]:
        now: Final = time.time()
        # A failed or interrupted retry becomes eligible on another worker after the lease.
        deadline: Final = now + 60
        redis: Final = self._cache.redis_cache
        if redis is not None:
            raw: Final = await redis.async_register_script(_RESERVE)(keys=(_QUEUE,), args=(now, deadline, _BATCH))
            return deadline, _IDS.validate_python(raw)
        ids: Final = tuple(islice((key for key, due in self._local.items() if due <= now), _BATCH))
        self._local.update(dict.fromkeys(ids, deadline))
        return deadline, ids

    @with_service_target("budget_alert_delivery")
    async def acknowledge(self, deadline: float, ids: Sequence[str]) -> None:
        redis: Final = self._cache.redis_cache
        if redis is not None:
            await redis.async_register_script(_ACK)(keys=(_QUEUE,), args=(deadline, *ids))
        else:
            for key in ids:
                if self._local.get(key) == deadline:
                    del self._local[key]
