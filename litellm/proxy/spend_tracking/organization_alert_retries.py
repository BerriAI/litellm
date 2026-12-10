"""Retain the crossing until its recipient accepts the message or is removed from the threshold."""

import hashlib
import time
from collections.abc import Sequence
from datetime import datetime
from itertools import chain, islice
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._internal_context import with_service_target
from litellm.caching.dual_cache import DualCache
from litellm.constants import EMAIL_BUDGET_ALERT_TTL

_QUEUE: Final = "{organization_budget_emails}:due"
_EVENTS: Final = "{organization_budget_emails}:events"
_BATCH: Final = 32
_ENQUEUE: Final = """
if not redis.call('SET', KEYS[3], '1', 'NX', 'EX', ARGV[2]) then return end
for i = 3, #ARGV, 2 do
    if redis.call('HSETNX', KEYS[2], ARGV[i], ARGV[i + 1]) == 1 then
        redis.call('ZADD', KEYS[1], ARGV[1], ARGV[i])
    end
end
"""
_RESERVE: Final = """
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, ARGV[3])
if #ids == 0 then return {} end
for _, id in ipairs(ids) do redis.call('ZADD', KEYS[1], ARGV[2], id) end
return redis.call('HMGET', KEYS[2], unpack(ids))
"""
_ACK: Final = """
for i = 2, #ARGV do
    if tonumber(redis.call('ZSCORE', KEYS[1], ARGV[i])) == tonumber(ARGV[1]) then
        redis.call('ZREM', KEYS[1], ARGV[i])
        redis.call('HDEL', KEYS[2], ARGV[i])
    end
end
"""
_PAYLOADS: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])


def recipient_digest(recipient: str) -> str:
    return hashlib.sha256(recipient.encode()).hexdigest()


def organization_threshold_ttl(reset_at: datetime | None) -> int:
    if reset_at is None:
        return 100 * 365 * 24 * 60 * 60
    return max(0, int(reset_at.timestamp() - time.time())) + EMAIL_BUDGET_ALERT_TTL


def organization_email_key(organization_id: str | None, reset_at: datetime | None, percentage: str, digest: str) -> str:
    period: Final = reset_at.isoformat() if reset_at else "lifetime"
    return f"email_budget_alerts:max_budget_alert:{percentage}:organization:{organization_id}:{period}:{digest}"


class OrganizationThresholdEmail(BaseModel):
    model_config = ConfigDict(frozen=True)
    organization_id: str
    budget_reset_at: datetime | None
    spend: float
    max_budget: float
    percentage: str
    recipient_hash: str

    @property
    def key(self) -> str:
        return organization_email_key(self.organization_id, self.budget_reset_at, self.percentage, self.recipient_hash)


class OrganizationAlertRetries:
    def __init__(self, cache: DualCache) -> None:
        self._cache: Final = cache
        self._local: Final[dict[str, tuple[float, OrganizationThresholdEmail]]] = {}

    @with_service_target("budget_alert_delivery")
    async def enqueue(self, events: Sequence[OrganizationThresholdEmail]) -> None:
        """Freeze one threshold's recipients with its first observed crossing."""
        if not events:
            return
        first: Final = events[0]
        crossing: Final = "{organization_budget_emails}:" + organization_email_key(
            first.organization_id, first.budget_reset_at, first.percentage, "crossed"
        )
        ttl: Final = organization_threshold_ttl(first.budget_reset_at)
        now: Final = time.time()
        redis: Final = self._cache.redis_cache
        if redis is None:
            if self._cache.in_memory_cache.get_cache(crossing) is not None:
                return
            self._cache.in_memory_cache.set_cache(crossing, 1, ttl=ttl)
            for event in events:
                self._local.setdefault(event.key, (now, event))
        else:
            args: Final = chain.from_iterable((event.key, event.model_dump_json()) for event in events)
            await redis.async_register_script(_ENQUEUE)(keys=(_QUEUE, _EVENTS, crossing), args=(now, ttl, *args))

    @with_service_target("budget_alert_delivery")
    async def reserve(self) -> tuple[float, tuple[OrganizationThresholdEmail, ...]]:
        now: Final = time.time()
        deadline: Final = now + 60
        redis: Final = self._cache.redis_cache
        if redis is not None:
            raw: Final = await redis.async_register_script(_RESERVE)(
                keys=(_QUEUE, _EVENTS), args=(now, deadline, _BATCH)
            )
            return deadline, tuple(
                OrganizationThresholdEmail.model_validate_json(s) for s in _PAYLOADS.validate_python(raw)
            )
        events: Final = tuple(islice((event for due, event in self._local.values() if due <= now), _BATCH))
        self._local.update((event.key, (deadline, event)) for event in events)
        return deadline, events

    @with_service_target("budget_alert_delivery")
    async def acknowledge(self, deadline: float, keys: Sequence[str]) -> None:
        redis: Final = self._cache.redis_cache
        if redis is not None:
            await redis.async_register_script(_ACK)(keys=(_QUEUE, _EVENTS), args=(deadline, *keys))
        else:
            for key in keys:
                local = self._local.get(key)
                if local is not None and local[0] == deadline:
                    del self._local[key]
