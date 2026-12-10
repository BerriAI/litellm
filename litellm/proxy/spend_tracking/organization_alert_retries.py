"""Retain the crossing until its recipient accepts the message or is removed from the threshold."""

import hashlib
import time
from collections.abc import Sequence
from datetime import datetime
from itertools import islice
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._internal_context import with_service_target
from litellm.caching.dual_cache import DualCache

_QUEUE: Final = "{organization_budget_emails}:due"
_EVENTS: Final = "{organization_budget_emails}:events"
_BATCH: Final = 32
_ENQUEUE: Final = """
for i = 2, #ARGV, 2 do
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
        self._local: Final[
            dict[str, tuple[float, OrganizationThresholdEmail]]
        ] = {}  # mutable-ok: pending local deliveries

    @with_service_target("budget_alert_delivery")
    async def enqueue(self, events: Sequence[OrganizationThresholdEmail]) -> None:
        now: Final = time.time()
        redis: Final = self._cache.redis_cache
        if redis is None:
            for event in events:
                self._local.setdefault(event.key, (now, event))
        elif events:
            args: Final = tuple(value for event in events for value in (event.key, event.model_dump_json()))
            await redis.async_register_script(_ENQUEUE)(keys=(_QUEUE, _EVENTS), args=(now, *args))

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
