from __future__ import annotations

import asyncio
import hashlib
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_router_logger
from litellm.exceptions import RateLimitError, RateLimitErrorCategory, RateLimitType, ServiceUnavailableError
from litellm.litellm_core_utils.attempt_settlement import release_in_background, released

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache
    from litellm.redis.stores.router_pod_sessions import PodAttemptLease

_TTL: Final = 90
_SLOT: Final = """
local key, owner, action = KEYS[1], ARGV[1], ARGV[2]
if action == 'release' then return redis.call('ZREM', key, owner) end
local now = tonumber(redis.call('TIME')[1])
local ttl = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', key, '-inf', now)
if not redis.call('ZSCORE', key, owner) then
    if action == 'renew' then return 0 end
    if redis.call('ZCARD', key) >= tonumber(ARGV[4]) then return 0 end
end
redis.call('ZADD', key, now + ttl, owner)
redis.call('EXPIRE', key, ttl)
return 1
"""


@dataclass(frozen=True, slots=True)
class _Reservation:
    redis: RedisCache
    key: str
    owner: str

    async def run(self, action: str, limit: int = 0) -> bool:
        result: Final = await self.redis.async_register_script(_SLOT)((self.key,), (self.owner, action, _TTL, limit))
        if result not in (0, 1):
            raise ValueError("Unexpected Redis slot response")
        return result == 1

    async def renew(self) -> None:
        while True:
            await asyncio.sleep(_TTL / 3)
            try:
                if not await self.run("renew"):
                    verbose_router_logger.warning("Distributed deployment slot expired during an active attempt")
                    return
            except Exception as error:  # noqa: BLE001  # retry transient Redis failures until the lease expires
                verbose_router_logger.warning("Could not renew deployment slot: %s", type(error).__name__)

    async def release(self) -> None:
        try:
            await self.run("release")
        except Exception as error:  # noqa: BLE001  # expiry reclaims an unreachable slot
            verbose_router_logger.warning("Could not release deployment slot: %s", type(error).__name__)


class DeploymentLease:
    def __init__(self, reservation: _Reservation, pod: PodAttemptLease | None) -> None:
        self._reservation: Final = reservation
        self._pod: Final = pod
        self.transferred = False
        self._closing: asyncio.Task[None] | None = None
        self._stop: Final = weakref.finalize(self, asyncio.create_task(reservation.renew()).cancel)

    def transfer(self) -> None:
        self.transferred = True
        if self._pod is not None:
            self._pod.transfer()

    def close(self) -> None:
        if self._closing is None:
            self._stop()
            self._closing = release_in_background(self._reservation.release())
            if self._pod is not None and self.transferred:
                self._pod.close()

    async def aclose(self) -> None:
        self.close()
        if self._closing is not None:
            await released((self._closing,))
        if self._pod is not None and self.transferred:
            await self._pod.aclose()


async def acquire_deployment_lease(
    redis: RedisCache | None, model_id: object, group: str, limit: object, owner: str, pod: PodAttemptLease | None
) -> DeploymentLease:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("distributed_max_parallel_requests must be a positive integer")
    if redis is None or not isinstance(model_id, str) or not model_id:
        raise ServiceUnavailableError(
            message="distributed_max_parallel_requests requires Redis and a deployment ID", llm_provider="", model=group
        )
    key: Final = "router:deployment:slots:" + hashlib.sha256(model_id.encode()).hexdigest()
    reservation: Final = _Reservation(redis, key, owner)
    try:
        admitted: Final = await reservation.run("acquire", limit)
    except asyncio.CancelledError:
        _ = release_in_background(reservation.release())
        raise
    except Exception as error:  # noqa: BLE001  # fail closed on any unconfirmed Redis admission
        raise ServiceUnavailableError(
            message="Cannot verify distributed deployment capacity", llm_provider="", model=group
        ) from error
    if not admitted:
        raise RateLimitError(
            message=f"Deployment {model_id} reached distributed_max_parallel_requests={limit}",
            model=group,
            llm_provider="",
            category=RateLimitErrorCategory.LITELLM_RATE_LIMIT,
            rate_limit_type=RateLimitType.CONCURRENT_REQUESTS,
        )
    return DeploymentLease(reservation, pod)
