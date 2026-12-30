from __future__ import annotations

from collections.abc import Awaitable, Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._internal_context import with_service_target
from litellm.caching.redis_batch import Batch
from litellm.redis.stores._route import post_call_request, ready, route
from litellm.redis.stores.spend_counters.handle import SpendCountersHandle
from litellm.redis.stores.spend_counters.types import (
    COMMITTED_COUNTER_PREFIX,
    END_USER_COUNTER_PREFIX,
    SPEND_COUNTER_PREFIX,
    SPEND_COUNTERS_TARGET,
    SpendIncrement,
    SpendReading,
    committed_counter,
    end_user_counter,
    is_rejected,
    is_unavailable,
    key_counter,
    key_window_counter,
    model_access_group_counter,
    org_counter,
    project_counter,
    shadow_eval_counter,
    tag_counter,
    team_counter,
    team_member_counter,
    team_window_counter,
    user_counter,
    user_window_counter,
)
from litellm.rust_bridge._rust import SpendCounters

if TYPE_CHECKING:
    from litellm.redis.stores.connection import RedisStores

__all__ = [
    "COMMITTED_COUNTER_PREFIX",
    "END_USER_COUNTER_PREFIX",
    "SPEND_COUNTERS_TARGET",
    "SPEND_COUNTER_PREFIX",
    "SpendCounterStore",
    "SpendIncrement",
    "SpendReading",
    "committed_counter",
    "end_user_counter",
    "is_rejected",
    "is_unavailable",
    "key_counter",
    "key_window_counter",
    "model_access_group_counter",
    "org_counter",
    "project_counter",
    "shadow_eval_counter",
    "tag_counter",
    "team_counter",
    "team_member_counter",
    "team_window_counter",
    "user_counter",
    "user_window_counter",
]


def _by_counter(counters: Sequence[str], read: Sequence[float | None] | None) -> Mapping[str, float | None] | None:
    return None if read is None else MappingProxyType(dict(zip(counters, read, strict=True)))


class SpendCounterStore:
    """The ``spend:*`` budget counters: Redis shared by every worker, and this worker's memory copy that answers
    only when Redis cannot. Counters are named by the builders in ``types``."""

    def __init__(self, handle: SpendCountersHandle) -> None:
        self._handle: Final = handle

    def attach_redis(self, redis: RedisStores) -> None:
        """Adds the Redis tier once, keeping the memory copies, as ``DualCache.attach_redis_cache`` does."""
        if redis.client is not None:
            self._handle.attach(redis.client)

    @property
    def handle(self) -> SpendCountersHandle:
        return self._handle

    @property
    def redis_ttl(self) -> float | None:
        """The TTL every Redis write gives a counter, None when there is no Redis."""
        return self._handle.redis_ttl_seconds

    @property
    def native(self) -> SpendCounters:
        """The native store behind this one, which the native invalidation channel applies broadcasts to. Raises for
        any other handle, such as a test double, since broadcasts would never reach it."""
        if not isinstance(self._handle, SpendCounters):
            raise TypeError(f"the spend counters are backed by {type(self._handle).__name__}, not the native store")
        return self._handle

    @property
    def has_redis(self) -> bool:
        return self._handle.has_redis

    def set_committed_ttl(self, ttl: float) -> None:
        """The least TTL a Redis write gives a committed twin, which keeps it past the DB write that holds its
        charges."""
        self._handle.set_committed_ttl(ttl)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def read(self, counter: str) -> SpendReading:
        reading: Final = await self._handle.read(counter)
        return reading.value, reading.from_redis

    @with_service_target(SPEND_COUNTERS_TARGET)
    def read_many(self, counters: Sequence[str], *, batch: Batch) -> Awaitable[Mapping[str, float | None] | None]:
        """One MGET declared now on the batch ``batch`` picks. None when there is no Redis or the read failed, so
        each caller reads on its own."""
        target: Final = route(batch)
        pending: Final = self._handle.read_many(counters, target.send)
        return (ready(None) if pending is None else target.result(pending)).map(partial(_by_counter, counters))

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def increment(self, counter: str, amount: float) -> float:
        """Raises when the increment may not have landed, after dropping the counter everywhere."""
        return await self._handle.increment(counter, amount)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def increment_many(self, increments: Sequence[SpendIncrement]) -> tuple[float, ...]:
        return tuple(await self._handle.increment_many(increments))

    @with_service_target(SPEND_COUNTERS_TARGET)
    def increment_many_post_call(self, increments: Sequence[SpendIncrement]) -> bool:
        """Declares the increments on the request's post-call batch, False when there is no Redis or request. Each
        total lands in memory once the batch goes out; a counter whose increment failed is dropped everywhere. The
        request tracks a committed charge until it lands, which ``tracked_writes_settled`` reports."""
        request: Final = post_call_request() if self.has_redis and increments else None
        return request is not None and self._handle.increment_many_post_call(request, increments)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def set_max(self, counter: str, spend: float) -> float | None:
        """Raise memory and Redis to ``spend``, never lowering either; what Redis holds after, None without Redis."""
        return await self._handle.set_max(counter, spend)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def seed(self, counter: str, spend: float, *, increment_if_lost: bool) -> float:
        """Seed a cold counter with SET NX so one worker wins, answering with what the counter then holds."""
        return await self._handle.seed(counter, spend, increment_if_lost=increment_if_lost)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def set(self, counter: str, spend: float, ttl: float | None = None) -> None:
        """Memory, then Redis; raises when Redis failed, with memory already written."""
        await self._handle.set(counter, spend, ttl)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def delete(self, counters: Sequence[str]) -> None:
        """Memory, then Redis in one round trip; raises when Redis failed, with memory already dropped."""
        await self._handle.delete(counters)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def delete_after_reset(self, resets: Sequence[tuple[str, float | None]]) -> None:
        """``delete`` for a spend reset, given each counter with the spend the reset left (None when unknown). Each
        counter is fenced in Redis first, so a repair or seed that read the spend from before the reset rises no
        higher than that spend, or not at all when it is unknown."""
        await self._handle.delete_after_reset(resets)

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def pending_committed(self, counter: str) -> float | None:
        """What the counter's committed twin holds while a charge in it may still be waiting on its batched DB write,
        None for a counter with no twin, without Redis, or once every charge in the twin has reached the row."""
        return await self._handle.pending_committed(counter)

    async def refresh_ttl(self, counter: str) -> bool:
        return await self._handle.refresh_ttl(counter)

    def get_local(self, counter: str) -> float | None:
        return self._handle.get_local(counter)

    def set_local(self, counter: str, spend: float, ttl: float | None = None) -> None:
        self._handle.set_local(counter, spend, ttl)

    def delete_local(self, counter: str) -> None:
        self._handle.delete_local(counter)

    def increment_local(self, counter: str, amount: float) -> float:
        return self._handle.increment_local(counter, amount)

    def flush_local(self) -> None:
        self._handle.flush_local()

    def snapshot(self) -> Mapping[str, float]:
        return self._handle.snapshot()
