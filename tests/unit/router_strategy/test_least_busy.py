import asyncio
import contextlib
import contextvars
import datetime
import json
import logging
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import DEFAULT_MAX_SIZE_IN_MEMORY, InMemoryCache
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.attempt_settlement import routed_attempt
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.router_strategy.least_busy import (
    IN_FLIGHT_BUCKET_SECONDS,
    IN_FLIGHT_COUNT_TTL_SECONDS,
    SELECTION_RESERVATION_TTL_SECONDS,
    LeastBusyLoggingHandler,
    owning_picks,
    picks_reserve,
    release_started_attempt,
    release_unstarted_picks,
)
from litellm.router_strategy.least_busy_picks import Candidate, SharedCounts
from litellm.types.utils import CallTypes, ModelResponse

GROUP: Final = "least-busy-group"
DEPLOYMENT_A: Final[dict[str, object]] = {"model_info": {"id": "dep-a"}}
DEPLOYMENT_B: Final[dict[str, object]] = {"model_info": {"id": "dep-b"}}
HEALTHY: Final = [DEPLOYMENT_A, DEPLOYMENT_B]


def _call_kwargs(deployment_id: str, call_id: str = "call-1") -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"model_group": GROUP}, "model_info": {"id": deployment_id}},
        "litellm_call_id": call_id,
    }


class SharedRedisCounters:
    """Mirrors what Redis gives the handler: increments clamped at zero, a TTL set once when
    the key is created and enforced against ``clock``, and ordered reads that raise rather than
    invent a value."""

    def __init__(self, clock: Callable[[], float] = lambda: 0.0) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}
        self._clock = clock
        self._expires_at: dict[str, float] = {}
        self.picks: dict[str, tuple[tuple[str, float], ...]] = {}

    def in_flight(self, deployment_id: str) -> int:
        self._drop_expired()
        prefix: Final = f"{GROUP}_request_count:{deployment_id}"
        return sum(count for key, count in self.counts.items() if key.startswith(prefix))

    def expire(self, deployment_id: str) -> None:
        prefix: Final = f"{GROUP}_request_count:{deployment_id}"
        for key in tuple(key for key in self.counts if key.startswith(prefix)):
            self._drop(key)

    def _drop(self, key: str) -> None:
        self.counts.pop(key, None)
        self.ttls.pop(key, None)
        self._expires_at.pop(key, None)

    def _drop_expired(self) -> None:
        now: Final = self._clock()
        for key in tuple(key for key, expires_at in self._expires_at.items() if expires_at <= now):
            self._drop(key)

    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        self._drop_expired()
        incremented: Final = max(0, self.counts.get(key, 0) + value)
        self.counts[key] = incremented
        self.ttls.setdefault(key, ttl)
        self._expires_at.setdefault(key, self._clock() + ttl)
        return incremented

    async def async_increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        return self.increment_with_floor(key, value, ttl)

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        self._drop_expired()
        return tuple(self.counts.get(key) for key in key_list)

    async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return self.batch_get_counts(key_list)

    def _reserved(self, deployment_id: str) -> tuple[tuple[str, float], ...]:
        now: Final = self._clock()
        return tuple((token, expires_at) for token, expires_at in self.picks.get(deployment_id, ()) if expires_at > now)

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        """The pick script's contract: the larger of each candidate's floor and its counters, plus its
        unshared picks and its deployment's live reservations, lowest first; ``token`` reserves it."""
        counts: Final = self.batch_get_counts(list(counter_keys))
        per: Final = len(counts) // len(candidates)
        loads: Final = tuple(
            max(candidate.floor, sum(count or 0 for count in counts[index * per : (index + 1) * per]))
            + candidate.unshared
            + len(self._reserved(candidate.deployment_id))
            for index, candidate in enumerate(candidates)
        )
        best: Final = min(range(len(loads)), key=loads.__getitem__)
        picked: Final = candidates[best].deployment_id
        if token:
            self.picks[picked] = (*self._reserved(picked), (token, self._clock() + SELECTION_RESERVATION_TTL_SECONDS))
        return best

    async def async_pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        return self.pick(candidates, counter_keys, token)

    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        self.increment_with_floor(counter_key, 1, counter_ttl)
        self.release((deployment_id,), token)

    def release(self, deployment_ids: Sequence[str], token: str) -> None:
        for deployment_id in deployment_ids:
            self.picks[deployment_id] = tuple(held for held in self.picks.get(deployment_id, ()) if held[0] != token)

    async def async_release(self, deployment_ids: Sequence[str], token: str) -> None:
        self.release(deployment_ids, token)


class SlowRedisPick(SharedRedisCounters):
    """Lets other work run while a pick is on its way to Redis, then runs it in one step as the script does."""

    def __init__(self) -> None:
        super().__init__()
        self.while_picking: Callable[[], None] = lambda: None

    async def async_pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        await asyncio.sleep(0)
        self.while_picking()
        return self.pick(candidates, counter_keys, token)


class ReplyNeverComes(SharedRedisCounters):
    """Redis takes the pick and reserves it, but its reply does not arrive before the caller gives up."""

    def __init__(self) -> None:
        super().__init__()
        self.reserved = asyncio.Event()

    async def async_pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        index: Final = self.pick(candidates, counter_keys, token)
        self.reserved.set()
        await asyncio.Event().wait()
        return index


class ReplyTimesOut(SharedRedisCounters):
    """Redis takes the pick and reserves it, but its reply misses the client's socket timeout."""

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        index: Final = super().pick(candidates, counter_keys, token)
        if token:
            raise TimeoutError("Timeout reading from socket")
        return index


def _worker(
    shared: SharedRedisCounters | None, wall_clock: Callable[[], float] = time.time
) -> LeastBusyLoggingHandler:
    cache: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=shared)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    return LeastBusyLoggingHandler(router_cache=cache, wall_clock=wall_clock, shared_picks=lambda _: shared)  # pyright: ignore[reportArgumentType, reportReturnType]  # the double serves the shared picks too


@pytest.mark.asyncio
async def test_worker_routes_around_a_request_another_worker_started() -> None:
    shared: Final = SharedRedisCounters()
    streaming_worker: Final = _worker(shared)
    picking_worker: Final = _worker(shared)

    picking_worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    await picking_worker.async_log_success_event(_call_kwargs("dep-a"), None, None, None)

    streaming_worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert await picking_worker.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    await streaming_worker.async_log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert await picking_worker.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


@pytest.mark.asyncio
async def test_a_request_that_starts_while_a_pick_is_on_its_way_to_redis_still_counts_on_its_deployment() -> None:
    redis: Final = SlowRedisPick()
    worker: Final = _worker(redis)
    assert await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    redis.while_picking = lambda: worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


def test_sync_pick_reads_the_shared_counts() -> None:
    shared: Final = SharedRedisCounters()
    streaming_worker: Final = _worker(shared)
    picking_worker: Final = _worker(shared)

    picking_worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    picking_worker.log_success_event(_call_kwargs("dep-a"), None, None, None)

    streaming_worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert picking_worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    streaming_worker.log_failure_event(_call_kwargs("dep-a"), None, None, None)

    assert picking_worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


@pytest.mark.asyncio
async def test_workers_picking_at_the_same_moment_through_one_redis_split_across_idle_deployments() -> None:
    shared: Final = SharedRedisCounters()
    workers: Final = tuple(_worker(shared) for _ in range(4))

    picks: Final = [
        await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True, call_id=f"call-{index}")
        for index, worker in enumerate(workers)
    ]

    assert picks == [DEPLOYMENT_A, DEPLOYMENT_B, DEPLOYMENT_A, DEPLOYMENT_B]


def test_sync_picks_on_two_workers_through_one_redis_reserve_different_deployments() -> None:
    shared: Final = SharedRedisCounters()
    first, second = _worker(shared), _worker(shared)

    assert first.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A
    assert second.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-2") is DEPLOYMENT_B


def test_looking_up_a_deployment_holds_it_for_no_other_worker() -> None:
    shared: Final = SharedRedisCounters()
    first, second = _worker(shared), _worker(shared)

    assert first.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A
    assert second.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


@pytest.mark.asyncio
async def test_a_started_pick_counts_once_for_other_workers_and_frees_its_deployment_when_it_ends() -> None:
    shared: Final = SharedRedisCounters()
    other, calling, picking = _worker(shared), _worker(shared), _worker(shared)
    other.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b", "call-b"))
    call: Final = _call_kwargs("dep-a", "call-1")
    assert await calling.async_get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A

    calling.log_pre_api_call(model="m", messages=[], kwargs=call)

    assert await picking.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A

    await other.async_log_success_event(_call_kwargs("dep-b", "call-b"), None, None, None)

    assert await picking.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    await calling.async_log_success_event(call, None, None, None)

    assert await picking.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


@pytest.mark.asyncio
async def test_a_pick_whose_caller_gives_up_before_redis_answers_is_freed_for_every_worker() -> None:
    redis: Final = ReplyNeverComes()
    giving_up, picking = _worker(redis), _worker(redis)
    pick: Final = asyncio.ensure_future(
        giving_up.async_get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1")
    )
    await redis.reserved.wait()

    pick.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pick

    assert picking.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_a_pick_whose_reply_times_out_is_freed_for_every_worker() -> None:
    redis: Final = ReplyTimesOut()
    slow, picking = _worker(redis), _worker(redis)

    assert slow.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A

    assert picking.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_a_pick_its_request_never_started_is_freed_for_every_worker_when_the_request_ends() -> None:
    shared: Final = SharedRedisCounters()
    store: Final = InMemoryCache()
    abandoning: Final = LeastBusyLoggingHandler(
        router_cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=shared),  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
        reservation_store=store,
        shared_picks=lambda _: shared,  # pyright: ignore[reportArgumentType, reportReturnType]  # the double serves the shared picks too
    )
    picking: Final = _worker(shared)

    with owning_picks(store, "call-1"):
        assert abandoning.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A
        assert picking.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    assert picking.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


@pytest.mark.asyncio
async def test_a_call_that_fails_before_reaching_its_provider_frees_its_pick_for_every_worker() -> None:
    shared: Final = SharedRedisCounters()
    failing, picking = _worker(shared), _worker(shared)
    assert await failing.async_get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A

    await failing.async_log_failure_event(_call_kwargs("dep-a", "call-1"), None, None, None)

    assert await picking.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


class FlakyRedis(SharedRedisCounters):
    def __init__(self) -> None:
        super().__init__()
        self.down = False

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        if self.down:
            raise ConnectionError("redis is down")
        return super().batch_get_counts(key_list)


def test_a_pick_made_while_redis_was_down_still_counts_once_redis_is_back() -> None:
    redis: Final = FlakyRedis()
    worker: Final = _worker(redis)
    redis.down = True
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A

    redis.down = False

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-2") is DEPLOYMENT_B


class RefusingWrites(SharedRedisCounters):
    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        raise ConnectionError("redis is down")

    def release(self, deployment_ids: Sequence[str], token: str) -> None:
        raise ConnectionError("redis is down")


def test_a_start_redis_refuses_still_counts_the_request_on_its_own_worker() -> None:
    worker: Final = _worker(RefusingWrites())
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a", "call-1"))

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-2") is DEPLOYMENT_B


class AnswersWithCountsWhileRefusingWrites(RefusingWrites):
    """Redis refuses writes, so a pick answers with the counters it read, while this worker starts a call that
    Redis never counts."""

    def __init__(self) -> None:
        super().__init__()
        self.while_picking: Callable[[], None] = lambda: None

    async def async_pick(  # pyright: ignore[reportIncompatibleMethodOverride]  # a refused pick answers with counts
        self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str
    ) -> SharedCounts:
        read: Final = SharedCounts(tuple(candidate.floor for candidate in candidates))
        await asyncio.sleep(0)
        self.while_picking()
        return read


@pytest.mark.asyncio
async def test_a_pick_answered_with_shared_counts_counts_a_call_this_worker_started_meanwhile() -> None:
    shared: Final = AnswersWithCountsWhileRefusingWrites()
    worker: Final = _worker(shared)
    assert await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A
    shared.while_picking = lambda: worker.log_pre_api_call(
        model="m", messages=[], kwargs=_call_kwargs("dep-a", "call-1")
    )

    assert await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-2") is DEPLOYMENT_B


def test_a_pick_redis_refuses_to_drop_ends_its_request_without_an_error() -> None:
    store: Final = InMemoryCache()
    shared: Final = RefusingWrites()
    worker: Final = LeastBusyLoggingHandler(
        router_cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=shared),  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
        reservation_store=store,
        shared_picks=lambda _: shared,  # pyright: ignore[reportArgumentType, reportReturnType]  # the double serves the shared picks too
    )

    with owning_picks(store, "call-1"):
        assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="call-1") is DEPLOYMENT_A

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def _routed_through_litellm_metadata(deployment_id: str) -> dict[str, object]:
    return {
        "litellm_params": {
            "metadata": {"tags": ["caller-tag"]},
            "litellm_metadata": {"model_group": GROUP},
            "model_info": {"id": deployment_id},
        },
        "litellm_call_id": "call-1",
    }


def test_a_request_routed_through_litellm_metadata_counts_while_in_flight() -> None:
    shared: Final = SharedRedisCounters()
    calling_worker: Final = _worker(shared)
    picking_worker: Final = _worker(shared)

    assert calling_worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    calling_worker.log_pre_api_call(model="m", messages=[], kwargs=_routed_through_litellm_metadata("dep-a"))

    assert picking_worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    calling_worker.log_success_event(_routed_through_litellm_metadata("dep-a"), None, None, None)

    assert calling_worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def _chat_call_left_with_an_outer_routers_metadata(deployment_id: str) -> dict[str, object]:
    return {
        "litellm_params": {
            "metadata": {
                "model_group": "smart-router",
                "deployment_model_name": GROUP,
                "model_info": {"id": deployment_id},
            },
            "litellm_metadata": {
                "model_group": "smart-router",
                "deployment_model_name": "smart-router",
                "model_info": {"id": "smart-router"},
            },
            "model_info": {"id": deployment_id},
        },
        "litellm_call_id": "call-1",
    }


def test_a_call_counts_under_the_group_stamped_with_its_own_deployment() -> None:
    shared: Final = SharedRedisCounters()
    calling_worker: Final = _worker(shared)
    picking_worker: Final = _worker(shared)

    calling_worker.log_pre_api_call(
        model="m", messages=[], kwargs=_chat_call_left_with_an_outer_routers_metadata("dep-a")
    )

    assert picking_worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    calling_worker.log_success_event(_chat_call_left_with_an_outer_routers_metadata("dep-a"), None, None, None)

    assert picking_worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_a_closed_realtime_session_leaves_its_deployment_idle() -> None:
    shared: Final = SharedRedisCounters()
    worker: Final = _worker(shared)
    session_event: Final = {**_routed_through_litellm_metadata("dep-a"), "call_type": CallTypes.arealtime.value}

    for _ in range(5):
        worker.log_pre_api_call(model="m", messages=[], kwargs=session_event)
    worker.log_success_event(session_event, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_the_handler_never_pushes_a_counters_ttl_forward() -> None:
    """A worker that dies mid-request leaves a +1 nobody will ever decrement. Redis expires that
    stuck count an hour after the key was created, which only works while nothing writes the TTL
    again: a handler that refreshed it on every touch would keep the count alive for as long as
    the group takes traffic, and the deployment would read busier than it is forever."""
    shared: Final = SharedRedisCounters()
    worker: Final = _worker(shared)

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    (key,) = shared.ttls
    assert shared.ttls == {key: IN_FLIGHT_COUNT_TTL_SECONDS}

    shared.ttls[key] = 5
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    worker.log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert shared.in_flight("dep-a") == 1
    assert shared.ttls == {key: 5}


@pytest.mark.asyncio
async def test_counts_stay_in_memory_without_redis() -> None:
    worker: Final = _worker(None)

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert await worker.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B
    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    await worker.async_log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert await worker.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A
    assert worker.router_cache.get_cache(f"{GROUP}_request_count:dep-a") == 0


class UnavailableRedis(SharedRedisCounters):
    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        raise ConnectionError("redis is down")

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        raise ConnectionError("redis is down")


@pytest.mark.asyncio
async def test_a_redis_outage_falls_back_to_this_workers_own_counts() -> None:
    worker: Final = _worker(UnavailableRedis())

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B
    assert await worker.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B

    await worker.async_log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_requests_that_outlive_their_counter_do_not_hide_the_ones_started_since() -> None:
    """Redis expires a counter a fixed time after it was created, however many requests are still
    in flight on it. When the requests that started before the expiry finished, their decrements
    landed on the counter the newer requests had recreated and erased them, so the deployment read
    idle while it was the busiest one and least-busy kept sending it traffic."""
    wall: Final = _ManualClock()
    shared: Final = SharedRedisCounters(clock=wall)

    old_worker, new_worker, reader = _worker(shared, wall), _worker(shared, wall), _worker(shared, wall)
    first: Final = _call_kwargs("dep-a", "first")
    old_worker.log_pre_api_call(model="m", messages=[], kwargs=first)
    old_worker.log_success_event(first, None, None, None)

    wall.now = IN_FLIGHT_COUNT_TTL_SECONDS - 60
    old: Final = tuple(_call_kwargs("dep-a", f"old-{index}") for index in range(3))
    for call in old:
        old_worker.log_pre_api_call(model="m", messages=[], kwargs=call)

    wall.now = IN_FLIGHT_COUNT_TTL_SECONDS + 60
    for index in range(3):
        new_worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a", f"new-{index}"))
    for index in range(2):
        new_worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b", f"b-{index}"))
    for call in old:
        old_worker.log_success_event(call, None, None, None)

    assert shared.in_flight("dep-a") == 3
    assert reader.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def test_a_request_started_by_a_worker_whose_clock_runs_ahead_still_counts() -> None:
    ahead: Final = _ManualClock()
    ahead.now = IN_FLIGHT_BUCKET_SECONDS + 1
    shared: Final = SharedRedisCounters()
    worker_ahead: Final = _worker(shared, ahead)
    reader: Final = _worker(shared, lambda: IN_FLIGHT_BUCKET_SECONDS - 1)

    worker_ahead.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert reader.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def test_a_call_without_an_id_that_runs_into_the_next_half_hour_settles_what_it_counted() -> None:
    wall: Final = _ManualClock()
    shared: Final = SharedRedisCounters(clock=wall)
    worker: Final = _worker(shared, wall)
    unidentified: Final = {"litellm_params": {"metadata": {"model_group": GROUP}, "model_info": {"id": "dep-a"}}}

    worker.log_pre_api_call(model="m", messages=[], kwargs=unidentified)
    wall.now = IN_FLIGHT_BUCKET_SECONDS + 1
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a", "newer"))
    worker.log_success_event(unidentified, None, None, None)

    assert shared.in_flight("dep-a") == 1

    worker.log_success_event(_call_kwargs("dep-a", "newer"), None, None, None)

    assert shared.in_flight("dep-a") == 0


def test_a_shared_counter_that_expired_mid_request_cannot_go_negative() -> None:
    shared: Final = SharedRedisCounters()
    worker: Final = _worker(shared)

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    shared.expire("dep-a")
    worker.log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert shared.in_flight("dep-a") == 0

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert shared.in_flight("dep-a") == 1
    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


@pytest.mark.asyncio
async def test_a_local_counter_that_expired_mid_request_cannot_go_negative() -> None:
    worker: Final = _worker(None)
    in_memory: Final = worker.router_cache.in_memory_cache

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    in_memory.delete_cache(f"{GROUP}_request_count:dep-a")
    await worker.async_log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert worker.router_cache.get_cache(f"{GROUP}_request_count:dep-a") == 0

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert await worker.async_get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def test_calls_without_a_deployment_are_ignored() -> None:
    shared: Final = SharedRedisCounters()
    worker: Final = _worker(shared)

    worker.log_pre_api_call(model="m", messages=[], kwargs={"litellm_params": {"metadata": None}})
    worker.log_pre_api_call(model="m", messages=[], kwargs={})

    assert shared.counts == {}


class OpenBreakerRedis(SharedRedisCounters):
    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        raise RedisCircuitBreakerOpenError("Redis circuit breaker is open")

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        raise RedisCircuitBreakerOpenError("Redis circuit breaker is open")


@pytest.mark.asyncio
async def test_an_open_circuit_breaker_falls_back_without_a_warning_per_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker: Final = _worker(OpenBreakerRedis())

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Router"):
        worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
        picked: Final = worker.get_available_deployments(GROUP, HEALTHY)

    assert picked is DEPLOYMENT_B
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert sum("circuit breaker is open" in record.getMessage() for record in caplog.records) == 2


def test_model_added():
    test_cache = DualCache()
    least_busy_logger = LeastBusyLoggingHandler(router_cache=test_cache)
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-3.5-turbo",
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": "1234"},
        }
    }
    least_busy_logger.log_pre_api_call(model="test", messages=[], kwargs=kwargs)
    request_count_api_key = "gpt-3.5-turbo_request_count:1234"
    assert test_cache.get_cache(key=request_count_api_key) == 1


def test_get_available_deployments():
    test_cache = DualCache()
    least_busy_logger = LeastBusyLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    deployment = "azure/gpt-4.1-mini"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": deployment,
            },
            "model_info": {"id": "1234"},
        }
    }
    least_busy_logger.log_pre_api_call(model="test", messages=[], kwargs=kwargs)
    request_count_api_key = f"{model_group}_request_count:1234"
    assert test_cache.get_cache(key=request_count_api_key) == 1


ROUTER_GROUP: Final = "least-busy-router-group"
ROUTER_DEPLOYMENT_IDS: Final = ("1", "2", "3")


def _least_busy_router(group: str = ROUTER_GROUP, *, use_in_pass_through: bool = False) -> Router:
    return Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "openai/gpt-4.1-mini",
                    "api_key": f"key-{deployment_id}",
                    "use_in_pass_through": use_in_pass_through,
                },
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ROUTER_DEPLOYMENT_IDS
        ],
        routing_strategy="least-busy",
        num_retries=0,
    )


def _router_counts(router: Router) -> dict[str, object]:
    return {
        deployment_id: router.cache.get_cache(key=f"{ROUTER_GROUP}_request_count:{deployment_id}")
        for deployment_id in ROUTER_DEPLOYMENT_IDS
    }


def _sse(chunks: tuple[dict[str, object], ...]) -> httpx.Response:
    body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def _chat_stream(_: httpx.Request) -> httpx.Response:
    return _sse(
        (
            {
                "id": "chatcmpl-least-busy",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "poem"}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-least-busy",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        )
    )


@pytest.mark.asyncio
async def test_router_spreads_open_chat_streams_across_least_busy_deployments(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_chat_stream)
    router: Final = _least_busy_router()

    streams: Final = [
        await router.acompletion(
            model=ROUTER_GROUP, messages=[{"role": "user", "content": "write a poem"}], stream=True
        )
        for _ in ROUTER_DEPLOYMENT_IDS
    ]

    assert _router_counts(router) == {"1": 1, "2": 1, "3": 1}
    assert sorted(stream._hidden_params["model_id"] for stream in streams) == list(ROUTER_DEPLOYMENT_IDS)
    assert sorted(call.request.headers["authorization"] for call in route.calls) == [
        "Bearer key-1",
        "Bearer key-2",
        "Bearer key-3",
    ]


@pytest.mark.asyncio
async def test_router_spreads_open_text_completion_streams_across_least_busy_deployments(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_chat_stream)
    router: Final = _least_busy_router()

    for _ in ROUTER_DEPLOYMENT_IDS:
        await router.atext_completion(model=ROUTER_GROUP, prompt="write a poem", stream=True)

    assert _router_counts(router) == {"1": 1, "2": 1, "3": 1}
    assert sorted(call.request.headers["authorization"] for call in route.calls) == [
        "Bearer key-1",
        "Bearer key-2",
        "Bearer key-3",
    ]


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.asyncio
async def test_router_picks_least_busy_deployment_and_completion_restores_counts(
    use_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-least-busy",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    router: Final = _least_busy_router()
    seeded: Final = {"1": 10, "2": 54, "3": 100}
    for deployment_id, count in seeded.items():
        router.cache.set_cache(key=f"{ROUTER_GROUP}_request_count:{deployment_id}", value=count)

    deployment: Final = (
        await router.async_get_available_deployment(model=ROUTER_GROUP, messages=None, request_kwargs={})
        if use_async
        else router.get_available_deployment(model=ROUTER_GROUP, messages=None)
    )
    response: Final = await router.acompletion(model=ROUTER_GROUP, messages=[{"role": "user", "content": "hi"}])
    for _ in range(10):
        await asyncio.sleep(0)
        await GLOBAL_LOGGING_WORKER.flush()

    assert deployment["model_info"]["id"] == "1"
    assert isinstance(response, ModelResponse)
    assert response._hidden_params["model_id"] == "1"
    assert route.calls.last.request.headers["authorization"] == "Bearer key-1"
    assert _router_counts(router) == seeded


@pytest.mark.asyncio
async def test_router_spreads_requests_that_start_together(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    burst: Final = 2 * len(ROUTER_DEPLOYMENT_IDS)
    all_started: Final = asyncio.Barrier(burst)

    async def completion_after_all_started(_: httpx.Request) -> httpx.Response:
        await all_started.wait()
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-least-busy",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=completion_after_all_started
    )
    router: Final = _least_busy_router()

    await asyncio.gather(
        *(router.acompletion(model=ROUTER_GROUP, messages=[{"role": "user", "content": "hi"}]) for _ in range(burst))
    )

    one_per_deployment: Final = tuple(f"Bearer key-{deployment_id}" for deployment_id in ROUTER_DEPLOYMENT_IDS)
    assert sorted(call.request.headers["authorization"] for call in route.calls) == sorted(one_per_deployment * 2)


def _openai_deployment(group: str, model: str, deployment_id: str) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": model, "api_key": f"key-{deployment_id}"},
        "model_info": {"id": deployment_id},
    }


def _router_with_names_in_front_of_one_tier() -> Router:
    return Router(
        model_list=[
            _openai_deployment("tier", "openai/gpt-4.1-mini", "tier-a"),
            _openai_deployment("tier", "openai/gpt-4.1-mini", "tier-b"),
            _openai_deployment("openai/*", "openai/*", "wildcard-a"),
            _openai_deployment("openai/*", "openai/*", "wildcard-b"),
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": "tier", "MEDIUM": "tier", "COMPLEX": "tier"}},
                    "complexity_router_default_model": "tier",
                },
                "model_info": {"id": "smart-router"},
            },
        ],
        model_group_alias={"alias": "tier"},
        routing_strategy="least-busy",
        num_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("busy_model", "next_model"),
    [
        ("smart-router", "smart-router"),
        ("smart-router", "tier"),
        ("tier", "smart-router"),
        ("alias", "tier"),
        ("tier", "alias"),
        ("openai/gpt-4.1-mini", "openai/gpt-4.1-nano"),
    ],
)
async def test_a_call_in_flight_keeps_its_deployment_busy_whatever_name_routed_it_there(
    busy_model: str, next_model: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    busy_call_reached_provider: Final = asyncio.Event()
    busy_call_may_finish: Final = asyncio.Event()

    async def hold_the_first_call(_: httpx.Request) -> httpx.Response:
        if not busy_call_reached_provider.is_set():
            busy_call_reached_provider.set()
            await busy_call_may_finish.wait()
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-least-busy",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=hold_the_first_call)
    router: Final = _router_with_names_in_front_of_one_tier()
    messages: Final = [{"role": "user", "content": "hi"}]

    busy: Final = asyncio.create_task(router.acompletion(model=busy_model, messages=messages))
    reached: Final = asyncio.create_task(busy_call_reached_provider.wait())
    try:
        await asyncio.wait((busy, reached), timeout=30, return_when=asyncio.FIRST_COMPLETED)
        assert not busy.done(), busy.result()
        assert reached.done(), "the first call never reached the provider"
        following: Final = await router.acompletion(model=next_model, messages=messages)
        busy_call_may_finish.set()
        held: Final = await busy
    finally:
        busy_call_may_finish.set()
        busy.cancel()
        reached.cancel()

    assert following._hidden_params["model_id"] != held._hidden_params["model_id"]


class _ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_reservation_that_never_reaches_the_api_call_expires() -> None:
    clock: Final = _ManualClock()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(), clock=clock)

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    clock.now = 1.0
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B
    clock.now = 2.0
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    clock.now = SELECTION_RESERVATION_TTL_SECONDS + 0.5
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A


def test_a_fresh_reservation_outlives_the_ttl_of_the_first_one_on_its_deployment() -> None:
    clock: Final = _ManualClock()
    cache: Final = DualCache(in_memory_cache=InMemoryCache(clock=clock))
    worker: Final = LeastBusyLoggingHandler(router_cache=cache, clock=clock)

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    worker.log_success_event(kwargs=_call_kwargs("dep-a"), response_obj=None, start_time=None, end_time=None)
    clock.now = SELECTION_RESERVATION_TTL_SECONDS - 0.1
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    clock.now = SELECTION_RESERVATION_TTL_SECONDS + 0.1

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


def test_a_started_request_moves_its_reservation_into_the_in_flight_count() -> None:
    worker: Final = _worker(None)

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A


def test_a_request_started_through_another_selector_of_the_router_releases_the_reservation() -> None:
    cache: Final = DualCache()
    reservations: Final = InMemoryCache()
    picker: Final = LeastBusyLoggingHandler(router_cache=cache, reservation_store=reservations)
    registered: Final = LeastBusyLoggingHandler(router_cache=cache, reservation_store=reservations)

    assert picker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    registered.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert picker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B
    assert picker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A


class _StoreWhereThreadsReadBeforeWriting:
    def __init__(self) -> None:
        self._store: Final = InMemoryCache()
        self._first_reads: Final = threading.Barrier(2, timeout=0.5)
        self._thread_state: Final = threading.local()
        self._meeting: Final = threading.Event()

    @contextlib.contextmanager
    def first_reads_meet(self) -> Generator[None, None, None]:
        self._meeting.set()
        yield
        self._meeting.clear()

    def get_cache(self, key: str) -> object:
        value: Final = self._store.get_cache(key)
        if self._meeting.is_set() and not getattr(self._thread_state, "has_read", False):
            self._thread_state.has_read = True
            with contextlib.suppress(threading.BrokenBarrierError):
                self._first_reads.wait()
        return value

    def set_cache(self, key: str, value: tuple[object, ...], *, ttl: float) -> None:
        self._store.set_cache(key, value, ttl=ttl)

    def delete_cache(self, key: str) -> None:
        self._store.delete_cache(key)


def test_two_threads_picking_at_once_reserve_different_deployments() -> None:
    store: Final = _StoreWhereThreadsReadBeforeWriting()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(), reservation_store=store)

    with store.first_reads_meet(), ThreadPoolExecutor(max_workers=2) as pool:
        picks: Final = tuple(
            pool.map(lambda _: worker.get_available_deployments(GROUP, HEALTHY, reserve=True), range(2))
        )

    assert sorted(pick["model_info"]["id"] for pick in picks if pick is not None) == ["dep-a", "dep-b"]


def test_a_reservation_and_a_release_on_one_deployment_at_once_both_count() -> None:
    store: Final = _StoreWhereThreadsReadBeforeWriting()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(), reservation_store=store)
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b"))
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b"))

    with store.first_reads_meet(), ThreadPoolExecutor(max_workers=2) as pool:
        reserved: Final = pool.submit(worker.get_available_deployments, GROUP, HEALTHY, True)
        started: Final = pool.submit(worker.log_pre_api_call, "m", [], _call_kwargs("dep-a"))
        assert reserved.result() is DEPLOYMENT_A
        started.result()

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


class _SlowLocalRead(InMemoryCache):
    """Answers a count read with the counts from when the read started, once another thread has begun its request."""

    def __init__(self) -> None:
        super().__init__()
        self.while_reading: Callable[[], None] = lambda: None
        self.other_thread: threading.Thread | None = None

    def batch_get_cache(self, keys: list[str], **kwargs: object) -> list[object]:
        counts_when_asked: Final = super().batch_get_cache(keys, **kwargs)
        began: Final = threading.Event()

        def begin_then_run() -> None:
            began.set()
            self.while_reading()

        self.other_thread = threading.Thread(target=begin_then_run)
        self.other_thread.start()
        began.wait()
        self.other_thread.join(timeout=0.2)
        return counts_when_asked


def test_a_request_that_starts_on_another_thread_while_counts_are_read_still_counts_on_its_deployment() -> None:
    local: Final = _SlowLocalRead()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(in_memory_cache=local))
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    local.while_reading = lambda: worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    picked_while_the_other_thread_started: Final = worker.get_available_deployments(GROUP, HEALTHY, reserve=True)
    if local.other_thread is not None:
        local.other_thread.join()

    assert picked_while_the_other_thread_started is DEPLOYMENT_B


def _router_pick(router: Router, group: str = ROUTER_GROUP) -> str:
    deployment: Final = router.get_available_deployment(group, request_kwargs={"metadata": {}})
    return deployment["model_info"]["id"]


def test_a_pick_stays_reserved_while_other_router_keys_fill_its_cache() -> None:
    router: Final = _least_busy_router()

    with picks_reserve(True):
        first: Final = _router_pick(router)
        for index in range(DEFAULT_MAX_SIZE_IN_MEMORY):
            router.health().store.set_cache(f"deployment-usage-{index}", 1, local_only=True, ttl=60)

        assert _router_pick(router) != first


@pytest.mark.asyncio
async def test_looking_up_a_deployment_does_not_hold_it_for_later_picks() -> None:
    router: Final = _least_busy_router()

    sync_picks: Final = [_router_pick(router) for _ in range(3)]
    async_picks: Final = [
        (await router.async_get_available_deployment(ROUTER_GROUP, request_kwargs={"metadata": {}}))["model_info"]["id"]
        for _ in range(3)
    ]

    assert sync_picks + async_picks == [ROUTER_DEPLOYMENT_IDS[0]] * 6


@pytest.mark.asyncio
async def test_looking_up_a_pass_through_deployment_does_not_hold_it_for_later_picks() -> None:
    router: Final = _least_busy_router(use_in_pass_through=True)

    selected: Final = [
        (await router.select(ROUTER_GROUP, {"metadata": {}}, kind="pass_through"))["model_info"]["id"] for _ in range(2)
    ]
    async_picks: Final = [
        (await router.async_get_available_deployment_for_pass_through(ROUTER_GROUP, request_kwargs={"metadata": {}}))[
            "model_info"
        ]["id"]
        for _ in range(2)
    ]
    sync_picks: Final = [
        router.get_available_deployment_for_pass_through(ROUTER_GROUP, request_kwargs={"metadata": {}})["model_info"][
            "id"
        ]
        for _ in range(2)
    ]

    assert selected + async_picks + sync_picks == [ROUTER_DEPLOYMENT_IDS[0]] * 6


@pytest.mark.asyncio
async def test_a_cache_hit_releases_the_pick_it_reserved() -> None:
    worker: Final = _worker(None)
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    assert await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B
    await worker.async_log_success_event({**_call_kwargs("dep-b"), "cache_hit": True}, None, None, None)

    assert await worker.async_get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


def test_a_cache_hit_leaves_requests_in_flight_on_its_deployment_counted() -> None:
    worker: Final = _worker(None)
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))

    worker.log_success_event({**_call_kwargs("dep-a", "cached-call"), "cache_hit": True}, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


@pytest.mark.parametrize(
    "outcome", [LeastBusyLoggingHandler.log_success_event, LeastBusyLoggingHandler.log_failure_event]
)
def test_a_call_that_ends_before_reaching_the_provider_frees_its_pick(
    outcome: Callable[[LeastBusyLoggingHandler, dict[str, object], None, None, None], None],
) -> None:
    worker: Final = _worker(None)
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A

    outcome(worker, _call_kwargs("dep-a"), None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_a_call_the_proxy_rejected_after_logging_its_start_leaves_no_count_behind() -> None:
    worker: Final = _worker(None)
    rejected: Final = {**_call_kwargs("dep-a"), LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True}

    worker.log_pre_api_call(model="m", messages=[], kwargs=rejected)
    worker.log_failure_event(rejected, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_a_proxy_error_logged_on_a_request_whose_failure_was_already_logged_leaves_no_count_behind() -> None:
    worker: Final = _worker(None)

    worker.log_pre_api_call(
        model="m", messages=[], kwargs={**_call_kwargs("dep-a"), LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True}
    )

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


@pytest.mark.asyncio
async def test_a_pass_through_failure_seen_by_both_failure_paths_frees_only_its_own_call() -> None:
    worker: Final = _worker(None)
    failed: Final = {**_call_kwargs("dep-a", "failed-call"), "call_type": CallTypes.pass_through.value}
    still_running: Final = {**_call_kwargs("dep-a", "still-running"), "call_type": CallTypes.pass_through.value}
    worker.log_pre_api_call(model="m", messages=[], kwargs=failed)
    worker.log_pre_api_call(model="m", messages=[], kwargs=still_running)

    await worker.async_log_failure_event(failed, None, None, None)
    await worker.async_post_call_failure_hook(
        request_data=dict(failed), original_exception=Exception("upstream 400"), user_api_key_dict=UserAPIKeyAuth()
    )

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running_call_type", "failed_request"),
    [
        (
            CallTypes.pass_through.value,
            {"call_type": CallTypes.pass_through.value, "litellm_params": _call_kwargs("dep-a")["litellm_params"]},
        ),
        (
            CallTypes.pass_through.value,
            {**_call_kwargs("dep-a", "never-started"), "call_type": CallTypes.pass_through.value},
        ),
        (CallTypes.acompletion.value, {**_call_kwargs("dep-a", "running"), "call_type": CallTypes.pass_through.value}),
    ],
    ids=["no call id", "call id that never started", "a running chat call's id"],
)
async def test_a_pass_through_failure_naming_no_started_pass_through_call_leaves_the_running_call_counted(
    running_call_type: str, failed_request: dict[str, object]
) -> None:
    worker: Final = _worker(None)
    worker.log_pre_api_call(
        model="m", messages=[], kwargs={**_call_kwargs("dep-a", "running"), "call_type": running_call_type}
    )

    await worker.async_post_call_failure_hook(
        request_data=failed_request, original_exception=Exception("401"), user_api_key_dict=UserAPIKeyAuth()
    )

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def test_a_call_logged_under_its_callers_group_name_frees_the_pick_made_for_another_group() -> None:
    worker: Final = _worker(None)
    assert worker.get_available_deployments("tier-group", HEALTHY, reserve=True) is DEPLOYMENT_A

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a"))
    worker.log_success_event(_call_kwargs("dep-a"), None, None, None)

    assert worker.get_available_deployments("tier-group", HEALTHY) is DEPLOYMENT_A


def test_a_fallback_attempt_that_fails_before_reaching_its_provider_frees_its_pick() -> None:
    worker: Final = _worker(None)
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a", "busy-call"))
    first_attempt_started_at: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    first_attempt: Final = {**_call_kwargs("dep-a", "fallback-call"), "api_call_start_time": first_attempt_started_at}
    worker.log_pre_api_call(model="m", messages=[], kwargs=first_attempt)
    worker.log_failure_event(first_attempt, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B
    second_attempt: Final = {**_call_kwargs("dep-b", "fallback-call"), "api_call_start_time": first_attempt_started_at}
    worker.log_failure_event(second_attempt, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def test_ending_one_request_frees_only_the_picks_it_never_started() -> None:
    reservations: Final = InMemoryCache()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(), reservation_store=reservations)
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b", "busy-call"))
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="ended-call") is DEPLOYMENT_A
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="running-call") is DEPLOYMENT_A

    release_unstarted_picks(reservations, "ended-call")

    assert [worker.get_available_deployments(GROUP, HEALTHY, reserve=True) for _ in range(2)] == [
        DEPLOYMENT_A,
        DEPLOYMENT_B,
    ]


def test_a_call_without_a_call_id_turns_its_own_pick_into_its_in_flight_count() -> None:
    reservations: Final = InMemoryCache()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(), reservation_store=reservations)
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b", "busy-call"))

    with owning_picks(reservations, None):
        assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
        worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a", "attempt-call"))

        assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


def test_another_call_starting_leaves_the_pick_of_a_call_without_a_call_id_reserved() -> None:
    reservations: Final = InMemoryCache()
    worker: Final = LeastBusyLoggingHandler(router_cache=DualCache(), reservation_store=reservations)
    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-b", "busy-call"))
    other_call: Final = contextvars.copy_context()

    with owning_picks(reservations, None):
        assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
        other_call.run(worker.log_pre_api_call, model="m", messages=[], kwargs=_call_kwargs("dep-a", "other-call"))

        assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_B


def test_a_call_started_without_a_pick_of_its_own_leaves_another_calls_pick_reserved() -> None:
    worker: Final = _worker(None)
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True, call_id="picked-call") is DEPLOYMENT_A

    worker.log_pre_api_call(model="m", messages=[], kwargs=_call_kwargs("dep-a", "looked-up-call"))

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


def _fallback_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "unreachable-group",
                "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "key-unreachable"},
                "model_info": {"id": "unreachable"},
            },
            *(
                {
                    "model_name": ROUTER_GROUP,
                    "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": f"key-{deployment_id}"},
                    "model_info": {"id": deployment_id},
                }
                for deployment_id in ROUTER_DEPLOYMENT_IDS
            ),
        ],
        routing_strategy="least-busy",
        num_retries=0,
        fallbacks=[{"unreachable-group": [ROUTER_GROUP]}],
    )


@pytest.mark.asyncio
async def test_a_fallback_hop_rejected_before_its_provider_frees_its_pick_when_every_hop_shares_one_logging_object(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "upstream down"}})
    )
    router: Final = _fallback_router()
    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.datetime(2026, 1, 1),
        model="unreachable-group",
        messages=[{"role": "user", "content": "hi"}],
        logit_bias={"1": 1},
        litellm_call_id="fallback-call",
    )

    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(**request, litellm_logging_obj=logging_obj)
    await _drain_logging()

    assert {call.request.headers["authorization"] for call in route.calls} == {"Bearer key-unreachable"}
    assert _router_pick(router) == ROUTER_DEPLOYMENT_IDS[0]


def test_a_retry_that_starts_before_the_failed_attempt_is_logged_counts_each_attempt_once() -> None:
    worker: Final = _worker(None)
    attempt: Final = _call_kwargs("dep-a", "retried-call")

    worker.log_pre_api_call(model="m", messages=[], kwargs=attempt)
    worker.log_pre_api_call(model="m", messages=[], kwargs=attempt)
    worker.log_failure_event(attempt, None, None, None)
    worker.log_success_event(attempt, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


async def _drain_logging() -> None:
    for _ in range(10):
        await asyncio.sleep(0)
        await GLOBAL_LOGGING_WORKER.flush()


def _called_deployment(route: respx.Route) -> str:
    return route.calls.last.request.headers["authorization"].removeprefix("Bearer key-")


_BATCH: Final = {
    "id": "batch_least_busy",
    "object": "batch",
    "endpoint": "/v1/chat/completions",
    "input_file_id": "file-least-busy",
    "completion_window": "24h",
    "status": "validating",
    "created_at": 1,
}
_REJECTED_BATCH: Final = {"error": {"message": "Invalid input file", "type": "invalid_request_error"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_response", [httpx.Response(200, json=_BATCH), httpx.Response(400, json=_REJECTED_BATCH)]
)
async def test_a_batch_create_does_not_keep_its_deployment_busy(
    provider_response: httpx.Response, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/batches").mock(return_value=provider_response)
    router: Final = _least_busy_router()

    with contextlib.suppress(openai.BadRequestError):
        await router.acreate_batch(
            model=ROUTER_GROUP,
            completion_window="24h",
            endpoint="/v1/chat/completions",
            input_file_id="file-least-busy",
        )
    await _drain_logging()

    assert _router_pick(router) == _called_deployment(route)


_VECTOR_STORE: Final = {
    "id": "vs_least_busy",
    "object": "vector_store",
    "created_at": 1,
    "name": "least-busy",
    "usage_bytes": 0,
    "file_counts": {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 0, "total": 0},
    "status": "completed",
}
_REJECTED_VECTOR_STORE: Final = {"error": {"message": "Invalid name", "type": "invalid_request_error"}}
_CALL_IDENTITIES: Final = ({"litellm_call_id": "least-busy-call"}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("call_identity", _CALL_IDENTITIES)
@pytest.mark.parametrize(
    "provider_response", [httpx.Response(200, json=_VECTOR_STORE), httpx.Response(400, json=_REJECTED_VECTOR_STORE)]
)
async def test_a_vector_store_create_does_not_keep_its_deployment_busy(
    provider_response: httpx.Response,
    call_identity: dict[str, str],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/vector_stores").mock(return_value=provider_response)
    router: Final = _least_busy_router()

    with contextlib.suppress(openai.BadRequestError):
        await router.avector_store_create(model=ROUTER_GROUP, name="least-busy", **call_identity)
    await _drain_logging()

    assert _router_pick(router) == _called_deployment(route)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_identity", _CALL_IDENTITIES)
async def test_listing_fine_tuning_jobs_does_not_keep_its_deployment_busy(
    call_identity: dict[str, str], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.get(url__startswith="https://api.openai.com/v1/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": [], "has_more": False})
    )
    router: Final = _least_busy_router()

    await router.alist_fine_tuning_jobs(model=ROUTER_GROUP, **call_identity)
    await _drain_logging()

    assert _router_pick(router) == _called_deployment(route)


class _InlineExecutor:
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final = Future[object]()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.mark.parametrize("call_identity", _CALL_IDENTITIES)
def test_a_sync_text_completion_does_not_keep_its_deployment_busy(
    call_identity: dict[str, str], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("litellm.utils.executor", _InlineExecutor())
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-least-busy",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )
    )
    router: Final = _least_busy_router()

    router.text_completion(model=ROUTER_GROUP, prompt="Say ok", **call_identity)

    assert _router_pick(router) == _called_deployment(route)


@pytest.mark.parametrize("call_identity", _CALL_IDENTITIES)
def test_a_sync_responses_call_that_fails_before_reaching_its_provider_frees_its_pick(
    call_identity: dict[str, str],
) -> None:
    router: Final = _least_busy_router()

    with pytest.raises(litellm.InternalServerError):
        router.responses(model=ROUTER_GROUP, input="hi", api_base="not-a-url", **call_identity)

    assert _router_pick(router) == ROUTER_DEPLOYMENT_IDS[0]


@pytest.mark.asyncio
async def test_a_batch_cancel_does_not_keep_its_deployment_busy(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/batches/batch_least_busy/cancel").mock(
        return_value=httpx.Response(200, json={**_BATCH, "status": "cancelling"})
    )
    router: Final = _least_busy_router()

    await router.acancel_batch(model=ROUTER_GROUP, batch_id="batch_least_busy")

    assert _router_pick(router) == _called_deployment(route)


@pytest.mark.asyncio
async def test_picking_a_deployment_without_calling_it_does_not_keep_it_busy() -> None:
    router: Final = _least_busy_router()

    picked: Final = await router.select(ROUTER_GROUP, {"metadata": {}})

    assert _router_pick(router) == picked["model_info"]["id"]


def _started_in_its_own_attempt(worker: LeastBusyLoggingHandler, kwargs: dict[str, object]) -> contextvars.Context:
    def start() -> contextvars.Context:
        with routed_attempt():
            worker.log_pre_api_call(model="m", messages=[], kwargs=kwargs)
            return contextvars.copy_context()

    return contextvars.copy_context().run(start)


def test_a_late_duplicate_failure_of_one_attempt_leaves_the_next_attempt_counted() -> None:
    worker: Final = _worker(None)
    attempt: Final = _call_kwargs("dep-a", "retried-call")
    first: Final = _started_in_its_own_attempt(worker, attempt)
    first.run(worker.log_failure_event, attempt, None, None, None)
    _ = _started_in_its_own_attempt(worker, attempt)

    first.run(worker.log_failure_event, attempt, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_B


class _HeldSharedDecrement(SharedRedisCounters):
    def __init__(self) -> None:
        super().__init__()
        self.decrementing: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def async_increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        if value < 0:
            self.decrementing.set()
            await self.release.wait()
        return self.increment_with_floor(key, value, ttl)


@pytest.mark.asyncio
async def test_a_failure_callback_cancelled_mid_decrement_still_frees_the_shared_count() -> None:
    shared: Final = _HeldSharedDecrement()
    worker: Final = _worker(shared)
    attempt: Final = _call_kwargs("dep-a")
    worker.log_pre_api_call(model="m", messages=[], kwargs=attempt)
    settling: Final = asyncio.create_task(worker.async_log_failure_event(attempt, None, None, None))
    await shared.decrementing.wait()

    settling.cancel()
    settling.cancel()
    with pytest.raises(asyncio.CancelledError):
        await settling
    shared.release.set()
    await asyncio.sleep(0)

    assert shared.in_flight("dep-a") == 0


_CHAT_REPLY: Final = {
    "id": "chatcmpl-least-busy",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4.1-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize(
    "attempts",
    [("hang",), ("503", "hang"), ("503", "503")],
    ids=["cancelled_while_waiting_on_the_provider", "cancelled_on_its_retry", "every_attempt_failed"],
)
@pytest.mark.asyncio
async def test_a_request_sharing_one_logging_object_that_ends_without_an_answer_leaves_its_deployment_idle(
    attempts: tuple[str, ...], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    waiting_on_provider: Final = asyncio.Event()
    script: Final = iter((*attempts, "ok"))

    async def upstream(_: httpx.Request) -> httpx.Response:
        match next(script):
            case "503":
                return httpx.Response(503, json={"error": {"message": "overloaded"}})
            case "hang":
                waiting_on_provider.set()
                await asyncio.Event().wait()
        return httpx.Response(200, json=_CHAT_REPLY)

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=upstream)
    router: Final = Router(
        model_list=[
            {
                "model_name": ROUTER_GROUP,
                "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "key-1"},
                "model_info": {"id": "1"},
            }
        ],
        routing_strategy="least-busy",
        num_retries=1,
        retry_after=0,
    )
    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.datetime(2026, 1, 1),
        model=ROUTER_GROUP,
        messages=[{"role": "user", "content": "hi"}],
        litellm_call_id="unanswered-call",
    )
    call: Final["asyncio.Task[object]"] = asyncio.create_task(
        router.acompletion(**request, litellm_logging_obj=logging_obj)
    )
    if "hang" in attempts:
        await waiting_on_provider.wait()
        call.cancel()

    with pytest.raises((asyncio.CancelledError, litellm.ServiceUnavailableError)):
        await call
    await _drain_logging()

    assert router.cache.get_cache(key=f"{ROUTER_GROUP}_request_count:1") == 0
    assert isinstance(
        await router.acompletion(model=ROUTER_GROUP, messages=[{"role": "user", "content": "hi"}]), ModelResponse
    )


@pytest.mark.asyncio
async def test_an_attempt_that_retried_inside_itself_frees_every_start_once_whatever_order_they_end_in() -> None:
    shared: Final = SharedRedisCounters()
    store: Final = InMemoryCache()
    cache: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=shared)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    worker: Final = LeastBusyLoggingHandler(
        router_cache=cache,
        reservation_store=store,
        shared_picks=lambda _: shared,  # pyright: ignore[reportArgumentType, reportReturnType]  # the double serves the shared picks too
    )
    attempt: Final = _call_kwargs("dep-a")

    async def retried_then_cancelled() -> None:
        with routed_attempt() as routed:
            worker.log_pre_api_call(model="m", messages=[], kwargs=attempt)
            worker.log_pre_api_call(model="m", messages=[], kwargs=attempt)
            await worker.async_log_failure_event(attempt, None, None, None)
            release: Final = release_started_attempt(store, cache, routed.attempt_id)
            if release is not None:
                await release

    await retried_then_cancelled()

    assert shared.in_flight("dep-a") == 0
    assert worker.get_available_deployments(GROUP, HEALTHY, reserve=True) is DEPLOYMENT_A


def test_every_call_in_flight_at_once_frees_its_count_with_the_default_store_size() -> None:
    worker: Final = _worker(None)
    in_flight: Final = 7_000
    calls: Final = tuple(_call_kwargs("dep-a", f"call-{n}") for n in range(in_flight))
    attempts: Final = tuple(_started_in_its_own_attempt(worker, call) for call in calls)

    for attempt, call in zip(attempts, calls, strict=True):
        attempt.run(worker.log_failure_event, call, None, None, None)

    assert worker.get_available_deployments(GROUP, HEALTHY) is DEPLOYMENT_A


class _JudgeInsideDeploymentHook(CustomLogger):
    def __init__(self, router: Router) -> None:
        super().__init__()
        self._router: Final = router
        self._entered: Final = asyncio.Event()
        self.judged: Final = asyncio.Event()
        self.second_call_done: Final = asyncio.Event()

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if self._entered.is_set():
            return None
        self._entered.set()
        await self._router.acompletion(model="judge", messages=[{"role": "user", "content": "safe?"}])
        self.judged.set()
        await self.second_call_done.wait()
        return None


@pytest.mark.asyncio
async def test_a_routed_call_made_by_a_deployment_hook_keeps_the_chat_calls_pick_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = Router(
        model_list=[
            *(
                {
                    "model_name": ROUTER_GROUP,
                    "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "key", "mock_response": "ok"},
                    "model_info": {"id": deployment_id},
                }
                for deployment_id in ("1", "2")
            ),
            {
                "model_name": "judge",
                "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "key", "mock_response": "SAFE"},
                "model_info": {"id": "judge"},
            },
        ],
        routing_strategy="least-busy",
        num_retries=0,
    )
    hook: Final = _JudgeInsideDeploymentHook(router)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    messages: Final = [{"role": "user", "content": "hi"}]

    judged_call: Final = asyncio.ensure_future(router.acompletion(model=ROUTER_GROUP, messages=messages))
    await hook.judged.wait()
    arriving: Final = await router.acompletion(model=ROUTER_GROUP, messages=messages)
    hook.second_call_done.set()
    judged: Final = await judged_call

    assert {judged._hidden_params["model_id"], arriving._hidden_params["model_id"]} == {"1", "2"}
