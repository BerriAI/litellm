from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator
from typing import TYPE_CHECKING, Final, ParamSpec, TypeVar
from unittest.mock import AsyncMock

import pytest
from time_machine import travel

from litellm.caching.dual_cache import DualCache
from litellm.integrations.SlackAlerting.budget_delivery import (
    BudgetDelivery,
    DeliveryOutcome,
    DestinationSender,
    RedisDigestQueue,
    RenewalOutcome,
)

if TYPE_CHECKING:
    from tests.unit.conftest import RouterRedis

_SECRET: Final = "/".join(("https:/", "user:password@hooks.example.test", "private-token"))
P = ParamSpec("P")
T = TypeVar("T")


class _Pause:
    def __init__(self) -> None:
        self.entered: Final = asyncio.Event()
        self.resume: Final = asyncio.Event()

    def after(self, operation: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        async def paused(*args: P.args, **kwargs: P.kwargs) -> T:
            result: Final = await operation(*args, **kwargs)
            self.entered.set()
            await self.resume.wait()
            return result

        return paused


class _Case:
    def __init__(self) -> None:
        self.cache: Final = DualCache()
        self.markers: Final = AsyncMock(wraps=self.cache)
        self.lease: Final = AsyncMock()
        self.lease.acquire.return_value = "acquired"
        self.renewals: Final[asyncio.Queue[RenewalOutcome]] = asyncio.Queue()
        self.renewal: RenewalOutcome = "renewed"
        self.lease.renew.side_effect = self.renew
        self.sender: Final = AsyncMock(return_value="sent")
        self.ticks: Final[asyncio.Queue[tuple[float, asyncio.Future[None]]]] = asyncio.Queue()
        self.delivery: Final = BudgetDelivery(self.markers, max_concurrent=2, sleep=self.sleep)

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        self.renewals.put_nowait(self.renewal)
        return self.renewal

    async def sleep(self, delay: float) -> None:
        resume: Final = asyncio.get_running_loop().create_future()
        self.ticks.put_nowait((delay, resume))
        await resume

    async def send(self, key: str = "same", sender: DestinationSender | None = None) -> DeliveryOutcome:
        return await self.delivery.deliver(key=key, send=sender or self.sender, ttl=60, lease=self.lease)

@pytest.fixture
def case() -> Iterator[_Case]:
    with travel("2026-12-01T12:00:00Z", tick=False):
        yield _Case()


@pytest.mark.parametrize(
    "outcome,failure,messages",
    [
        ("sent", None, ()),
        ("skipped", None, ()),
        ("failed", None, ()),
        ("sent", "lease", ("lease release failed",)),
        ("sent", "markers", ("marker read failed", "marker write failed")),
        ("failed", "sender", ("destination delivery failed",)),
    ],
)
async def test_only_accepted_handoffs_suppress_retries_despite_dependency_failures(
    case: _Case,
    outcome: DeliveryOutcome,
    failure: str | None,
    messages: tuple[str, ...],
    caplog: pytest.LogCaptureFixture,
) -> None:
    case.sender.return_value = outcome
    if failure == "lease":
        case.lease.acquire.return_value = "unavailable"
        case.lease.release.side_effect = ConnectionError(_SECRET)
    elif failure == "markers":
        case.markers.async_get_cache.side_effect = ConnectionError(_SECRET)
        case.markers.async_set_cache.side_effect = ConnectionError(_SECRET)
    elif failure == "sender":
        case.sender.side_effect = RuntimeError(_SECRET)
    healthy: Final = AsyncMock(return_value="sent")
    marked: Final = outcome == "sent" and failure != "markers"
    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        assert tuple(await asyncio.gather(case.send(_SECRET), case.send("healthy", healthy))) == (outcome, "sent")
        assert await case.send(_SECRET) == ("skipped" if marked else outcome)
        assert case.sender.await_count == (1 if marked else 2)
        case.sender.side_effect = None
        case.sender.return_value = "sent"
        assert await case.send(_SECRET) == ("skipped" if marked else "sent")
        assert await case.send("healthy", healthy) == ("sent" if failure == "markers" else "skipped")
        assert healthy.await_count == (2 if failure == "markers" else 1)
    assert all(message in caplog.text for message in messages)
    assert all(secret not in caplog.text for secret in (_SECRET, "password", "private-token"))


@pytest.mark.parametrize("stage", ["marker", "acquire", "sender", "renew"])
async def test_cancellation_at_each_await_releases_the_local_claim_and_lease(case: _Case, stage: str) -> None:
    pause: Final = _Pause()
    operation, delegate = {
        "marker": (case.markers.async_get_cache, case.cache.async_get_cache),
        "acquire": (case.lease.acquire, AsyncMock(return_value="acquired")),
        "sender": (case.sender, AsyncMock(return_value="sent")),
        "renew": (case.lease.renew, case.renew),
    }[stage]
    operation.side_effect = pause.after(delegate)
    sending: Final = _Pause()
    if stage == "renew":
        case.sender.side_effect = sending.after(AsyncMock(return_value="sent"))
    pending: Final = asyncio.create_task(case.send())
    if stage == "renew":
        _, tick = await case.ticks.get()
        tick.set_result(None)
    await pause.entered.wait()
    assert await case.send() == "skipped"
    if stage == "sender":
        assert await case.send("other", AsyncMock(return_value="sent")) == "sent"
        assert not pending.done()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert case.lease.release.await_count == (0 if stage == "marker" else 2 if stage == "sender" else 1)
    if stage != "marker":
        assert case.lease.release.await_args.args == case.lease.acquire.await_args_list[0].args[:2]
    pause.resume.set()
    sending.resume.set()
    assert await case.send() == "sent"
    assert case.sender.await_count == (2 if stage in ("sender", "renew") else 1)


async def test_admission_precedes_leasing_and_overload_remains_retryable(case: _Case) -> None:
    pause: Final = _Pause()
    case.sender.side_effect = pause.after(AsyncMock(return_value="sent"))
    active: Final = tuple(asyncio.create_task(case.send(f"active:{i}")) for i in range(2))
    await pause.entered.wait()
    queued: Final = AsyncMock(return_value="sent")
    pending: Final = tuple(asyncio.create_task(case.send(f"queued:{i}", queued)) for i in range(126))
    try:
        await asyncio.sleep(0)
        assert await case.send("overflow", queued) == "skipped"
        assert queued.await_count == 0
        assert case.lease.acquire.await_count == 2
    finally:
        for task in (*active, *pending):
            task.cancel()
        await asyncio.gather(*active, *pending, return_exceptions=True)
    assert await case.send("queued:0", queued) == "sent"
    assert await case.send("overflow", queued) == "sent"
    assert queued.await_count == 2


@pytest.mark.parametrize("ending", ["sent", "failed", "cancelled", "replaced"])
@pytest.mark.parametrize("outage", [None, "unavailable", "exception"])
async def test_leased_delivery_survives_outage_and_cleans_up_without_releasing_successors(
    case: _Case,
    ending: str,
    outage: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pause: Final = _Pause()
    case.sender.side_effect = pause.after(AsyncMock(return_value="failed" if ending == "failed" else "sent"))
    peer: Final = BudgetDelivery(case.cache, sleep=case.sleep)
    succeeding: Final = AsyncMock(return_value="failed" if ending == "replaced" else "sent")
    with travel("2026-12-01T12:00:00Z", tick=False) as clock, caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        pending: Final = asyncio.create_task(case.send())
        await pause.entered.wait()
        acquisition: Final = case.lease.acquire.await_args.args
        case.lease.renew.side_effect = ConnectionError(_SECRET) if outage == "exception" else case.renew
        if outage == "unavailable":
            case.lease.renew.side_effect = AsyncMock(return_value="unavailable")
        for index in range(5):
            delay, tick = await case.ticks.get()
            assert 0 < delay <= 40
            clock.shift(delay)
            if index == 1:
                case.lease.renew.side_effect = case.renew
            tick.set_result(None)
            if outage is None or index > 0:
                assert await case.renewals.get() == "renewed"
        _, next_tick = await case.ticks.get()
        clock.shift(70)
        assert not pending.done()
        assert all(call.args == acquisition for call in case.lease.renew.await_args_list)
        case.lease.acquire.return_value = "contended"
        assert await peer.deliver(key="same", send=succeeding, ttl=60, lease=case.lease) == "skipped"
        assert succeeding.await_count == 0
        if ending == "replaced":
            case.renewal = "lost"
            next_tick.set_result(None)
            assert await case.renewals.get() == "lost"
            assert not pending.done()
        if ending in ("sent", "failed"):
            pause.resume.set()
            assert await pending == ending
        else:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert next_tick.cancelled() == (ending != "replaced")
        assert case.lease.release.await_args.args == acquisition[:2]
        case.lease.acquire.return_value = "acquired"
        case.sender.side_effect = None
        assert await case.send() == ("skipped" if ending == "sent" else "sent")
        assert case.sender.await_count == (1 if ending == "sent" else 2)
        assert await peer.deliver(key="same", send=succeeding, ttl=60, lease=case.lease) == "skipped"
        assert succeeding.await_count == 0
    assert all(secret not in caplog.text for secret in (_SECRET, "password", "private-token"))


@pytest.mark.parametrize("race", ["holder_disappears", "marker_written"])
async def test_acquisition_rechecks_markers_and_never_turns_contention_into_ownership(case: _Case, race: str) -> None:
    pause: Final = _Pause()
    outcome: Final = "contended" if race == "holder_disappears" else "acquired"
    case.lease.acquire.side_effect = pause.after(AsyncMock(return_value=outcome))
    pending: Final = asyncio.create_task(case.send())
    await pause.entered.wait()
    case.lease.acquire.side_effect = None
    if race == "marker_written":
        await case.cache.async_set_cache(key="same", value=time.time() + 60, ttl=60)
    pause.resume.set()
    assert (await pending, case.sender.await_count) == ("skipped", 0)
    assert case.lease.release.await_args.args == case.lease.acquire.await_args.args[:2]
    assert await case.send() == ("sent" if race == "holder_disappears" else "skipped")


@pytest.mark.parametrize("renew_elsewhere", [False, True])
async def test_backfilled_markers_keep_original_expiry_and_observe_renewal(
    router_redis: RouterRedis, renew_elsewhere: bool
) -> None:
    redis, _ = router_redis
    first: Final = BudgetDelivery(DualCache(redis_cache=redis))
    second: Final = BudgetDelivery(DualCache(redis_cache=redis, default_in_memory_ttl=3600))
    sender: Final = AsyncMock(return_value="sent")
    with travel("2026-12-01T12:00:00Z", tick=False) as clock:
        assert await first.deliver(key="same", send=sender, ttl=60) == "sent"
        clock.shift(30)
        assert await second.deliver(key="same", send=sender, ttl=60) == "skipped"
        clock.shift(31)
        renewed: Final = await first.deliver(key="same", send=sender, ttl=60) if renew_elsewhere else None
        observed: Final = await second.deliver(key="same", send=sender, ttl=60)
        assert (renewed, observed) == (("sent", "skipped") if renew_elsewhere else (None, "sent"))
    assert sender.await_count == 2


async def test_a_digest_whose_queueing_was_interrupted_is_queued_by_the_next_refusal(router_redis: RouterRedis) -> None:
    redis, _ = router_redis
    queue: Final = RedisDigestQueue(redis)
    await redis.init_async_client().hsetnx("budget_alert_digests:alerts", "receipt", "first")
    assert await queue.due(1) == ()
    await queue.put("receipt", 1, "later")
    assert await queue.due(1) == (("receipt", "first"),)
    await queue.remove("receipt")
    assert await queue.due(1) == ()
