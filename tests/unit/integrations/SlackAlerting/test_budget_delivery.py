from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Literal

import pytest
import time_machine

from litellm.caching.dual_cache import DualCache
from litellm.integrations.SlackAlerting.budget_delivery import (
    BudgetDelivery,
    DeliveryLease,
    DeliveryMarkerCache,
    DeliveryOutcome,
    LeaseOutcome,
    RenewalOutcome,
)

if TYPE_CHECKING:
    from tests.unit.conftest import RouterRedis

_SECRET: Final = "https://user:password@hooks.example.test/private-token"


class _Sender:
    def __init__(self, outcome: DeliveryOutcome = "sent", *, blocked: bool = False) -> None:
        self.outcome: DeliveryOutcome = outcome
        self.calls = 0
        self.started: Final = asyncio.Event()
        self.resume: Final = asyncio.Event()
        if not blocked:
            self.resume.set()

    async def __call__(self) -> DeliveryOutcome:
        self.calls += 1
        self.started.set()
        await self.resume.wait()
        return self.outcome


class _GatedMarkers:
    def __init__(self) -> None:
        self.cache: Final[DeliveryMarkerCache] = DualCache()
        self.read_started: Final = asyncio.Event()
        self.resume: Final = asyncio.Event()

    async def async_get_cache(self, key: str, *, _accept_entry: Callable[[float | None], bool]) -> float | None:
        self.read_started.set()
        await self.resume.wait()
        return await self.cache.async_get_cache(key=key, _accept_entry=_accept_entry)

    async def async_set_cache(self, key: str, value: float, *, ttl: float) -> None:
        await self.cache.async_set_cache(key=key, value=value, ttl=ttl)


class _MemoryLease:
    def __init__(self) -> None:
        self.owners: Final[dict[str, tuple[str, float]]] = {}  # mutable-ok: in-memory lease dependency
        self.renewals: Final[asyncio.Queue[RenewalOutcome]] = asyncio.Queue()

    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome:
        current: Final = self.owners.get(key)
        if current is not None and current[1] > time.time():
            return "contended"
        self.owners[key] = (owner, time.time() + ttl)
        return "acquired"

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        current: Final = self.owners.get(key)
        if current is None or current[0] != owner or current[1] <= time.time():
            self.renewals.put_nowait("lost")
            return "lost"
        self.owners[key] = (owner, time.time() + ttl)
        self.renewals.put_nowait("renewed")
        return "renewed"

    async def release(self, key: str, owner: str) -> None:
        current: Final = self.owners.get(key)
        if current is not None and current[0] == owner:
            del self.owners[key]


class _GatedLease:
    def __init__(self, delegate: DeliveryLease) -> None:
        self.delegate: Final = delegate
        self.acquisition_finished: Final = asyncio.Event()
        self.resume: Final = asyncio.Event()

    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome:
        result: Final = await self.delegate.acquire(key, owner, ttl)
        self.acquisition_finished.set()
        await self.resume.wait()
        return result

    async def release(self, key: str, owner: str) -> None:
        await self.delegate.release(key, owner)

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        return await self.delegate.renew(key, owner, ttl)


class _RenewalTicks:
    def __init__(self) -> None:
        self.waits: Final[asyncio.Queue[tuple[float, asyncio.Future[None]]]] = asyncio.Queue()

    async def __call__(self, delay: float) -> None:
        resume: Final[asyncio.Future[None]] = asyncio.get_running_loop().create_future()
        self.waits.put_nowait((delay, resume))
        await resume


class _FlakyRenewal:
    def __init__(self, delegate: DeliveryLease, failure: Literal["unavailable", "exception"]) -> None:
        self.delegate: Final = delegate
        self.failure: Final = failure
        self.failing = True
        self.attempted: Final = asyncio.Event()

    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome:
        return await self.delegate.acquire(key, owner, ttl)

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        self.attempted.set()
        if self.failing:
            if self.failure == "exception":
                raise ConnectionError(_SECRET)
            return "unavailable"
        return await self.delegate.renew(key, owner, ttl)

    async def release(self, key: str, owner: str) -> None:
        await self.delegate.release(key, owner)


class _BlockedRenewal:
    def __init__(self, delegate: DeliveryLease) -> None:
        self.delegate: Final = delegate
        self.entered: Final = asyncio.Event()
        self.resume: Final = asyncio.Event()
        self.cancelled: Final = asyncio.Event()

    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome:
        return await self.delegate.acquire(key, owner, ttl)

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        self.entered.set()
        try:
            await self.resume.wait()
            return await self.delegate.renew(key, owner, ttl)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def release(self, key: str, owner: str) -> None:
        await self.delegate.release(key, owner)


class _UnavailableLease:
    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome:
        return "unavailable"

    async def release(self, key: str, owner: str) -> None:
        raise ConnectionError(_SECRET)

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        return "unavailable"


class _UnavailableMarkers:
    async def async_get_cache(self, key: str, *, _accept_entry: Callable[[float | None], bool]) -> float | None:
        raise ConnectionError(_SECRET)

    async def async_set_cache(self, key: str, value: float, *, ttl: float) -> None:
        raise ConnectionError(_SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["sent", "queued", "skipped", "failed"])
async def test_only_accepted_handoffs_suppress_the_next_attempt(outcome: DeliveryOutcome) -> None:
    delivery: Final = BudgetDelivery(DualCache())
    sender: Final = _Sender(outcome)

    first: Final = await delivery.deliver(key="destination", send=sender, ttl=60)
    second: Final = await delivery.deliver(key="destination", send=sender, ttl=60)

    assert first == outcome
    assert (second, sender.calls) == (("skipped", 1) if outcome in ("sent", "queued") else (outcome, 2))


@pytest.mark.asyncio
async def test_only_the_failed_recipient_is_retried_on_the_same_dispatcher() -> None:
    delivery: Final = BudgetDelivery(DualCache())
    successful: Final = _Sender()
    failed: Final = _Sender("failed")

    first: Final = tuple(
        await asyncio.gather(
            delivery.deliver(key="email:a", send=successful, ttl=60),
            delivery.deliver(key="email:b", send=failed, ttl=60),
        )
    )
    failed.outcome = "sent"
    second: Final = tuple(
        await asyncio.gather(
            delivery.deliver(key="email:a", send=successful, ttl=60),
            delivery.deliver(key="email:b", send=failed, ttl=60),
        )
    )

    assert (first, second, successful.calls, failed.calls) == (("sent", "failed"), ("skipped", "sent"), 1, 2)


@pytest.mark.asyncio
async def test_a_suspended_destination_does_not_block_another_admitted_sender() -> None:
    delivery: Final = BudgetDelivery(DualCache(), max_concurrent=2)
    slow: Final = _Sender(blocked=True)
    fast: Final = _Sender()
    pending: Final = asyncio.create_task(delivery.deliver(key="slow", send=slow, ttl=60))
    await slow.started.wait()

    assert await delivery.deliver(key="fast", send=fast, ttl=60) == "sent"
    assert not pending.done()
    slow.resume.set()

    assert await pending == "sent"
    assert (slow.calls, fast.calls) == (1, 1)


@pytest.mark.asyncio
async def test_local_claim_precedes_the_first_cache_await_and_cancellation_releases_it() -> None:
    markers: Final = _GatedMarkers()
    delivery: Final = BudgetDelivery(markers)
    sender: Final = _Sender()
    pending: Final = asyncio.create_task(delivery.deliver(key="same", send=sender, ttl=60))
    await markers.read_started.wait()

    concurrent: Final = await delivery.deliver(key="same", send=sender, ttl=60)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    markers.resume.set()
    retry: Final = await delivery.deliver(key="same", send=sender, ttl=60)

    assert (concurrent, retry, sender.calls) == ("skipped", "sent", 1)


@pytest.mark.asyncio
async def test_a_cancelled_sender_leaves_no_marker_and_can_retry() -> None:
    delivery: Final = BudgetDelivery(DualCache())
    sender: Final = _Sender(blocked=True)
    pending: Final = asyncio.create_task(delivery.deliver(key="same", send=sender, ttl=60))
    await sender.started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    sender.resume.set()

    retry: Final = await delivery.deliver(key="same", send=sender, ttl=60)

    assert (retry, sender.calls) == ("sent", 2)


@pytest.mark.asyncio
async def test_admission_is_bounded_before_a_queued_destination_acquires_a_lease() -> None:
    lease: Final = _MemoryLease()
    delivery: Final = BudgetDelivery(DualCache(), max_concurrent=1)
    first: Final = _Sender(blocked=True)
    second: Final = _Sender()
    queued: Final = asyncio.Event()

    async def deliver_second() -> DeliveryOutcome:
        queued.set()
        return await delivery.deliver(key="second", send=second, ttl=60, lease=lease)

    first_task: Final = asyncio.create_task(delivery.deliver(key="first", send=first, ttl=60, lease=lease))
    await first.started.wait()
    second_task: Final = asyncio.create_task(deliver_second())
    await queued.wait()
    assert second.calls == 0
    assert await lease.acquire("second", "observer", 120) == "acquired"
    await lease.release("second", "observer")
    second_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second_task
    first.resume.set()

    assert await first_task == "sent"
    assert await delivery.deliver(key="second", send=second, ttl=60, lease=lease) == "sent"
    assert second.calls == 1


@pytest.mark.asyncio
async def test_overload_skips_without_a_receipt_and_cancelled_waiters_free_admission() -> None:
    delivery: Final = BudgetDelivery(DualCache(), max_concurrent=1)
    lease: Final = _MemoryLease()
    first: Final = _Sender(blocked=True)
    queued: Final = _Sender()
    overflow: Final = _Sender()
    arrivals: Final[asyncio.Queue[None]] = asyncio.Queue()

    async def enqueue(index: int) -> DeliveryOutcome:
        arrivals.put_nowait(None)
        return await delivery.deliver(key=f"queued:{index}", send=queued, ttl=60, lease=lease)

    active: Final = asyncio.create_task(delivery.deliver(key="active", send=first, ttl=60, lease=lease))
    await first.started.wait()
    pending: Final = tuple(asyncio.create_task(enqueue(index)) for index in range(127))
    try:
        for _ in pending:
            await arrivals.get()
        assert await delivery.deliver(key="overflow", send=overflow, ttl=60, lease=lease) == "skipped"
        assert (first.calls, queued.calls, overflow.calls) == (1, 0, 0)
        assert await lease.acquire("overflow", "observer", 120) == "acquired"
        await lease.release("overflow", "observer")
    finally:
        active.cancel()
        for pending_task in pending:
            pending_task.cancel()
        await asyncio.gather(active, *pending, return_exceptions=True)

    assert await delivery.deliver(key="overflow", send=overflow, ttl=60, lease=lease) == "sent"
    assert await delivery.deliver(key="queued:0", send=queued, ttl=60, lease=lease) == "sent"
    assert (queued.calls, overflow.calls) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_long_send_stays_leased_and_completion_stops_renewal(cancelled: bool) -> None:
    lease: Final = _MemoryLease()
    ticks: Final = _RenewalTicks()
    delivery: Final = BudgetDelivery(DualCache(), sleep=ticks)
    competitor: Final = BudgetDelivery(DualCache())
    sender: Final = _Sender(blocked=True)
    duplicate: Final = _Sender()
    with time_machine.travel("2026-12-01T12:00:00Z", tick=False) as clock:
        pending: Final = asyncio.create_task(delivery.deliver(key="slow", send=sender, ttl=60, lease=lease))
        await sender.started.wait()
        for _ in range(5):
            delay, resume = await ticks.waits.get()
            assert 0 < delay <= 40
            clock.shift(delay)
            resume.set_result(None)
            assert await lease.renewals.get() == "renewed"
        _, next_tick = await ticks.waits.get()
        assert await competitor.deliver(key="slow", send=duplicate, ttl=60, lease=lease) == "skipped"
        assert duplicate.calls == 0
        if cancelled:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            sender.resume.set()
            assert await pending == "sent"
        assert next_tick.cancelled()
        assert await lease.acquire("slow", "observer", 120) == "acquired"
        await lease.release("slow", "observer")
        sender.resume.set()
        retry: Final = await delivery.deliver(key="slow", send=sender, ttl=60, lease=lease)
        assert (retry, sender.calls) == (("sent", 2) if cancelled else ("skipped", 1))


@pytest.mark.asyncio
async def test_expired_sender_cannot_renew_or_release_a_successors_lease() -> None:
    lease: Final = _MemoryLease()
    ticks: Final = _RenewalTicks()
    delivery: Final = BudgetDelivery(DualCache(), sleep=ticks)
    sender: Final = _Sender(blocked=True)
    with time_machine.travel("2026-12-01T12:00:00Z", tick=False) as clock:
        pending: Final = asyncio.create_task(delivery.deliver(key="slow", send=sender, ttl=60, lease=lease))
        await sender.started.wait()
        _, resume = await ticks.waits.get()
        clock.shift(121)
        assert await lease.acquire("slow", "successor", 10) == "acquired"
        resume.set_result(None)
        assert await lease.renewals.get() == "lost"
        assert not pending.done()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await lease.acquire("slow", "observer", 120) == "contended"
        clock.shift(11)
        assert await lease.acquire("slow", "observer", 120) == "acquired"
        await lease.release("slow", "observer")
        sender.resume.set()
        assert await delivery.deliver(key="slow", send=sender, ttl=60, lease=lease) == "sent"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unavailable", "exception"])
async def test_renewal_outage_keeps_sending_and_recovers_without_logging_secrets(
    failure: Literal["unavailable", "exception"], caplog: pytest.LogCaptureFixture
) -> None:
    lease: Final = _MemoryLease()
    flaky: Final = _FlakyRenewal(lease, failure)
    ticks: Final = _RenewalTicks()
    delivery: Final = BudgetDelivery(DualCache(), sleep=ticks)
    sender: Final = _Sender(blocked=True)
    with time_machine.travel("2026-12-01T12:00:00Z", tick=False) as clock:
        with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
            pending: Final = asyncio.create_task(delivery.deliver(key=_SECRET, send=sender, ttl=60, lease=flaky))
            await sender.started.wait()
            delay, resume = await ticks.waits.get()
            clock.shift(delay)
            resume.set_result(None)
            await flaky.attempted.wait()
            assert not pending.done()
            flaky.failing = False
            retry_delay, retry_tick = await ticks.waits.get()
            clock.shift(retry_delay)
            retry_tick.set_result(None)
            assert await lease.renewals.get() == "renewed"
            clock.shift(70)
            assert await lease.acquire(_SECRET, "observer", 120) == "contended"
            sender.resume.set()
            assert await pending == "sent"
        assert all(secret not in caplog.text for secret in (_SECRET, "password", "private-token"))
        assert await delivery.deliver(key=_SECRET, send=sender, ttl=60, lease=lease) == "skipped"
        assert sender.calls == 1


@pytest.mark.asyncio
async def test_cancellation_stops_an_in_progress_renewal_and_leaves_delivery_retryable() -> None:
    lease: Final = _MemoryLease()
    blocked: Final = _BlockedRenewal(lease)
    ticks: Final = _RenewalTicks()
    delivery: Final = BudgetDelivery(DualCache(), sleep=ticks)
    sender: Final = _Sender(blocked=True)
    pending: Final = asyncio.create_task(delivery.deliver(key="slow", send=sender, ttl=60, lease=blocked))
    await sender.started.wait()
    _, resume = await ticks.waits.get()
    resume.set_result(None)
    await blocked.entered.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert blocked.cancelled.is_set()
    assert await lease.acquire("slow", "observer", 120) == "acquired"
    await lease.release("slow", "observer")
    sender.resume.set()
    assert await delivery.deliver(key="slow", send=sender, ttl=60, lease=lease) == "sent"
    assert sender.calls == 2


@pytest.mark.asyncio
async def test_a_disappearing_holder_still_skips_until_a_later_attempt_reacquires() -> None:
    lease: Final = _MemoryLease()
    delayed: Final = _GatedLease(lease)
    delivery: Final = BudgetDelivery(DualCache())
    sender: Final = _Sender()
    assert await lease.acquire("destination", "other-owner", 120) == "acquired"

    contended: Final = asyncio.create_task(delivery.deliver(key="destination", send=sender, ttl=60, lease=delayed))
    await delayed.acquisition_finished.wait()
    await lease.release("destination", "other-owner")
    delayed.resume.set()
    assert (await contended, sender.calls) == ("skipped", 0)
    sender.resume.clear()
    retry: Final = asyncio.create_task(delivery.deliver(key="destination", send=sender, ttl=60, lease=lease))
    await sender.started.wait()
    assert await lease.acquire("destination", "observer", 120) == "contended"
    sender.resume.set()

    assert await retry == "sent"
    assert await lease.acquire("destination", "observer", 120) == "acquired"
    await lease.release("destination", "observer")


@pytest.mark.asyncio
async def test_cancellation_after_acquisition_but_before_its_reply_releases_ownership() -> None:
    lease: Final = _MemoryLease()
    delayed: Final = _GatedLease(lease)
    delivery: Final = BudgetDelivery(DualCache())
    sender: Final = _Sender()
    pending: Final = asyncio.create_task(delivery.deliver(key="same", send=sender, ttl=60, lease=delayed))
    await delayed.acquisition_finished.wait()
    assert await lease.acquire("same", "observer", 120) == "contended"
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert await delivery.deliver(key="same", send=sender, ttl=60, lease=lease) == "sent"
    assert sender.calls == 1


@pytest.mark.asyncio
@time_machine.travel("2026-12-01T12:00:00Z", tick=False)
async def test_a_marker_written_during_acquisition_prevents_a_second_send() -> None:
    markers: Final[DeliveryMarkerCache] = DualCache()
    lease: Final = _MemoryLease()
    delayed: Final = _GatedLease(lease)
    delivery: Final = BudgetDelivery(markers)
    sender: Final = _Sender()
    pending: Final = asyncio.create_task(delivery.deliver(key="same", send=sender, ttl=60, lease=delayed))
    await delayed.acquisition_finished.wait()
    await markers.async_set_cache(key="same", value=time.time() + 60, ttl=60)
    delayed.resume.set()

    assert (await pending, sender.calls) == ("skipped", 0)
    assert await lease.acquire("same", "observer", 120) == "acquired"


@pytest.mark.asyncio
async def test_two_dispatchers_share_one_lease_and_retry_after_the_holder_fails() -> None:
    lease: Final = _MemoryLease()
    first: Final = BudgetDelivery(DualCache())
    second: Final = BudgetDelivery(DualCache())
    failing: Final = _Sender("failed", blocked=True)
    succeeding: Final = _Sender()
    holder: Final = asyncio.create_task(first.deliver(key="same", send=failing, ttl=60, lease=lease))
    await failing.started.wait()

    assert await second.deliver(key="same", send=succeeding, ttl=60, lease=lease) == "skipped"
    assert succeeding.calls == 0
    failing.resume.set()
    assert await holder == "failed"

    assert await second.deliver(key="same", send=succeeding, ttl=60, lease=lease) == "sent"
    assert (failing.calls, succeeding.calls) == (1, 1)


@pytest.mark.asyncio
async def test_expired_sender_cannot_release_a_replacement_owners_lease() -> None:
    lease: Final = _MemoryLease()
    markers: Final = DualCache()
    delivery: Final = BudgetDelivery(markers)
    replacement: Final = BudgetDelivery(markers)
    sender: Final = _Sender(blocked=True)
    replacing_sender: Final = _Sender("failed", blocked=True)
    with time_machine.travel("2026-12-01T12:00:00Z", tick=False) as clock:
        pending: Final = asyncio.create_task(delivery.deliver(key="same", send=sender, ttl=60, lease=lease))
        await sender.started.wait()
        clock.shift(121)
        replacing: Final = asyncio.create_task(
            replacement.deliver(key="same", send=replacing_sender, ttl=60, lease=lease)
        )
        await replacing_sender.started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await lease.acquire("same", "observer", 120) == "contended"
        replacing_sender.resume.set()
        assert await replacing == "failed"
        sender.resume.set()

        assert await delivery.deliver(key="same", send=sender, ttl=60, lease=lease) == "sent"
    assert (sender.calls, replacing_sender.calls) == (2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("renew_elsewhere", [False, True])
async def test_backfilled_markers_honor_original_expiry_and_observe_later_renewal(
    router_redis: RouterRedis, renew_elsewhere: bool
) -> None:
    redis, _ = router_redis
    first: Final = BudgetDelivery(DualCache(redis_cache=redis))
    second: Final = BudgetDelivery(DualCache(redis_cache=redis, default_in_memory_ttl=3600))
    sender: Final = _Sender()
    with time_machine.travel("2026-12-01T12:00:00Z", tick=False) as clock:
        assert await first.deliver(key="same", send=sender, ttl=60) == "sent"
        clock.shift(30)
        assert await second.deliver(key="same", send=sender, ttl=60) == "skipped"
        clock.shift(31)
        renewed: Final = await first.deliver(key="same", send=sender, ttl=60) if renew_elsewhere else None
        observed: Final = await second.deliver(key="same", send=sender, ttl=60)
        assert (renewed, observed) == (("sent", "skipped") if renew_elsewhere else (None, "sent"))

    assert sender.calls == 2


@pytest.mark.asyncio
async def test_lease_unavailability_sends_and_cleanup_errors_do_not_override_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    delivery: Final = BudgetDelivery(DualCache())
    sender: Final = _Sender()
    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        outcome: Final = await delivery.deliver(key=_SECRET, send=sender, ttl=60, lease=_UnavailableLease())

    assert (outcome, sender.calls) == ("sent", 1)
    assert "lease release failed" in caplog.text
    assert _SECRET not in caplog.text
    assert "password" not in caplog.text
    assert "private-token" not in caplog.text


@pytest.mark.asyncio
async def test_marker_outages_preserve_the_send_result_without_logging_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    delivery: Final = BudgetDelivery(_UnavailableMarkers())
    sender: Final = _Sender()
    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        first: Final = await delivery.deliver(key="same", send=sender, ttl=60)
        retry: Final = await delivery.deliver(key="same", send=sender, ttl=60)

    assert (first, retry, sender.calls) == ("sent", "sent", 2)
    assert "marker read failed" in caplog.text
    assert "marker write failed" in caplog.text
    assert all(secret not in caplog.text for secret in (_SECRET, "password", "private-token"))


@pytest.mark.asyncio
async def test_sender_exceptions_are_isolated_redacted_and_retryable(caplog: pytest.LogCaptureFixture) -> None:
    delivery: Final = BudgetDelivery(DualCache())
    lease: Final = _MemoryLease()
    good: Final = _Sender()

    async def broken() -> DeliveryOutcome:
        raise RuntimeError(_SECRET)

    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        results: Final = tuple(
            await asyncio.gather(
                delivery.deliver(key="good", send=good, ttl=60, lease=lease),
                delivery.deliver(key=_SECRET, send=broken, ttl=60, lease=lease),
            )
        )
    retry: Final = _Sender()

    assert results == ("sent", "failed")
    assert "destination delivery failed" in caplog.text
    assert all(secret not in caplog.text for secret in (_SECRET, "password", "private-token"))
    assert await delivery.deliver(key=_SECRET, send=retry, ttl=60, lease=lease) == "sent"
    assert (good.calls, retry.calls) == (1, 1)
