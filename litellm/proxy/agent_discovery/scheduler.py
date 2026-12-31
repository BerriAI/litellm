import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass
from math import ceil
from typing import Final, TypeAlias

import psycopg

from litellm._logging import verbose_proxy_logger

from .contracts import Agent, DiscoverySource, Failed
from .credentials import environment
from .database import Store
from .processes import complete_cleanup, controls_available
from .records import Result, Unavailable
from .scans import LEASE, MARGIN, Claim, Expired, claim, finish, purge, release, renew
from .supervisor import scan

Scan: TypeAlias = Callable[[DiscoverySource, Mapping[str, str]], Coroutine[object, object, tuple[Agent, ...] | Failed]]


@dataclass(frozen=True, slots=True)
class Scanned:
    result: Result
    # The claim lasts at least LEASE seconds from here, when it was last asked for or renewed.
    held: float


async def monitor(store: Store, work: Claim, task: asyncio.Task[Result], requested: float) -> Scanned | None:
    """Renew the claim while the scan runs. `requested` is when the claim was asked for.

    Return None, with the scan ended, once the claim is lost.
    """
    loop: Final = asyncio.get_running_loop()
    held = requested  # rebind-ok: start of the last successful claim or renewal
    # The scan ends on this timer, whatever a renewal is doing.
    cutoff = loop.call_at(held + LEASE - MARGIN, task.cancel)  # rebind-ok: rearmed by each renewal
    try:
        while not task.done():
            done, _ = await asyncio.wait((task,), timeout=min(5, cutoff.when() - loop.time()))
            if done or loop.time() >= cutoff.when():
                break
            started = loop.time()
            try:
                if not await renew(store, work, min(5, cutoff.when() - started)):
                    break
                held = started
                cutoff.cancel()
                cutoff = loop.call_at(held + LEASE - MARGIN, task.cancel)
            except (psycopg.Error, asyncio.TimeoutError, Unavailable, OSError):
                # A failed renewal is not lost ownership. The claim outlives a short database outage,
                # and the cutoff still ends a scan that the outage outlasts.
                pass
    finally:
        cutoff.cancel()
        task.cancel()
        await complete_cleanup(asyncio.gather(task, return_exceptions=True))
    return None if task.cancelled() else Scanned(task.result(), held)


_RETRYABLE: Final = (
    psycopg.OperationalError,
    psycopg.errors.ReadOnlySqlTransaction,
    Unavailable,
    Expired,
    asyncio.TimeoutError,
)


def _unserved(result: Result, served: float) -> Result:
    """The result with only what is left of the provider's wait."""
    if not isinstance(result, Failed) or not result.wait:
        return result
    return result.model_copy(update={"wait": max(0, ceil(result.wait - served))})


async def _finish(store: Store, work: Claim, result: Result, deadline: float) -> None:
    loop: Final = asyncio.get_running_loop()
    began: Final = loop.time()
    delay = 0.25  # rebind-ok: capped backoff until the deadline
    while True:
        try:
            await finish(store, work, _unserved(result, loop.time() - began), min(10, deadline - loop.time()))
        except _RETRYABLE:
            if loop.time() + delay >= deadline:
                raise
        else:
            return
        await asyncio.sleep(delay)
        delay = min(delay * 2, 5.0)


async def save(store: Store, work: Claim, result: Result, held: float) -> None:
    """Save the result, retrying while the claim surely lasts, or while the provider's wait still runs."""
    lapses: Final = held + LEASE
    if isinstance(result, Failed):
        # finish() saves a wait after the claim too, so a database outage does not lose it.
        waited: Final = asyncio.get_running_loop().time() + result.wait
        return await _finish(store, work, result, max(lapses, waited))
    try:
        # Keep the margin to record that the inventory could not be published.
        await _finish(store, work, result, lapses - MARGIN)
    except (psycopg.Error, *_RETRYABLE) as error:
        verbose_proxy_logger.warning("Discovery could not publish a scan (%s)", type(error).__name__)
        failure: Final = "timeout" if isinstance(error, _RETRYABLE) else "internal"
        await _finish(store, work, Failed(failure=failure, wait=0), lapses)


async def execute(store: Store, work: Claim, requested: float, scan: Scan) -> None:
    try:
        try:
            credentials: Final = await environment(work.record.source, store.credential)
        except ValueError:
            return await save(store, work, Failed(failure="denied", wait=0), requested)
        except Unavailable:
            return await save(store, work, Failed(failure="transient", wait=0), requested)
        task: Final = asyncio.create_task(scan(work.record.source, credentials))
        if scanned := await monitor(store, work, task, requested):
            await save(store, work, scanned.result, scanned.held)
        else:
            # A renewal that landed after the cutoff would otherwise hold a claim that has no scan.
            await release(store, work)
    except asyncio.CancelledError:
        await complete_cleanup(asyncio.create_task(release(store, work)), cancelling=True)


async def schedule(
    store: Store,
    *,
    probe_interval: float = 60.0,
    scan: Scan = scan,
    controls_available: Callable[[], Awaitable[bool]] = controls_available,
) -> None:
    while not await controls_available():
        verbose_proxy_logger.warning("Discovery cannot scan: it needs Linux, /proc and a Python child process")
        await asyncio.sleep(probe_interval)
    cleanup: Final = asyncio.Event()
    cleanup.set()
    loop: Final = asyncio.get_running_loop()
    while True:
        try:
            requested = loop.time()
            work = await claim(store)
            if work:
                await execute(store, work, requested, scan)
            if cleanup.is_set():
                await purge(store)
                cleanup.clear()
                loop.call_later(3600, cleanup.set)
            await asyncio.sleep(0 if work else 5)
        except Unavailable:
            await asyncio.sleep(10)
        except (Expired, psycopg.Error, OSError, asyncio.TimeoutError, ValueError, RuntimeError, LookupError) as error:
            verbose_proxy_logger.warning("Discovery unavailable (%s)", type(error).__name__)
            await asyncio.sleep(5)


async def shut_down(task: asyncio.Task[None]) -> None:
    while not task.done():
        # A database call ended by its cut raises a database error in place of the cancellation.
        task.cancel()
        await asyncio.wait((task,), timeout=1)
    await asyncio.gather(task, return_exceptions=True)
