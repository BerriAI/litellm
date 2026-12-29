"""Event loop lag: how late the loop runs a timer it was asked to run. A saturated loop runs it late even
while the worker sits below its CPU limit."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Final, Protocol

from litellm.types.integrations.prometheus import NoOpMetric

EVENT_LOOP_LAG_METRIC: Final = "litellm_event_loop_lag_seconds"
EVENT_LOOP_LAG_SAMPLE_INTERVAL_SECONDS: Final = 1.0


class _SettableGauge(Protocol):
    def set(self, value: float) -> object: ...


async def _timer_lateness(
    clock: Callable[[], float], sleep: Callable[[float], Awaitable[object]], interval_seconds: float
) -> float:
    due: Final = clock() + interval_seconds
    await sleep(interval_seconds)
    return max(0.0, clock() - due)


async def sample_event_loop_lag(
    gauge: _SettableGauge,
    interval_seconds: float = EVENT_LOOP_LAG_SAMPLE_INTERVAL_SECONDS,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> None:
    loop_clock: Final = asyncio.get_running_loop().time if clock is None else clock
    while True:
        gauge.set(await _timer_lateness(loop_clock, sleep, interval_seconds))


def start_event_loop_lag_sampler(
    gauge_factory: Callable[..., _SettableGauge | NoOpMetric],
) -> asyncio.Task[None] | None:
    """Sample the running loop's lag into a gauge with one series per live worker. Returns None when no loop is
    running, since there is nothing to measure, or when the factory leaves the metric out."""
    try:
        loop: Final = asyncio.get_running_loop()
    except RuntimeError:
        return None
    gauge: Final = gauge_factory(
        EVENT_LOOP_LAG_METRIC,
        "Seconds the worker's event loop ran its last one second timer late, a saturation signal",
        multiprocess_mode="liveall",
    )
    return None if isinstance(gauge, NoOpMetric) else loop.create_task(sample_event_loop_lag(gauge))
