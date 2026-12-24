"""Event loop lag: how late the loop runs a timer it was asked to run. A saturated loop runs it late even
while the worker sits below its CPU limit."""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from prometheus_client import Gauge

EVENT_LOOP_LAG_METRIC: Final = "litellm_event_loop_lag_seconds"
EVENT_LOOP_LAG_SAMPLE_INTERVAL_SECONDS: Final = 1.0


class _SettableGauge(Protocol):
    def set(self, value: float) -> object: ...


async def _timer_lateness(loop: asyncio.AbstractEventLoop, interval_seconds: float) -> float:
    due: Final = loop.time() + interval_seconds
    await asyncio.sleep(interval_seconds)
    return max(0.0, loop.time() - due)


async def sample_event_loop_lag(
    gauge: _SettableGauge, interval_seconds: float = EVENT_LOOP_LAG_SAMPLE_INTERVAL_SECONDS
) -> None:
    loop: Final = asyncio.get_running_loop()
    while True:
        gauge.set(await _timer_lateness(loop, interval_seconds))


@lru_cache(maxsize=1)
def _event_loop_lag_gauge(gauge_class: type[Gauge]) -> Gauge:
    return gauge_class(
        EVENT_LOOP_LAG_METRIC,
        "Seconds the worker's event loop ran its last one second timer late, a saturation signal",
        multiprocess_mode="liveall",
    )


def start_event_loop_lag_sampler(gauge_class: type[Gauge]) -> asyncio.Task[None] | None:
    """Sample the running loop's lag into a gauge with one series per live worker. Returns None when no loop is
    running, since there is nothing to measure."""
    try:
        loop: Final = asyncio.get_running_loop()
    except RuntimeError:
        return None
    return loop.create_task(sample_event_loop_lag(_event_loop_lag_gauge(gauge_class)))
