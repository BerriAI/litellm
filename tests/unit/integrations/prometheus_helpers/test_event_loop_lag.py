"""A worker reports how late its event loop runs timers, sampled only while the prometheus callback wants it."""

import asyncio
import time
from collections.abc import Callable, Generator
from typing import Final

import pytest
from prometheus_client import REGISTRY, Gauge

import litellm
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.prometheus_helpers.event_loop_lag import (
    EVENT_LOOP_LAG_METRIC,
    sample_event_loop_lag,
    start_event_loop_lag_sampler,
)

BLOCKED_SECONDS: Final = 0.3
SAMPLE_INTERVAL_SECONDS: Final = 0.01
REPORTED_AS_BLOCKED: Final = BLOCKED_SECONDS - 10 * SAMPLE_INTERVAL_SECONDS


class _RecordingGauge:
    def __init__(self) -> None:
        self.values: Final[list[float]] = []

    def set(self, value: float) -> None:
        self.values.append(value)


async def _until(condition: Callable[[], bool], seconds: float = 10.0) -> None:
    deadline: Final = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        await asyncio.sleep(SAMPLE_INTERVAL_SECONDS)


def _samplers() -> frozenset[asyncio.Task[object]]:
    return frozenset(
        task
        for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "__name__", "") == sample_event_loop_lag.__name__
    )


@pytest.fixture
def fresh_registry() -> Generator[None]:
    def unregister_everything() -> None:
        for collector in tuple(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # prometheus_client has no public reset
            REGISTRY.unregister(collector)

    unregister_everything()
    yield
    unregister_everything()


async def test_a_blocked_loop_is_reported_as_lag_and_an_idle_loop_reports_less() -> None:
    gauge: Final = _RecordingGauge()
    sampler: Final = asyncio.create_task(sample_event_loop_lag(gauge, interval_seconds=SAMPLE_INTERVAL_SECONDS))
    try:
        await _until(lambda: len(gauge.values) > 0)
        idle_samples: Final = len(gauge.values)

        time.sleep(BLOCKED_SECONDS)  # noqa: ASYNC251  # blocking the loop is the condition under test
        await _until(lambda: len(gauge.values) > idle_samples)
        blocked_sample: Final = gauge.values[idle_samples]
        await _until(lambda: gauge.values[-1] < REPORTED_AS_BLOCKED and len(gauge.values) > idle_samples + 1)
    finally:
        sampler.cancel()

    assert blocked_sample >= REPORTED_AS_BLOCKED
    assert all(value >= 0 for value in gauge.values)


def test_no_sampler_starts_without_a_running_loop() -> None:
    assert start_event_loop_lag_sampler(Gauge) is None


async def test_the_prometheus_callback_samples_the_loop_it_was_created_on_until_the_proxy_closes(
    fresh_registry: None,
) -> None:
    before: Final = _samplers()

    logger: Final = PrometheusLogger()
    started: Final = _samplers() - before
    reported: Final = REGISTRY.get_sample_value(EVENT_LOOP_LAG_METRIC)
    await logger.async_close_proxy()
    await asyncio.sleep(0)

    assert reported is not None
    assert len(started) == 1
    assert all(sampler.cancelled() for sampler in started)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("prometheus_exclude_metrics", [EVENT_LOOP_LAG_METRIC]),
        ("prometheus_metrics_config", [{"group": "others", "metrics": ["litellm_proxy_total_requests_metric"]}]),
    ],
)
async def test_a_config_that_leaves_the_metric_out_reports_no_lag_and_starts_no_sampler(
    fresh_registry: None, monkeypatch: pytest.MonkeyPatch, setting: str, value: object
) -> None:
    monkeypatch.setattr(litellm, setting, value)
    before: Final = _samplers()

    logger: Final = PrometheusLogger()

    assert REGISTRY.get_sample_value(EVENT_LOOP_LAG_METRIC) is None
    assert _samplers() == before
    await logger.async_close_proxy()
