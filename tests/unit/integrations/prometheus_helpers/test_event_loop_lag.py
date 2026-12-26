"""A worker reports how late its event loop runs timers, sampled only while the prometheus callback wants it."""

import asyncio
from collections.abc import Generator
from typing import Final
from unittest.mock import Mock

import pytest
from prometheus_client import REGISTRY, Gauge

import litellm
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.prometheus_helpers.event_loop_lag import (
    EVENT_LOOP_LAG_METRIC,
    sample_event_loop_lag,
    start_event_loop_lag_sampler,
)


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


async def test_a_timer_that_fires_late_is_reported_as_lag_and_an_early_one_as_zero() -> None:
    interval: Final = 1.0
    clock: Final = iter((10.0, 13.5, 13.5, 14.4, 14.4))
    samples_left: Final = iter(range(2))
    gauge: Final = Mock(spec_set=["set"])

    async def sleep_until_the_readings_run_out(seconds: float) -> None:
        assert seconds == interval
        if next(samples_left, None) is None:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await sample_event_loop_lag(
            gauge, interval_seconds=interval, clock=lambda: next(clock), sleep=sleep_until_the_readings_run_out
        )

    assert [call.args for call in gauge.set.call_args_list] == [(2.5,), (0.0,)]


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


async def test_a_metrics_config_that_lists_the_metric_reports_it(
    fresh_registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "prometheus_metrics_config",
        [{"group": "health", "metrics": [EVENT_LOOP_LAG_METRIC], "include_labels": []}],
    )

    logger: Final = PrometheusLogger()
    reported: Final = REGISTRY.get_sample_value(EVENT_LOOP_LAG_METRIC)
    await logger.async_close_proxy()

    assert reported is not None
