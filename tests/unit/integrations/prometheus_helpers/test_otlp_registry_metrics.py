"""Metrics the proxy creates outside the Prometheus callback are read from the registry and pushed as deltas."""

from collections.abc import Iterable, Sequence
from itertools import count
from typing import Final

import pytest
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.metrics_core import CounterMetricFamily, Metric
from prometheus_client.registry import Collector
from prometheus_client.values import MutexValue

from litellm.integrations.prometheus_helpers.otlp_push_metrics import HistogramPoint, PushedMetric
from litellm.integrations.prometheus_helpers.otlp_registry_metrics import RegistryMetricsReader


@pytest.fixture
def registry() -> CollectorRegistry:
    return CollectorRegistry()


def _reader(registry: CollectorRegistry, pushed_elsewhere: tuple[str, ...] = ()) -> RegistryMetricsReader:
    return RegistryMetricsReader(registry=registry, not_read=lambda: pushed_elsewhere)


def test_a_counter_is_read_as_its_increase_since_the_previous_read(registry: CollectorRegistry) -> None:
    rejected: Final = Counter("litellm_admission_rejected_requests_total", "Rejected", ("reason",), registry=registry)
    reader: Final = _reader(registry)
    rejected.labels("queue_full").inc(3)

    first: Final = reader.read()
    rejected.labels("queue_full").inc(2)
    rejected.labels("timeout").inc()
    second: Final = reader.read()
    third: Final = reader.read()

    assert first.counters == {"litellm_admission_rejected_requests": {("queue_full",): 3.0}}
    assert second.counters == {"litellm_admission_rejected_requests": {("queue_full",): 2.0, ("timeout",): 1.0}}
    assert third.counters == {}
    assert first.metrics["litellm_admission_rejected_requests"] == PushedMetric(
        "litellm_admission_rejected_requests", "counter", "Rejected", ("reason",)
    )


def test_a_gauge_is_read_as_its_current_value_on_every_read(registry: CollectorRegistry) -> None:
    in_flight: Final = Gauge("litellm_in_flight_requests", "In flight", registry=registry)
    reader: Final = _reader(registry)
    in_flight.inc(4)

    first: Final = reader.read()
    in_flight.dec()
    second: Final = reader.read()

    assert first.gauges == {"litellm_in_flight_requests": {(): 4.0}}
    assert second.gauges == {"litellm_in_flight_requests": {(): 3.0}}


def test_a_histogram_is_read_as_the_observations_since_the_previous_read(registry: CollectorRegistry) -> None:
    latency: Final = Histogram("litellm_redis_latency", "Latency", ("redis",), buckets=(0.1, 1.0), registry=registry)
    reader: Final = _reader(registry)
    latency.labels("redis").observe(0.05)
    latency.labels("redis").observe(0.5)

    first: Final = reader.read()
    latency.labels("redis").observe(5.0)
    second: Final = reader.read()
    third: Final = reader.read()

    assert first.metrics["litellm_redis_latency"].upper_bounds == (0.1, 1.0)
    assert first.histograms == {
        "litellm_redis_latency": {("redis",): HistogramPoint((1, 1, 0), pytest.approx(0.55), 2, None, None)}
    }
    assert second.histograms == {"litellm_redis_latency": {("redis",): HistogramPoint((0, 0, 1), 5.0, 1, None, None)}}
    assert third.histograms == {}


def test_metrics_the_callback_pushes_and_metrics_of_other_libraries_are_not_read(registry: CollectorRegistry) -> None:
    Counter("litellm_requests_metric", "Pushed by the callback", registry=registry).inc()
    Gauge("litellm_remaining_team_budget_metric", "Pushed by the callback", registry=registry).set(1)
    Gauge("process_open_fds", "Not a LiteLLM metric", registry=registry).set(9)
    Gauge("litellm_in_flight_requests", "In flight", registry=registry).set(2)

    read: Final = _reader(
        registry, pushed_elsewhere=("litellm_requests_metric", "litellm_remaining_team_budget_metric")
    ).read()

    assert set(read.metrics) == {"litellm_in_flight_requests"}
    assert read.counters == {}
    assert read.gauges == {"litellm_in_flight_requests": {(): 2.0}}


def test_a_metric_registered_after_the_reader_was_built_is_read(registry: CollectorRegistry) -> None:
    reader: Final = _reader(registry)
    assert reader.read().gauges == {}

    Gauge("litellm_in_flight_requests", "In flight", registry=registry).set(1)

    assert reader.read().gauges == {"litellm_in_flight_requests": {(): 1.0}}


def test_a_collector_the_callback_pushes_is_never_collected(registry: CollectorRegistry) -> None:
    class HighCardinalityCollector:
        def describe(self) -> list[Metric]:
            return [Metric("litellm_requests_metric", "Pushed by the callback", "counter")]

        def collect(self) -> list[Metric]:
            raise AssertionError("collected a metric the callback already pushes")

    registry.register(HighCardinalityCollector())
    Gauge("litellm_in_flight_requests", "In flight", registry=registry).set(2)

    read: Final = _reader(registry, pushed_elsewhere=("litellm_requests_metric",)).read()

    assert read.gauges == {"litellm_in_flight_requests": {(): 2.0}}


def test_a_counter_series_removed_and_recreated_is_read_from_zero(registry: CollectorRegistry) -> None:
    failures: Final = Counter("litellm_redis_failed_requests", "Failures", ("redis",), registry=registry)
    reader: Final = _reader(registry)
    failures.labels("redis").inc(5)
    assert reader.read().counters == {"litellm_redis_failed_requests": {("redis",): 5.0}}

    failures.remove("redis")
    failures.labels("redis").inc(2)

    assert reader.read().counters == {"litellm_redis_failed_requests": {("redis",): 2.0}}


def test_a_histogram_series_removed_and_recreated_is_read_from_zero(registry: CollectorRegistry) -> None:
    latency: Final = Histogram("litellm_redis_latency", "Latency", ("redis",), buckets=(0.1, 1.0), registry=registry)
    reader: Final = _reader(registry)
    latency.labels("redis").observe(0.05)
    latency.labels("redis").observe(0.05)
    assert reader.read().histograms["litellm_redis_latency"][("redis",)].count == 2

    latency.remove("redis")
    latency.labels("redis").observe(0.5)

    assert reader.read().histograms == {
        "litellm_redis_latency": {("redis",): HistogramPoint((0, 1, 0), 0.5, 1, None, None)}
    }


@pytest.fixture
def creation_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks: Final = count(1_800_000_000)
    monkeypatch.setattr("prometheus_client.metrics.time.time", lambda: float(next(ticks)))


@pytest.mark.usefixtures("creation_clock")
@pytest.mark.parametrize(("regained", "pushed"), [(5, 5.0), (8, 8.0)])
def test_a_counter_series_recreated_and_back_at_its_old_value_or_past_it_is_read_from_zero(
    registry: CollectorRegistry, regained: int, pushed: float
) -> None:
    failures: Final = Counter("litellm_redis_failed_requests", "Failures", ("redis",), registry=registry)
    reader: Final = _reader(registry)
    failures.labels("redis").inc(5)
    assert reader.read().counters == {"litellm_redis_failed_requests": {("redis",): 5.0}}

    failures.remove("redis")
    failures.labels("redis").inc(regained)

    assert reader.read().counters == {"litellm_redis_failed_requests": {("redis",): pushed}}
    assert reader.read().counters == {}


@pytest.mark.usefixtures("creation_clock")
def test_a_histogram_series_recreated_and_back_at_its_old_counts_is_read_from_zero(registry: CollectorRegistry) -> None:
    latency: Final = Histogram("litellm_redis_latency", "Latency", ("redis",), buckets=(0.1, 1.0), registry=registry)
    reader: Final = _reader(registry)
    latency.labels("redis").observe(0.05)
    assert reader.read().histograms["litellm_redis_latency"][("redis",)].count == 1

    latency.remove("redis")
    latency.labels("redis").observe(0.05)
    latency.labels("redis").observe(0.5)

    assert reader.read().histograms == {
        "litellm_redis_latency": {("redis",): HistogramPoint((1, 1, 0), 0.55, 2, None, None)}
    }


def _kept_value_class() -> type[MutexValue]:
    """A value class whose values survive their series being removed, as a multiprocess sample file keeps them."""
    kept: Final[dict[tuple[str, tuple[str, ...]], float]] = {}

    class KeptValue(MutexValue):
        def __init__(
            self,
            typ: str,
            metric_name: str,
            name: str,
            labelnames: Sequence[str],
            labelvalues: Sequence[str],
            help_text: str,
            **kwargs: object,
        ) -> None:
            super().__init__(typ, metric_name, name, labelnames, labelvalues, help_text, **kwargs)
            self._series: Final = (name, tuple(labelvalues))
            self._value = kept.get(self._series, 0.0)

        def inc(self, amount: float) -> None:
            super().inc(amount)
            kept[self._series] = self.get()

    return KeptValue


@pytest.mark.usefixtures("creation_clock")
def test_a_recreated_series_whose_value_survived_its_removal_is_read_as_its_increase(
    monkeypatch: pytest.MonkeyPatch, registry: CollectorRegistry
) -> None:
    monkeypatch.setattr("prometheus_client.values.ValueClass", _kept_value_class())
    failures: Final = Counter("litellm_redis_failed_requests", "Failures", ("redis",), registry=registry)
    latency: Final = Histogram("litellm_redis_latency", "Latency", ("redis",), buckets=(0.1, 1.0), registry=registry)
    reader: Final = _reader(registry)
    failures.labels("redis").inc(5)
    latency.labels("redis").observe(0.05)
    reader.read()

    failures.remove("redis")
    latency.remove("redis")
    failures.labels("redis").inc(4)
    latency.labels("redis").observe(0.5)
    read: Final = reader.read()

    assert read.counters == {"litellm_redis_failed_requests": {("redis",): 4.0}}
    assert read.histograms == {"litellm_redis_latency": {("redis",): HistogramPoint((0, 1, 0), 0.5, 1, None, None)}}


class _RestampedCollector(Collector):
    """A collector that reports a new creation time on every collection while its total only grows."""

    def __init__(self) -> None:
        self.total = 0.0
        self._stamps: Final = count(1_800_000_000)

    def describe(self) -> Iterable[Metric]:
        return [CounterMetricFamily("litellm_restamped_rows", "Rows")]

    def collect(self) -> Iterable[Metric]:
        return [
            CounterMetricFamily("litellm_restamped_rows", "Rows", value=self.total, created=float(next(self._stamps)))
        ]


def test_a_collector_that_restamps_its_creation_time_is_still_read_as_its_increase(registry: CollectorRegistry) -> None:
    rows: Final = _RestampedCollector()
    registry.register(rows)
    reader: Final = _reader(registry)
    rows.total = 10.0
    assert reader.read().counters == {"litellm_restamped_rows": {(): 10.0}}

    rows.total = 11.0

    assert reader.read().counters == {"litellm_restamped_rows": {(): 1.0}}
    assert reader.read().counters == {}
