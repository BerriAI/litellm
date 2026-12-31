import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Final

import pytest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
from opentelemetry.sdk.metrics.export import MetricExportResult, MetricsData
from prometheus_client import REGISTRY, generate_latest

from litellm.integrations.prometheus_helpers.metrics_export_mode import metrics_export_mode, settings_export_mode
from litellm.integrations.prometheus_helpers.otlp_push_metrics import (
    DEFAULT_PUSH_INTERVAL_SECONDS,
    OtlpMetricsPusher,
    PushedCounter,
    PushedGauge,
    PushedHistogram,
    PushedSeriesStore,
    push_interval_seconds,
)


class RecordingExporter:
    def __init__(self, result: MetricExportResult = MetricExportResult.SUCCESS, error: Exception | None = None) -> None:
        self.pushes: Final[list[dict]] = []
        self.result: Final = result
        self.error: Final = error
        self.shutdowns = 0

    def export(self, metrics_data: MetricsData) -> MetricExportResult:
        if self.error is not None:
            raise self.error
        self.pushes.append(json.loads(metrics_data.to_json()))
        return self.result

    def shutdown(self) -> None:
        self.shutdowns += 1


def _metrics(push: dict) -> dict[str, dict]:
    (resource,) = push["resource_metrics"]
    (scope,) = resource["scope_metrics"]
    return {metric["name"]: metric["data"] for metric in scope["metrics"]}


def _pusher(store: PushedSeriesStore, exporter: RecordingExporter) -> OtlpMetricsPusher:
    return OtlpMetricsPusher(store=store, exporter=exporter, interval_seconds=3600, instance_id="host:7")


@pytest.fixture(autouse=True)
def _unregister_test_metrics() -> Iterator[None]:
    before: Final = set(REGISTRY._collector_to_names)
    yield
    for collector in set(REGISTRY._collector_to_names) - before:
        REGISTRY.unregister(collector)


@pytest.mark.parametrize(("configured", "expected"), [(None, "prometheus"), ("otlp", "otlp"), ("both", "both")])
def test_export_mode_defaults_to_the_prometheus_scrape(configured: object, expected: str) -> None:
    assert metrics_export_mode(configured) == expected
    assert settings_export_mode({"prometheus_metrics_export_mode": configured}) == expected


@pytest.mark.parametrize("configured", ["OTLP", "push", True, 1])
def test_unknown_export_mode_is_refused_with_the_allowed_values(configured: object) -> None:
    with pytest.raises(ValueError, match="prometheus, otlp, both"):
        metrics_export_mode(configured)


def test_counter_is_pushed_as_a_delta_and_the_next_push_holds_only_new_increments() -> None:
    store: Final = PushedSeriesStore()
    exporter: Final = RecordingExporter()
    pusher: Final = _pusher(store, exporter)
    requests: Final = PushedCounter(
        "t_requests", "requests", labelnames=["user", "hashed_api_key"], push_store=store, keeps_prometheus=False
    )

    requests.labels("alice", "key-a").inc()
    requests.labels("alice", "key-a").inc(2)
    requests.labels(user="bob", hashed_api_key="key-b").inc(5)
    assert pusher.push() is True
    requests.labels("alice", "key-a").inc(4)
    assert pusher.push() is True
    assert pusher.push() is True, "an empty window is not an export failure"

    first, second = (_metrics(push)["t_requests"] for push in exporter.pushes)
    assert len(exporter.pushes) == 2, "a window with no series sends nothing"
    assert first["aggregation_temporality"] == second["aggregation_temporality"] == 1, "1 is DELTA"
    assert first["is_monotonic"] is True
    assert sorted(((point["attributes"], point["value"]) for point in first["data_points"]), key=str) == [
        ({"user": "alice", "hashed_api_key": "key-a"}, 3.0),
        ({"user": "bob", "hashed_api_key": "key-b"}, 5.0),
    ]
    assert [(point["attributes"], point["value"]) for point in second["data_points"]] == [
        ({"user": "alice", "hashed_api_key": "key-a"}, 4.0)
    ]
    assert second["data_points"][0]["start_time_unix_nano"] == first["data_points"][0]["time_unix_nano"]


def test_pushed_only_counter_keeps_no_series_after_a_push_and_is_absent_from_the_scrape() -> None:
    store: Final = PushedSeriesStore()
    requests: Final = PushedCounter("t_drained", "d", labelnames=["user"], push_store=store, keeps_prometheus=False)
    latency: Final = PushedHistogram("t_drained_s", "d", labelnames=["user"], push_store=store, keeps_prometheus=False)
    for user in range(500):
        requests.labels(f"user-{user}").inc()
        latency.labels(f"user-{user}").observe(0.1)

    assert store.drain().series_count == 1000
    assert len(requests._metrics) == 0 and len(latency._metrics) == 0, "label children must not outlive the push"
    assert store.drain().series_count == 0
    assert b"t_drained" not in generate_latest(REGISTRY)


def test_histogram_is_pushed_as_delta_buckets_matching_prometheus_boundaries() -> None:
    store: Final = PushedSeriesStore()
    exporter: Final = RecordingExporter()
    latency: Final = PushedHistogram(
        "t_latency", "latency", labelnames=["model"], buckets=(0.1, 1.0, float("inf")), push_store=store,
        keeps_prometheus=False,
    )  # fmt: skip

    for seconds in (0.05, 0.1, 0.5, 7.0):
        latency.labels("gpt").observe(seconds)
    _pusher(store, exporter).push()

    data: Final = _metrics(exporter.pushes[0])["t_latency"]
    (point,) = data["data_points"]
    assert data["aggregation_temporality"] == 1
    assert point["explicit_bounds"] == [0.1, 1.0]
    assert point["bucket_counts"] == [2, 1, 1], "0.1 lands in the le=0.1 bucket, as in Prometheus"
    assert (point["count"], point["sum"], point["min"], point["max"]) == (4, pytest.approx(7.65), 0.05, 7.0)
    assert point["attributes"] == {"model": "gpt"}


def test_gauge_is_pushed_as_its_current_value_on_every_push_until_removed() -> None:
    store: Final = PushedSeriesStore()
    exporter: Final = RecordingExporter()
    pusher: Final = _pusher(store, exporter)
    budget: Final = PushedGauge("t_budget", "budget", labelnames=["team"], push_store=store, keeps_prometheus=False)
    in_flight: Final = PushedGauge("t_in_flight", "in flight", push_store=store, keeps_prometheus=False)

    budget.labels("red").set(100)
    budget.labels("red").set(40)
    budget.labels("blue").set(9)
    in_flight.inc(3)
    in_flight.dec()
    pusher.push()
    pusher.push()
    budget.remove("blue")
    pusher.push()

    def values(push: dict, name: str) -> dict[str, float]:
        return {json.dumps(point["attributes"]): point["value"] for point in _metrics(push)[name]["data_points"]}

    assert "aggregation_temporality" not in _metrics(exporter.pushes[0])["t_budget"], "gauges are not sums"
    for push in exporter.pushes[:2]:
        assert values(push, "t_budget") == {'{"team": "red"}': 40.0, '{"team": "blue"}': 9.0}
        assert values(push, "t_in_flight") == {"{}": 2.0}
    assert values(exporter.pushes[2], "t_budget") == {'{"team": "red"}': 40.0}


def test_gauge_idle_past_the_ttl_stops_being_pushed_and_frees_its_series() -> None:
    now: Final = [1_000.0]
    store: Final = PushedSeriesStore(gauge_ttl_seconds=60, clock=lambda: now[0])
    budget: Final = PushedGauge("t_ttl", "budget", labelnames=["key"], push_store=store, keeps_prometheus=False)

    budget.labels("idle").set(1)
    budget.labels("active").set(2)
    now[0] += 59
    budget.labels("active").set(3)
    assert store.drain().gauges == {"t_ttl": {("idle",): 1.0, ("active",): 3.0}}
    now[0] += 2
    assert store.drain().gauges == {"t_ttl": {("active",): 3.0}}
    assert set(budget._metrics) == {("active",)}, "the expired label child is released too"
    now[0] += 61
    assert store.drain().gauges == {}


def test_both_mode_writes_the_same_values_to_the_scrape_and_the_push() -> None:
    store: Final = PushedSeriesStore()
    requests: Final = PushedCounter("t_both", "b", labelnames=["user"], push_store=store, keeps_prometheus=True)
    latency: Final = PushedHistogram(
        "t_both_seconds", "b", labelnames=["user"], buckets=(1.0,), push_store=store, keeps_prometheus=True
    )
    budget: Final = PushedGauge("t_both_budget", "b", labelnames=["user"], push_store=store, keeps_prometheus=True)

    requests.labels("alice").inc(3)
    latency.labels("alice").observe(0.5)
    budget.labels("alice").set(12)
    first: Final = store.drain()
    requests.labels("alice").inc(2)
    second: Final = store.drain()

    assert first.counters == {"t_both": {("alice",): 3.0}}
    assert second.counters == {"t_both": {("alice",): 2.0}}
    assert first.histograms["t_both_seconds"][("alice",)].bucket_counts == (1, 0)
    assert REGISTRY.get_sample_value("t_both_total", {"user": "alice"}) == 5.0, "the scrape stays cumulative"
    assert REGISTRY.get_sample_value("t_both_seconds_bucket", {"user": "alice", "le": "1.0"}) == 1.0
    assert REGISTRY.get_sample_value("t_both_budget", {"user": "alice"}) == 12.0
    assert second.gauges == {"t_both_budget": {("alice",): 12.0}}


def test_each_push_names_the_worker_and_service_on_the_resource(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "gateway")
    store: Final = PushedSeriesStore()
    exporter: Final = RecordingExporter()
    PushedCounter("t_identity", "i", push_store=store, keeps_prometheus=False).inc()

    _pusher(store, exporter).push()

    attributes: Final = exporter.pushes[0]["resource_metrics"][0]["resource"]["attributes"]
    assert attributes["service.instance.id"] == "host:7"
    assert attributes["service.name"] == "gateway"


@pytest.mark.parametrize(
    "exporter",
    [RecordingExporter(result=MetricExportResult.FAILURE), RecordingExporter(error=ConnectionError("refused"))],
)
def test_failed_push_is_reported_and_its_window_is_dropped_instead_of_kept_in_memory(
    exporter: RecordingExporter,
) -> None:
    store: Final = PushedSeriesStore()
    counter: Final = PushedCounter("t_failed", "f", labelnames=["user"], push_store=store, keeps_prometheus=False)
    counter.labels("alice").inc()

    assert _pusher(store, exporter).push() is False
    assert store.drain().series_count == 0


class HeldExporter(RecordingExporter):
    """An exporter whose export waits to be released, so a test can act while a push is in flight."""

    def __init__(self) -> None:
        super().__init__()
        self.exporting: Final = threading.Event()
        self.released: Final = threading.Event()

    def export(self, metrics_data: MetricsData) -> MetricExportResult:
        self.exporting.set()
        assert self.released.wait(10), "the held export was never released"
        return super().export(metrics_data)


def test_a_stop_called_while_another_is_stopping_waits_for_the_last_push() -> None:
    store: Final = PushedSeriesStore()
    exporter: Final = HeldExporter()
    pusher: Final = _pusher(store, exporter)
    PushedCounter("t_stop_twice", "s", push_store=store, keeps_prometheus=False).inc(2)
    first: Final = threading.Thread(target=pusher.stop)
    second: Final = threading.Thread(target=pusher.stop)

    first.start()
    assert exporter.exporting.wait(10), "the first stop never reached its last push"
    second.start()
    second.join(0.2)
    was_waiting: Final = second.is_alive()
    exporter.released.set()
    first.join(10)
    second.join(10)

    assert was_waiting, "the second stop returned before the last push was out"
    assert len(exporter.pushes) == 1
    assert exporter.shutdowns == 1


class HeldShutdownExporter(RecordingExporter):
    """An exporter whose shutdown waits to be released, so a test can act while it is shutting down."""

    def __init__(self) -> None:
        super().__init__()
        self.shutting_down: Final = threading.Event()
        self.released: Final = threading.Event()

    def shutdown(self) -> None:
        self.shutting_down.set()
        assert self.released.wait(10), "the held shutdown was never released"
        super().shutdown()


def test_a_stop_called_while_the_exporter_is_shutting_down_waits_for_the_shutdown() -> None:
    store: Final = PushedSeriesStore()
    exporter: Final = HeldShutdownExporter()
    pusher: Final = _pusher(store, exporter)
    PushedCounter("t_stop_shutdown", "s", push_store=store, keeps_prometheus=False).inc(2)
    first: Final = threading.Thread(target=pusher.stop)
    second: Final = threading.Thread(target=pusher.stop)

    first.start()
    assert exporter.shutting_down.wait(10), "the first stop never reached the exporter shutdown"
    second.start()
    second.join(0.2)
    was_waiting: Final = second.is_alive()
    exporter.released.set()
    first.join(10)
    second.join(10)

    assert was_waiting, "the second stop returned before the exporter had shut down"
    assert exporter.shutdowns == 1


def test_a_stop_reentered_on_the_stopping_thread_returns_instead_of_deadlocking() -> None:
    """A signal handler can call stop on the thread that is already inside it."""

    class ReenteringExporter(RecordingExporter):
        def __init__(self) -> None:
            super().__init__()
            self.reenter: Callable[[], None] = lambda: None

        def export(self, metrics_data: MetricsData) -> MetricExportResult:
            self.reenter()
            return super().export(metrics_data)

    store: Final = PushedSeriesStore()
    exporter: Final = ReenteringExporter()
    pusher: Final = _pusher(store, exporter)
    exporter.reenter = pusher.stop
    PushedCounter("t_stop_reentered", "s", push_store=store, keeps_prometheus=False).inc(2)
    stopping: Final = threading.Thread(target=pusher.stop, daemon=True)

    stopping.start()
    stopping.join(5)

    assert not stopping.is_alive(), "stop deadlocked on its own lock"
    assert len(exporter.pushes) == 1
    assert exporter.shutdowns == 1


def test_stop_pushes_the_last_window_once_and_shuts_the_exporter_down() -> None:
    store: Final = PushedSeriesStore()
    exporter: Final = RecordingExporter()
    pusher: Final = _pusher(store, exporter)
    PushedCounter("t_stop", "s", push_store=store, keeps_prometheus=False).inc(2)

    pusher.stop()
    pusher.stop()

    assert [_metrics(push)["t_stop"]["data_points"][0]["value"] for push in exporter.pushes] == [2.0]
    assert exporter.shutdowns == 1


def test_negative_counter_increment_is_refused_like_prometheus() -> None:
    store: Final = PushedSeriesStore()
    counter: Final = PushedCounter("t_negative", "n", push_store=store, keeps_prometheus=False)
    with pytest.raises(ValueError, match="non-negative"):
        counter.inc(-1)
    assert store.drain().series_count == 0


@pytest.mark.parametrize(
    ("environ", "seconds"),
    [
        ({}, DEFAULT_PUSH_INTERVAL_SECONDS),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "5000"}, 5.0),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "1000"}, 1.0),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "999"}, DEFAULT_PUSH_INTERVAL_SECONDS),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "0"}, DEFAULT_PUSH_INTERVAL_SECONDS),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "inf"}, DEFAULT_PUSH_INTERVAL_SECONDS),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "nan"}, DEFAULT_PUSH_INTERVAL_SECONDS),
        ({"OTEL_METRIC_EXPORT_INTERVAL": "soon"}, DEFAULT_PUSH_INTERVAL_SECONDS),
    ],
)
def test_push_interval_reads_the_standard_variable_in_milliseconds(environ: dict[str, str], seconds: float) -> None:
    assert push_interval_seconds(environ) == seconds


def _data_point_count(request: ExportMetricsServiceRequest) -> int:
    scopes: Final = chain.from_iterable(resource.scope_metrics for resource in request.resource_metrics)
    metrics: Final = chain.from_iterable(scope.metrics for scope in scopes)
    return sum(len(getattr(metric, metric.WhichOneof("data")).data_points) for metric in metrics)


@dataclass(frozen=True, slots=True)
class _Delivered:
    success: bool = True


class _RecordingTransport:
    """Stands in for the exporter's gRPC stub (``Export``) and for its HTTP client (``export``)."""

    def __init__(self) -> None:
        self.requests: Final[list[ExportMetricsServiceRequest]] = []

    def Export(self, request: ExportMetricsServiceRequest, **_: object) -> None:
        self.requests.append(request)

    def export(self, serialized_request: bytes) -> _Delivered:
        self.requests.append(ExportMetricsServiceRequest.FromString(serialized_request))
        return _Delivered()

    def shutdown(self) -> None:
        pass


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_built_exporter_splits_a_large_push_into_bounded_requests(
    monkeypatch: pytest.MonkeyPatch, protocol: str
) -> None:
    from litellm.integrations.prometheus_helpers import otlp_push_metrics

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", raising=False)
    limit: Final = otlp_push_metrics.MAX_DATA_POINTS_PER_EXPORT_REQUEST
    store: Final = PushedSeriesStore()
    counter: Final = PushedCounter("t_split", "s", labelnames=["key"], push_store=store, keeps_prometheus=False)
    for index in range(2 * limit + 1):
        counter.labels(f"key-{index}").inc()
    exporter: Final = otlp_push_metrics.build_otlp_metric_exporter()
    transport: Final = _RecordingTransport()
    monkeypatch.setattr(exporter, "_client", transport)

    try:
        OtlpMetricsPusher(store=store, exporter=exporter, interval_seconds=3600, instance_id="host:7").push()
    finally:
        exporter.shutdown()

    assert [_data_point_count(request) for request in transport.requests] == [2000, 2000, 1]


@pytest.mark.parametrize(
    ("environ", "exporter_module"),
    [
        ({}, "opentelemetry.exporter.otlp.proto.http.metric_exporter"),
        ({"OTEL_EXPORTER_OTLP_PROTOCOL": "grpc"}, "opentelemetry.exporter.otlp.proto.grpc.metric_exporter"),
        (
            {"OTEL_EXPORTER_OTLP_PROTOCOL": "grpc", "OTEL_EXPORTER_OTLP_METRICS_PROTOCOL": "http/protobuf"},
            "opentelemetry.exporter.otlp.proto.http.metric_exporter",
        ),
        (
            {"OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf", "OTEL_EXPORTER_OTLP_METRICS_PROTOCOL": "grpc"},
            "opentelemetry.exporter.otlp.proto.grpc.metric_exporter",
        ),
    ],
)
def test_the_standard_protocol_variables_choose_the_exporter_and_the_metrics_one_wins(
    monkeypatch: pytest.MonkeyPatch, environ: dict[str, str], exporter_module: str
) -> None:
    from litellm.integrations.prometheus_helpers import otlp_push_metrics

    for name in ("OTEL_EXPORTER_OTLP_PROTOCOL", "OTEL_EXPORTER_OTLP_METRICS_PROTOCOL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)

    exporter: Final = otlp_push_metrics.build_otlp_metric_exporter()
    try:
        assert type(exporter).__module__ == exporter_module
    finally:
        exporter.shutdown()


@pytest.mark.parametrize("keeps_prometheus", [False, True])
def test_removed_counter_and_histogram_series_leave_the_push_window(keeps_prometheus: bool) -> None:
    from litellm.integrations.prometheus_helpers.otlp_push_metrics import PushedCounter, PushedHistogram

    store: Final = PushedSeriesStore()
    suffix: Final = "both" if keeps_prometheus else "otlp"
    counter: Final = PushedCounter(
        f"evicted_counter_{suffix}", "d", ["user"], push_store=store, keeps_prometheus=keeps_prometheus
    )
    histogram: Final = PushedHistogram(
        f"evicted_histogram_{suffix}", "d", ["user"], push_store=store, keeps_prometheus=keeps_prometheus
    )
    try:
        for user in ("kept", "evicted"):
            counter.labels(user).inc()
            histogram.labels(user).observe(0.5)

        counter.remove("evicted")
        histogram.remove("evicted")

        drained: Final = store.drain()
        assert set(drained.counters[counter._push_name]) == {("kept",)}
        assert set(drained.histograms[histogram._push_name]) == {("kept",)}
    finally:
        if keeps_prometheus:
            REGISTRY.unregister(counter)
            REGISTRY.unregister(histogram)


def test_expired_gauge_labels_are_released_when_the_scrape_keeps_the_children() -> None:
    now: Final = [0.0]
    store: Final = PushedSeriesStore(gauge_ttl_seconds=60, clock=lambda: now[0])
    budget: Final = PushedGauge("t_ttl_both", "budget", labelnames=["key"], push_store=store, keeps_prometheus=True)
    try:
        for index in range(100):
            budget.labels(f"key-{index}").set(1)
            now[0] += 61
            store.drain()

        assert store._expired_gauges == {}
        assert store.drain().gauges == {}
        assert len(budget._metrics) == 100, "the scrape's children are left to the Prometheus series cap"
    finally:
        REGISTRY.unregister(budget)
