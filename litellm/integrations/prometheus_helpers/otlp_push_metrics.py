"""Push the proxy's operational metrics over OTLP instead of serving them on a Prometheus scrape.

``PushedCounter``, ``PushedGauge`` and ``PushedHistogram`` are the prometheus-client metric classes with every
write also recorded in a per-process ``PushedSeriesStore``. ``OtlpMetricsPusher`` drains that store on a timer and
exports it: counters and histograms as deltas, so a worker holds only the series that changed since its last
push, and gauges as their current value.
"""

from __future__ import annotations

import atexit
import math
import os
import socket
import threading
import time
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from litellm._logging import verbose_logger

if TYPE_CHECKING:
    from opentelemetry.sdk.metrics.export import MetricExportResult, MetricsData
    from opentelemetry.sdk.resources import Resource

_PushedKind: TypeAlias = Literal["counter", "gauge", "histogram"]
_LabelValues: TypeAlias = tuple[str, ...]

DEFAULT_PUSH_INTERVAL_SECONDS: Final = 60.0
MIN_PUSH_INTERVAL_SECONDS: Final = 1.0
# One push of a high-cardinality window is split into requests of this many data points, so it stays under the
# 4 MiB message limit gRPC receivers apply by default
MAX_DATA_POINTS_PER_EXPORT_REQUEST: Final = 2000


@dataclass(frozen=True, slots=True)
class PushedMetric:
    name: str
    kind: _PushedKind
    documentation: str
    labelnames: tuple[str, ...]
    upper_bounds: tuple[float, ...] = ()


@dataclass(slots=True)
class _HistogramSeries:
    bucket_counts: list[int]  # mutable-ok: one worker's counts for the current push window, guarded by the store lock
    total: float = 0.0
    count: int = 0
    minimum: float = float("inf")
    maximum: float = float("-inf")


@dataclass(frozen=True, slots=True)
class HistogramPoint:
    bucket_counts: tuple[int, ...]
    total: float
    count: int
    # None when the smallest and largest observation are not known, as for a histogram read from a registry
    minimum: float | None
    maximum: float | None


@dataclass(frozen=True, slots=True)
class DrainedMetrics:
    """What one push sends: the counter and histogram changes since the previous drain and every live gauge."""

    started_at_unix_nano: int
    ended_at_unix_nano: int
    counters: Mapping[str, Mapping[_LabelValues, float]]
    histograms: Mapping[str, Mapping[_LabelValues, HistogramPoint]]
    gauges: Mapping[str, Mapping[_LabelValues, float]]

    @property
    def series_count(self) -> int:
        return sum(
            len(series) for series in chain(self.counters.values(), self.histograms.values(), self.gauges.values())
        )


@dataclass(frozen=True, slots=True)
class RegistryMetrics:
    """The metrics one push reads from a Prometheus registry, keyed like ``DrainedMetrics``, with their
    descriptions."""

    metrics: Mapping[str, PushedMetric]
    counters: Mapping[str, Mapping[_LabelValues, float]]
    histograms: Mapping[str, Mapping[_LabelValues, HistogramPoint]]
    gauges: Mapping[str, Mapping[_LabelValues, float]]


def _with_registry_metrics(drained: DrainedMetrics, read: RegistryMetrics) -> DrainedMetrics:
    return replace(
        drained,
        counters={**read.counters, **drained.counters},
        histograms={**read.histograms, **drained.histograms},
        gauges={**read.gauges, **drained.gauges},
    )


@dataclass(slots=True)
class _GaugeSeries:
    value: float
    written_at: float


@dataclass(slots=True)
class PushedSeriesStore:
    """One worker's operational metrics between pushes. Draining empties the counters and histograms, so their
    memory follows the series active in one push interval. Gauges stay until removed or idle past the TTL."""

    gauge_ttl_seconds: float | None = None
    clock: Callable[[], float] = time.monotonic
    metrics: dict[str, PushedMetric] = field(default_factory=dict)  # mutable-ok: filled as metrics are created
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _counters: dict[str, dict[_LabelValues, float]] = field(default_factory=dict)  # mutable-ok: push window state
    _histograms: dict[str, dict[_LabelValues, _HistogramSeries]] = field(  # mutable-ok: push window state
        default_factory=dict
    )
    _gauges: dict[str, dict[_LabelValues, _GaugeSeries]] = field(default_factory=dict)  # mutable-ok: live gauges
    _expired_gauges: dict[str, list[_LabelValues]] = field(default_factory=dict)  # mutable-ok: emptied by gauges
    _after_drain: list[Callable[[], None]] = field(default_factory=list)  # mutable-ok: filled as metrics are created
    _window_started_at: int = field(default_factory=time.time_ns)
    _window_started_monotonic: float = field(default_factory=time.monotonic)

    def register(self, metric: PushedMetric, after_drain: Callable[[], None] | None = None) -> None:
        with self._lock:
            self.metrics[metric.name] = metric
        if after_drain is not None:
            self.call_after_drain(after_drain)

    def call_after_drain(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._after_drain.append(callback)

    def windowed_metric_names(self) -> frozenset[str]:
        """The counters and histograms, whose series are emptied by every drain."""
        with self._lock:
            return frozenset(name for name, metric in self.metrics.items() if metric.kind != "gauge")

    def window_started_monotonic(self) -> float:
        """When the current push window began, on the clock the series cap stamps its admissions with."""
        with self._lock:
            return self._window_started_monotonic

    def expired_gauge_labels(self) -> Mapping[str, tuple[_LabelValues, ...]]:
        """The gauge series the last drain expired, readable by an after-drain callback until their gauge takes
        them."""
        with self._lock:
            return {name: tuple(labels) for name, labels in self._expired_gauges.items()}

    def take_expired_gauge_labels(self, name: str) -> tuple[_LabelValues, ...]:
        with self._lock:
            return tuple(self._expired_gauges.pop(name, ()))

    def add(self, name: str, labels: _LabelValues, amount: float) -> None:
        with self._lock:
            series: Final = self._counters.setdefault(name, {})
            series[labels] = series.get(labels, 0.0) + amount

    def observe(self, name: str, labels: _LabelValues, amount: float) -> None:
        bounds: Final = self.metrics[name].upper_bounds
        with self._lock:
            series: Final = self._histograms.setdefault(name, {})
            point: Final = series.get(labels) or series.setdefault(
                labels, _HistogramSeries(bucket_counts=[0] * (len(bounds) + 1))
            )
            point.bucket_counts[bisect_left(bounds, amount)] += 1
            point.total += amount
            point.count += 1
            point.minimum = min(point.minimum, amount)
            point.maximum = max(point.maximum, amount)

    def discard_windowed(self, name: str, labels: _LabelValues) -> None:
        """Drop one counter or histogram series from the current push window, for a series evicted by a cap."""
        with self._lock:
            self._counters.get(name, {}).pop(labels, None)
            self._histograms.get(name, {}).pop(labels, None)

    def set_gauge(self, name: str, labels: _LabelValues, value: float) -> None:
        with self._lock:
            self._gauges.setdefault(name, {})[labels] = _GaugeSeries(value, self.clock())

    def shift_gauge(self, name: str, labels: _LabelValues, amount: float) -> None:
        with self._lock:
            series: Final = self._gauges.setdefault(name, {})
            current: Final = series.get(labels)
            series[labels] = _GaugeSeries((0.0 if current is None else current.value) + amount, self.clock())

    def remove_gauge(self, name: str, labels: _LabelValues) -> None:
        with self._lock:
            self._gauges.get(name, {}).pop(labels, None)

    def _expire_idle_gauges(self, now: float, ttl_seconds: float) -> None:
        idle: Final = {
            name: [labels for labels, point in series.items() if now - point.written_at > ttl_seconds]
            for name, series in self._gauges.items()
        }
        self._gauges = {
            name: {labels: point for labels, point in series.items() if now - point.written_at <= ttl_seconds}
            for name, series in self._gauges.items()
        }
        for name, labels in idle.items():
            if labels:
                self._expired_gauges.setdefault(name, []).extend(labels)

    def drain(self) -> DrainedMetrics:
        now: Final = self.clock()
        with self._lock:
            counters: Final = self._counters
            histograms: Final = self._histograms
            self._counters = {}
            self._histograms = {}
            started_at: Final = self._window_started_at
            self._window_started_at = time.time_ns()
            self._window_started_monotonic = time.monotonic()
            if self.gauge_ttl_seconds is not None:
                self._expire_idle_gauges(now, self.gauge_ttl_seconds)
            gauges: Final = {
                name: {labels: point.value for labels, point in series.items()}
                for name, series in self._gauges.items()
                if series
            }
            after_drain: Final = tuple(self._after_drain)
            ended_at: Final = self._window_started_at
        for forget_children in after_drain:
            forget_children()
        with self._lock:
            # Gauges that also serve the scrape keep their children, so nothing takes their expired labels.
            self._expired_gauges.clear()
        return DrainedMetrics(
            started_at_unix_nano=started_at,
            ended_at_unix_nano=ended_at,
            counters=counters,
            histograms={
                name: {
                    labels: HistogramPoint(
                        tuple(point.bucket_counts), point.total, point.count, point.minimum, point.maximum
                    )
                    for labels, point in series.items()
                }
                for name, series in histograms.items()
            },
            gauges=gauges,
        )


def _upper_bounds(buckets: Iterable[float | str]) -> tuple[float, ...]:
    return tuple(sorted(bound for bound in (float(bucket) for bucket in buckets) if bound != float("inf")))


class PushedCounter(Counter):
    def __init__(
        self,
        name: str,
        documentation: str,
        labelnames: Iterable[str] = (),
        namespace: str = "",
        subsystem: str = "",
        unit: str = "",
        _labelvalues: Sequence[str] | None = None,
        *,
        push_store: PushedSeriesStore,
        keeps_prometheus: bool,
        push_name: str | None = None,
    ) -> None:
        label_names: Final = tuple(labelnames)
        self._push_store: Final = push_store
        self._keeps_prometheus: Final = keeps_prometheus
        self._push_name: Final = push_name or name
        super().__init__(
            name,
            documentation,
            label_names,
            namespace,
            subsystem,
            unit,
            registry=REGISTRY if keeps_prometheus else None,
            _labelvalues=_labelvalues,
        )
        self._kwargs = {"push_store": push_store, "keeps_prometheus": keeps_prometheus, "push_name": self._push_name}
        if push_name is None:
            push_store.register(
                PushedMetric(self._push_name, "counter", documentation, label_names),
                after_drain=None if keeps_prometheus or not label_names else self.clear,
            )

    def _metric_init(self) -> None:
        if self._keeps_prometheus:
            super()._metric_init()

    def inc(self, amount: float = 1, exemplar: Mapping[str, str] | None = None) -> None:
        if amount < 0:
            raise ValueError("Counters can only be incremented by non-negative amounts.")
        if self._keeps_prometheus:
            super().inc(amount, None if exemplar is None else dict(exemplar))
        self._push_store.add(self._push_name, self._labelvalues, amount)

    def remove(self, *labelvalues: object) -> None:
        self._push_store.discard_windowed(self._push_name, tuple(str(value) for value in labelvalues))
        super().remove(*labelvalues)


class PushedHistogram(Histogram):
    def __init__(
        self,
        name: str,
        documentation: str,
        labelnames: Iterable[str] = (),
        namespace: str = "",
        subsystem: str = "",
        unit: str = "",
        _labelvalues: Sequence[str] | None = None,
        buckets: Sequence[float | str] = Histogram.DEFAULT_BUCKETS,
        *,
        push_store: PushedSeriesStore,
        keeps_prometheus: bool,
        push_name: str | None = None,
    ) -> None:
        label_names: Final = tuple(labelnames)
        self._push_store: Final = push_store
        self._keeps_prometheus: Final = keeps_prometheus
        self._push_name: Final = push_name or name
        super().__init__(
            name,
            documentation,
            label_names,
            namespace,
            subsystem,
            unit,
            registry=REGISTRY if keeps_prometheus else None,
            _labelvalues=_labelvalues,
            buckets=buckets,
        )
        self._kwargs = {
            "buckets": buckets,
            "push_store": push_store,
            "keeps_prometheus": keeps_prometheus,
            "push_name": self._push_name,
        }
        if push_name is None:
            push_store.register(
                PushedMetric(self._push_name, "histogram", documentation, label_names, _upper_bounds(buckets)),
                after_drain=None if keeps_prometheus or not label_names else self.clear,
            )

    def _metric_init(self) -> None:
        if self._keeps_prometheus:
            super()._metric_init()

    def observe(self, amount: float, exemplar: Mapping[str, str] | None = None) -> None:
        if self._keeps_prometheus:
            super().observe(amount, None if exemplar is None else dict(exemplar))
        self._push_store.observe(self._push_name, self._labelvalues, amount)

    def remove(self, *labelvalues: object) -> None:
        self._push_store.discard_windowed(self._push_name, tuple(str(value) for value in labelvalues))
        super().remove(*labelvalues)


class PushedGauge(Gauge):
    def __init__(
        self,
        name: str,
        documentation: str,
        labelnames: Iterable[str] = (),
        namespace: str = "",
        subsystem: str = "",
        unit: str = "",
        _labelvalues: Sequence[str] | None = None,
        multiprocess_mode: Literal[
            "all", "liveall", "min", "livemin", "max", "livemax", "sum", "livesum", "mostrecent", "livemostrecent"
        ] = "all",
        *,
        push_store: PushedSeriesStore,
        keeps_prometheus: bool,
        push_name: str | None = None,
    ) -> None:
        label_names: Final = tuple(labelnames)
        self._push_store: Final = push_store
        self._keeps_prometheus: Final = keeps_prometheus
        self._push_name: Final = push_name or name
        super().__init__(
            name,
            documentation,
            label_names,
            namespace,
            subsystem,
            unit,
            registry=REGISTRY if keeps_prometheus else None,
            _labelvalues=_labelvalues,
            multiprocess_mode=multiprocess_mode,
        )
        self._kwargs = {
            "multiprocess_mode": multiprocess_mode,
            "push_store": push_store,
            "keeps_prometheus": keeps_prometheus,
            "push_name": self._push_name,
        }
        if push_name is None:
            push_store.register(
                PushedMetric(self._push_name, "gauge", documentation, label_names),
                after_drain=None if keeps_prometheus or not label_names else self._forget_idle_children,
            )

    def _forget_idle_children(self) -> None:
        """A pushed-only gauge keeps its values in the store, so the label child of a value that went idle past
        the TTL is dropped with it."""
        for labels in self._push_store.take_expired_gauge_labels(self._push_name):
            try:
                super().remove(*labels)
            except KeyError:
                pass

    def _metric_init(self) -> None:
        if self._keeps_prometheus:
            super()._metric_init()

    def set(self, value: float) -> None:
        if self._keeps_prometheus:
            super().set(value)
        self._push_store.set_gauge(self._push_name, self._labelvalues, float(value))

    def inc(self, amount: float = 1) -> None:
        if self._keeps_prometheus:
            super().inc(amount)
        self._push_store.shift_gauge(self._push_name, self._labelvalues, amount)

    def dec(self, amount: float = 1) -> None:
        if self._keeps_prometheus:
            super().dec(amount)
        self._push_store.shift_gauge(self._push_name, self._labelvalues, -amount)

    def remove(self, *labelvalues: object) -> None:
        self._push_store.remove_gauge(self._push_name, tuple(str(value) for value in labelvalues))
        try:
            super().remove(*labelvalues)
        except KeyError:
            if self._keeps_prometheus:
                raise


@dataclass(frozen=True, slots=True)
class PushedMetricClasses:
    """Constructors for the pushed metrics, typed as the prometheus_client classes they extend so callers read
    one metric type in every export mode."""

    counter: Callable[..., Counter]  # mutable-ok: the prometheus_client metric, not collections.Counter
    gauge: Callable[..., Gauge]
    histogram: Callable[..., Histogram]


def pushed_metric_classes(store: PushedSeriesStore, *, keeps_prometheus: bool) -> PushedMetricClasses:
    return PushedMetricClasses(
        counter=partial(PushedCounter, push_store=store, keeps_prometheus=keeps_prometheus),
        gauge=partial(PushedGauge, push_store=store, keeps_prometheus=keeps_prometheus),
        histogram=partial(PushedHistogram, push_store=store, keeps_prometheus=keeps_prometheus),
    )


class MetricsExporter(Protocol):
    def export(self, metrics_data: MetricsData) -> MetricExportResult: ...

    def shutdown(self) -> None: ...


def _worker_instance_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def _worker_resource(instance_id: str) -> Resource:
    """Built once per pusher, because the SDK cannot build a resource while the interpreter is shutting down, which
    is when the last push runs."""
    from opentelemetry.sdk.resources import SERVICE_INSTANCE_ID, SERVICE_NAME, Resource

    return Resource.create(
        {SERVICE_NAME: os.environ.get("OTEL_SERVICE_NAME", "litellm"), SERVICE_INSTANCE_ID: instance_id}
    )


def otlp_metrics_data(drained: DrainedMetrics, metrics: Mapping[str, PushedMetric], resource: Resource) -> MetricsData:
    """The OTLP payload for one drain: delta sums and histograms, plus current-value gauges, with the Prometheus
    metric names and label names, on a resource that names this worker."""
    from opentelemetry.sdk.metrics.export import (
        AggregationTemporality,
        HistogramDataPoint,
        Metric,
        MetricsData,
        NumberDataPoint,
        ResourceMetrics,
        ScopeMetrics,
        Sum,
    )
    from opentelemetry.sdk.metrics.export import (
        Gauge as OtelGauge,
    )
    from opentelemetry.sdk.metrics.export import (
        Histogram as OtelHistogram,
    )
    from opentelemetry.sdk.util.instrumentation import InstrumentationScope

    started: Final = drained.started_at_unix_nano
    ended: Final = drained.ended_at_unix_nano

    def attributes(name: str, labels: _LabelValues) -> Mapping[str, str]:
        return dict(zip(metrics[name].labelnames, labels))

    def described(name: str, data: Sum | OtelHistogram | OtelGauge) -> Metric:
        return Metric(name=name, description=metrics[name].documentation, unit="", data=data)

    sums: Final = [
        described(
            name,
            Sum(
                data_points=[
                    NumberDataPoint(attributes(name, labels), started, ended, value) for labels, value in series.items()
                ],
                aggregation_temporality=AggregationTemporality.DELTA,
                is_monotonic=True,
            ),
        )
        for name, series in drained.counters.items()
    ]
    histograms: Final = [
        described(
            name,
            OtelHistogram(
                data_points=[
                    HistogramDataPoint(
                        attributes=attributes(name, labels),
                        start_time_unix_nano=started,
                        time_unix_nano=ended,
                        count=point.count,
                        sum=point.total,
                        bucket_counts=point.bucket_counts,
                        explicit_bounds=metrics[name].upper_bounds,
                        min=point.minimum,  # pyright: ignore[reportArgumentType]  # OTLP min and max are optional, None leaves them unset
                        max=point.maximum,  # pyright: ignore[reportArgumentType]  # OTLP min and max are optional, None leaves them unset
                    )
                    for labels, point in series.items()
                ],
                aggregation_temporality=AggregationTemporality.DELTA,
            ),
        )
        for name, series in drained.histograms.items()
    ]
    gauges: Final = [
        described(
            name,
            OtelGauge(
                data_points=[
                    NumberDataPoint(attributes(name, labels), 0, ended, value) for labels, value in series.items()
                ]
            ),
        )
        for name, series in drained.gauges.items()
    ]
    return MetricsData(
        resource_metrics=[
            ResourceMetrics(
                resource=resource,
                scope_metrics=[
                    ScopeMetrics(
                        scope=InstrumentationScope("litellm.proxy.operational_metrics"),
                        metrics=[*sums, *histograms, *gauges],
                        schema_url="",
                    )
                ],
                schema_url="",
            )
        ]
    )


def build_otlp_metric_exporter() -> MetricsExporter:
    """The OTLP exporter the standard ``OTEL_EXPORTER_OTLP_*`` variables describe. HTTP unless the protocol
    variable says gRPC."""
    protocol: Final = os.environ.get("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL") or os.environ.get(
        "OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf"
    )
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter as GrpcExporter

        return GrpcExporter(max_export_batch_size=MAX_DATA_POINTS_PER_EXPORT_REQUEST)
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter as HttpExporter

    return HttpExporter(max_export_batch_size=MAX_DATA_POINTS_PER_EXPORT_REQUEST)


def _milliseconds_as_seconds(configured: str) -> float | None:
    try:
        return float(configured) / 1000
    except ValueError:
        return None


def push_interval_seconds(environ: Mapping[str, str]) -> float:
    """``OTEL_METRIC_EXPORT_INTERVAL`` in milliseconds, as the OpenTelemetry SDK reads it."""
    configured: Final = environ.get("OTEL_METRIC_EXPORT_INTERVAL")
    if configured is None:
        return DEFAULT_PUSH_INTERVAL_SECONDS
    seconds: Final = _milliseconds_as_seconds(configured)
    if seconds is not None and math.isfinite(seconds) and seconds >= MIN_PUSH_INTERVAL_SECONDS:
        return seconds
    verbose_logger.warning(
        "OTEL_METRIC_EXPORT_INTERVAL is ignored because it is not a finite number of milliseconds of at least %d "
        "(got %r)",
        MIN_PUSH_INTERVAL_SECONDS * 1000,
        configured,
    )
    return DEFAULT_PUSH_INTERVAL_SECONDS


_NO_REGISTRY_METRICS: Final = RegistryMetrics(metrics={}, counters={}, histograms={}, gauges={})


class OtlpMetricsPusher:
    """Drains a store on a timer and exports it. A failed export drops that window, as the OpenTelemetry SDK
    does, so an unreachable receiver cannot grow the worker's memory."""

    def __init__(
        self,
        store: PushedSeriesStore,
        exporter: MetricsExporter,
        interval_seconds: float,
        instance_id: str | None = None,
        read_registry_metrics: Callable[[], RegistryMetrics] | None = None,
    ) -> None:
        self._store: Final = store
        self._read_registry_metrics: Final = read_registry_metrics
        self._exporter: Final = exporter
        self._interval_seconds: Final = interval_seconds
        self._resource: Final = _worker_resource(instance_id or _worker_instance_id())
        self._stopped: Final = threading.Event()
        self._stop_lock: Final = threading.RLock()
        self._push_lock: Final = threading.Lock()
        self._thread: Final = threading.Thread(target=self._run, name="litellm-otlp-metrics-push", daemon=True)

    def start(self) -> None:
        self._thread.start()
        atexit.register(self.stop)

    def stop(self) -> None:
        """Push what is left and shut the exporter down. Safe to call more than once, and a call made while
        another is stopping returns only once that last push is out."""
        with self._stop_lock:
            if self._stopped.is_set():
                return
            self._stopped.set()
            self.push()
            self._exporter.shutdown()

    def wait_until_stopped(self, timeout: float) -> bool:
        """True once the push thread has ended, which it does after ``stop``. False if it never started."""
        if self._thread.ident is None:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def push(self) -> bool:
        from opentelemetry.sdk.metrics.export import MetricExportResult

        with self._push_lock:
            read: Final = self._read_registry()
            drained: Final = _with_registry_metrics(self._store.drain(), read)
            if drained.series_count == 0:
                return True
            try:
                result: Final = self._exporter.export(
                    otlp_metrics_data(drained, {**read.metrics, **self._store.metrics}, self._resource)
                )
            except Exception as error:  # noqa: BLE001  # any exporter error drops one window, never the push thread
                verbose_logger.warning("OTLP metrics push failed, %s series dropped: %s", drained.series_count, error)
                return False
            if result is MetricExportResult.SUCCESS:
                return True
            verbose_logger.warning("OTLP metrics push failed, %s series dropped", drained.series_count)
            return False

    def _read_registry(self) -> RegistryMetrics:
        if self._read_registry_metrics is None:
            return _NO_REGISTRY_METRICS
        try:
            return self._read_registry_metrics()
        except Exception as error:  # noqa: BLE001  # a collector that fails to collect must not stop the callback's metrics
            verbose_logger.warning("OTLP metrics push skipped the registry metrics: %s", error)
            return _NO_REGISTRY_METRICS

    def _run(self) -> None:
        while not self._stopped.wait(self._interval_seconds):
            self.push()
