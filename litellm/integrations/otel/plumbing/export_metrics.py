"""Counters for what every span exporter delivered, failed to send, and dropped.

The OpenTelemetry SDK reports a failed export only as a log line and a full queue only as a warning, so trace loss
is invisible to an operator's alerting. These counters are written twice, as OpenTelemetry instruments on the
``litellm`` meter and as prometheus-client collectors in the default registry, which is what ``/metrics`` serves.

The SDK's own internal metrics (``OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED``) are not reused. They label every series
with a per-instance component name and the exporter's host, so each key or team destination would mint its own
series, they carry no backend name, and they never reach ``/metrics``.
"""

import inspect
import os
import threading
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from opentelemetry import metrics
from opentelemetry.metrics import Counter as OtelCounter
from opentelemetry.metrics import Meter
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult

from litellm._logging import verbose_logger
from litellm._version import version as litellm_version

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry
    from prometheus_client import Counter as PrometheusCounter

ExportScope: TypeAlias = Literal["operator", "tenant"]
DropReason: TypeAlias = Literal["export_failed", "queue_full", "forward_failed", "pending_cap"]
_LossFinalizer: TypeAlias = "weakref.finalize[[int], ReadableSpan]"

_DESTINATION_LABELS: Final = ("destination", "scope")
_DROP_LABELS: Final = (*_DESTINATION_LABELS, "reason")
_PROMETHEUS_EXPORTED: Final = "litellm_otel_spans_exported"
_PROMETHEUS_FAILURES: Final = "litellm_otel_span_export_failures"
_PROMETHEUS_DROPPED: Final = "litellm_otel_spans_dropped"
_EXPORTED_HELP: Final = "Spans an OTel v2 exporter delivered to its destination"
_FAILURES_HELP: Final = "Export calls an OTel v2 exporter gave up on, each losing its batch of spans"
_DROPPED_HELP: Final = (
    "Spans OTel v2 never delivered: export_failed lost them with a failed batch, queue_full overflowed the "
    "exporter's queue, forward_failed never reached a key or team exporter, and pending_cap was sampled out "
    "early because too many spans were waiting on their request's outcome"
)


@dataclass(frozen=True, slots=True)
class ExportTarget:
    """What a counter is labeled with: the backend (``arize``, ``langfuse_otel``, ``otel``) and whether the
    operator or a key or team configured it. Never the endpoint or a credential, which grow with the tenants."""

    destination: str
    scope: ExportScope


class SpanExportRecorder(Protocol):
    def exported(self, target: ExportTarget, spans: int) -> None: ...

    def export_failed(self, target: ExportTarget, spans: int) -> None: ...

    def dropped(self, target: ExportTarget, reason: DropReason, spans: int) -> None: ...


@dataclass(frozen=True, slots=True)
class _OtelCounters:
    exported: OtelCounter
    failures: OtelCounter
    dropped: OtelCounter


@dataclass(frozen=True, slots=True)
class _PrometheusCounters:
    exported: "PrometheusCounter"
    failures: "PrometheusCounter"
    dropped: "PrometheusCounter"


def prometheus_export_counters(registry: "CollectorRegistry | None" = None) -> _PrometheusCounters | None:
    """The three collectors in ``registry`` (the default one when omitted), or ``None`` without prometheus-client."""
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PrometheusCounter
    except ImportError:
        return None
    target: Final = REGISTRY if registry is None else registry
    return _PrometheusCounters(
        exported=PrometheusCounter(
            _PROMETHEUS_EXPORTED, _EXPORTED_HELP, labelnames=_DESTINATION_LABELS, registry=target
        ),
        failures=PrometheusCounter(
            _PROMETHEUS_FAILURES, _FAILURES_HELP, labelnames=_DESTINATION_LABELS, registry=target
        ),
        dropped=PrometheusCounter(_PROMETHEUS_DROPPED, _DROPPED_HELP, labelnames=_DROP_LABELS, registry=target),
    )


_OTEL_METER_EXPORTS_THE_COUNTERS: Final = threading.Event()


def otel_meter_exports_span_export_counters() -> None:
    """OTel v2 calls this once it has published a meter provider it built, whose reader exports the counters."""
    _OTEL_METER_EXPORTS_THE_COUNTERS.set()


def span_export_counters_on_the_otel_meter() -> frozenset[str]:
    """The prometheus names of the counters OTel v2's own meter provider already exports under their OTel names.
    A push of the prometheus registry over OTLP leaves these out, or a backend would receive every span twice.
    A meter provider the operator installed is not assumed to export them, so they stay in the push."""
    if _OTEL_METER_EXPORTS_THE_COUNTERS.is_set():
        return frozenset({_PROMETHEUS_EXPORTED, _PROMETHEUS_FAILURES, _PROMETHEUS_DROPPED})
    return frozenset()


def _labels(target: ExportTarget) -> Mapping[str, str]:
    return {"destination": target.destination, "scope": target.scope}


def _count_in_prometheus(counter: "PrometheusCounter | None", labels: Mapping[str, str], amount: int) -> None:
    if counter is None:
        return
    try:
        counter.labels(**labels).inc(amount)
    except Exception as exc:  # noqa: BLE001  # a counter that cannot be written must not fail the span export it counts
        verbose_logger.debug("OTel V2 export metrics: prometheus write failed: %s", exc)


class SpanExportMetrics:
    def __init__(self, meter: Meter, prometheus: _PrometheusCounters | None) -> None:
        self._prometheus: Final = prometheus
        self._otel: Final = _OtelCounters(
            exported=meter.create_counter("litellm.otel.spans.exported", unit="{span}", description=_EXPORTED_HELP),
            failures=meter.create_counter(
                "litellm.otel.span.export.failures", unit="{export}", description=_FAILURES_HELP
            ),
            dropped=meter.create_counter("litellm.otel.spans.dropped", unit="{span}", description=_DROPPED_HELP),
        )

    def exported(self, target: ExportTarget, spans: int) -> None:
        labels: Final = _labels(target)
        self._otel.exported.add(spans, labels)
        _count_in_prometheus(self._prometheus.exported if self._prometheus is not None else None, labels, spans)

    def export_failed(self, target: ExportTarget, spans: int) -> None:
        labels: Final = _labels(target)
        self._otel.failures.add(1, labels)
        _count_in_prometheus(self._prometheus.failures if self._prometheus is not None else None, labels, 1)
        self.dropped(target, "export_failed", spans)

    def dropped(self, target: ExportTarget, reason: DropReason, spans: int) -> None:
        labels: Final = {**_labels(target), "reason": reason}
        self._otel.dropped.add(spans, labels)
        _count_in_prometheus(self._prometheus.dropped if self._prometheus is not None else None, labels, spans)


_PROCESS_METRICS_LOCK: Final = threading.Lock()


@lru_cache(maxsize=1)
def _build_process_span_export_metrics() -> SpanExportMetrics:
    return SpanExportMetrics(metrics.get_meter("litellm", litellm_version), prometheus_export_counters())


def process_span_export_metrics() -> SpanExportMetrics:
    """The one recorder of this process. Its instruments come from the global meter provider, which forwards to
    the provider OTel v2 publishes even when that happens after the first exporter is built.

    ``lru_cache`` lets concurrent first calls each run the body, and a second registration of the same collectors
    raises, so the first call is taken under a lock."""
    with _PROCESS_METRICS_LOCK:
        return _build_process_span_export_metrics()


class _CountingExporter(SpanExporter):
    def __init__(
        self,
        inner: SpanExporter,
        recorder: SpanExportRecorder,
        target: ExportTarget,
        on_handed: Callable[[Sequence[ReadableSpan]], None] | None = None,
    ) -> None:
        self._inner: Final = inner
        self._recorder: Final = recorder
        self._target: Final = target
        self._on_handed: Final = on_handed

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._on_handed is not None:
            self._on_handed(spans)
        try:
            result: Final = self._inner.export(spans)
        except Exception:
            self._recorder.export_failed(self._target, len(spans))
            raise
        if result is SpanExportResult.SUCCESS:
            self._recorder.exported(self._target, len(spans))
        else:
            self._recorder.export_failed(self._target, len(spans))
        return result

    def shutdown(self, timeout_millis: float | None = None) -> None:
        """A batch processor hands its remaining shutdown time to an exporter whose ``shutdown`` names
        ``timeout_millis``, and calls any other with no argument, as a simple processor always does. The
        destination exporter is asked the same question, so it is called exactly as it would be unwrapped."""
        shut_down: Final[Callable[..., None]] = self._inner.shutdown
        if timeout_millis is not None and "timeout_millis" in inspect.getfullargspec(shut_down).args:
            shut_down(timeout_millis=timeout_millis)
        else:
            shut_down()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _while_alive(
    method: "weakref.WeakMethod[Callable[[Sequence[ReadableSpan]], None]]",
) -> Callable[[Sequence[ReadableSpan]], None]:
    """Call a processor's method without owning the processor, which owns the exporter that makes the call."""

    def call(spans: Sequence[ReadableSpan]) -> None:
        alive: Final = method()
        if alive is not None:
            alive(spans)

    return call


_LIVE_BATCH_PROCESSORS: Final["weakref.WeakSet[_CountedBatchProcessor]"] = weakref.WeakSet()


def _forget_spans_inherited_by_fork() -> None:
    """One hook for every processor: a fork hook cannot be unregistered, so one per processor would outlive it."""
    for processor in tuple(_LIVE_BATCH_PROCESSORS):
        processor.forget_inherited()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_spans_inherited_by_fork)


class _CountedBatchProcessor(BatchSpanProcessor):
    """A batch processor that counts its exports and the spans its queue dropped.

    The SDK's queue discards its oldest span when a new one arrives at a full queue, and says so only in a log
    line. A span handed to the queue therefore either reaches the exporter or is released without having been
    exported, so each one carries a finalizer that the exporter disarms. A finalizer can run in the middle of
    any other call, so it only notes the loss, and the count is recorded by the next call that is not one.

    ``span_exporter`` stays the destination's own exporter, as on any batch processor, unless the SDK itself
    keeps its exporter there. Until 1.34 it assigned that attribute in its constructor and exported through it,
    so there it holds the counting exporter, as it does on a simple processor.
    """

    def __init__(self, exporter: SpanExporter, recorder: SpanExportRecorder, target: ExportTarget) -> None:
        self._loss_recorder: Final = recorder
        self._loss_target: Final = target
        self._awaiting_export: Final[dict[int, _LossFinalizer]] = {}  # mutable-ok: only the spans in the queue
        self._lost_spans: Final[deque[int]] = deque()  # mutable-ok: finalizers append, the next call drains
        self._being_queued: Final[set[int]] = set()  # mutable-ok: only the spans an on_end is handing to the queue
        self._shut_down = False
        self._destination_exporter: Final = exporter
        self._exporter_the_sdk_keeps_here: SpanExporter | None = None
        super().__init__(
            _CountingExporter(exporter, recorder, target, _while_alive(weakref.WeakMethod(self._handed_to_exporter)))
        )
        _LIVE_BATCH_PROCESSORS.add(self)

    @property
    def span_exporter(self) -> SpanExporter:
        kept_here: Final = self._exporter_the_sdk_keeps_here
        return kept_here if kept_here is not None else self._destination_exporter

    @span_exporter.setter
    def span_exporter(self, exporter: SpanExporter) -> None:
        self._exporter_the_sdk_keeps_here = exporter

    def on_end(self, span: ReadableSpan) -> None:
        awaited: Final = not self._shut_down and span.context is not None and span.context.trace_flags.sampled
        if awaited:
            self._being_queued.add(id(span))
            loss: Final = weakref.finalize(span, self._note_lost, id(span))
            loss.atexit = False
            self._awaiting_export[id(span)] = loss
        try:
            super().on_end(span)
        finally:
            self._being_queued.discard(id(span))
        if awaited and self._shut_down:
            unqueued: Final = self._awaiting_export.pop(id(span), None)
            if unqueued is not None:
                unqueued.detach()
        self._record_lost()

    def shutdown(self) -> None:
        """Every span still awaiting export once the queue has drained never reached the exporter, whether the
        queue discarded it or the drain timed out, so it is counted now: no later call would record it."""
        self._shut_down = True
        super().shutdown()
        self._record_lost(self._forget_awaiting())

    def forget_inherited(self) -> None:
        """A forked child holds copies of the parent's queued spans, which the parent exports, not the child."""
        self._being_queued.clear()
        self._forget_awaiting()
        self._lost_spans.clear()

    def _forget_awaiting(self) -> int:
        """Stop watching every span awaiting export, and return how many had not been noted lost yet. A span an
        ``on_end`` is still handing to the queue is left to that call, which knows whether the queue took it."""
        awaiting: Final = tuple(
            self._awaiting_export.pop(key, None)
            for key in tuple(self._awaiting_export)
            if key not in self._being_queued
        )
        return sum(1 for loss in awaiting if loss is not None and loss.detach() is not None)

    def force_flush(self, timeout_millis: int | None = None) -> bool:
        flushed: Final = super().force_flush(timeout_millis)
        self._record_lost()
        return flushed

    def _handed_to_exporter(self, spans: Sequence[ReadableSpan]) -> None:
        for span in spans:
            loss = self._awaiting_export.pop(id(span), None)
            if loss is not None:
                loss.detach()
        self._record_lost()

    def _note_lost(self, key: int) -> None:
        self._awaiting_export.pop(key, None)
        self._lost_spans.append(key)

    def _next_lost(self) -> int | None:
        try:
            return self._lost_spans.popleft()
        except IndexError:
            return None

    def _record_lost(self, never_exported: int = 0) -> None:
        lost: Final = never_exported + sum(1 for _ in iter(self._next_lost, None))
        if lost:
            self._loss_recorder.dropped(self._loss_target, "queue_full", lost)


def counted_processor(
    exporter: SpanExporter, use_simple: bool, recorder: SpanExportRecorder, target: ExportTarget
) -> SpanProcessor:
    """The Simple or Batch processor for ``exporter``, reporting its exports and losses to ``recorder``."""
    if use_simple:
        return SimpleSpanProcessor(_CountingExporter(exporter, recorder, target))
    return _CountedBatchProcessor(exporter, recorder, target)
