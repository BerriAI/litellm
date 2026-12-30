"""OTel v2 counts what each span exporter delivered, failed to send, and dropped, in Prometheus and in OTel."""

import contextvars
import gc
import threading
import tracemalloc
import weakref
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.metrics import MeterProvider as ApiMeterProvider
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.metrics._internal import _ProxyMeterProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import NoOpTracer, SpanContext, TraceFlags
from prometheus_client import CollectorRegistry
from prometheus_client import Counter as PrometheusCounter

from litellm.integrations.otel.model.config import ExporterOwner, ExporterSpec, OpenTelemetryV2Config
from litellm.integrations.otel.model.destination import OtelDestination
from litellm.integrations.otel.plumbing import export_metrics
from litellm.integrations.otel.plumbing import providers as otel_providers
from litellm.integrations.otel.plumbing.context import set_request_destinations
from litellm.integrations.otel.plumbing.export_metrics import (
    ExportScope,
    ExportTarget,
    SpanExportMetrics,
    _CountingExporter,
    _PrometheusCounters,
    counted_processor,
    prometheus_export_counters,
)
from litellm.integrations.otel.plumbing.providers import TenantFanOutSpanProcessor, build_tracer_provider, get_tracer
from litellm.integrations.otel.plumbing.routing import TenantTracerCache
from litellm.integrations.otel.presets.destinations import destination_for

EXPORTED: Final = "litellm_otel_spans_exported_total"
FAILURES: Final = "litellm_otel_span_export_failures_total"
DROPPED: Final = "litellm_otel_spans_dropped_total"
ARIZE_TENANT: Final = ExportTarget("arize", "tenant")
ARIZE_LABELS: Final = {"destination": "arize", "scope": "tenant"}
ARIZE_TEAM_PARAMS: Final = {"arize_space_key": "space-export-metrics", "arize_api_key": "<ARIZE_API_KEY>"}
#: Trace ids whose SHA-256 reads 0.40 and 0.80 of the way through its first eight bytes,
#: so a rate of 0.5 keeps the first and drops the second.
KEPT_AT_HALF: Final = 4
DROPPED_AT_HALF: Final = 5
FAILING_KIND: Final = "export_metrics_failing"


@dataclass(frozen=True, slots=True)
class Counted:
    recorder: SpanExportMetrics
    registry: CollectorRegistry
    reader: InMemoryMetricReader

    def prometheus(self, name: str, **labels: str) -> float:
        return self.registry.get_sample_value(name, labels) or 0.0

    def otel(self, name: str, **labels: str) -> int:
        data: Final = self.reader.get_metrics_data()
        return sum(
            point.value
            for resource in (data.resource_metrics if data is not None else ())
            for scope in resource.scope_metrics
            for metric in scope.metrics
            if metric.name == name
            for point in metric.data.data_points
            if dict(point.attributes or {}) == labels
        )


@pytest.fixture
def counted() -> Counted:
    registry: Final = CollectorRegistry()
    reader: Final = InMemoryMetricReader()
    meter: Final = MeterProvider(metric_readers=[reader]).get_meter("litellm")
    counters: Final = prometheus_export_counters(registry)
    assert counters is not None
    return Counted(SpanExportMetrics(meter, counters), registry, reader)


class _ScriptedExporter(SpanExporter):
    """Answers every export with ``result``, or raises it when it is an exception."""

    def __init__(self, result: SpanExportResult | Exception) -> None:
        self._result: Final = result

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class _HeldExporter(SpanExporter):
    """Blocks its first export until ``release`` is set, the way a destination that never answers does."""

    def __init__(self) -> None:
        self.entered: Final = threading.Event()
        self.release: Final = threading.Event()
        self.exported: Final[list[str]] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.entered.set()
        assert self.release.wait(timeout=30), "the test never released the held export"
        self.exported.extend(span.name for span in spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class _Holding(SpanProcessor):
    """Keeps every span it forwards, the way a second exporter's queue holds the span the first one dropped."""

    def __init__(self, inner: SpanProcessor) -> None:
        self._inner: Final = inner
        self.held: Final[list[ReadableSpan]] = []

    def on_end(self, span: ReadableSpan) -> None:
        self.held.append(span)
        self._inner.on_end(span)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


class _EndsDuringShutdown(ReadableSpan):
    """A sampled span whose processor is shut down by another thread between the processor's own check that it
    is running and the hand to its queue: reading the span's context is the last step before that hand."""

    def __init__(self, processor: SpanProcessor) -> None:
        super().__init__("ends-during-shutdown")
        self._processor: Final = processor

    @property
    def context(self) -> SpanContext:
        self._processor.shutdown()
        return SpanContext(7, 1, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED))


class _FixedTraceId(RandomIdGenerator):
    def __init__(self, trace_id: int) -> None:
        self._trace_id: Final = trace_id

    def generate_trace_id(self) -> int:
        return self._trace_id


def _provider(processor: SpanProcessor) -> TracerProvider:
    provider: Final = TracerProvider()
    provider.add_span_processor(processor)
    return provider


def _end_spans(provider: TracerProvider, names: Sequence[str]) -> None:
    tracer: Final = provider.get_tracer("litellm")
    for name in names:
        tracer.start_span(name, context=trace_api.Context()).end()


def _batch_ended_together(processor: SpanProcessor, names: Sequence[str]) -> None:
    """One export call carrying a span per name: a batch processor flushed after they all ended."""
    provider: Final = _provider(processor)
    _end_spans(provider, names)
    provider.force_flush()


def test_a_delivered_batch_counts_every_span_as_exported_in_both_backends(counted: Counted):
    processor: Final = counted_processor(
        _ScriptedExporter(SpanExportResult.SUCCESS), False, counted.recorder, ARIZE_TENANT
    )

    _batch_ended_together(processor, ("a", "b", "c"))

    assert counted.prometheus(EXPORTED, **ARIZE_LABELS) == 3
    assert counted.otel("litellm.otel.spans.exported", **ARIZE_LABELS) == 3
    assert counted.prometheus(FAILURES, **ARIZE_LABELS) == 0
    assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="export_failed") == 0


@pytest.mark.parametrize(
    "outcome",
    [SpanExportResult.FAILURE, RuntimeError("the collector hung up")],
    ids=["failure-result", "exporter-raised"],
)
def test_a_failed_export_counts_one_failure_and_every_span_of_its_batch_as_dropped(
    counted: Counted, outcome: SpanExportResult | Exception
):
    processor: Final = counted_processor(_ScriptedExporter(outcome), False, counted.recorder, ARIZE_TENANT)

    _batch_ended_together(processor, ("a", "b", "c"))

    assert counted.prometheus(FAILURES, **ARIZE_LABELS) == 1
    assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="export_failed") == 3
    assert counted.otel("litellm.otel.span.export.failures", **ARIZE_LABELS) == 1
    assert counted.otel("litellm.otel.spans.dropped", **ARIZE_LABELS, reason="export_failed") == 3
    assert counted.prometheus(EXPORTED, **ARIZE_LABELS) == 0


def test_a_simple_processor_counts_each_span_it_exports(counted: Counted):
    exporter: Final = InMemorySpanExporter()
    processor: Final = counted_processor(exporter, True, counted.recorder, ExportTarget("otel", "operator"))

    _end_spans(_provider(processor), ("a", "b"))

    assert [span.name for span in exporter.get_finished_spans()] == ["a", "b"]
    assert counted.prometheus(EXPORTED, destination="otel", scope="operator") == 2


class TestFullQueue:
    @pytest.fixture
    def held(self, monkeypatch: pytest.MonkeyPatch) -> _HeldExporter:
        monkeypatch.setenv("OTEL_BSP_MAX_QUEUE_SIZE", "2")
        monkeypatch.setenv("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "1")
        return _HeldExporter()

    def test_the_spans_a_full_queue_discards_are_counted_and_the_rest_are_exported(
        self, counted: Counted, held: _HeldExporter
    ):
        provider: Final = _provider(counted_processor(held, False, counted.recorder, ARIZE_TENANT))

        _end_spans(provider, ("in-flight",))
        assert held.entered.wait(timeout=30), "the exporter never took the first span"
        _end_spans(provider, ("dropped-1", "dropped-2", "queued-1", "queued-2"))

        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 2
        assert counted.otel("litellm.otel.spans.dropped", **ARIZE_LABELS, reason="queue_full") == 2

        held.release.set()
        provider.force_flush()

        assert sorted(held.exported) == ["in-flight", "queued-1", "queued-2"]
        assert counted.prometheus(EXPORTED, **ARIZE_LABELS) == 3
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 2

    def test_a_discarded_span_another_processor_still_holds_is_counted_once_it_is_let_go(
        self, counted: Counted, held: _HeldExporter
    ):
        holding: Final = _Holding(counted_processor(held, False, counted.recorder, ARIZE_TENANT))
        provider: Final = _provider(holding)

        _end_spans(provider, ("in-flight",))
        assert held.entered.wait(timeout=30), "the exporter never took the first span"
        _end_spans(provider, ("dropped-1", "dropped-2", "queued-1", "queued-2"))
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 0

        holding.held.clear()
        held.release.set()
        provider.force_flush()

        assert sorted(held.exported) == ["in-flight", "queued-1", "queued-2"]
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 2

    def test_discarded_spans_another_processor_holds_past_shutdown_are_counted_by_the_shutdown(
        self, counted: Counted, held: _HeldExporter
    ):
        holding: Final = _Holding(counted_processor(held, False, counted.recorder, ARIZE_TENANT))
        provider: Final = _provider(holding)

        _end_spans(provider, ("in-flight",))
        assert held.entered.wait(timeout=30), "the exporter never took the first span"
        _end_spans(provider, ("dropped-1", "dropped-2", "queued-1", "queued-2"))
        held.release.set()
        provider.shutdown()

        assert sorted(held.exported) == ["in-flight", "queued-1", "queued-2"]
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 2
        holding.held.clear()
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 2

    def test_a_span_that_ends_while_the_processor_shuts_down_is_not_a_queue_loss(
        self, counted: Counted, held: _HeldExporter
    ):
        held.release.set()
        processor: Final = counted_processor(held, False, counted.recorder, ARIZE_TENANT)

        processor.on_end(_EndsDuringShutdown(processor))
        processor.force_flush()

        assert held.exported == []
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 0

    def test_spans_the_sampler_dropped_or_that_end_after_shutdown_are_not_queue_losses(
        self, counted: Counted, held: _HeldExporter
    ):
        held.release.set()
        processor: Final = counted_processor(held, False, counted.recorder, ARIZE_TENANT)
        for span_id in (1, 2, 3):
            processor.on_end(
                ReadableSpan("unsampled", context=SpanContext(7, span_id, is_remote=False, trace_flags=TraceFlags(0)))
            )
        processor.shutdown()
        _end_spans(_provider(processor), ("late-1", "late-2", "late-3"))
        processor.force_flush()

        assert held.exported == []
        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 0


def _arize_destination(**rates: str) -> OtelDestination:
    destination: Final = destination_for("arize", {**ARIZE_TEAM_PARAMS, **rates})
    assert destination is not None, "the fixture must resolve for the test to mean anything"
    return destination


def _in_fresh_context(run: object) -> None:
    contextvars.copy_context().run(run)


class _Raising(SpanProcessor):
    def on_end(self, span: ReadableSpan) -> None:
        raise RuntimeError("the destination's processor broke")


class TestTenantFanOut:
    @pytest.mark.parametrize("processor", [None, _Raising()], ids=["no-exporter", "forwarding-raised"])
    def test_a_span_the_fan_out_could_not_hand_to_its_destination_is_counted(
        self, counted: Counted, processor: SpanProcessor | None
    ):
        provider: Final = _provider(
            TenantFanOutSpanProcessor(
                processor_factory=lambda _destination: processor, export_recorder=counted.recorder
            )
        )

        def run() -> None:
            set_request_destinations((_arize_destination(),))
            _end_spans(provider, ("chat gpt-4", "chat gpt-4"))

        _in_fresh_context(run)

        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="forward_failed") == 2

    @pytest.mark.parametrize(
        ("trace_id", "dropped"),
        [(DROPPED_AT_HALF, otel_providers._MAX_PENDING_SPANS_PER_TREE), (KEPT_AT_HALF, 0)],
        ids=["sampled-out-early", "kept"],
    )
    def test_a_tree_decided_early_at_the_span_cap_counts_the_spans_its_verdict_drops(
        self, counted: Counted, trace_id: int, dropped: int
    ):
        exporter: Final = InMemorySpanExporter()
        provider: Final = TracerProvider(id_generator=_FixedTraceId(trace_id))
        provider.add_span_processor(
            TenantFanOutSpanProcessor(
                processor_factory=lambda _destination: SimpleSpanProcessor(exporter), export_recorder=counted.recorder
            )
        )

        def run() -> None:
            set_request_destinations((_arize_destination(arize_success_sampling_rate="0.5"),))
            tracer = get_tracer(provider, "litellm")
            with tracer.start_as_current_span("POST /v1/chat/completions"):
                for index in range(otel_providers._MAX_PENDING_SPANS_PER_TREE):
                    with tracer.start_as_current_span(f"chat {index}"):
                        pass

        _in_fresh_context(run)

        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="pending_cap") == dropped
        assert len(exporter.get_finished_spans()) == (0 if dropped else otel_providers._MAX_PENDING_SPANS_PER_TREE + 1)

    def test_a_tree_the_sampling_rate_drops_once_its_request_ended_is_not_a_loss(self, counted: Counted):
        provider: Final = TracerProvider(id_generator=_FixedTraceId(DROPPED_AT_HALF))
        provider.add_span_processor(
            TenantFanOutSpanProcessor(
                processor_factory=lambda _destination: SimpleSpanProcessor(InMemorySpanExporter()),
                export_recorder=counted.recorder,
            )
        )

        def run() -> None:
            set_request_destinations((_arize_destination(arize_success_sampling_rate="0.5"),))
            tracer = get_tracer(provider, "litellm")
            with tracer.start_as_current_span("POST /v1/chat/completions"):
                with tracer.start_as_current_span("chat gpt-4"):
                    pass

        _in_fresh_context(run)

        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="pending_cap") == 0

    def test_a_tree_the_sampling_rate_drops_at_shutdown_is_not_a_loss(self, counted: Counted):
        provider: Final = TracerProvider(id_generator=_FixedTraceId(DROPPED_AT_HALF))
        provider.add_span_processor(
            TenantFanOutSpanProcessor(
                processor_factory=lambda _destination: SimpleSpanProcessor(InMemorySpanExporter()),
                export_recorder=counted.recorder,
            )
        )

        def run() -> None:
            set_request_destinations((_arize_destination(arize_success_sampling_rate="0.5"),))
            tracer = get_tracer(provider, "litellm")
            root = tracer.start_span("POST /v1/chat/completions", context=trace_api.Context())
            tracer.start_span("chat gpt-4", context=trace_api.set_span_in_context(root)).end()
            provider.shutdown()
            tracer.start_span("late", context=trace_api.set_span_in_context(root)).end()

        _in_fresh_context(run)

        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="pending_cap") == 0

    def test_the_oldest_tree_decided_early_at_the_tree_cap_counts_the_spans_its_verdict_drops(self, counted: Counted):
        provider: Final = TracerProvider(id_generator=_FixedTraceId(DROPPED_AT_HALF))
        provider.add_span_processor(
            TenantFanOutSpanProcessor(
                processor_factory=lambda _destination: SimpleSpanProcessor(InMemorySpanExporter()),
                export_recorder=counted.recorder,
            )
        )

        def run() -> None:
            set_request_destinations((_arize_destination(arize_success_sampling_rate="0.5"),))
            tracer = get_tracer(provider, "litellm")
            for index in range(otel_providers._MAX_PENDING_TREES + 1):
                root = tracer.start_span(f"POST {index}", context=trace_api.Context())
                tracer.start_span(f"chat {index}", context=trace_api.set_span_in_context(root)).end()

        _in_fresh_context(run)

        assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="pending_cap") == 1


class TestBuiltExportersAreCounted:
    @pytest.fixture
    def process_counted(self, counted: Counted, monkeypatch: pytest.MonkeyPatch) -> Iterator[Counted]:
        """The exporters litellm builds report to the process-wide recorder, here ``counted``, and the
        ``FAILING_KIND`` protocol builds an exporter whose every export fails."""
        monkeypatch.setattr(otel_providers, "process_span_export_metrics", lambda: counted.recorder)
        otel_providers.register_exporter_factory(
            FAILING_KIND, lambda _spec: _ScriptedExporter(SpanExportResult.FAILURE)
        )
        yield counted
        otel_providers._EXPORTER_FACTORIES.pop(FAILING_KIND, None)

    @pytest.mark.parametrize(
        ("owner", "scope", "labels"),
        [
            (ExporterOwner.ARIZE_AX, "operator", {"destination": "arize", "scope": "operator"}),
            (None, "operator", {"destination": "otel", "scope": "operator"}),
            (ExporterOwner.LANGFUSE_OTEL, "tenant", {"destination": "langfuse_otel", "scope": "tenant"}),
        ],
        ids=["preset-owned", "plain-otlp", "routed-to-a-tenant-account"],
    )
    def test_an_exporter_of_the_tracer_provider_is_labeled_by_its_backend_and_owner(
        self, process_counted: Counted, owner: ExporterOwner | None, scope: ExportScope, labels: dict[str, str]
    ):
        spec: Final = ExporterSpec(kind=FAILING_KIND, endpoint="http://collector.invalid", owner=owner)
        provider: Final = build_tracer_provider(
            OpenTelemetryV2Config(exporters=[spec]),
            use_simple_processor=True,
            export_scope=scope,
        )

        _end_spans(provider, ("chat gpt-4",))

        assert process_counted.prometheus(FAILURES, **labels) == 1
        assert process_counted.prometheus(DROPPED, **labels, reason="export_failed") == 1

    def test_a_provider_routed_to_a_key_or_team_account_counts_as_a_tenant_exporter(self, process_counted: Counted):
        cache: Final = TenantTracerCache(
            OpenTelemetryV2Config(
                exporters=[ExporterSpec(kind=FAILING_KIND, owner=ExporterOwner.NEWRELIC, use_simple_processor=True)]
            ),
            "newrelic",
            "litellm",
        )

        route: Final = cache.route_for(NoOpTracer(), {"newrelic_api_key": "<NEW_RELIC_KEY>"})
        route.tracer.start_span("chat gpt-4", context=trace_api.Context()).end()

        assert process_counted.prometheus(FAILURES, destination="newrelic", scope="tenant") == 1

    def test_a_provider_routed_for_a_key_or_team_service_name_alone_still_counts_as_the_operators(
        self, process_counted: Counted
    ):
        cache: Final = TenantTracerCache(
            OpenTelemetryV2Config(
                exporters=[ExporterSpec(kind=FAILING_KIND, owner=ExporterOwner.NEWRELIC, use_simple_processor=True)]
            ),
            "newrelic",
            "litellm",
        )

        route: Final = cache.route_for(NoOpTracer(), None, {"otel_service_name": "checkout"})
        route.tracer.start_span("chat gpt-4", context=trace_api.Context()).end()

        assert route.provider is not None
        assert process_counted.prometheus(FAILURES, destination="newrelic", scope="operator") == 1
        assert process_counted.prometheus(FAILURES, destination="newrelic", scope="tenant") == 0

    def test_an_exporter_co_configured_beside_the_routed_one_still_counts_as_the_operators(
        self, process_counted: Counted
    ):
        cache: Final = TenantTracerCache(
            OpenTelemetryV2Config(
                exporters=[
                    ExporterSpec(kind=FAILING_KIND, owner=ExporterOwner.NEWRELIC, use_simple_processor=True),
                    ExporterSpec(kind=FAILING_KIND, endpoint="http://collector.invalid", use_simple_processor=True),
                ]
            ),
            "newrelic",
            "litellm",
        )

        route: Final = cache.route_for(NoOpTracer(), {"newrelic_api_key": "<NEW_RELIC_KEY>"})
        route.tracer.start_span("chat gpt-4", context=trace_api.Context()).end()

        assert process_counted.prometheus(FAILURES, destination="newrelic", scope="tenant") == 1
        assert process_counted.prometheus(FAILURES, destination="otel", scope="operator") == 1
        assert process_counted.prometheus(FAILURES, destination="otel", scope="tenant") == 0

    def test_a_console_exporter_is_not_counted(self, process_counted: Counted):
        provider: Final = build_tracer_provider(
            OpenTelemetryV2Config(exporters=[ExporterSpec(kind="in_memory")]), console_default=True
        )

        _end_spans(provider, ("chat gpt-4",))

        assert [sample for family in process_counted.registry.collect() for sample in family.samples] == []

    @pytest.mark.parametrize(
        ("callback_name", "destination"), [("arize", "arize"), (None, "otel")], ids=["named-backend", "plain-otlp"]
    )
    def test_a_key_or_team_destination_exporter_is_labeled_by_its_backend_never_its_account(
        self, process_counted: Counted, callback_name: str | None, destination: str
    ):
        processor: Final = otel_providers._destination_processor(
            OtelDestination(
                endpoint="http://tenant-collector.invalid/v1/traces",
                headers={"arize-space-id": "space-export-metrics", "api_key": "<ARIZE_API_KEY>"},
                callback_name=callback_name,
                protocol=FAILING_KIND,
            )
        )
        assert processor is not None

        _batch_ended_together(processor, ("chat gpt-4", "auth"))

        labels: Final = {"destination": destination, "scope": "tenant"}
        assert process_counted.prometheus(FAILURES, **labels) == 1
        assert process_counted.prometheus(DROPPED, **labels, reason="export_failed") == 2
        label_values: Final = {
            value
            for family in process_counted.registry.collect()
            for sample in family.samples
            for value in sample.labels.values()
        }
        assert label_values == {destination, "tenant", "export_failed"}


def test_a_prometheus_counter_that_cannot_be_written_does_not_cost_a_failed_batch_its_otel_drop_count():
    registry: Final = CollectorRegistry()
    reader: Final = InMemoryMetricReader()
    unwritable: Final = PrometheusCounter("unwritable", "rejects the export labels", ("other",), registry=registry)
    recorder: Final = SpanExportMetrics(
        MeterProvider(metric_readers=[reader]).get_meter("litellm"),
        _PrometheusCounters(exported=unwritable, failures=unwritable, dropped=unwritable),
    )
    counted: Final = Counted(recorder, registry, reader)
    processor: Final = counted_processor(
        _ScriptedExporter(SpanExportResult.FAILURE), False, counted.recorder, ARIZE_TENANT
    )

    _batch_ended_together(processor, ("a", "b", "c"))

    assert counted.otel("litellm.otel.span.export.failures", **ARIZE_LABELS) == 1
    assert counted.otel("litellm.otel.spans.dropped", **ARIZE_LABELS, reason="export_failed") == 3


def _kept_by_discarded_processors(counted: Counted, discarded: int) -> int:
    """The bytes ``export_metrics`` still holds once ``discarded`` batch processors were shut down and collected."""
    source: Final = (tracemalloc.Filter(True, export_metrics.__file__),)
    gc.collect()
    before: Final = tracemalloc.take_snapshot().filter_traces(source)
    for _ in range(discarded):
        counted_processor(_ScriptedExporter(SpanExportResult.SUCCESS), False, counted.recorder, ARIZE_TENANT).shutdown()
    gc.collect()
    after: Final = tracemalloc.take_snapshot().filter_traces(source)
    return sum(difference.size_diff for difference in after.compare_to(before, "filename"))


def test_a_batch_processor_that_was_shut_down_and_collected_leaves_nothing_behind(counted: Counted):
    """A key or team destination builds a processor and discards it on eviction, as often as tenants rotate."""
    was_tracing: Final = tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        _kept_by_discarded_processors(counted, 20)
        after_a_few: Final = _kept_by_discarded_processors(counted, 20)
        after_many: Final = _kept_by_discarded_processors(counted, 220)
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert after_many == after_a_few


def test_a_discarded_batch_processor_is_freed_at_once_without_the_cycle_collector(counted: Counted):
    """A proxy with many key or team destinations discards processors far faster than a full collection runs."""
    collector_was_on: Final = gc.isenabled()
    gc.disable()
    try:
        processor = counted_processor(
            _ScriptedExporter(SpanExportResult.SUCCESS), False, counted.recorder, ARIZE_TENANT
        )
        discarded: Final = weakref.ref(processor)
        processor.on_end(
            ReadableSpan(
                "exported", context=SpanContext(7, 1, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED))
            )
        )
        processor.shutdown()
        del processor

        assert discarded() is None
    finally:
        if collector_was_on:
            gc.enable()
    assert counted.prometheus(EXPORTED, **ARIZE_LABELS) == 1
    assert counted.prometheus(DROPPED, **ARIZE_LABELS, reason="queue_full") == 0


def test_an_sdk_that_keeps_its_exporter_on_the_batch_processor_and_exports_through_it_is_still_counted(
    counted: Counted,
):
    """Until 1.34 the SDK's batch processor assigned ``span_exporter`` in its constructor and exported through it."""
    destination: Final = _ScriptedExporter(SpanExportResult.SUCCESS)
    processor: Final = counted_processor(destination, False, counted.recorder, ARIZE_TENANT)
    assert processor.span_exporter is destination
    handed_to_the_sdk: Final = _CountingExporter(destination, counted.recorder, ARIZE_TENANT)

    processor.span_exporter = handed_to_the_sdk
    processor.span_exporter.export(
        [ReadableSpan("kept", context=SpanContext(7, 1, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)))]
    )
    processor.shutdown()

    assert processor.span_exporter is handed_to_the_sdk
    assert counted.prometheus(EXPORTED, **ARIZE_LABELS) == 1


class _RecordsHowItIsShutDown(SpanExporter):
    def __init__(self) -> None:
        self.shutdowns: Final[list[str]] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.SUCCESS

    def _shut_down_with(self, timeout_millis: float | None) -> None:
        within_the_processors: Final = timeout_millis is not None and 0 <= timeout_millis <= 30000
        self.shutdowns.append("with a deadline" if within_the_processors else f"with {timeout_millis}")


class _RequiresADeadline(_RecordsHowItIsShutDown):
    def shutdown(self, timeout_millis: float) -> None:
        self._shut_down_with(timeout_millis)


class _TakesADeadline(_RecordsHowItIsShutDown):
    def shutdown(self, timeout_millis: float | None = None) -> None:
        self._shut_down_with(timeout_millis)


class _TakesNoDeadline(_RecordsHowItIsShutDown):
    def shutdown(self) -> None:
        self._shut_down_with(None)


class _TakesAnyKeyword(_RecordsHowItIsShutDown):
    def shutdown(self, **keywords: float) -> None:
        self._shut_down_with(keywords.get("timeout_millis"))


def _how_it_shut_down(processor: SpanProcessor, exporter: _RecordsHowItIsShutDown) -> list[str]:
    try:
        processor.shutdown()
    except TypeError:
        return ["refused, for want of a deadline"]
    return exporter.shutdowns


@pytest.mark.parametrize("simple", [False, True], ids=["batch", "simple"])
@pytest.mark.parametrize(
    "exporter_type",
    [_RequiresADeadline, _TakesADeadline, _TakesNoDeadline, _TakesAnyKeyword],
    ids=["requires-a-deadline", "takes-a-deadline", "takes-no-deadline", "takes-any-keyword"],
)
def test_a_counted_exporter_is_shut_down_exactly_as_the_sdk_shuts_it_down_uncounted(
    counted: Counted, exporter_type: type[_RecordsHowItIsShutDown], simple: bool
):
    uncounted: Final = exporter_type()
    destination: Final = exporter_type()
    by_the_sdk: Final = _how_it_shut_down(
        SimpleSpanProcessor(uncounted) if simple else BatchSpanProcessor(uncounted), uncounted
    )

    assert _how_it_shut_down(counted_processor(destination, simple, counted.recorder, ARIZE_TENANT), destination) == (
        by_the_sdk
    )


SPAN_EXPORT_COUNTERS: Final = frozenset(
    {"litellm_otel_spans_exported", "litellm_otel_span_export_failures", "litellm_otel_spans_dropped"}
)


@pytest.mark.parametrize(
    ("already_global", "on_the_otel_meter"),
    [
        (_ProxyMeterProvider(), SPAN_EXPORT_COUNTERS),
        (MeterProvider(), frozenset[str]()),
        (NoOpMeterProvider(), frozenset[str]()),
    ],
    ids=["nobody-published-one", "an-sdk-one-is-already-global", "the-operator-opted-out-of-metrics"],
)
def test_only_the_meter_provider_otel_v2_builds_and_publishes_marks_the_counters_as_exported_by_the_otel_meter(
    monkeypatch: pytest.MonkeyPatch, already_global: ApiMeterProvider, on_the_otel_meter: frozenset[str]
):
    published: Final[list[ApiMeterProvider]] = []
    monkeypatch.setattr(otel_providers.metrics, "get_meter_provider", lambda: already_global)
    monkeypatch.setattr(otel_providers.metrics, "set_meter_provider", published.append)
    monkeypatch.setattr(export_metrics, "_OTEL_METER_EXPORTS_THE_COUNTERS", threading.Event())

    resolved: Final = otel_providers.resolve_meter_provider(OpenTelemetryV2Config(exporter="console"))

    assert export_metrics.span_export_counters_on_the_otel_meter() == on_the_otel_meter
    assert published == ([resolved] if on_the_otel_meter else [])
    assert (resolved is already_global) is not on_the_otel_meter
    for built in published:
        built.shutdown()
