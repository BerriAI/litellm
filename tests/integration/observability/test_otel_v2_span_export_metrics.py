"""OTel v2 counts what every span exporter delivered, failed to send, and dropped, on ``/metrics`` and over OTLP.

The operator's exporter, a team's destination, and a key's destination each report ``litellm_otel_spans_exported``,
``litellm_otel_span_export_failures``, and ``litellm_otel_spans_dropped``, labeled by the destination's backend, by
whether the operator or a tenant owns it, and by why a span was dropped. An operator alerts on trace loss from those
counters without comparing request counts against the backend afterwards.
"""

from __future__ import annotations

import functools
import threading
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, Literal
from urllib.parse import urlparse

import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.otlp_sink import (
    GrpcSink,
    SpanSinks,
    configure_sink,
    owned_grpc_sink,
    recorded_spans,
)
from integration._support.ports import allocate_port
from integration._support.process import owned_proxy_process
from integration._support.prometheus_series import Sample, scrape
from integration._support.wire import Reply, Request, Wire, wire_server
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from pydantic import JsonValue, TypeAdapter

EXPORTED: Final = "litellm_otel_spans_exported_total"
FAILURES: Final = "litellm_otel_span_export_failures_total"
DROPPED: Final = "litellm_otel_spans_dropped_total"
OTLP_DROPPED: Final = "litellm.otel.spans.dropped"
OTLP_FAILURES: Final = "litellm.otel.span.export.failures"
ALLOWED_LABELS: Final = frozenset({"destination", "scope", "reason"})
ARIZE_API_KEY: Final = "arize-export-metrics-key"
Tenant = Literal["team", "key"]
_CONFIG: Final = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True, slots=True)
class Datapoint:
    metric: str
    attributes: Mapping[str, str]
    value: int


@dataclass(slots=True)
class _Collected:
    lock: threading.Lock = field(default_factory=threading.Lock)
    datapoints: list[Datapoint] = field(default_factory=list)
    spans: int = 0
    trace_status: int = 200


class _CollectorHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: object, collected: _Collected, **kwargs: object) -> None:
        self._collected: Final = collected
        super().__init__(*args, **kwargs)

    def do_POST(self) -> None:
        body: Final = self.rfile.read(int(self.headers.get("content-length") or 0))
        status: Final = self._record(body)
        self.send_response(status)
        self.send_header("content-length", "0")
        self.end_headers()

    def _record(self, body: bytes) -> int:
        with self._collected.lock:
            if self.path.endswith("/v1/metrics"):
                self._collected.datapoints.extend(_datapoints(ExportMetricsServiceRequest.FromString(body)))
                return 200
            if self._collected.trace_status == 200:
                self._collected.spans += _span_count(ExportTraceServiceRequest.FromString(body))
            return self._collected.trace_status

    def log_message(self, format: str, *args: object) -> None:
        pass


def _span_count(export: ExportTraceServiceRequest) -> int:
    return sum(len(scope.spans) for resource in export.resource_spans for scope in resource.scope_spans)


def _datapoints(export: ExportMetricsServiceRequest) -> Iterator[Datapoint]:
    for resource in export.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                for point in metric.sum.data_points:
                    attributes = {pair.key: pair.value.string_value for pair in point.attributes}
                    yield Datapoint(metric.name, attributes, point.as_int)


@dataclass(frozen=True, slots=True)
class Collector:
    """The operator's OTLP/HTTP collector: it counts the spans it accepted and keeps every metric datapoint."""

    url: str
    collected: _Collected

    def spans(self) -> int:
        with self.collected.lock:
            return self.collected.spans

    def datapoints(self) -> tuple[Datapoint, ...]:
        with self.collected.lock:
            return tuple(self.collected.datapoints)

    @contextmanager
    def answering_traces_with(self, status: int) -> Iterator[None]:
        with self.collected.lock:
            self.collected.trace_status = status
        try:
            yield
        finally:
            with self.collected.lock:
                self.collected.trace_status = 200


@contextmanager
def _collector() -> Iterator[Collector]:
    collected: Final = _Collected()
    port: Final = allocate_port()
    server: Final = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(_CollectorHandler, collected=collected))
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Collector(f"http://127.0.0.1:{port}", collected)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _chat(request: Request) -> Reply:
    return Reply(
        body=(
            b'{"id":"chatcmpl-export-metrics","object":"chat.completion","created":1,"model":"gpt-4o-mini",'
            b'"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}}'
        )
    )


def _write_config(directory: Path, collector: Collector, allowed_hosts: tuple[str, ...]) -> Path:
    config: Final = _CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = _CONFIG.validate_python(config.get("litellm_settings", {}))
    general: Final = _CONFIG.validate_python(config.get("general_settings", {}))
    configured: Final = {
        **config,
        "litellm_settings": {
            **settings,
            "callbacks": ["otel", "prometheus"],
            "provider_url_destination_allowed_hosts": list(allowed_hosts),
        },
        "callback_settings": {"otel": {"exporter": "http/protobuf", "endpoint": collector.url}},
        "general_settings": {**general, "user_api_key_cache_ttl": 2},
    }
    path: Final = directory / f"otel-span-export-metrics-{uuid.uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump(configured))
    return path


def _total(samples: tuple[Sample, ...], name: str, **labels: str) -> float:
    return sum(
        sample.value
        for sample in samples
        if sample.name == name and all(sample.labels.get(label) == value for label, value in labels.items())
    )


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    scenario: Scenario
    model: str
    collector: Collector
    arize: GrpcSink
    langfuse_host: str

    def arize_key(self, tenant: Tenant, space: str) -> str:
        """A key whose spans go to the Arize space ``space``, named on its team or on the key itself."""
        variables: Final[dict[str, JsonValue]] = {"arize_space_key": space, "arize_api_key": ARIZE_API_KEY}
        if tenant == "key":
            entry: Final[dict[str, JsonValue]] = {
                "callback_name": "arize",
                "callback_type": "success",
                "callback_vars": variables,
            }
            return self.scenario.key(metadata={"logging": [entry]})
        team: Final = self.scenario.team()
        self.proxy.post(f"/team/{team}/callback", {"callback_name": "arize", "callback_vars": variables})
        return self.scenario.key(team_id=team)

    def langfuse_key(self) -> str:
        team: Final = self.scenario.team()
        variables: Final[dict[str, JsonValue]] = {
            "langfuse_public_key": "<LANGFUSE_PUBLIC_KEY>",
            "langfuse_secret_key": "<LANGFUSE_SECRET_KEY>",
            "langfuse_host": self.langfuse_host,
        }
        self.proxy.post(f"/team/{team}/callback", {"callback_name": "langfuse_otel", "callback_vars": variables})
        return self.scenario.key(team_id=team)

    def chat(self, key: str) -> None:
        self.proxy.chat(self.model, key=key)

    def total(self, name: str, **labels: str) -> float:
        return _total(scrape(self.proxy), name, **labels)

    @contextmanager
    def arize_never_answering(self) -> Iterator[None]:
        configure_sink(self.arize.control_url, paused=True)
        try:
            yield
        finally:
            configure_sink(self.arize.control_url, paused=False)


@contextmanager
def _owned_rig(directory: Path, sinks: SpanSinks, environment: Mapping[str, str]) -> Iterator[Rig]:
    with (
        wire_server(_chat) as upstream,
        _collector() as collector,
        owned_grpc_sink(directory / "arize") as arize,
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {
                "LITELLM_OTEL_V2": "1",
                "LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true",
                "OTEL_METRIC_EXPORT_INTERVAL": "1000",
                "OTEL_BSP_SCHEDULE_DELAY": "200",
                "OTEL_EXPORTER_OTLP_TIMEOUT": "1",
                "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT": "1",
                "ARIZE_ENDPOINT": arize.url,
                "NO_PROXY": "127.0.0.1,localhost",
                **environment,
            },
            config=_write_config(directory, collector, (urlparse(sinks.tenant).netloc, urlparse(arize.url).netloc)),
            remove_environment=(
                "OTEL_ENDPOINT",
                "OTEL_EXPORTER",
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
                "ARIZE_HTTP_ENDPOINT",
                "ARIZE_SPACE_KEY",
                "ARIZE_SPACE_ID",
                "ARIZE_API_KEY",
                "LITELLM_OTEL_TENANT_DESTINATION_MODE",
                "PROMETHEUS_MULTIPROC_DIR",
            ),
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(api_base=upstream.url + "/v1")
        yield Rig(owned.gateway, scenario, model, collector, arize, sinks.tenant)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory, audit_sinks: SpanSinks) -> Iterator[Rig]:
    with _owned_rig(tmp_path_factory.mktemp("otel-span-export-metrics"), audit_sinks, {}) as owned:
        yield owned


@pytest.fixture(scope="module")
def small_queue_rig(tmp_path_factory: pytest.TempPathFactory, audit_sinks: SpanSinks) -> Iterator[Rig]:
    """A proxy of its own, because the queue bound is read once per process and applies to every exporter."""
    with _owned_rig(
        tmp_path_factory.mktemp("otel-span-export-metrics-queue"),
        audit_sinks,
        {"OTEL_BSP_MAX_QUEUE_SIZE": "4", "OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "2"},
    ) as owned:
        yield owned


@pytest.mark.parametrize("tenant", ["team", "key"])
def test_a_destination_that_never_answers_counts_failed_exports_and_dropped_spans(rig: Rig, tenant: Tenant) -> None:
    """The ticket's case: the destination accepts the connection and never answers the export."""
    space: Final = f"space-{uuid.uuid4().hex}"
    key: Final = rig.arize_key(tenant, space)
    calls: Final = 3
    failures_before: Final = rig.total(FAILURES, destination="arize", scope="tenant")
    dropped_before: Final = rig.total(DROPPED, destination="arize", scope="tenant", reason="export_failed")

    with rig.arize_never_answering():
        for _ in range(calls):
            rig.chat(key)
        samples: Final = eventually(
            lambda: scrape(rig.proxy),
            lambda scraped: (
                _total(scraped, FAILURES, destination="arize", scope="tenant") > failures_before
                and _total(scraped, DROPPED, destination="arize", scope="tenant", reason="export_failed")
                >= dropped_before + calls
            ),
            seconds=60,
            return_last_on_timeout=True,
        )

    assert _total(samples, FAILURES, destination="arize", scope="tenant") > failures_before
    assert (
        _total(samples, DROPPED, destination="arize", scope="tenant", reason="export_failed") >= dropped_before + calls
    ), "every call ends at least one span, and none of them reached the destination"
    counters: Final = tuple(sample for sample in samples if sample.name in (EXPORTED, FAILURES, DROPPED))
    assert {label for sample in counters for label in sample.labels} <= ALLOWED_LABELS
    values: Final = {value for sample in counters for value in sample.labels.values()}
    leaked: Final = {value for value in values if space in value or ARIZE_API_KEY in value or "127.0.0.1" in value}
    assert leaked == set(), "a label carries the tenant's space, credential, or endpoint"


def test_delivered_spans_are_counted_as_exported_and_none_as_dropped(rig: Rig) -> None:
    key: Final = rig.langfuse_key()
    exported_before: Final = rig.total(EXPORTED, destination="langfuse_otel", scope="tenant")
    dropped_before: Final = rig.total(DROPPED, destination="langfuse_otel", scope="tenant")
    cursor: Final = recorded_spans(rig.langfuse_host)[0]
    calls: Final = 3

    for _ in range(calls):
        rig.chat(key)

    delivered, exported = eventually(
        lambda: (
            len(recorded_spans(rig.langfuse_host, cursor)[1]),
            rig.total(EXPORTED, destination="langfuse_otel", scope="tenant") - exported_before,
        ),
        lambda seen: seen[0] >= calls and seen[0] == seen[1],
        seconds=60,
        return_last_on_timeout=True,
    )

    assert delivered >= calls, "the team's destination received no span for some call"
    assert exported == delivered
    assert rig.total(DROPPED, destination="langfuse_otel", scope="tenant") == dropped_before
    assert rig.total(FAILURES, destination="langfuse_otel", scope="tenant") == 0


def test_the_operators_exporter_counts_its_own_deliveries_and_failures(rig: Rig) -> None:
    key: Final = rig.scenario.key()
    rig.chat(key)
    eventually(
        lambda: (rig.collector.spans(), rig.total(EXPORTED, destination="otel", scope="operator")),
        lambda seen: seen[0] > 0 and seen[0] == seen[1],
        seconds=60,
    )
    failures_before: Final = rig.total(FAILURES, destination="otel", scope="operator")
    dropped_before: Final = rig.total(DROPPED, destination="otel", scope="operator", reason="export_failed")

    with rig.collector.answering_traces_with(503):
        rig.chat(key)
        failures, dropped = eventually(
            lambda: (
                rig.total(FAILURES, destination="otel", scope="operator") - failures_before,
                rig.total(DROPPED, destination="otel", scope="operator", reason="export_failed") - dropped_before,
            ),
            lambda seen: seen[0] > 0 and seen[1] > 0,
            seconds=60,
            return_last_on_timeout=True,
        )

    assert failures > 0
    assert dropped > 0


def test_the_counters_reach_the_otlp_metrics_pipeline(rig: Rig) -> None:
    key: Final = rig.arize_key("team", f"space-{uuid.uuid4().hex}")
    seen_before: Final = len(rig.collector.datapoints())

    with rig.arize_never_answering():
        rig.chat(key)
        datapoints: Final = eventually(
            lambda: rig.collector.datapoints()[seen_before:],
            lambda points: any(
                point.metric == OTLP_DROPPED
                and point.attributes == {"destination": "arize", "scope": "tenant", "reason": "export_failed"}
                and point.value > 0
                for point in points
            ),
            seconds=60,
            return_last_on_timeout=True,
        )

    dropped: Final = [point for point in datapoints if point.metric == OTLP_DROPPED]
    failed: Final = [point for point in datapoints if point.metric == OTLP_FAILURES]
    assert any(
        point.attributes == {"destination": "arize", "scope": "tenant", "reason": "export_failed"} and point.value > 0
        for point in dropped
    ), dropped
    assert any(
        point.attributes == {"destination": "arize", "scope": "tenant"} and point.value > 0 for point in failed
    ), failed


def test_a_full_export_queue_counts_the_spans_it_drops(small_queue_rig: Rig) -> None:
    """A destination that never answers holds its exporter on one batch, and the queue behind it overflows."""
    rig: Final = small_queue_rig
    key: Final = rig.arize_key("team", f"space-{uuid.uuid4().hex}")
    calls: Final = 12

    with rig.arize_never_answering():
        with ThreadPoolExecutor(max_workers=4) as pool:
            for sent in [pool.submit(rig.chat, key) for _ in range(calls)]:
                sent.result()
        dropped: Final = eventually(
            lambda: rig.total(DROPPED, destination="arize", scope="tenant", reason="queue_full"),
            lambda count: count > 0,
            seconds=60,
            return_last_on_timeout=True,
        )

    assert dropped > 0
