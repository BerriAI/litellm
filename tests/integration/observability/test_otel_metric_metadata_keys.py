"""OTel v2 metrics carry the request metadata keys an operator lists in ``callback_settings.otel.metric_metadata_keys``,
as ``litellm.metadata.<key>``, on success and on failure, and nothing else the caller sent. A worker keeps a bounded
number of label sets carrying those values and records the rest without the listed keys."""

from __future__ import annotations

import functools
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, held
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
from opentelemetry.proto.metrics.v1.metrics_pb2 import Metric, ResourceMetrics
from pydantic import JsonValue, TypeAdapter

COMPONENT: Final = "litellm.metadata.component"
FLOOD: Final = "litellm.metadata.flood"
TOKEN_USAGE: Final = "gen_ai.client.token.usage"
DURATION: Final = "gen_ai.client.operation.duration"
ERROR_TYPE: Final = "error.type"
KEY_ALIAS: Final = "metadata.user_api_key_alias"
PROXY_WORKERS: Final = 2
PER_WORKER_VALUE_LIMIT: Final = 100
FAIL_PROMPT: Final = "fail this request"
_CONFIG: Final = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True, slots=True)
class Datapoint:
    metric: str
    attributes: Mapping[str, str]


@dataclass(slots=True)
class _Recorded:
    lock: threading.Lock = field(default_factory=threading.Lock)
    datapoints: list[Datapoint] = field(default_factory=list)
    event_traces: list[str] = field(default_factory=list)


def _metric_datapoints(metric: Metric) -> Iterator[Datapoint]:
    for point in (*metric.histogram.data_points, *metric.sum.data_points, *metric.gauge.data_points):
        yield Datapoint(metric.name, {pair.key: pair.value.string_value for pair in point.attributes})


def _resource_datapoints(resource: ResourceMetrics) -> Iterator[Datapoint]:
    for scope in resource.scope_metrics:
        for metric in scope.metrics:
            yield from _metric_datapoints(metric)


def _export_datapoints(export: ExportMetricsServiceRequest) -> Iterator[Datapoint]:
    for resource in export.resource_metrics:
        yield from _resource_datapoints(resource)


def _event_traces(export: ExportLogsServiceRequest) -> Iterator[str]:
    for resource in export.resource_logs:
        for scope in resource.scope_logs:
            yield from (record.trace_id.hex() for record in scope.log_records)


class _MetricsHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: object, recorded: _Recorded, **kwargs: object) -> None:
        self._recorded: Final = recorded
        super().__init__(*args, **kwargs)

    def do_POST(self) -> None:
        body: Final = self.rfile.read(int(self.headers.get("content-length") or 0))
        if self.path.endswith("/v1/metrics"):
            export: Final = ExportMetricsServiceRequest.FromString(body)
            points: Final = tuple(_export_datapoints(export))
            with self._recorded.lock:
                self._recorded.datapoints.extend(points)
        if self.path.endswith("/v1/logs"):
            traces: Final = tuple(_event_traces(ExportLogsServiceRequest.FromString(body)))
            with self._recorded.lock:
                self._recorded.event_traces.extend(traces)
        self.send_response(200)
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


@dataclass(frozen=True, slots=True)
class MetricsSink:
    url: str
    recorded: _Recorded

    def datapoints(self) -> tuple[Datapoint, ...]:
        with self.recorded.lock:
            return tuple(self.recorded.datapoints)

    def event_traces(self) -> frozenset[str]:
        with self.recorded.lock:
            return frozenset(self.recorded.event_traces)


@contextmanager
def metrics_sink() -> Iterator[MetricsSink]:
    recorded: Final = _Recorded()
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_MetricsHandler, recorded=recorded))
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield MetricsSink(url=f"http://127.0.0.1:{server.server_port}", recorded=recorded)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _chat(request: Request) -> Reply:
    if FAIL_PROMPT.encode() in request.body:
        return Reply(status=500, body=b'{"error":{"message":"upstream failed","type":"server_error"}}')
    return Reply(
        body=(
            b'{"id":"chatcmpl-metric-keys","object":"chat.completion","created":1,"model":"gpt-4o-mini",'
            b'"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}}'
        )
    )


def _write_config(directory: Path, sink: MetricsSink, keys: tuple[str, ...]) -> Path:
    config: Final = _CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = _CONFIG.validate_python(config.get("litellm_settings", {}))
    configured: Final = {
        **config,
        "litellm_settings": {**settings, "callbacks": ["otel"]},
        "callback_settings": {
            "otel": {
                "exporter": "http/protobuf",
                "endpoint": sink.url,
                "metric_metadata_keys": list(keys),
            }
        },
    }
    path: Final = directory / f"otel-metric-metadata-keys-{uuid.uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump(configured))
    return path


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: MetricsSink
    upstream: Wire

    def send(self, key: str, model: str, prompt: str, metadata: Mapping[str, JsonValue]) -> int:
        response: Final = self.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "metadata": dict(metadata),
                "num_retries": 0,
            },
            key=key,
        )
        return response.status_code


@contextmanager
def _owned_rig(directory: Path, keys: tuple[str, ...]) -> Iterator[Rig]:
    with (
        wire_server(_chat) as upstream,
        metrics_sink() as sink,
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {
                "LITELLM_OTEL_V2": "1",
                "LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true",
                "LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS": "true",
                "OTEL_BLRP_SCHEDULE_DELAY": "200",
                "OTEL_METRIC_EXPORT_INTERVAL": "1000",
                "NO_PROXY": "127.0.0.1,localhost",
            },
            config=_write_config(directory, sink, keys),
            remove_environment=(
                "OTEL_ENDPOINT",
                "OTEL_EXPORTER",
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
                "LITELLM_OTEL_METRIC_METADATA_KEYS",
            ),
            workers=PROXY_WORKERS,
        ) as owned,
    ):
        yield Rig(owned.gateway, sink, upstream)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _owned_rig(tmp_path_factory.mktemp("otel-metric-metadata-keys"), ("requester_metadata.component",)) as owned:
        yield owned


@pytest.fixture(scope="module")
def flood_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    """A proxy of its own, because the value limit is shared by every listed key of a worker."""
    with _owned_rig(tmp_path_factory.mktemp("otel-metric-metadata-flood"), ("requester_metadata.flood",)) as owned:
        yield owned


def _carrying(points: tuple[Datapoint, ...], marker: str) -> tuple[Datapoint, ...]:
    return tuple(point for point in points if marker in point.attributes.values())


def _metrics_named(points: tuple[Datapoint, ...]) -> frozenset[str]:
    return frozenset(point.metric for point in points)


def test_listed_key_labels_every_metric_and_unlisted_metadata_stays_off(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        marker: Final = uuid.uuid4().hex
        component: Final = f"gateway-{marker}"
        traceparent: Final = f"00-{marker}-{uuid.uuid4().hex[:16]}-01"
        status: Final = rig.send(
            key,
            model,
            "hi",
            {"component": component, "traceparent": traceparent, "unlisted": f"unlisted-{marker}"},
        )
        assert status == 200
        labelled: Final = eventually(
            lambda: _carrying(rig.sink.datapoints(), component),
            lambda found: {TOKEN_USAGE, DURATION} <= _metrics_named(found),
            seconds=40,
        )
        leaked: Final = tuple(
            point
            for point in rig.sink.datapoints()
            if traceparent in point.attributes.values() or f"unlisted-{marker}" in point.attributes.values()
        )

    assert {point.attributes.get(COMPONENT) for point in labelled} == {component}, labelled
    assert leaked == (), leaked


def test_failed_request_duration_carries_the_listed_key(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        component: Final = f"failing-{uuid.uuid4().hex}"
        status: Final = rig.send(key, model, FAIL_PROMPT, {"component": component})
        assert status >= 500
        failed: Final = eventually(
            lambda: tuple(
                point for point in _carrying(rig.sink.datapoints(), component) if ERROR_TYPE in point.attributes
            ),
            lambda found: DURATION in _metrics_named(found),
            seconds=40,
        )

    assert {(point.metric, point.attributes.get(COMPONENT)) for point in failed} == {(DURATION, component)}, failed


def test_request_without_the_key_records_no_label(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        marker: Final = f"alias-{uuid.uuid4().hex}"
        key: Final = scenario.key(key_alias=marker)
        assert rig.send(key, model, "hi", {"other": "value"}) == 200
        unlabelled: Final = eventually(
            lambda: _carrying(rig.sink.datapoints(), marker),
            lambda found: DURATION in _metrics_named(found),
            seconds=40,
        )

    assert [point.attributes.get(COMPONENT) for point in unlabelled] == [None] * len(unlabelled), unlabelled


@pytest.mark.parametrize("name", ["otel", "opentelemetry"])
def test_a_key_that_disabled_the_generic_exporter_records_no_metric_and_no_exception_event(rig: Rig, name: str) -> None:
    assert os.environ.get("LITELLM_LICENSE"), (
        "LITELLM_LICENSE must be set: disabling callbacks is an enterprise feature"
    )
    disabled: Final = f"disabled-{uuid.uuid4().hex}"
    control: Final = f"control-{uuid.uuid4().hex}"
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")

        def failed_trace(key: str) -> str:
            assert rig.send(key, model, "hi", {}) == 200
            trace_id: Final = uuid.uuid4().hex
            response: Final = rig.proxy.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": FAIL_PROMPT}], "num_retries": 0},
                key=key,
                headers={"traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"},
            )
            assert response.status_code >= 500, response.text
            return trace_id

        silent: Final = failed_trace(
            scenario.key(key_alias=disabled, metadata={"litellm_disabled_callbacks": ["s3", name]})
        )
        reported: Final = failed_trace(scenario.key(key_alias=control))
        held(
            lambda: _carrying(rig.sink.datapoints(), control),
            lambda found: {TOKEN_USAGE, DURATION} <= _metrics_named(found)
            and any(ERROR_TYPE in point.attributes for point in found),
            holding=4,
            seconds=60,
        )
        eventually(rig.sink.event_traces, lambda traces: reported in traces, seconds=40)

    assert _carrying(rig.sink.datapoints(), disabled) == ()
    assert silent not in rig.sink.event_traces()


def test_values_past_the_per_worker_limit_are_recorded_without_the_key(flood_rig: Rig) -> None:
    rig: Final = flood_rig
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        alias: Final = f"distinct-{uuid.uuid4().hex}"
        key: Final = scenario.key(key_alias=alias)
        sent: Final = PROXY_WORKERS * PER_WORKER_VALUE_LIMIT + 10
        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses: Final = list(
                pool.map(lambda index: rig.send(key, model, "hi", {"flood": f"{alias}-{index}"}), range(sent))
            )
        assert statuses == [200] * sent
        recorded: Final = eventually(
            lambda: tuple(
                point
                for point in rig.sink.datapoints()
                if point.metric == DURATION and point.attributes.get(KEY_ALIAS) == alias
            ),
            lambda found: None in {point.attributes.get(FLOOD) for point in found},
            seconds=60,
        )

    kept: Final = {point.attributes.get(FLOOD) for point in recorded} - {None}
    assert len(kept) <= PROXY_WORKERS * PER_WORKER_VALUE_LIMIT, len(kept)
    assert kept <= {f"{alias}-{index}" for index in range(sent)}, kept
