import gzip
import json
import secrets
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final

import pytest
from google.protobuf.message import Message
from google.protobuf.unknown_fields import UnknownFieldSet
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, InstrumentationScope, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs
from opentelemetry.proto.metrics.v1.metrics_pb2 import (
    Exemplar,
    ExponentialHistogram,
    ExponentialHistogramDataPoint,
    Gauge,
    Histogram,
    HistogramDataPoint,
    Metric,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
    Sum,
    Summary,
    SummaryDataPoint,
)
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status
from starlette.requests import Request
from starlette.types import Message as AsgiMessage

from litellm.proxy._types import ClaudeCodeGatewayTelemetryDestination, LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.gateway_telemetry import OtlpRelay, OtlpSignal

_COLLECTOR_AUTH: Final = " ".join(("Bearer", secrets.token_hex(8)))
_DOWN_COLLECTOR_AUTH: Final = " ".join(("Bearer", secrets.token_hex(8)))
_TRACE_ID: Final = bytes(range(16))
_SPAN_ID: Final = bytes(range(8, 16))
_HEX_TRACE_ID: Final = _TRACE_ID.hex()
_HEX_SPAN_ID: Final = _SPAN_ID.hex()
_SCOPE: Final = InstrumentationScope(name="com.anthropic.claude_code", version="2.1.0")
_SIGNED_IN: Final = UserAPIKeyAuth(user_id="user-123", team_id="team-a")
_USER_ROW: Final = LiteLLM_UserTable(user_id="user-123", user_email="dev@example.com", teams=["team-a", "team-b"])
_PROTOBUF: Final = "application/x-protobuf"
_JSON: Final = "application/json"


def _attribute(key: str, value: str) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(string_value=value))


_CLIENT_ATTRIBUTES: Final = (
    _attribute("event.name", "tool_decision"),
    _attribute("user.id", "anonymous-installation-hash"),
    _attribute("session.id", "session-1"),
    _attribute("user.email", "someone-else@example.com"),
    _attribute("decision", "accept"),
)
_KEPT_ATTRIBUTES: Final = (
    _attribute("event.name", "tool_decision"),
    _attribute("session.id", "session-1"),
    _attribute("decision", "accept"),
)
_GATEWAY_ATTRIBUTES: Final = (
    _attribute("user.id", "user-123"),
    _attribute("user.email", "dev@example.com"),
    _attribute("user.groups", "team-a,team-b"),
)
_STAMPED_ATTRIBUTES: Final = (*_KEPT_ATTRIBUTES, *_GATEWAY_ATTRIBUTES)


def _log_record(attributes: Sequence[KeyValue], time_unix_nano: int) -> LogRecord:
    return LogRecord(
        time_unix_nano=time_unix_nano,
        observed_time_unix_nano=time_unix_nano + 1,
        severity_number=9,
        severity_text="INFO",
        body=AnyValue(string_value="claude_code.tool_decision"),
        attributes=attributes,
        trace_id=_TRACE_ID,
        span_id=_SPAN_ID,
        event_name="claude_code.tool_decision",
    )


def _logs(resource: Sequence[KeyValue], records: Sequence[KeyValue]) -> Message:
    return ExportLogsServiceRequest(
        resource_logs=[
            ResourceLogs(
                resource=Resource(attributes=resource, dropped_attributes_count=2),
                schema_url="https://opentelemetry.io/schemas/1.26.0",
                scope_logs=[ScopeLogs(scope=_SCOPE, log_records=[_log_record(records, 10), _log_record(records, 20)])],
            ),
            ResourceLogs(
                resource=Resource(attributes=resource),
                scope_logs=[ScopeLogs(log_records=[_log_record(records, 30)])],
            ),
        ]
    )


def _number_point(attributes: Sequence[KeyValue], value: int) -> NumberDataPoint:
    return NumberDataPoint(
        attributes=attributes,
        start_time_unix_nano=1,
        time_unix_nano=2,
        as_int=value,
        exemplars=[Exemplar(as_double=0.5, trace_id=_TRACE_ID, span_id=_SPAN_ID, time_unix_nano=2)],
    )


def _metrics(resource: Sequence[KeyValue], points: Sequence[KeyValue]) -> Message:
    return ExportMetricsServiceRequest(
        resource_metrics=[
            ResourceMetrics(
                resource=Resource(attributes=resource),
                scope_metrics=[
                    ScopeMetrics(
                        scope=_SCOPE,
                        metrics=[
                            Metric(
                                name="claude_code.token.usage",
                                unit="tokens",
                                sum=Sum(
                                    data_points=[_number_point(points, 7), _number_point(points, -3)],
                                    aggregation_temporality=1,
                                    is_monotonic=True,
                                ),
                            ),
                            Metric(
                                name="claude_code.active_sessions",
                                gauge=Gauge(data_points=[_number_point(points, 1)]),
                            ),
                            Metric(
                                name="claude_code.request.latency",
                                histogram=Histogram(
                                    data_points=[
                                        HistogramDataPoint(
                                            attributes=points,
                                            count=3,
                                            sum=12.5,
                                            bucket_counts=[1, 2],
                                            explicit_bounds=[5.0],
                                            min=0.0,
                                            max=9.0,
                                        )
                                    ],
                                    aggregation_temporality=2,
                                ),
                            ),
                            Metric(
                                name="claude_code.response.size",
                                exponential_histogram=ExponentialHistogram(
                                    data_points=[
                                        ExponentialHistogramDataPoint(
                                            attributes=points,
                                            count=2,
                                            scale=-2,
                                            zero_count=1,
                                            positive=ExponentialHistogramDataPoint.Buckets(
                                                offset=-1, bucket_counts=[1]
                                            ),
                                        )
                                    ]
                                ),
                            ),
                            Metric(
                                name="claude_code.cost.quantiles",
                                summary=Summary(
                                    data_points=[
                                        SummaryDataPoint(
                                            attributes=points,
                                            count=4,
                                            sum=1.25,
                                            quantile_values=[SummaryDataPoint.ValueAtQuantile(quantile=0.5, value=0.3)],
                                        )
                                    ]
                                ),
                            ),
                        ],
                    )
                ],
            )
        ]
    )


def _traces(resource: Sequence[KeyValue], spans: Sequence[KeyValue]) -> Message:
    return ExportTraceServiceRequest(
        resource_spans=[
            ResourceSpans(
                resource=Resource(attributes=resource),
                scope_spans=[
                    ScopeSpans(
                        scope=_SCOPE,
                        spans=[
                            Span(
                                trace_id=_TRACE_ID,
                                span_id=_SPAN_ID,
                                name="claude_code.tool",
                                kind=Span.SPAN_KIND_INTERNAL,
                                start_time_unix_nano=1,
                                end_time_unix_nano=5,
                                attributes=spans,
                                events=[Span.Event(name="tool.result", attributes=[_attribute("tool", "Bash")])],
                                links=[Span.Link(trace_id=_TRACE_ID, span_id=_SPAN_ID, flags=1)],
                                status=Status(code=Status.STATUS_CODE_OK),
                            ),
                            Span(trace_id=_TRACE_ID, span_id=bytes(8), parent_span_id=_SPAN_ID, attributes=spans),
                        ],
                    )
                ],
            )
        ]
    )


_Build = Callable[[Sequence[KeyValue], Sequence[KeyValue]], Message]
_BUILDERS: Final[Mapping[OtlpSignal, _Build]] = MappingProxyType(
    {"logs": _logs, "metrics": _metrics, "traces": _traces}
)
_EXPORT_TYPES: Final[Mapping[OtlpSignal, type[Message]]] = MappingProxyType(
    {"logs": ExportLogsServiceRequest, "metrics": ExportMetricsServiceRequest, "traces": ExportTraceServiceRequest}
)


class _ExportBody:
    def __init__(self, data: bytes) -> None:
        self.data: Final = data
        self.reads = 0

    async def receive(self) -> AsgiMessage:
        self.reads += 1
        return {"type": "http.request", "body": self.data, "more_body": False}


def _request(body: _ExportBody, content_type: str, content_encoding: str | None = None) -> Request:
    headers: Final = (
        (b"content-type", content_type.encode()),
        *(() if content_encoding is None else ((b"content-encoding", content_encoding.encode()),)),
    )
    return Request(
        {"type": "http", "method": "POST", "path": "/claude_code_gateway/v1/logs", "headers": list(headers)},
        body.receive,
    )


class _Collectors:
    def __init__(self, statuses: Mapping[str, int] = MappingProxyType({})) -> None:
        self.statuses: Final = statuses
        self.received: tuple[tuple[str, bytes, Mapping[str, str]], ...] = ()

    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> int:
        self.received = (*self.received, (url, body, MappingProxyType(dict(headers))))
        status: Final = self.statuses.get(url, 200)
        if status < 0:
            raise ConnectionError(f"connection to {url} refused")
        return status

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(url for url, _, _ in self.received)

    def body_for(self, url: str) -> bytes:
        return next(body for sent_url, body, _ in self.received if sent_url == url)

    def headers_for(self, url: str) -> Mapping[str, str]:
        return next(headers for sent_url, _, headers in self.received if sent_url == url)


class _Users:
    def __init__(self, row: LiteLLM_UserTable | None = _USER_ROW) -> None:
        self.row: Final = row
        self.looked_up: tuple[str, ...] = ()

    async def __call__(self, user_id: str) -> LiteLLM_UserTable | None:
        self.looked_up = (*self.looked_up, user_id)
        return self.row


def _destination(
    url: str = "https://collector.example.com", *, metrics: bool = True, logs: bool = False, traces: bool = False
) -> ClaudeCodeGatewayTelemetryDestination:
    return ClaudeCodeGatewayTelemetryDestination(url=url, metrics=metrics, logs=logs, traces=traces)


def _all_signals(url: str = "https://collector.example.com") -> ClaudeCodeGatewayTelemetryDestination:
    return _destination(url, metrics=True, logs=True, traces=True)


def _relay(
    destinations: Sequence[ClaudeCodeGatewayTelemetryDestination],
    collectors: _Collectors,
    users: _Users | None = None,
    max_decompressed_bytes: int = 1024 * 1024,
) -> OtlpRelay:
    return OtlpRelay(
        destinations=tuple(destinations),
        lookup_user=users or _Users(),
        post=collectors,
        max_decompressed_bytes=max_decompressed_bytes,
    )


def _resource_attributes(body: bytes) -> tuple[KeyValue, ...]:
    return tuple(ExportLogsServiceRequest.FromString(body).resource_logs[0].resource.attributes)


@pytest.mark.parametrize("signal", ["metrics", "logs", "traces"])
async def test_a_protobuf_export_is_forwarded_as_the_same_message_with_the_gateway_identity_stamped(signal: OtlpSignal):
    build: Final = _BUILDERS[signal]
    collectors: Final = _Collectors()
    body: Final = _ExportBody(build(_CLIENT_ATTRIBUTES, _CLIENT_ATTRIBUTES).SerializeToString())

    await _relay([_all_signals()], collectors).forward(signal, _request(body, _PROTOBUF), _SIGNED_IN)

    url: Final = f"https://collector.example.com/v1/{signal}"
    assert collectors.urls == (url,)
    assert _EXPORT_TYPES[signal].FromString(collectors.body_for(url)) == build(_STAMPED_ATTRIBUTES, _STAMPED_ATTRIBUTES)
    assert collectors.headers_for(url) == {"Content-Type": _PROTOBUF}


async def test_a_resource_block_without_a_resource_gets_one_carrying_the_gateway_identity():
    collectors: Final = _Collectors()
    export: Final = ExportLogsServiceRequest(
        resource_logs=[ResourceLogs(scope_logs=[ScopeLogs(log_records=[_log_record((), 1)])])]
    )

    await _relay([_destination(logs=True)], collectors).forward(
        "logs", _request(_ExportBody(export.SerializeToString()), _PROTOBUF), _SIGNED_IN
    )

    forwarded: Final = ExportLogsServiceRequest.FromString(collectors.body_for("https://collector.example.com/v1/logs"))
    assert tuple(forwarded.resource_logs[0].resource.attributes) == _GATEWAY_ATTRIBUTES
    assert tuple(forwarded.resource_logs[0].scope_logs[0].log_records[0].attributes) == _GATEWAY_ATTRIBUTES


async def test_protobuf_fields_from_a_newer_otlp_version_are_forwarded_untouched():
    collectors: Final = _Collectors()
    field_two_the_request_does_not_define: Final = KeyValue(value=AnyValue(string_value="newer")).SerializeToString()
    export: Final = _logs(_CLIENT_ATTRIBUTES, _CLIENT_ATTRIBUTES).SerializeToString()

    await _relay([_destination(logs=True)], collectors).forward(
        "logs", _request(_ExportBody(export + field_two_the_request_does_not_define), _PROTOBUF), _SIGNED_IN
    )

    forwarded: Final = ExportLogsServiceRequest.FromString(collectors.body_for("https://collector.example.com/v1/logs"))
    assert [(field.field_number, field.data) for field in UnknownFieldSet(forwarded)] == [
        (2, AnyValue(string_value="newer").SerializeToString())
    ]
    assert forwarded == ExportLogsServiceRequest.FromString(
        _logs(_STAMPED_ATTRIBUTES, _STAMPED_ATTRIBUTES).SerializeToString() + field_two_the_request_does_not_define
    )


@pytest.mark.parametrize(
    ("caller", "row", "expected_lookups", "expected"),
    [
        pytest.param(
            UserAPIKeyAuth(user_id="user-123", team_id="team-a"),
            _USER_ROW,
            ("user-123",),
            _GATEWAY_ATTRIBUTES,
            id="user_row_fills_email_and_teams",
        ),
        pytest.param(
            UserAPIKeyAuth(user_id="user-123", user_email="session@example.com"),
            _USER_ROW,
            ("user-123",),
            (
                _attribute("user.id", "user-123"),
                _attribute("user.email", "session@example.com"),
                _attribute("user.groups", "team-a,team-b"),
            ),
            id="session_email_wins_over_the_row",
        ),
        pytest.param(
            UserAPIKeyAuth(user_id="user-123", team_id="team-a"),
            None,
            ("user-123",),
            (_attribute("user.id", "user-123"), _attribute("user.groups", "team-a")),
            id="unreadable_row_falls_back_to_the_session_team",
        ),
        pytest.param(
            UserAPIKeyAuth(team_id="team-a"),
            _USER_ROW,
            (),
            (_attribute("user.groups", "team-a"),),
            id="team_key_has_no_user",
        ),
        pytest.param(
            UserAPIKeyAuth(user_id="user-123", team_id="team-a"),
            LiteLLM_UserTable(user_id="user-123", teams=[]),
            ("user-123",),
            (_attribute("user.id", "user-123"),),
            id="user_in_no_team",
        ),
    ],
)
async def test_the_gateway_replaces_every_client_identity_attribute_with_what_it_knows(
    caller: UserAPIKeyAuth,
    row: LiteLLM_UserTable | None,
    expected_lookups: tuple[str, ...],
    expected: tuple[KeyValue, ...],
):
    collectors: Final = _Collectors()
    users: Final = _Users(row)
    body: Final = _ExportBody(_logs(_CLIENT_ATTRIBUTES, _CLIENT_ATTRIBUTES).SerializeToString())

    await _relay([_destination(logs=True)], collectors, users).forward("logs", _request(body, _PROTOBUF), caller)

    assert users.looked_up == expected_lookups
    forwarded: Final = collectors.body_for("https://collector.example.com/v1/logs")
    assert _resource_attributes(forwarded) == (*_KEPT_ATTRIBUTES, *expected)
    assert ExportLogsServiceRequest.FromString(forwarded) == _logs(
        (*_KEPT_ATTRIBUTES, *expected), (*_KEPT_ATTRIBUTES, *expected)
    )


def _json_attribute(key: str, value: str) -> Mapping[str, object]:
    return {"key": key, "value": {"stringValue": value}}


_JSON_GATEWAY_ATTRIBUTES: Final = (
    _json_attribute("user.id", "user-123"),
    _json_attribute("user.email", "dev@example.com"),
    _json_attribute("user.groups", "team-a,team-b"),
)


def _json_logs(resource_logs: str, scope_logs: str, log_records: str, attributes: Sequence[object]) -> bytes:
    return json.dumps(
        {
            resource_logs: [
                {
                    "resource": {"attributes": list(attributes), "droppedAttributesCount": 0},
                    scope_logs: [
                        {
                            "scope": {"name": "com.anthropic.claude_code"},
                            log_records: [
                                {
                                    "timeUnixNano": "1700000000000000000",
                                    "severityNumber": 9,
                                    "body": {"stringValue": "claude_code.tool_decision"},
                                    "attributes": list(attributes),
                                    "traceId": _HEX_TRACE_ID,
                                    "spanId": _HEX_SPAN_ID,
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    ).encode()


@pytest.mark.parametrize(
    ("resource_logs", "scope_logs", "log_records"),
    [("resourceLogs", "scopeLogs", "logRecords"), ("resource_logs", "scope_logs", "log_records")],
    ids=["lower_camel_case", "snake_case"],
)
async def test_a_json_export_is_forwarded_as_json_with_its_hex_ids_and_the_gateway_identity(
    resource_logs: str, scope_logs: str, log_records: str
):
    collectors: Final = _Collectors()
    client: Final = (
        _json_attribute("event.name", "tool_decision"),
        _json_attribute("user.id", "anonymous-installation-hash"),
        _json_attribute("session.id", "session-1"),
    )
    body: Final = _ExportBody(_json_logs(resource_logs, scope_logs, log_records, client))

    await _relay([_destination(logs=True)], collectors).forward(
        "logs", _request(body, "application/json; charset=utf-8"), _SIGNED_IN
    )

    url: Final = "https://collector.example.com/v1/logs"
    expected: Final = (client[0], client[2], *_JSON_GATEWAY_ATTRIBUTES)
    assert json.loads(collectors.body_for(url)) == json.loads(
        _json_logs(resource_logs, scope_logs, log_records, expected)
    )
    assert collectors.headers_for(url) == {"Content-Type": "application/json; charset=utf-8"}


async def test_every_metric_kind_in_a_json_export_gets_the_gateway_identity():
    collectors: Final = _Collectors()
    point: Final = {"attributes": [_json_attribute("user.email", "spoof@example.com")], "timeUnixNano": "2"}
    kinds: Final = ("sum", "gauge", "histogram", "exponentialHistogram", "summary")
    export: Final = {
        "resourceMetrics": [
            {"scopeMetrics": [{"metrics": [{"name": kind, kind: {"dataPoints": [point, point]}} for kind in kinds]}]}
        ]
    }

    await _relay([_destination()], collectors).forward(
        "metrics", _request(_ExportBody(json.dumps(export).encode()), _JSON), _SIGNED_IN
    )

    stamped_point: Final = {"attributes": list(_JSON_GATEWAY_ATTRIBUTES), "timeUnixNano": "2"}
    assert json.loads(collectors.body_for("https://collector.example.com/v1/metrics")) == {
        "resourceMetrics": [
            {
                "scopeMetrics": [
                    {
                        "metrics": [
                            {"name": kind, kind: {"dataPoints": [stamped_point, stamped_point]}} for kind in kinds
                        ]
                    }
                ],
                "resource": {"attributes": list(_JSON_GATEWAY_ATTRIBUTES)},
            }
        ]
    }


_TRACES_URL: Final = "https://collector.example.com/v1/traces"


@pytest.mark.parametrize("content_encoding", ["gzip", "x-gzip", "GZIP"])
async def test_a_gzip_protobuf_export_is_forwarded_gzip_compressed(content_encoding: str):
    collectors: Final = _Collectors()
    plain: Final = _traces(_CLIENT_ATTRIBUTES, _CLIENT_ATTRIBUTES).SerializeToString()

    await _relay([_destination(traces=True)], collectors).forward(
        "traces", _request(_ExportBody(gzip.compress(plain)), _PROTOBUF, content_encoding), _SIGNED_IN
    )

    assert collectors.headers_for(_TRACES_URL) == {"Content-Type": _PROTOBUF, "Content-Encoding": "gzip"}
    assert ExportTraceServiceRequest.FromString(gzip.decompress(collectors.body_for(_TRACES_URL))) == _traces(
        _STAMPED_ATTRIBUTES, _STAMPED_ATTRIBUTES
    )


async def test_a_gzip_json_export_is_forwarded_gzip_compressed():
    collectors: Final = _Collectors()
    plain: Final = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": _HEX_TRACE_ID}]}]}]})

    await _relay([_destination(traces=True)], collectors).forward(
        "traces", _request(_ExportBody(gzip.compress(plain.encode())), _JSON, "gzip"), _SIGNED_IN
    )

    assert collectors.headers_for(_TRACES_URL) == {"Content-Type": _JSON, "Content-Encoding": "gzip"}
    assert json.loads(gzip.decompress(collectors.body_for(_TRACES_URL))) == {
        "resourceSpans": [
            {
                "scopeSpans": [{"spans": [{"traceId": _HEX_TRACE_ID, "attributes": list(_JSON_GATEWAY_ATTRIBUTES)}]}],
                "resource": {"attributes": list(_JSON_GATEWAY_ATTRIBUTES)},
            }
        ]
    }


@pytest.mark.parametrize(
    ("body", "content_type", "content_encoding", "reason"),
    [
        pytest.param(b"\x0a\x05hello\x12\x03{{{", _PROTOBUF, None, "protobuf body does not parse", id="bad_protobuf"),
        pytest.param(b"{not json", _JSON, None, "body is not JSON", id="bad_json"),
        pytest.param(b"[]", _JSON, None, "not an OTLP JSON object", id="json_array"),
        pytest.param(gzip.compress(b"x" * 2048), _PROTOBUF, "gzip", "decompresses past 1024 bytes", id="over_cap"),
        pytest.param(gzip.compress(b"payload")[:-6], _PROTOBUF, "gzip", "truncated", id="truncated_gzip"),
        pytest.param(b"not gzip at all", _PROTOBUF, "gzip", "does not decompress", id="not_gzip"),
        pytest.param(b"\x28\xb5\x2f\xfd", _PROTOBUF, "zstd", "content encoding 'zstd' is not gzip", id="zstd"),
        pytest.param(b"payload", "text/plain", None, "content type 'text/plain'", id="wrong_content_type"),
    ],
)
async def test_an_export_the_gateway_cannot_read_is_dropped_with_a_warning(
    body: bytes,
    content_type: str,
    content_encoding: str | None,
    reason: str,
    caplog: pytest.LogCaptureFixture,
):
    collectors: Final = _Collectors()

    await _relay([_all_signals()], collectors, max_decompressed_bytes=1024).forward(
        "logs", _request(_ExportBody(body), content_type, content_encoding), _SIGNED_IN
    )

    assert collectors.received == ()
    warnings: Final = tuple(record.getMessage() for record in caplog.records if record.levelname == "WARNING")
    assert any(message.startswith("Claude Code gateway dropped a logs export") for message in warnings)
    assert any(reason in message for message in warnings)


@pytest.mark.parametrize("signal", ["metrics", "logs", "traces"])
async def test_without_a_destination_for_the_signal_nothing_is_read_or_sent(signal: OtlpSignal):
    collectors: Final = _Collectors()
    users: Final = _Users()
    body: Final = _ExportBody(_BUILDERS[signal]((), ()).SerializeToString())
    every_other_signal: Final = _destination(
        metrics=signal != "metrics", logs=signal != "logs", traces=signal != "traces"
    )

    await _relay([every_other_signal], collectors, users).forward(signal, _request(body, _PROTOBUF), _SIGNED_IN)

    assert body.reads == 0
    assert users.looked_up == ()
    assert collectors.received == ()


async def test_only_destinations_that_take_the_signal_get_it_with_their_resolved_headers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LITELLM_TEST_OTLP_COLLECTOR_AUTH", _COLLECTOR_AUTH)
    collectors: Final = _Collectors()
    destinations: Final = (
        ClaudeCodeGatewayTelemetryDestination(
            url="https://security.example.com/otlp/",
            headers={"Authorization": "os.environ/LITELLM_TEST_OTLP_COLLECTOR_AUTH", "X-Tenant": "secops"},
            logs=True,
            metrics=False,
        ),
        _destination("https://metrics-only.example.com"),
        _destination("http://audit.example.com:4318", logs=True),
    )

    await _relay(destinations, collectors).forward(
        "logs", _request(_ExportBody(_logs((), ()).SerializeToString()), _PROTOBUF), _SIGNED_IN
    )

    assert sorted(collectors.urls) == [
        "http://audit.example.com:4318/v1/logs",
        "https://security.example.com/otlp/v1/logs",
    ]
    assert collectors.headers_for("https://security.example.com/otlp/v1/logs") == {
        "Authorization": _COLLECTOR_AUTH,
        "X-Tenant": "secops",
        "Content-Type": _PROTOBUF,
    }
    assert collectors.headers_for("http://audit.example.com:4318/v1/logs") == {"Content-Type": _PROTOBUF}


async def test_a_destination_whose_secret_is_unset_is_skipped_and_the_others_still_get_the_export(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.delenv("LITELLM_TEST_UNSET_OTLP_AUTH", raising=False)
    collectors: Final = _Collectors()
    destinations: Final = (
        ClaudeCodeGatewayTelemetryDestination(
            url="https://security.example.com",
            headers={"Authorization": "os.environ/LITELLM_TEST_UNSET_OTLP_AUTH"},
        ),
        _destination("https://audit.example.com"),
    )

    await _relay(destinations, collectors).forward(
        "metrics", _request(_ExportBody(_metrics((), ()).SerializeToString()), _PROTOBUF), _SIGNED_IN
    )

    assert collectors.urls == ("https://audit.example.com/v1/metrics",)
    assert any(
        "https://security.example.com/v1/metrics" in record.getMessage() and "Authorization" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("failure", "logged"),
    [(503, "which answered 503"), (-1, "ConnectionError: connection to https://down.example.com/v1/logs refused")],
    ids=["error_status", "connection_refused"],
)
async def test_a_failing_destination_is_logged_without_its_headers_and_does_not_stop_the_others(
    failure: int, logged: str, caplog: pytest.LogCaptureFixture
):
    collectors: Final = _Collectors({"https://down.example.com/v1/logs": failure})
    destinations: Final = (
        ClaudeCodeGatewayTelemetryDestination(
            url="https://down.example.com", headers={"Authorization": _DOWN_COLLECTOR_AUTH}, logs=True
        ),
        _destination("https://up.example.com", logs=True),
    )

    await _relay(destinations, collectors).forward(
        "logs", _request(_ExportBody(_logs((), ()).SerializeToString()), _PROTOBUF), _SIGNED_IN
    )

    assert sorted(collectors.urls) == ["https://down.example.com/v1/logs", "https://up.example.com/v1/logs"]
    messages: Final = tuple(record.getMessage() for record in caplog.records if record.levelname == "WARNING")
    assert any("https://down.example.com/v1/logs" in message and logged in message for message in messages)
    assert not any("down-secret" in message for message in messages)
