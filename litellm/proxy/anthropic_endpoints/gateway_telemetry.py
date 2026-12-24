from __future__ import annotations

import asyncio
import gzip
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypeVar
from urllib.parse import urlsplit

import anyio.to_thread
import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError
from starlette.datastructures import Headers
from starlette.requests import Request
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.constants import MAX_DECOMPRESSED_REQUEST_BODY_SIZE_MB
from litellm.proxy._types import ClaudeCodeGatewayTelemetryDestination, LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.middleware.request_body_decompression_middleware import CODING_ALIASES
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from google.protobuf.internal.containers import RepeatedCompositeFieldContainer
    from google.protobuf.message import Message
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import KeyValue
    from opentelemetry.proto.metrics.v1.metrics_pb2 import Metric

OtlpSignal: TypeAlias = Literal["metrics", "logs", "traces"]
_Encoding: TypeAlias = Literal["protobuf", "json"]
_JsonObject: TypeAlias = Mapping[str, JsonValue]
_Attributes: TypeAlias = "RepeatedCompositeFieldContainer[KeyValue]"
_Export = TypeVar("_Export", bound="Message")

_USER_ID_ATTRIBUTE: Final = "user.id"
_USER_EMAIL_ATTRIBUTE: Final = "user.email"
_USER_GROUPS_ATTRIBUTE: Final = "user.groups"
_IDENTITY_ATTRIBUTE_KEYS: Final = frozenset({_USER_ID_ATTRIBUTE, _USER_EMAIL_ATTRIBUTE, _USER_GROUPS_ATTRIBUTE})
_MAX_DECOMPRESSED_EXPORT_BYTES: Final = int(MAX_DECOMPRESSED_REQUEST_BODY_SIZE_MB * 1024 * 1024)
_FORWARD_TIMEOUT_SECONDS: Final = 5.0
_SECRET_REFERENCE_PREFIX: Final = "os.environ/"
_GZIP: Final = "gzip"
_ENCODINGS: Final[Mapping[str, _Encoding]] = MappingProxyType(
    {"application/x-protobuf": "protobuf", "application/json": "json"}
)
_JSON: Final = TypeAdapter[JsonValue](JsonValue)
_ATTRIBUTES: Final = "attributes"
_RESOURCE: Final = "resource"
_METRIC_KINDS: Final = frozenset(
    {"sum", "gauge", "histogram", "exponentialHistogram", "exponential_histogram", "summary"}
)
_DATA_POINTS: Final = frozenset({"dataPoints", "data_points"})


class LookupGatewayUser(Protocol):
    async def __call__(self, user_id: str) -> LiteLLM_UserTable | None: ...


class PostOtlpExport(Protocol):
    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> int: ...


@dataclass(frozen=True, slots=True)
class _GatewayIdentity:
    user_id: str | None
    user_email: str | None
    user_groups: str | None

    @property
    def attributes(self) -> tuple[tuple[str, str], ...]:
        named: Final = (
            (_USER_ID_ATTRIBUTE, self.user_id),
            (_USER_EMAIL_ATTRIBUTE, self.user_email),
            (_USER_GROUPS_ATTRIBUTE, self.user_groups),
        )
        return tuple((key, value) for key, value in named if value)


@dataclass(frozen=True, slots=True)
class _Dropped:
    reason: str


@dataclass(frozen=True, slots=True)
class _ExportFormat:
    content_type: str
    encoding: _Encoding
    gzipped: bool

    @property
    def headers(self) -> Mapping[str, str]:
        return MappingProxyType(
            {"Content-Type": self.content_type, **({"Content-Encoding": _GZIP} if self.gzipped else {})}
        )


@dataclass(frozen=True, slots=True)
class _JsonPath:
    resources: frozenset[str]
    scopes: frozenset[str]
    records: frozenset[str]
    stamp_record: Callable[[_JsonObject, Sequence[JsonValue]], JsonValue]


async def _resolve_gateway_identity(auth: UserAPIKeyAuth, lookup_user: LookupGatewayUser) -> _GatewayIdentity:
    user: Final = None if auth.user_id is None else await lookup_user(auth.user_id)
    return _GatewayIdentity(
        user_id=auth.user_id,
        user_email=auth.user_email or (None if user is None else user.user_email),
        user_groups=auth.team_id if user is None else ",".join(user.teams),
    )


def _export_format(headers: Headers) -> _ExportFormat | _Dropped:
    content_type: Final = headers.get("content-type", "")
    encoding: Final = _ENCODINGS.get(content_type.partition(";")[0].strip().lower())
    if encoding is None:
        return _Dropped(f"its content type {content_type!r} is neither OTLP protobuf nor OTLP JSON")
    named_coding: Final = ",".join(headers.getlist("content-encoding")).strip().lower()
    coding: Final = CODING_ALIASES.get(named_coding, named_coding)
    if coding not in ("", _GZIP):
        return _Dropped(f"its content encoding {named_coding!r} is not gzip")
    return _ExportFormat(content_type=content_type, encoding=encoding, gzipped=coding == _GZIP)


def _gunzipped(body: bytes, max_bytes: int) -> bytes | _Dropped:
    decompressor: Final = zlib.decompressobj(wbits=31)
    try:
        plain: Final = decompressor.decompress(body, max_bytes + 1)
    except zlib.error as err:
        return _Dropped(f"its gzip body does not decompress: {err}")
    if len(plain) > max_bytes:
        return _Dropped(f"its gzip body decompresses past {max_bytes} bytes")
    if not decompressor.eof or decompressor.unused_data:
        return _Dropped("its gzip body is truncated or carries data after the gzip stream")
    return plain


def _restamp(attributes: _Attributes, stamps: Sequence[KeyValue]) -> None:
    stale: Final = tuple(
        index for index, attribute in enumerate(attributes) if attribute.key in _IDENTITY_ATTRIBUTE_KEYS
    )
    for index in reversed(stale):
        attributes.pop(index)
    attributes.extend(stamps)


def _restamped(
    export: _Export, attribute_lists: Callable[[_Export], Iterator[_Attributes]], stamps: Sequence[KeyValue]
) -> bytes:
    for attributes in attribute_lists(export):
        _restamp(attributes, stamps)
    return export.SerializeToString()


def _log_attribute_lists(export: ExportLogsServiceRequest) -> Iterator[_Attributes]:
    for resource_logs in export.resource_logs:
        yield resource_logs.resource.attributes
        for scope_logs in resource_logs.scope_logs:
            yield from (record.attributes for record in scope_logs.log_records)


def _span_attribute_lists(export: ExportTraceServiceRequest) -> Iterator[_Attributes]:
    for resource_spans in export.resource_spans:
        yield resource_spans.resource.attributes
        for scope_spans in resource_spans.scope_spans:
            yield from (span.attributes for span in scope_spans.spans)


def _metric_attribute_lists(export: ExportMetricsServiceRequest) -> Iterator[_Attributes]:
    for resource_metrics in export.resource_metrics:
        yield resource_metrics.resource.attributes
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                yield from _data_point_attribute_lists(metric)


def _data_point_attribute_lists(metric: Metric) -> Iterator[_Attributes]:
    match metric.WhichOneof("data"):
        case "sum":
            yield from (point.attributes for point in metric.sum.data_points)
        case "gauge":
            yield from (point.attributes for point in metric.gauge.data_points)
        case "histogram":
            yield from (point.attributes for point in metric.histogram.data_points)
        case "exponential_histogram":
            yield from (point.attributes for point in metric.exponential_histogram.data_points)
        case "summary":
            yield from (point.attributes for point in metric.summary.data_points)
        case None:
            return


def _stamped_protobuf(signal: OtlpSignal, body: bytes, identity: _GatewayIdentity) -> bytes | _Dropped:
    from google.protobuf.message import DecodeError
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

    stamps: Final = tuple(KeyValue(key=key, value=AnyValue(string_value=value)) for key, value in identity.attributes)
    try:
        match signal:
            case "logs":
                return _restamped(ExportLogsServiceRequest.FromString(body), _log_attribute_lists, stamps)
            case "metrics":
                return _restamped(ExportMetricsServiceRequest.FromString(body), _metric_attribute_lists, stamps)
            case "traces":
                return _restamped(ExportTraceServiceRequest.FromString(body), _span_attribute_lists, stamps)
            case _:
                assert_never(signal)
    except DecodeError as err:
        return _Dropped(f"its protobuf body does not parse: {err}")


def _is_identity_attribute(attribute: JsonValue) -> bool:
    return isinstance(attribute, dict) and attribute.get("key") in _IDENTITY_ATTRIBUTE_KEYS


def _json_stamp(key: str, value: str) -> JsonValue:
    return {"key": key, "value": {"stringValue": value}}


def _with_identity(node: _JsonObject, stamps: Sequence[JsonValue]) -> JsonValue:
    current: Final = node.get(_ATTRIBUTES)
    kept: Final = (
        tuple(attribute for attribute in current if not _is_identity_attribute(attribute))
        if isinstance(current, list)
        else ()
    )
    return {**node, _ATTRIBUTES: [*kept, *stamps]}


def _mapped_objects(value: JsonValue, transform: Callable[[_JsonObject], JsonValue]) -> JsonValue:
    if not isinstance(value, list):
        return value
    return [transform(item) if isinstance(item, dict) else item for item in value]


def _with_each(node: _JsonObject, names: frozenset[str], transform: Callable[[_JsonObject], JsonValue]) -> JsonValue:
    return {key: _mapped_objects(value, transform) if key in names else value for key, value in node.items()}


def _stamped_metric_data(data: JsonValue, stamps: Sequence[JsonValue]) -> JsonValue:
    if not isinstance(data, dict):
        return data
    return _with_each(data, _DATA_POINTS, lambda point: _with_identity(point, stamps))


def _stamped_json_metric(metric: _JsonObject, stamps: Sequence[JsonValue]) -> JsonValue:
    return {
        key: _stamped_metric_data(value, stamps) if key in _METRIC_KINDS else value for key, value in metric.items()
    }


_JSON_PATHS: Final[Mapping[OtlpSignal, _JsonPath]] = MappingProxyType(
    {
        "logs": _JsonPath(
            resources=frozenset({"resourceLogs", "resource_logs"}),
            scopes=frozenset({"scopeLogs", "scope_logs"}),
            records=frozenset({"logRecords", "log_records"}),
            stamp_record=_with_identity,
        ),
        "metrics": _JsonPath(
            resources=frozenset({"resourceMetrics", "resource_metrics"}),
            scopes=frozenset({"scopeMetrics", "scope_metrics"}),
            records=frozenset({"metrics"}),
            stamp_record=_stamped_json_metric,
        ),
        "traces": _JsonPath(
            resources=frozenset({"resourceSpans", "resource_spans"}),
            scopes=frozenset({"scopeSpans", "scope_spans"}),
            records=frozenset({"spans"}),
            stamp_record=_with_identity,
        ),
    }
)


def _stamped_json_resource_block(block: _JsonObject, path: _JsonPath, stamps: Sequence[JsonValue]) -> JsonValue:
    resource: Final = block.get(_RESOURCE)
    with_resource: Final = {**block, _RESOURCE: _with_identity(resource if isinstance(resource, dict) else {}, stamps)}
    return _with_each(
        with_resource,
        path.scopes,
        lambda scope: _with_each(scope, path.records, lambda record: path.stamp_record(record, stamps)),
    )


def _stamped_json(signal: OtlpSignal, body: bytes, identity: _GatewayIdentity) -> bytes | _Dropped:
    try:
        export: Final = _JSON.validate_json(body)
    except ValidationError:
        return _Dropped("its body is not JSON")
    if not isinstance(export, dict):
        return _Dropped("its body is not an OTLP JSON object")
    path: Final = _JSON_PATHS[signal]
    stamps: Final = tuple(_json_stamp(key, value) for key, value in identity.attributes)
    stamped: Final = _with_each(export, path.resources, lambda block: _stamped_json_resource_block(block, path, stamps))
    return _JSON.dump_json(stamped)


def _stamped_body(
    signal: OtlpSignal,
    export_format: _ExportFormat,
    body: bytes,
    identity: _GatewayIdentity,
    max_decompressed_bytes: int,
) -> bytes | _Dropped:
    plain: Final = _gunzipped(body, max_decompressed_bytes) if export_format.gzipped else body
    if isinstance(plain, _Dropped):
        return plain
    stamped: Final = (
        _stamped_protobuf(signal, plain, identity)
        if export_format.encoding == "protobuf"
        else _stamped_json(signal, plain, identity)
    )
    if isinstance(stamped, _Dropped) or not export_format.gzipped:
        return stamped
    return gzip.compress(stamped)


def _sends(destination: ClaudeCodeGatewayTelemetryDestination, signal: OtlpSignal) -> bool:
    match signal:
        case "metrics":
            return destination.metrics
        case "logs":
            return destination.logs
        case "traces":
            return destination.traces
        case _:
            assert_never(signal)


def _resolved_header(value: str) -> str | None:
    return get_secret_str(value) if value.startswith(_SECRET_REFERENCE_PREFIX) else value


def _resolved_headers(headers: Mapping[str, str]) -> Mapping[str, str] | _Dropped:
    resolved: Final = {name: _resolved_header(value) for name, value in headers.items()}
    unset: Final = tuple(name for name, value in resolved.items() if value is None)
    if unset:
        return _Dropped(f"the secret behind its {', '.join(unset)} header is not set")
    return MappingProxyType({name: value for name, value in resolved.items() if value is not None})


def _without_userinfo(url: str) -> str:
    parts: Final = urlsplit(url)
    return parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()


@dataclass(frozen=True, slots=True)
class OtlpRelay:
    destinations: tuple[ClaudeCodeGatewayTelemetryDestination, ...]
    lookup_user: LookupGatewayUser
    post: PostOtlpExport
    max_decompressed_bytes: int = _MAX_DECOMPRESSED_EXPORT_BYTES

    async def forward(self, signal: OtlpSignal, request: Request, auth: UserAPIKeyAuth) -> None:
        targets: Final = tuple(destination for destination in self.destinations if _sends(destination, signal))
        if not targets:
            return
        export_format: Final = _export_format(request.headers)
        if isinstance(export_format, _Dropped):
            verbose_proxy_logger.warning("Claude Code gateway dropped a %s export: %s", signal, export_format.reason)
            return
        body: Final = await request.body()
        identity: Final = await _resolve_gateway_identity(auth, self.lookup_user)
        stamped: Final = await anyio.to_thread.run_sync(
            _stamped_body, signal, export_format, body, identity, self.max_decompressed_bytes
        )
        if isinstance(stamped, _Dropped):
            verbose_proxy_logger.warning("Claude Code gateway dropped a %s export: %s", signal, stamped.reason)
            return
        await asyncio.gather(
            *(self._send(signal, destination, stamped, export_format.headers) for destination in targets)
        )

    async def _send(
        self,
        signal: OtlpSignal,
        destination: ClaudeCodeGatewayTelemetryDestination,
        body: bytes,
        content_headers: Mapping[str, str],
    ) -> None:
        url: Final = f"{destination.url.rstrip('/')}/v1/{signal}"
        try:
            outcome: Final = await self._post(url, destination.headers, body, content_headers)
        except Exception as err:  # noqa: BLE001  # any secret or transport failure only costs this destination its copy
            verbose_proxy_logger.warning(
                "Claude Code gateway could not forward a %s export to %s: %s: %s",
                signal,
                _without_userinfo(url),
                type(err).__name__,
                err,
            )
            return
        if isinstance(outcome, _Dropped):
            verbose_proxy_logger.warning(
                "Claude Code gateway skipped forwarding a %s export to %s: %s",
                signal,
                _without_userinfo(url),
                outcome.reason,
            )
            return
        if not 200 <= outcome < 300:
            verbose_proxy_logger.warning(
                "Claude Code gateway forwarded a %s export to %s, which answered %s",
                signal,
                _without_userinfo(url),
                outcome,
            )

    async def _post(
        self, url: str, destination_headers: Mapping[str, str], body: bytes, content_headers: Mapping[str, str]
    ) -> int | _Dropped:
        headers: Final = _resolved_headers(destination_headers)
        if isinstance(headers, _Dropped):
            return headers
        return await self.post(url, body, MappingProxyType({**headers, **content_headers}))


async def read_gateway_user(user_id: str) -> LiteLLM_UserTable | None:
    from litellm.proxy.auth.auth_checks import get_user_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    try:
        return await get_user_object(
            user_id=user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as err:  # noqa: BLE001  # a missing row, no database, or a driver error leaves the teams unknown
        verbose_proxy_logger.debug("Claude Code gateway telemetry could not read user %s: %s", user_id, err)
        return None


async def post_otlp_export(url: str, body: bytes, headers: Mapping[str, str]) -> int:
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
    try:
        response: Final = await client.post(url, content=body, headers=headers, timeout=_FORWARD_TIMEOUT_SECONDS)
    except httpx.HTTPStatusError as err:
        return err.response.status_code
    return response.status_code
