from __future__ import annotations

import asyncio
import gzip
import io
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypeVar

import anyio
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
    from opentelemetry.proto.metrics.v1.metrics_pb2 import Exemplar, Metric

OtlpSignal: TypeAlias = Literal["metrics", "logs", "traces"]
_Encoding: TypeAlias = Literal["protobuf", "json"]
_JsonObject: TypeAlias = Mapping[str, JsonValue]
_Attributes: TypeAlias = "RepeatedCompositeFieldContainer[KeyValue]"
_AttributeLevel: TypeAlias = "tuple[RepeatedCompositeFieldContainer[KeyValue], bool]"
_Export = TypeVar("_Export", bound="Message")

_USER_ID_ATTRIBUTE: Final = "user.id"
_USER_EMAIL_ATTRIBUTE: Final = "user.email"
_USER_GROUPS_ATTRIBUTE: Final = "user.groups"
_RESERVED_IDENTITY_PREFIXES: Final = ("user.", "enduser.", "identity.")
_MAX_DECOMPRESSED_EXPORT_BYTES: Final = int(MAX_DECOMPRESSED_REQUEST_BODY_SIZE_MB * 1024 * 1024)
_FORWARD_DEADLINE_SECONDS: Final = 5.0
_SECRET_REFERENCE_PREFIX: Final = "os.environ/"
_GZIP: Final = "gzip"
_MEDIA_TYPES: Final[Mapping[_Encoding, str]] = MappingProxyType(
    {"protobuf": "application/x-protobuf", "json": "application/json"}
)
_ENCODINGS: Final[Mapping[str, _Encoding]] = MappingProxyType(
    {media_type: encoding for encoding, media_type in _MEDIA_TYPES.items()}
)
_LOGGED_HEADER_CHARACTERS: Final = 100
_JSON: Final = TypeAdapter[JsonValue](JsonValue)
_ATTRIBUTES: Final = "attributes"
_RESOURCE: Final = "resource"
_METRIC_KINDS: Final = frozenset(
    {"sum", "gauge", "histogram", "exponentialHistogram", "exponential_histogram", "summary"}
)


class LookupGatewayUser(Protocol):
    async def __call__(self, user_id: str) -> LiteLLM_UserTable | None: ...


class PostOtlpExport(Protocol):
    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> int: ...


class _ExemplifiedPoint(Protocol):
    @property
    def attributes(self) -> RepeatedCompositeFieldContainer[KeyValue]: ...

    @property
    def exemplars(self) -> RepeatedCompositeFieldContainer[Exemplar]: ...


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
    encoding: _Encoding
    gzipped: bool

    @property
    def headers(self) -> Mapping[str, str]:
        return MappingProxyType(
            {"Content-Type": _MEDIA_TYPES[self.encoding], **({"Content-Encoding": _GZIP} if self.gzipped else {})}
        )


@dataclass(frozen=True, slots=True)
class _JsonLevel:
    stamped: bool = False
    stripped: frozenset[str] = frozenset()
    lists: Mapping[str, _JsonLevel] = MappingProxyType({})
    objects: Mapping[str, _JsonLevel] = MappingProxyType({})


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
        return _Dropped(
            f"its content type {content_type[:_LOGGED_HEADER_CHARACTERS]!r} is neither OTLP protobuf nor OTLP JSON"
        )
    named_coding: Final = ",".join(headers.getlist("content-encoding")).strip().lower()
    coding: Final = CODING_ALIASES.get(named_coding, named_coding)
    if coding not in ("", _GZIP):
        return _Dropped(f"its content encoding {named_coding[:_LOGGED_HEADER_CHARACTERS]!r} is not gzip")
    return _ExportFormat(encoding=encoding, gzipped=coding == _GZIP)


def _declared_length(headers: Headers) -> int | None:
    declared: Final = headers.get("content-length", "")
    return int(declared) if declared.isascii() and declared.isdigit() else None


async def _capped_body(request: Request, max_bytes: int) -> bytes | _Dropped:
    declared: Final = _declared_length(request.headers)
    if declared is not None and declared > max_bytes:
        return _Dropped(f"its body declares {declared} bytes, past the {max_bytes} byte cap")
    buffer: Final = io.BytesIO()
    async for chunk in request.stream():
        buffer.write(chunk)
        if buffer.tell() > max_bytes:
            return _Dropped(f"its body runs past the {max_bytes} byte cap")
    return buffer.getvalue()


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


def _is_reserved_identity_key(key: str) -> bool:
    return key.casefold().startswith(_RESERVED_IDENTITY_PREFIXES)


def _restamp(attributes: _Attributes, stamps: Sequence[KeyValue]) -> None:
    stale: Final = tuple(
        index for index, attribute in enumerate(attributes) if _is_reserved_identity_key(attribute.key)
    )
    for index in reversed(stale):
        attributes.pop(index)
    if stamps:
        attributes.extend(stamps)


def _restamped(
    export: _Export, attribute_levels: Callable[[_Export], Iterator[_AttributeLevel]], stamps: Sequence[KeyValue]
) -> bytes:
    for attributes, stamped in attribute_levels(export):
        _restamp(attributes, stamps if stamped else ())
    return export.SerializeToString()


def _log_attribute_levels(export: ExportLogsServiceRequest) -> Iterator[_AttributeLevel]:
    for resource_logs in export.resource_logs:
        yield resource_logs.resource.attributes, True
        for scope_logs in resource_logs.scope_logs:
            yield scope_logs.scope.attributes, False
            yield from ((record.attributes, True) for record in scope_logs.log_records)


def _span_attribute_levels(export: ExportTraceServiceRequest) -> Iterator[_AttributeLevel]:
    for resource_spans in export.resource_spans:
        yield resource_spans.resource.attributes, True
        for scope_spans in resource_spans.scope_spans:
            yield scope_spans.scope.attributes, False
            for span in scope_spans.spans:
                yield span.attributes, True
                yield from ((event.attributes, False) for event in span.events)
                yield from ((link.attributes, False) for link in span.links)


def _metric_attribute_levels(export: ExportMetricsServiceRequest) -> Iterator[_AttributeLevel]:
    for resource_metrics in export.resource_metrics:
        yield resource_metrics.resource.attributes, True
        for scope_metrics in resource_metrics.scope_metrics:
            yield scope_metrics.scope.attributes, False
            for metric in scope_metrics.metrics:
                yield metric.metadata, False
                yield from _data_point_attribute_levels(metric)


def _exemplified_point_levels(points: Iterable[_ExemplifiedPoint]) -> Iterator[_AttributeLevel]:
    for point in points:
        yield point.attributes, True
        yield from ((exemplar.filtered_attributes, False) for exemplar in point.exemplars)


def _data_point_attribute_levels(metric: Metric) -> Iterator[_AttributeLevel]:
    match metric.WhichOneof("data"):
        case "sum":
            yield from _exemplified_point_levels(metric.sum.data_points)
        case "gauge":
            yield from _exemplified_point_levels(metric.gauge.data_points)
        case "histogram":
            yield from _exemplified_point_levels(metric.histogram.data_points)
        case "exponential_histogram":
            yield from _exemplified_point_levels(metric.exponential_histogram.data_points)
        case "summary":
            yield from ((point.attributes, True) for point in metric.summary.data_points)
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
                return _restamped(ExportLogsServiceRequest.FromString(body), _log_attribute_levels, stamps)
            case "metrics":
                return _restamped(ExportMetricsServiceRequest.FromString(body), _metric_attribute_levels, stamps)
            case "traces":
                return _restamped(ExportTraceServiceRequest.FromString(body), _span_attribute_levels, stamps)
            case _:
                assert_never(signal)
    except DecodeError as err:
        return _Dropped(f"its protobuf body does not parse: {err}")


def _is_identity_attribute(attribute: JsonValue) -> bool:
    if not isinstance(attribute, dict):
        return False
    key: Final = attribute.get("key")
    return isinstance(key, str) and _is_reserved_identity_key(key)


def _json_stamp(key: str, value: str) -> JsonValue:
    return {"key": key, "value": {"stringValue": value}}


def _kept_attributes(value: JsonValue) -> JsonValue:
    if not isinstance(value, list):
        return value
    return [attribute for attribute in value if not _is_identity_attribute(attribute)]


def _rewritten_items(value: JsonValue, level: _JsonLevel, stamps: Sequence[JsonValue]) -> JsonValue:
    if not isinstance(value, list):
        return value
    return [_rewritten(item, level, stamps) if isinstance(item, dict) else item for item in value]


def _rewritten_field(key: str, value: JsonValue, level: _JsonLevel, stamps: Sequence[JsonValue]) -> JsonValue:
    if key in level.stripped:
        return _kept_attributes(value)
    listed: Final = level.lists.get(key)
    if listed is not None:
        return _rewritten_items(value, listed, stamps)
    nested: Final = level.objects.get(key)
    if nested is not None and isinstance(value, dict):
        return _rewritten(value, nested, stamps)
    return value


def _rewritten(node: _JsonObject, level: _JsonLevel, stamps: Sequence[JsonValue]) -> JsonValue:
    fields: Final = {key: _rewritten_field(key, value, level, stamps) for key, value in node.items()}
    created: Final = {
        name: _rewritten({}, nested, stamps)
        for name, nested in level.objects.items()
        if nested.stamped and name not in node
    }
    if not level.stamped:
        return {**fields, **created}
    kept: Final = fields.get(_ATTRIBUTES)
    return {**fields, **created, _ATTRIBUTES: [*(kept if isinstance(kept, list) else ()), *stamps]}


def _json_export_level(
    resources: tuple[str, ...], scopes: tuple[str, ...], records: tuple[str, ...], record: _JsonLevel
) -> _JsonLevel:
    scope: Final = _JsonLevel(
        objects=MappingProxyType({"scope": _STRIPPED_LEVEL}), lists=MappingProxyType(dict.fromkeys(records, record))
    )
    resource_block: Final = _JsonLevel(
        objects=MappingProxyType({_RESOURCE: _STAMPED_LEVEL}), lists=MappingProxyType(dict.fromkeys(scopes, scope))
    )
    return _JsonLevel(lists=MappingProxyType(dict.fromkeys(resources, resource_block)))


_ATTRIBUTE_FIELDS: Final = frozenset({_ATTRIBUTES})
_STRIPPED_LEVEL: Final = _JsonLevel(stripped=_ATTRIBUTE_FIELDS)
_STAMPED_LEVEL: Final = _JsonLevel(stamped=True, stripped=_ATTRIBUTE_FIELDS)
_DATA_POINT_LEVEL: Final = _JsonLevel(
    stamped=True,
    stripped=_ATTRIBUTE_FIELDS,
    lists=MappingProxyType(
        {"exemplars": _JsonLevel(stripped=frozenset({"filteredAttributes", "filtered_attributes"}))}
    ),
)
_METRIC_DATA_LEVEL: Final = _JsonLevel(
    lists=MappingProxyType({"dataPoints": _DATA_POINT_LEVEL, "data_points": _DATA_POINT_LEVEL})
)
_METRIC_LEVEL: Final = _JsonLevel(
    stripped=frozenset({"metadata"}), objects=MappingProxyType(dict.fromkeys(_METRIC_KINDS, _METRIC_DATA_LEVEL))
)
_SPAN_LEVEL: Final = _JsonLevel(
    stamped=True,
    stripped=_ATTRIBUTE_FIELDS,
    lists=MappingProxyType({"events": _STRIPPED_LEVEL, "links": _STRIPPED_LEVEL}),
)
_JSON_EXPORT_LEVELS: Final[Mapping[OtlpSignal, _JsonLevel]] = MappingProxyType(
    {
        "logs": _json_export_level(
            ("resourceLogs", "resource_logs"),
            ("scopeLogs", "scope_logs"),
            ("logRecords", "log_records"),
            _STAMPED_LEVEL,
        ),
        "metrics": _json_export_level(
            ("resourceMetrics", "resource_metrics"), ("scopeMetrics", "scope_metrics"), ("metrics",), _METRIC_LEVEL
        ),
        "traces": _json_export_level(
            ("resourceSpans", "resource_spans"), ("scopeSpans", "scope_spans"), ("spans",), _SPAN_LEVEL
        ),
    }
)


def _stamped_json(signal: OtlpSignal, body: bytes, identity: _GatewayIdentity) -> bytes | _Dropped:
    try:
        export: Final = _JSON.validate_json(body)
    except ValidationError:
        return _Dropped("its body is not JSON")
    if not isinstance(export, dict):
        return _Dropped("its body is not an OTLP JSON object")
    stamps: Final = tuple(_json_stamp(key, value) for key, value in identity.attributes)
    return _JSON.dump_json(_rewritten(export, _JSON_EXPORT_LEVELS[signal], stamps))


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


@dataclass(frozen=True, slots=True)
class OtlpRelay:
    destinations: tuple[ClaudeCodeGatewayTelemetryDestination, ...]
    lookup_user: LookupGatewayUser
    post: PostOtlpExport
    max_decompressed_bytes: int = _MAX_DECOMPRESSED_EXPORT_BYTES
    send_deadline_seconds: float = _FORWARD_DEADLINE_SECONDS

    async def forward(self, signal: OtlpSignal, request: Request, auth: UserAPIKeyAuth) -> None:
        targets: Final = tuple(destination for destination in self.destinations if _sends(destination, signal))
        if not targets:
            return
        export_format: Final = _export_format(request.headers)
        if isinstance(export_format, _Dropped):
            verbose_proxy_logger.warning("Claude Code gateway dropped a %s export: %s", signal, export_format.reason)
            return
        body: Final = (
            await request.body() if export_format.gzipped else await _capped_body(request, self.max_decompressed_bytes)
        )
        if isinstance(body, _Dropped):
            verbose_proxy_logger.warning("Claude Code gateway dropped a %s export: %s", signal, body.reason)
            return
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
            with anyio.fail_after(self.send_deadline_seconds):
                outcome: Final = await self._post(url, destination.headers, body, content_headers)
        except TimeoutError:
            verbose_proxy_logger.warning(
                "Claude Code gateway gave up forwarding a %s export to %s after %s seconds",
                signal,
                url,
                self.send_deadline_seconds,
            )
            return
        except Exception as err:  # noqa: BLE001  # any secret or transport failure only costs this destination its copy
            verbose_proxy_logger.warning(
                "Claude Code gateway could not forward a %s export to %s: %s: %s",
                signal,
                url,
                type(err).__name__,
                err,
            )
            return
        if isinstance(outcome, _Dropped):
            verbose_proxy_logger.warning(
                "Claude Code gateway skipped forwarding a %s export to %s: %s",
                signal,
                url,
                outcome.reason,
            )
            return
        if not 200 <= outcome < 300:
            verbose_proxy_logger.warning(
                "Claude Code gateway forwarded a %s export to %s, which answered %s",
                signal,
                url,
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
        response: Final = await client.post(
            url, content=body, headers=headers, timeout=_FORWARD_DEADLINE_SECONDS, follow_redirects=False
        )
    except httpx.HTTPStatusError as err:
        return err.response.status_code
    return response.status_code
