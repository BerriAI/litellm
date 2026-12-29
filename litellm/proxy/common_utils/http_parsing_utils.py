import json
import re
import sys
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, islice, repeat
from operator import sub
from types import MappingProxyType, UnionType
from typing import (
    Annotated,
    Any,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    Union,
    cast,  # noqa: TID251  # UserAPIKeyAuth.aliases is declared as a bare dict
    get_args,
    get_origin,
)

import meteorjson
from fastapi import HTTPException, Request, UploadFile, status
from pydantic import Field, TypeAdapter, ValidationError
from python_multipart.multipart import parse_options_header
from starlette._utils import get_route_path
from starlette.datastructures import FormData
from starlette.requests import ClientDisconnect, HTTPConnection
from typing_extensions import NotRequired, ReadOnly, Required, assert_never

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    AZURE_SPEECH_PASS_THROUGH_ROUTE_PREFIX,
    CLIENT_REQUESTED_MODEL_SCOPE_KEY,
    CURSOR_CLI_PASS_THROUGH_ROUTE_PREFIX,
    LITELLM_CLIENT_DISCONNECT_DETAIL,
    LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
    MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB,
    OPENSEARCH_PASS_THROUGH_ROUTE_PREFIX,
    URL_MODEL_ALIAS_TARGET_SCOPE_KEY,
)
from litellm.integrations.otel.runtime import phase_event
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, has_attributes, require_attributes
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.common_utils.callback_utils import (
    get_metadata_variable_name_from_kwargs,
)
from litellm.types.router import Deployment

_FORM_CONTENT_TYPES: Final[frozenset[str]] = frozenset({"application/x-www-form-urlencoded", "multipart/form-data"})
_STARLETTE_FORM_MEDIA_TYPES: Final = frozenset(media_type.encode() for media_type in _FORM_CONTENT_TYPES)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
# Binary bodies (e.g. OTLP trace exports on POST /v1/traces) are not JSON: arbitrary bytes used to
# hit the JSON surrogate-repair path and fail auth with a 400. JSON under these types still parses.
_BINARY_CONTENT_TYPES: Final[frozenset[str]] = frozenset({"application/x-protobuf", "application/protobuf"})
FORM_JSON_PART: Final = "request"
_FORM_JSON_PART_ROUTES: Final[frozenset[str]] = frozenset({"/v1/systemone", "/systemone"})

_ANNOTATION_QUALIFIERS: Final[frozenset[object]] = frozenset({Annotated, NotRequired, ReadOnly, Required})
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_REQUEST_BODY: Final = TypeAdapter(Mapping[str, object])
_REQUEST_PATH_PARAMS: Final = TypeAdapter(Mapping[str, object])
_FORM_FALLBACK_FIELDS: Final[frozenset[str]] = frozenset(
    {"fallbacks", "context_window_fallbacks", "content_policy_fallbacks"}
)
_FORM_FALLBACK_LIST: Final = TypeAdapter(list[object])
_FORM_OWNED_FIELDS: Final = frozenset({"file", "model", "extra_headers"})
MAX_JSON_NESTING: Final = 1024
_FORM_ROUTING_NUMBERS: Final[Mapping[str, TypeAdapter[int] | TypeAdapter[float]]] = MappingProxyType(
    {
        "num_retries": TypeAdapter(Annotated[int, Field(ge=0)]),
        "max_retries": TypeAdapter(Annotated[int, Field(ge=0)]),
        "cooldown_time": TypeAdapter(Annotated[float, Field(ge=0, allow_inf_nan=False)]),
    }
)
_URL_MODEL_DISPATCH_MARKER: Final = "__litellm_url_model_dispatch__"


InferenceModelKind: TypeAlias = Literal[
    "completion", "image_generation", "image_edit", "moderation", "speech", "body", "path"
]
GroupAliasAtDispatch: TypeAlias = Literal["applied", "ignored"]
_Handler = TypeVar("_Handler", bound=Callable[..., object])


def read_request_path_params(request: Request | None) -> Mapping[str, object] | None:
    path_params: Final = _DECODED_JSON.validate_python(getattr(request, "path_params", None))
    return _REQUEST_PATH_PARAMS.validate_python(path_params) if isinstance(path_params, Mapping) else None


class _ReadableUpload(Protocol):
    async def read(self) -> bytes: ...


class _UploadedFileInfo(Protocol):
    @property
    def filename(self) -> str | None: ...

    @property
    def content_type(self) -> str | None: ...


def resolve_realtime_route_model(model: str | None, intent: str | None, is_translation: bool) -> str | None:
    if model is not None:
        return model
    if is_translation:
        return "gpt-realtime-translate"
    if intent == "transcription":
        return "gpt-realtime-whisper"
    return None


def resolve_inference_model(
    body_model: object,
    settings: Mapping[str, object],
    cli_model: str | None,
    endpoint_model: object = None,
    *,
    kind: InferenceModelKind = "completion",
) -> object:
    match kind:
        case "image_generation":
            return cli_model or endpoint_model or settings.get("image_generation_model") or body_model
        case "image_edit":
            return (
                settings.get("completion_model")
                or cli_model
                or endpoint_model
                or settings.get("image_generation_model")
                or body_model
            )
        case "moderation":
            return cli_model or settings.get("moderation_model") or body_model
        case "speech":
            return cli_model or body_model
        case "body":
            return body_model
        case "path":
            return endpoint_model or body_model
        case "completion":
            return settings.get("completion_model") or cli_model or endpoint_model or body_model
    return assert_never(kind)


def apply_model_name_aliases(model: object, key: UserAPIKeyAuth) -> object:
    """``model`` after ``litellm.model_alias_map`` and then the key's ``aliases``, the order dispatch applies them."""
    global_target: Final = (
        litellm.model_alias_map[model] if isinstance(model, str) and model in litellm.model_alias_map else model
    )
    if not isinstance(global_target, str):
        return global_target
    key_aliases: Final = cast(Mapping[str, object] | None, key.aliases)  # cast-ok: aliases is declared as a bare dict
    return (
        key_aliases[global_target]
        if isinstance(key_aliases, Mapping) and global_target in key_aliases
        else global_target
    )


@dataclass(frozen=True, slots=True)
class _UrlModelDispatch:
    param: Literal["model", "model_name"] | None
    kind: InferenceModelKind
    group_alias: GroupAliasAtDispatch


class ResolvedModelTarget(str):
    """Model name already resolved past key, team, and global aliases."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class DispatchedUrlModel:
    name: str
    group_alias: GroupAliasAtDispatch
    target: str


def dispatches_url_model(
    param: Literal["model", "model_name"], kind: InferenceModelKind, *, group_alias: GroupAliasAtDispatch
) -> Callable[[_Handler], _Handler]:
    """Mark a handler that runs its ``param`` argument as ``resolve_inference_model`` ranks ``kind``,
    then applies the key's ``model_group_alias`` to it or not, as ``group_alias`` says."""

    def mark(handler: _Handler) -> _Handler:
        setattr(handler, _URL_MODEL_DISPATCH_MARKER, _UrlModelDispatch(param, kind, group_alias))
        return handler

    return mark


def dispatches_model_kind(kind: InferenceModelKind) -> Callable[[_Handler], _Handler]:
    """Mark a handler that takes no model from its URL and ranks its model sources as ``kind``."""

    def mark(handler: _Handler) -> _Handler:
        setattr(handler, _URL_MODEL_DISPATCH_MARKER, _UrlModelDispatch(None, kind, "applied"))
        return handler

    return mark


def _endpoint_dispatch(request: object) -> _UrlModelDispatch | None:
    scope: Final[Mapping[str, object]] = getattr(request, "scope", {})
    dispatch: Final = getattr(scope.get("endpoint"), _URL_MODEL_DISPATCH_MARKER, None)
    return dispatch if isinstance(dispatch, _UrlModelDispatch) else None


def _dispatch_url_model(request: object, dispatch: _UrlModelDispatch) -> str | None:
    if dispatch.param is None:
        return None
    scope: Final[Mapping[str, object]] = getattr(request, "scope", {})
    in_path: Final = dispatch.param in getattr(scope.get("route"), "param_convertors", ())
    params: Final[Mapping[str, object]] = getattr(request, "path_params" if in_path else "query_params", {})
    url_model: Final = params.get(dispatch.param)
    return url_model if isinstance(url_model, str) and url_model else None


def _url_model_dispatch(request: object) -> tuple[_UrlModelDispatch, str] | None:
    dispatch: Final = _endpoint_dispatch(request)
    url_model: Final = _dispatch_url_model(request, dispatch) if dispatch is not None else None
    return (dispatch, url_model) if dispatch is not None and url_model is not None else None


@dataclass(frozen=True, slots=True)
class HandlerDispatch:
    kind: InferenceModelKind
    group_alias: GroupAliasAtDispatch
    url_model: str | None


def handler_dispatch(request: object) -> HandlerDispatch | None:
    dispatch: Final = _endpoint_dispatch(request)
    if dispatch is None:
        return None
    return HandlerDispatch(dispatch.kind, dispatch.group_alias, _dispatch_url_model(request, dispatch))


def handler_url_model(request: object) -> str | None:
    dispatched: Final = handler_dispatch(request)
    return dispatched.url_model if dispatched is not None else None


def dispatched_url_model(request: object, body_model: object) -> DispatchedUrlModel | None:
    """The URL model the dispatched handler runs in place of ``body_model``, or None."""
    if litellm.check_url_model_against_key_models is False:
        return None
    dispatched: Final = _url_model_dispatch(request)
    if dispatched is None:
        return None
    dispatch, url_model = dispatched
    scope: Final[Mapping[str, object]] = getattr(request, "scope", {})
    from litellm.proxy import proxy_server  # noqa: PLC0415  # circular import

    settings: Final = proxy_server.general_settings_view()
    user_model: Final[object] = getattr(proxy_server, "user_model", None)
    cli_model: Final = user_model if isinstance(user_model, str) else None
    with_url_model: Final = resolve_inference_model(body_model, settings, cli_model, url_model, kind=dispatch.kind)
    without_url_model: Final = resolve_inference_model(body_model, settings, cli_model, kind=dispatch.kind)
    if with_url_model == without_url_model:
        return None
    match scope.get(URL_MODEL_ALIAS_TARGET_SCOPE_KEY):
        case (str() as aliased, str() as target) if aliased == url_model:
            return DispatchedUrlModel(url_model, dispatch.group_alias, ResolvedModelTarget(target))
        case _:
            return DispatchedUrlModel(url_model, dispatch.group_alias, url_model)


def _normalize_media_type(content_type: str) -> str:
    """Return the bare media type per RFC 7231: strip params, trim, lowercase."""
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def is_multipart_content_type(content_type: str) -> bool:
    return _normalize_media_type(content_type) == "multipart/form-data"


def is_form_content_type(content_type: str) -> bool:
    """
    True iff Starlette's ``request.form()`` will actually parse this body.

    Substring matching ``"form"`` is unsafe: ``request.form()`` returns empty
    ``FormData`` for non-canonical types without consuming the body, leaving
    the auth-time pre-read and the handler's read seeing different payloads.
    """
    return _normalize_media_type(content_type) in _FORM_CONTENT_TYPES


def _request_content_type(request: Request) -> str:
    match safe_get_request_headers(request=request).get("content-type"):
        case str() as content_type:
            return content_type
        case _:
            return ""


RequestBodyKind: TypeAlias = Literal["binary", "form", "json"]


def request_body_kind(content_type: str) -> RequestBodyKind:
    """How the proxy parses a request body with this ``Content-Type``: binary bodies as bytes, forms with
    ``request.form()``, and anything else, a missing type included, as JSON."""
    if _normalize_media_type(content_type) in _BINARY_CONTENT_TYPES or _is_unparsed_form_label(content_type):
        return "binary"
    return "form" if is_form_content_type(content_type) else "json"


def form_labelled_body_error(request: Request, error: Exception) -> Exception:
    """The error for a JSON route whose own body read failed. Key auth parses a form-labelled body with
    ``request.form()``, which drains the stream, so that failure is the caller's label and gets a 415."""
    if not is_form_content_type(_request_content_type(request)):
        return error
    return _json_required_error()


def json_route_form_error(request: Request) -> ProxyException | None:
    if request_body_kind(_request_content_type(request)) != "form":
        return None
    return _json_required_error()


def _json_required_error() -> ProxyException:
    return ProxyException(
        message="Send the request body as JSON with the header 'Content-Type: application/json'",
        type="invalid_request_error",
        param="content-type",
        code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    )


async def parse_json_route_body(request: Request) -> Any:  # noqa: ANN401  # any JSON value
    """The parsed body of a route that only takes JSON, answering a form-labelled body auth already parsed with a 415."""
    try:
        return await request.json()
    except RuntimeError as error:
        raise form_labelled_body_error(request, error) from None


async def read_json_route_object(request: Request) -> Mapping[str, object]:
    """Reject form labels and reuse the JSON object parsed during authorization."""
    if (error := json_route_form_error(request)) is not None:
        raise error
    return _JSON_OBJECT.validate_python(await read_request_body(request))


async def read_json_route_body(request: Request) -> bytes:
    """The raw body of a route that only takes JSON, answering a form-labelled body auth already parsed with a 415."""
    try:
        return await request.body()
    except RuntimeError as error:
        raise form_labelled_body_error(request, error) from None


def parses_request_body_like_route() -> bool:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view().get("parse_request_body_like_route", True) is not False


def _is_unparsed_form_label(content_type: str) -> bool:
    return (
        is_form_content_type(content_type)
        and parse_options_header(content_type)[0] not in _STARLETTE_FORM_MEDIA_TYPES
        and parses_request_body_like_route()
    )


def is_json_content_type(content_type: str) -> bool:
    """True iff the body should be parsed as JSON."""
    return _normalize_media_type(content_type) == "application/json"


def _unqualified(annotation: object) -> object:
    """Which qualifiers ``get_type_hints`` already stripped varies by interpreter version, so peel them all."""
    if get_origin(annotation) not in _ANNOTATION_QUALIFIERS:
        return annotation
    qualified: Final[tuple[object, ...]] = get_args(annotation)
    return _unqualified(qualified[0])


def _union_members(annotation: object) -> tuple[object, ...]:
    """The non-``None`` members of a union annotation, or the annotation itself when it is not a union."""
    if get_origin(annotation) not in (Union, UnionType):
        return (annotation,)
    members: Final[tuple[object, ...]] = get_args(annotation)
    return tuple(arg for arg in members if arg is not type(None))


def _numeric_form_type(annotation: object) -> type[int] | type[float] | None:
    """The scalar to parse an ``int``/``float``-typed field as, else ``None``."""
    unwrapped: Final = _unqualified(annotation)
    candidates: Final = _union_members(unwrapped)
    if len(candidates) != 1:
        return None
    if candidates[0] is int:
        return int
    if candidates[0] is float:
        return float
    return None


def numeric_form_fields(annotations: Mapping[str, object]) -> Mapping[str, type[int] | type[float]]:
    """
    The numeric fields of a request schema, mapped to the scalar to parse them as.

    Only a bare ``int``/``float`` or an optional one qualifies, so container and
    literal fields are left alone and ``bool`` is excluded on purpose.
    """
    return MappingProxyType(
        {
            name: scalar
            for name, annotation in annotations.items()
            if (scalar := _numeric_form_type(annotation)) is not None
        }
    )


def _numeric_form_value(value: object, scalar: type[int] | type[float]) -> object:
    if not isinstance(value, str):
        return value
    try:
        return scalar(value)
    except ValueError:
        return value


def coerce_numeric_form_fields(
    parsed_body: Mapping[str, object],
    numeric_fields: Mapping[str, type[int] | type[float]],
) -> Mapping[str, object]:
    """
    Parse the numeric fields of a form-encoded body back into numbers.

    ``request.form()`` yields every field as a string, so a provider that puts the
    value in a JSON body would send a string where its API requires a number. A
    value that will not parse is left as-is for the provider to reject as before.
    """
    return {
        name: _numeric_form_value(value, numeric_fields[name]) if name in numeric_fields else value
        for name, value in parsed_body.items()
    }


_DIGIT: Final = 1
_MINUS: Final = 2
_BEFORE_A_VALUE: Final = 3
_NUMBER_MASK: Final = bytes(
    _DIGIT if 48 <= byte <= 57 else _MINUS if byte == 45 else _BEFORE_A_VALUE if byte in b"[,: \t\n\r" else 0
    for byte in range(256)
)
_SHORTEST_DIGIT_RUN_ORJSON_ROUNDS: Final = bytes((_DIGIT,)) * 19
_INTEGER_ABOVE_ORJSON_RANGE: Final = bytes((_BEFORE_A_VALUE,)) + bytes((_DIGIT,)) * 20
_INTEGER_BELOW_ORJSON_RANGE: Final = bytes((_MINUS,)) + _SHORTEST_DIGIT_RUN_ORJSON_ROUNDS


def _may_hold_an_integer_orjson_rounds(body: bytes) -> bool:
    """``meteorjson`` reads an integer above 2**64-1 or below -2**63 as a float. The first is at least 20 digits right
    after ``[``, ``,``, ``:`` or whitespace, the second a minus sign then at least 19."""
    mask: Final = body.translate(_NUMBER_MASK)
    if _SHORTEST_DIGIT_RUN_ORJSON_ROUNDS not in mask:
        return False
    return _INTEGER_ABOVE_ORJSON_RANGE in mask or _INTEGER_BELOW_ORJSON_RANGE in mask


@dataclass(frozen=True, slots=True)
class DecodedJson:
    value: object


@dataclass(frozen=True, slots=True)
class UndecodableJson:
    reason: str


@dataclass(frozen=True, slots=True)
class JsonNestedTooDeep:
    reason: str = f"nested deeper than {MAX_JSON_NESTING} levels"


NESTED_TOO_DEEP_FOR_THIS_PYTHON: Final = "nested too deep for this Python version to decode"


def _is_json_container(value: object) -> bool:
    return isinstance(value, (dict, list))


def _json_members(container: object) -> Collection[object]:
    mapping: Final = as_str_mapping(container)
    if mapping is not None:
        return mapping.values()
    return as_object_list(container) or ()


def _nested_containers(containers: tuple[object, ...]) -> tuple[object, ...]:
    return tuple(filter(_is_json_container, chain.from_iterable(map(_json_members, containers))))


def _nested_deeper_than_limit(value: object) -> bool:
    outermost: Final = (value,) if _is_json_container(value) else ()
    levels: Final = accumulate(range(MAX_JSON_NESTING), lambda level, _: _nested_containers(level), initial=outermost)
    return all(levels)


_NESTING_STEP_PLUS_ONE: Final = bytes(2 if byte in b"[{" else 0 for byte in range(256))
_NOT_A_JSON_BRACKET: Final = bytes(byte for byte in range(256) if byte not in b"[]{}")


def _text_nests_deeper_than_limit(text: str) -> bool:
    """Reads the depth off the brackets outside strings, which costs far less than walking the decoded value."""
    if text.count("[") + text.count("{") <= MAX_JSON_NESTING:
        return False
    outside_strings: Final = "".join(text.replace("\\\\", "").replace('\\"', "").split('"')[::2])
    steps_plus_one: Final = outside_strings.encode(errors="ignore").translate(
        _NESTING_STEP_PLUS_ONE, _NOT_A_JSON_BRACKET
    )
    return max(accumulate(map(sub, steps_plus_one, repeat(1))), default=0) > MAX_JSON_NESTING


def decode_json_within_nesting_limit(text: str | bytes) -> DecodedJson | UndecodableJson | JsonNestedTooDeep:
    """``json.loads`` has no depth limit, so JSON nested past ``meteorjson``'s limit would otherwise reach code that
    walks it recursively, the native bridge included, whose stack overflow kills the worker."""
    try:
        decoded: Final = _DECODED_JSON.validate_python(json.loads(text))
    except RecursionError:
        if isinstance(text, str) and not _text_nests_deeper_than_limit(text):
            return JsonNestedTooDeep(reason=NESTED_TOO_DEEP_FOR_THIS_PYTHON)
        return JsonNestedTooDeep()
    except (TypeError, ValueError) as e:
        return UndecodableJson(str(e))
    too_deep: Final = (
        _text_nests_deeper_than_limit(text) if isinstance(text, str) else _nested_deeper_than_limit(decoded)
    )
    return JsonNestedTooDeep() if too_deep else DecodedJson(decoded)


def _decode_encodable_json_within_nesting_limit(text: str) -> DecodedJson | UndecodableJson | JsonNestedTooDeep:
    """``json.loads`` accepts lone surrogate escapes that no provider or database can encode, so those are refused."""
    decoded: Final = decode_json_within_nesting_limit(text)
    if not isinstance(decoded, DecodedJson):
        return decoded
    try:
        json.dumps(decoded.value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as e:
        return UndecodableJson(str(e))
    return decoded


def _decode_json_object(body: bytes) -> Mapping[str, object]:
    """Only a body that may hold an integer ``meteorjson`` rounds is decoded a second time, by the exact stdlib parser."""
    decoded: Final = _JSON_REQUEST_BODY.validate_python(meteorjson.loads(body))
    if not _may_hold_an_integer_orjson_rounds(body):
        return decoded
    try:
        return _JSON_REQUEST_BODY.validate_python(json.loads(body))
    except (ValueError, RecursionError):
        return decoded


@dataclass(frozen=True, slots=True)
class _ParsedJsonObject:
    value: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _NotJsonObject:
    pass


@dataclass(frozen=True, slots=True)
class _UnencodableJsonObject:
    pass


def _json_object_reading(value: object) -> _ParsedJsonObject | _NotJsonObject | _UnencodableJsonObject:
    try:
        parsed: Final = _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return _NotJsonObject()
    try:
        json.dumps(parsed, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return _UnencodableJsonObject()
    return _ParsedJsonObject(parsed)


def _read_json_bytes(body: bytes) -> _ParsedJsonObject | _NotJsonObject | _UnencodableJsonObject | JsonNestedTooDeep:
    """Read the bytes the way Starlette's ``request.json()`` does."""
    match decode_json_within_nesting_limit(body):
        case DecodedJson(value=value):
            return _json_object_reading(value)
        case UndecodableJson():
            return _NotJsonObject()
        case JsonNestedTooDeep() as too_deep:
            return too_deep


_WITHOUT_JSON_WHITESPACE: Final = str.maketrans("", "", " \t\r\n")


def _json_wire_layout(body: bytes) -> tuple[int, str]:
    if body.startswith(b"\x00\x00\xfe\xff"):
        return 4, "utf-32-be"
    if body.startswith(b"\xff\xfe\x00\x00"):
        return 4, "utf-32-le"
    if body.startswith(b"\xfe\xff"):
        return 2, "utf-16-be"
    if body.startswith(b"\xff\xfe"):
        return 2, "utf-16-le"
    if body.startswith(b"\xef\xbb\xbf"):
        return 3, "utf-8"
    return 0, json.detect_encoding(body[:4])


def _non_whitespace_chars(body: bytes) -> Iterator[str]:
    bom_len, encoding = _json_wire_layout(body)
    chunk_size: Final = 4096
    for offset in range(bom_len, len(body), chunk_size):
        text = body[offset : offset + chunk_size].decode(encoding, errors="replace")
        yield from text.translate(_WITHOUT_JSON_WHITESPACE)


def _starts_like_json_object(body: bytes) -> bool:
    """True iff ``json.loads`` could accept the body as an object: whitespace, ``{``, whitespace, then ``"`` or ``}``."""
    return "".join(islice(_non_whitespace_chars(body), 2)) in ('{"', "{}")


def _over_repair_limit(body: bytes) -> bool:
    repair_limit_bytes: Final = MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB * 1024 * 1024
    return repair_limit_bytes > 0 and len(body) > repair_limit_bytes


def _invalid_json_payload(reason: str) -> ProxyException:
    verbose_proxy_logger.error("Invalid JSON payload received: %s", reason)
    return ProxyException(
        message=f"Invalid JSON payload: {reason}",
        type="invalid_request_error",
        param="request_body",
        code=status.HTTP_400_BAD_REQUEST,
    )


def _parsed_or_refused(body: bytes, error: ValueError) -> Mapping[str, object]:
    if _over_repair_limit(body):
        if _starts_like_json_object(body):
            raise _invalid_json_payload(str(error))
        return {}
    reading: Final = _read_json_bytes(body)
    match reading:
        case _ParsedJsonObject(value=value):
            return value
        case _NotJsonObject():
            return {}
        case _UnencodableJsonObject():
            raise _invalid_json_payload(str(error))
        case JsonNestedTooDeep(reason=reason):
            raise _invalid_json_payload(reason)
        case _:
            assert_never(reading)


def _is_utf8(body: bytes) -> bool:
    try:
        body.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _refuse_json_nested_too_deep(body: bytes) -> None:
    if isinstance(decode_json_within_nesting_limit(body), JsonNestedTooDeep):
        raise _invalid_json_payload(JsonNestedTooDeep().reason)


def _parse_binary_body(body: bytes) -> dict[str, object]:
    """JSON sent under a binary content type still parses; real binary (protobuf) carries no params -> {}."""
    try:
        return dict(_decode_json_object(body))
    except ValidationError:
        return {}
    except meteorjson.JSONDecodeError as e:
        if parses_request_body_like_route():
            return dict(_parsed_or_refused(body, e))
    if not _over_repair_limit(body):
        _refuse_json_nested_too_deep(body)
    return {}


_BODY_SENT_SCOPE_KEY: Final = "litellm_request_sent_body"
_RAW_BODY_SCOPE_KEY: Final = "litellm_request_raw_body"


def _declared_content_length(headers: Mapping[str, str]) -> int | None:
    declared: Final = headers.get("content-length")
    return int(declared) if isinstance(declared, str) and declared.isdigit() else None


def _request_declares_body(headers: Mapping[str, str]) -> bool:
    content_length: Final = _declared_content_length(headers)
    return "transfer-encoding" in headers or (content_length is not None and content_length > 0)


def request_sent_body(request: Request) -> bool:
    recorded: Final[object] = request.scope.get(_BODY_SENT_SCOPE_KEY) if hasattr(request, "scope") else None
    if isinstance(recorded, bool):
        return recorded
    return _request_declares_body(request.headers)


def _record_body_sent(request: Request, sent: bool) -> None:
    if hasattr(request, "scope"):
        request.scope[_BODY_SENT_SCOPE_KEY] = sent  # rebind-ok: the ASGI scope is per-request shared state


def _mark_body_received(byte_count: int | None) -> None:
    """Marks the end of body transfer on the request's server span, once per body read."""
    phase_event(
        "litellm.request.body_received",
        None if byte_count is None else {"litellm.request.body_bytes": byte_count},
    )


async def _receive_body(request: Request) -> bytes:
    body: Final = await request.body()
    _record_body_sent(request, len(body) > 0)
    if hasattr(request, "scope"):
        request.scope[_RAW_BODY_SCOPE_KEY] = body  # rebind-ok: the ASGI scope is per-request shared state
    _mark_body_received(len(body))
    return body


def request_sent_json_object(request: Request) -> Mapping[str, object] | None:
    raw: Final[object] = request.scope.get(_RAW_BODY_SCOPE_KEY) if hasattr(request, "scope") else None
    if not isinstance(raw, bytes) or not raw:
        return None
    try:
        return _decode_json_object(raw)
    except (ValueError, ValidationError):
        return None


def route_takes_form_json_part(route: str) -> bool:
    """True iff the route reads a multipart body's JSON from its ``FORM_JSON_PART`` part."""
    return route in _FORM_JSON_PART_ROUTES


def is_otlp_trace_request(request: HTTPConnection) -> bool:
    if request.scope.get("type") != "http":
        return False
    return request.scope.get("method") == "POST" and get_route_path(request.scope) in {"/v1/traces", "/v1/logs"}


def parse_form_metadata(raw_metadata: str) -> object:
    """The JSON body path rejects a lone surrogate escape (``"\\ud800"``) with a
    400 because no provider or database can encode it. ``json.loads`` accepts
    the escape, so the multipart ``metadata`` field gets the same check."""
    match _decode_encodable_json_within_nesting_limit(raw_metadata):
        case DecodedJson(value=parsed):
            return parsed
        case UndecodableJson(reason=reason) | JsonNestedTooDeep(reason=reason):
            raise ProxyException(
                message=f"Invalid form payload: metadata {reason}",
                type="invalid_request_error",
                param="metadata",
                code=status.HTTP_400_BAD_REQUEST,
            )


def parse_form_fallbacks(raw_fallbacks: str) -> Sequence[object] | str:
    try:
        return _FORM_FALLBACK_LIST.validate_json(raw_fallbacks)
    except ValidationError:
        return raw_fallbacks


def parse_form_routing_number(field: str, raw_value: str) -> int | float:
    """A form field the router reads as a number. A form carries it as text, and text reaching the
    router fails the request with a 500, so text that is not a non-negative number is a 400 naming the field."""
    try:
        return _FORM_ROUTING_NUMBERS[field].validate_python(raw_value)
    except ValidationError:
        raise ProxyException(
            message=f"Invalid form payload: {field} must be a non-negative number",
            type="invalid_request_error",
            param=field,
            code=status.HTTP_400_BAD_REQUEST,
        ) from None


def decode_form_routing_fields(form: Mapping[str, object]) -> Mapping[str, object]:
    return {field: _parse_form_routing_field(field, value) for field, value in form.items()}


def decode_transcription_form_fields(form: Mapping[str, object]) -> Mapping[str, object]:
    """A form carries `extra_body` as JSON text. A JSON object there is sent like the OpenAI SDK's
    `extra_body`, except a transcription param LiteLLM itself reads moves to the top level when its
    value has that param's type (`stream` always does, so the stream check sees it), a field the form
    also sends top-level keeps the top-level value, and the fields the form itself carries (`file`,
    `model`, `extra_headers`) are left out."""
    fields: Final = decode_form_routing_fields(form)
    extra_body: Final = _form_extra_body_object(fields.get("extra_body"))
    if extra_body is None:
        return fields
    lifted: Final = {key: value for key, value in extra_body.items() if _is_top_level_transcription_param(key, value)}
    nested: Final = {key: value for key, value in extra_body.items() if _stays_in_form_extra_body(key, lifted, fields)}
    return {
        **lifted,
        **{key: value for key, value in fields.items() if key != "extra_body"},
        **({"extra_body": nested} if nested else {}),
    }


def _is_top_level_transcription_param(key: str, value: object) -> bool:
    match key:
        case "language" | "prompt" | "response_format":
            return isinstance(value, str)
        case "temperature":
            return isinstance(value, int | float) and not isinstance(value, bool)
        case "stream":
            return True
        case "timestamp_granularities" | "languages" | "keywords":
            items: Final = as_object_list(value)
            return items is not None and all(isinstance(item, str) for item in items)
        case _:
            return False


def _stays_in_form_extra_body(key: str, lifted: Mapping[str, object], fields: Mapping[str, object]) -> bool:
    return key not in lifted and key not in fields and key not in _FORM_OWNED_FIELDS


def _form_extra_body_object(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, str) or isinstance(decode_json_within_nesting_limit(value), UndecodableJson):
        return None
    match _decode_encodable_json_within_nesting_limit(value):
        case DecodedJson(value=decoded):
            return as_str_mapping(decoded)
        case UndecodableJson(reason=reason) | JsonNestedTooDeep(reason=reason):
            raise ProxyException(
                message=f"Invalid form payload: extra_body {reason}",
                type="invalid_request_error",
                param="extra_body",
                code=status.HTTP_400_BAD_REQUEST,
            )


def _parse_form_routing_field(field: str, value: object) -> object:
    if not isinstance(value, str):
        return value
    if field in _FORM_FALLBACK_FIELDS:
        return parse_form_fallbacks(value)
    if field in _FORM_ROUTING_NUMBERS:
        return parse_form_routing_number(field, value)
    return value


def _parse_form_field(field: str, value: object) -> object:
    if field == "metadata" and isinstance(value, str):
        return parse_form_metadata(value)
    return _parse_form_routing_field(field, value)


def _reraise_request_size_error(error: Exception) -> None:
    if isinstance(error, HTTPException) and error.status_code == status.HTTP_413_CONTENT_TOO_LARGE:
        raise error


_FORM_PAYLOAD_FAILURE_SCOPE_KEY: Final = "litellm_form_payload_failure"


def _decode_surrogate_repaired_json(body_str: str, primary_error: Exception) -> Mapping[str, object]:
    match _decode_encodable_json_within_nesting_limit(body_str):
        case DecodedJson(value=decoded):
            return _JSON_REQUEST_BODY.validate_python(decoded)
        case JsonNestedTooDeep(reason=reason):
            raise _invalid_json_payload(reason)
        case UndecodableJson():
            raise _invalid_json_payload(str(primary_error))


def _invalid_form_payload(reason: str) -> ProxyException:
    return ProxyException(
        message=f"Invalid form payload: {reason}",
        type="invalid_request_error",
        param="request_body",
        code=status.HTTP_400_BAD_REQUEST,
    )


async def _read_form_data(request: Request, uncapped_fields: bool) -> FormData:
    earlier_failure: Final[object] = request.scope.get(_FORM_PAYLOAD_FAILURE_SCOPE_KEY)
    if isinstance(earlier_failure, str):
        raise _invalid_form_payload(earlier_failure)
    try:
        form_data: Final = await (request.form(max_part_size=sys.maxsize) if uncapped_fields else request.form())
        _record_body_sent(request, len(form_data) > 0)
        _mark_body_received(_declared_content_length(request.headers))
    except ClientDisconnect:
        raise
    except Exception as e:
        _reraise_request_size_error(e)
        # ``request.form()`` raises on malformed multipart (missing
        # boundary, malformed chunk encoding, …). Surface as 400 so
        # the auth-time pre-read does not silently cache ``{}`` while
        # a later raw-body re-read sees the original payload —
        # banned-param checks must see the same body the handler
        # acts on.
        verbose_proxy_logger.error("Invalid form payload: %s", e)
        request.scope[_FORM_PAYLOAD_FAILURE_SCOPE_KEY] = str(e)  # rebind-ok: per-request cache the second read needs
        raise _invalid_form_payload(str(e))
    return form_data


def _check_json_repair_size(body: bytes, e: ValueError) -> None:
    # The surrogate-repair fallback below runs two full-body re.sub
    # passes, which block the event loop on multi-MB malformed bodies.
    # Above the configured size, skip the repair and raise the 400 now.
    if _over_repair_limit(body):
        raise _invalid_json_payload(str(e))


async def read_request_body(request: Request | None, *, uncapped_form_fields: bool = False) -> dict:
    """
    Safely read the request body and parse it as JSON.

    Parameters:
    - request: The request object to read the body from

    Returns:
    - dict: Parsed request data as a dictionary or an empty dictionary if parsing fails
    """
    if request is None:
        return {}
    try:
        if is_otlp_trace_request(request):
            return {}

        # Check if we already read and parsed the body
        _cached_request_body: Final[dict[str, object] | None] = _safe_get_request_parsed_body(request=request)
        if _cached_request_body is not None:
            return _cached_request_body

        content_type: Final = _request_content_type(request)

        kind: Final = request_body_kind(content_type)
        if kind == "binary":
            binary_body: Final = await _receive_body(request)
            parsed_body = _parse_binary_body(binary_body)
        elif kind == "form":
            form_body: Final[dict[str, object]] = dict(await _read_form_data(request, uncapped_form_fields))
            parsed_body = {field: _parse_form_field(field, value) for field, value in form_body.items()}
        else:
            # Read the request body
            body: Final = await _receive_body(request)

            # Return empty dict if body is empty or None
            if not body:
                parsed_body = {}
            else:
                try:
                    parsed_body = dict(_decode_json_object(body))
                except meteorjson.JSONDecodeError as e:
                    _check_json_repair_size(body, e)
                    utf8: Final = _is_utf8(body)
                    if not utf8 and parses_request_body_like_route():
                        non_utf8_body: Final = dict(_parsed_or_refused(body, e))
                        safe_set_request_parsed_body(request=request, parsed_body=non_utf8_body)
                        return non_utf8_body
                    if not utf8:
                        _refuse_json_nested_too_deep(body)

                    # First try the standard json module which is more forgiving
                    # First decode bytes to string if needed
                    body_str = body.decode("utf-8") if isinstance(body, bytes) else body

                    # Replace invalid surrogate pairs
                    # This regex finds incomplete surrogate pairs
                    body_str = re.sub(r"[\uD800-\uDBFF](?![\uDC00-\uDFFF])", "", body_str)
                    # This regex finds low surrogates without high surrogates
                    body_str = re.sub(r"(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]", "", body_str)

                    parsed_body = dict(_decode_surrogate_repaired_json(body_str, e))

        # Cache the parsed result
        safe_set_request_parsed_body(request=request, parsed_body=parsed_body)
        return parsed_body

    except ValidationError as e:
        from fastapi.routing import APIRoute

        from litellm.integrations.lens.proxy.buffering import LensRoute
        from litellm.proxy.auth.auth_utils import (
            request_dispatched_to_pass_through_endpoint,
            request_dispatched_to_provider_pass_through,
        )

        route: Final[object] = request.scope.get("route")
        if (
            request_dispatched_to_pass_through_endpoint(request)
            or request_dispatched_to_provider_pass_through(request)
            or isinstance(route, LensRoute)
            or (
                isinstance(route, APIRoute)
                and route.body_field is not None
                and not route.body_field.field_info.is_required()
                and (await request.body()).strip() == b"null"
            )
        ):
            return {}
        raise ProxyException(
            message="Invalid JSON payload: expected an object",
            type="invalid_request_error",
            param="request_body",
            code=status.HTTP_400_BAD_REQUEST,
        ) from e
    except (json.JSONDecodeError, meteorjson.JSONDecodeError, ProxyException) as e:
        # Re-raise ProxyException as-is
        verbose_proxy_logger.error("Invalid JSON payload received: %s", e)
        raise
    except ClientDisconnect as e:
        from litellm.proxy.proxy_server import (
            _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; the Starlette HTTPException handler does not stamp the OTel server span opened at auth time, so the body reader must before it aborts
        )

        verbose_proxy_logger.info("Client disconnected before the request body was fully received")
        disconnected: Final = HTTPException(
            status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail=LITELLM_CLIENT_DISCONNECT_DETAIL
        )
        _close_dangling_otel_server_span(request, LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, exc=disconnected)
        raise disconnected from e
    except Exception as e:
        # Catch unexpected errors to avoid crashes
        _reraise_request_size_error(e)
        verbose_proxy_logger.exception("Unexpected error reading request body - %s", e)
        return {}


_read_request_body: Final = read_request_body


_ASSEMBLYAI_UPLOAD_ROUTES: Final[frozenset[str]] = frozenset({"/assemblyai/v2/upload", "/eu.assemblyai/v2/upload"})


def is_assemblyai_upload(route: str, content_type: str) -> bool:
    return (
        route.rstrip("/") in _ASSEMBLYAI_UPLOAD_ROUTES and _normalize_media_type(content_type) != "multipart/form-data"
    )


def is_opaque_pass_through_request(route: str, content_type: str) -> bool:
    """Identify bodies auth must preserve byte for byte for the upstream service."""
    if route.startswith((f"{OPENSEARCH_PASS_THROUGH_ROUTE_PREFIX}/", f"{CURSOR_CLI_PASS_THROUGH_ROUTE_PREFIX}/")):
        return True
    if is_assemblyai_upload(route, content_type):
        return True
    media_type: Final = _normalize_media_type(content_type)
    return route.startswith(f"{AZURE_SPEECH_PASS_THROUGH_ROUTE_PREFIX}/") and (
        media_type.startswith("audio/") or media_type == "multipart/form-data"
    )


async def read_raw_json_body(request: Request | None) -> bytes | None:
    if request is None or _safe_get_request_parsed_body(request=request) is None:
        return None
    if request_body_kind(_request_content_type(request)) == "form":
        return None
    try:
        return await request.body()
    except RuntimeError:
        return None


_FORM_SERVED_FROM_PARSED_BODY_SCOPE_KEY: Final = "litellm_form_served_from_parsed_body"


def cache_form_as_served_body(request: Request, data: Mapping[str, object]) -> None:
    safe_set_request_parsed_body(request=request, parsed_body=data)
    request.scope[_FORM_SERVED_FROM_PARSED_BODY_SCOPE_KEY] = True  # rebind-ok: per-request flag auth's rewrites read


def is_form_served_from_parsed_body(request: Request) -> bool:
    return request.scope.get(_FORM_SERVED_FROM_PARSED_BODY_SCOPE_KEY) is True


async def can_rewrite_request_model(request: Request | None) -> bool:
    if request is not None and is_form_served_from_parsed_body(request):
        return True
    return await read_raw_json_body(request=request) is not None


def _safe_get_request_parsed_body(request: Request | None) -> dict[str, object] | None:
    if request is None:
        return None
    if hasattr(request, "scope") and "parsed_body" in request.scope and isinstance(request.scope["parsed_body"], tuple):
        accepted_keys, parsed_body = request.scope["parsed_body"]
        return {key: parsed_body[key] for key in accepted_keys}
    return None


safe_get_request_parsed_body: Final = _safe_get_request_parsed_body


def get_client_requested_model(request: Request | None) -> str | None:
    if request is None or not hasattr(request, "scope"):
        return None
    model: Final = request.scope.get(CLIENT_REQUESTED_MODEL_SCOPE_KEY)
    return model if isinstance(model, str) else None


def safe_get_request_query_params(request: Request | None) -> dict:
    if request is None:
        return {}
    try:
        if hasattr(request, "query_params"):
            return dict(request.query_params)
        return {}
    except Exception as e:
        verbose_proxy_logger.debug("Unexpected error reading request query params - %s", e)
        return {}


_safe_get_request_query_params: Final = safe_get_request_query_params


def safe_set_request_parsed_body(
    request: Request | None,
    parsed_body: Mapping[str, object],
) -> None:
    try:
        if request is None:
            return
        request.scope["parsed_body"] = (tuple(parsed_body.keys()), parsed_body)
    except Exception as e:
        verbose_proxy_logger.debug("Unexpected error setting request parsed body - %s", e)


_safe_set_request_parsed_body: Final = safe_set_request_parsed_body


def detach_request_parsed_body(
    request: Request, request_data: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the client's body copy, which the base tag merges write into
    client_body: Final = dict(request_data)
    cached: Final[object] = request.scope.get("parsed_body")
    if isinstance(cached, tuple) and cached[1] is request_data:
        request.scope["parsed_body"] = (cached[0], client_body)  # rebind-ok: cache holds the client copy
    return client_body


def rewrite_request_model(
    request_data: dict[str, object],  # mutable-ok: the request body is rewritten in place for every downstream reader
    request: Request | None,
    model: str,
) -> None:
    """Point the auth-time payload, the parsed-body cache, ``request.json()`` and ``request.body()`` at ``model``.
    The cache and raw body keep only the keys the client sent, not params auth merged into ``request_data``.
    """
    request_data["model"] = model
    if request is None:
        return
    cached_body: Final = _safe_get_request_parsed_body(request=request)
    body: Final = (
        {**_JSON_REQUEST_BODY.validate_python(cached_body), "model": model} if cached_body is not None else request_data
    )
    safe_set_request_parsed_body(request=request, parsed_body=body)
    request._json = body  # pyright: ignore[reportPrivateUsage]  # Starlette JSON cache
    try:
        request._body = meteorjson.dumps(body)  # pyright: ignore[reportPrivateUsage]  # Starlette body cache
    except meteorjson.JSONEncodeError:
        exact_body: Final = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        request._body = exact_body  # pyright: ignore[reportPrivateUsage]  # rebind-ok: meteorjson cannot encode this body


def safe_get_request_headers(request: Request | None) -> dict[str, str]:
    """
    [Non-Blocking] Safely get the request headers.
    Caches the result on request.state to avoid re-creating dict(request.headers) per call.

    Warning: Callers must NOT mutate the returned dict — it is shared across
    all callers within the same request via the cache.
    """
    if request is None:
        return {}
    state: Final = getattr(request, "state", None)
    cached: Final[object] = getattr(state, "_cached_headers", None)
    if isinstance(cached, dict):
        return cached
    if cached is not None:
        verbose_proxy_logger.debug("Unexpected cached request headers type - %s", type(cached))
    try:
        headers = dict(request.headers)
    except Exception as e:
        verbose_proxy_logger.debug("Unexpected error reading request headers - %s", e)
        headers = {}
    try:
        if state is not None:
            state._cached_headers = headers
    except Exception:
        pass  # request.state may not be available in all contexts
    return headers


_safe_get_request_headers: Final = safe_get_request_headers


def check_file_size_under_limit(
    request_data: dict,
    file: UploadFile,
    router_model_names: Collection[str],
) -> bool:
    """
    Check if any files passed in request are under max_file_size_mb

    Returns True -> when file size is under max_file_size_mb limit
    Raises ProxyException -> when file size is over max_file_size_mb limit or not a premium_user
    """
    from litellm.proxy.proxy_server import (
        CommonProxyErrors,
        ProxyException,
        llm_router,
        premium_user,
    )

    file_contents_size: Final = file.size or 0
    file_content_size_in_mb: Final = file_contents_size / (1024 * 1024)
    if "metadata" not in request_data:
        request_data["metadata"] = {}
    request_data["metadata"]["file_size_in_mb"] = file_content_size_in_mb
    max_file_size_mb = None

    if llm_router is not None and request_data["model"] in router_model_names:
        try:
            deployment: Final[Deployment | None] = llm_router.registry().deployments(
                request_data["model"], source="first_in_group"
            )
            if (
                deployment
                and deployment.litellm_params is not None
                and deployment.litellm_params.max_file_size_mb is not None
            ):
                max_file_size_mb = deployment.litellm_params.max_file_size_mb
        except Exception as e:
            verbose_proxy_logger.error("Got error when checking file size: %s", (str(e)))

    if max_file_size_mb is not None:
        verbose_proxy_logger.debug(
            "Checking file size, file content size=%s, max_file_size_mb=%s",
            file_content_size_in_mb,
            max_file_size_mb,
        )
        if not premium_user:
            raise ProxyException(
                message=f"Tried setting max_file_size_mb for /audio/transcriptions. {CommonProxyErrors.not_premium_user.value}",
                code=status.HTTP_400_BAD_REQUEST,
                type="bad_request",
                param="file",
            )
        if file_content_size_in_mb > max_file_size_mb:
            raise ProxyException(
                message=f"File size is too large. Please check your file size. Passed file size: {file_content_size_in_mb} MB. Max file size: {max_file_size_mb} MB",
                code=status.HTTP_400_BAD_REQUEST,
                type="bad_request",
                param="file",
            )

    return True


async def get_form_data(request: Request) -> dict[str, Any]:
    """
    Read form data from request

    Handles when OpenAI SDKs pass form keys as `timestamp_granularities[]="word"` instead of `timestamp_granularities=["word", "sentence"]`
    """
    form: Final = await request.form()
    form_items: Final = tuple(form.multi_items() if hasattr(form, "multi_items") else form.items())
    array_keys: Final = frozenset(key[:-2] for key, _ in form_items if key.endswith("[]"))
    normalized_items: Final = tuple((key.removesuffix("[]"), value) for key, value in form_items)
    normalized_keys: Final = tuple(dict.fromkeys(key for key, _ in normalized_items))
    return {
        key: [value for item_key, value in normalized_items if item_key == key]
        if key in array_keys
        else next(value for item_key, value in reversed(normalized_items) if item_key == key)
        for key in normalized_keys
    }


async def convert_upload_files_to_file_data(
    form_data: Mapping[str, object],
) -> dict[str, Any]:
    """
    Convert FastAPI UploadFile objects to file data tuples for litellm.

    Converts UploadFile objects to tuples of (filename, content, content_type)
    which is the format expected by httpx and litellm's HTTP handlers.

    Args:
        form_data: Dictionary containing form data with potential UploadFile objects

    Returns:
        Dictionary with UploadFile objects converted to file data tuples

    Example:
        ```python
        form_data = await get_form_data(request)
        data = await convert_upload_files_to_file_data(form_data)
        # data["files"] is now [(filename, content, content_type), ...]
        ```
    """
    data: Final = {}
    for key, value in form_data.items():
        values = as_object_list(value)
        if values is not None:
            # Check if it's a list of UploadFile objects
            if values and has_attributes(values[0], _ReadableUpload, "read"):
                files: list[tuple[str | None, bytes, str | None]] = []
                for f in values:
                    file_content = await require_attributes(f, _ReadableUpload, "read").read()
                    file_info = require_attributes(f, _UploadedFileInfo, "filename", "content_type")
                    # Create tuple: (filename, content, content_type)
                    files.append((file_info.filename, file_content, file_info.content_type))
                data[key] = files
            else:
                data[key] = value
        elif has_attributes(value, _ReadableUpload, "read"):
            # Single UploadFile object - read and convert to list for consistency
            file_content = await value.read()
            upload_info = require_attributes(value, _UploadedFileInfo, "filename", "content_type")
            data[key] = [(upload_info.filename, file_content, upload_info.content_type)]
        else:
            # Regular form field
            data[key] = value
    return data


async def get_request_body(request: Request) -> dict[str, object]:
    """
    Read the request body and parse it as JSON.
    """
    if request.method == "POST":
        content_type: Final = request.headers.get("content-type", "")
        if is_json_content_type(content_type):
            return await read_request_body(request)
        elif is_form_content_type(content_type):
            return await get_form_data(request)
        else:
            raise ValueError(f"Unsupported content type: {content_type}")
    return {}


def extract_nested_form_metadata(
    form_data: Mapping[str, object], prefix: str = "litellm_metadata["
) -> dict[str, object]:
    """
    Extract nested metadata from form data with bracket notation.

    Handles form data that uses bracket notation to represent nested dictionaries,
    such as litellm_metadata[spend_logs_metadata][owner] = "value".

    This is commonly encountered when SDKs or clients send form data with nested
    structures using bracket notation instead of JSON.

    Args:
        form_data: Dictionary containing form data (from request.form())
        prefix: The prefix to look for in form keys (default: "litellm_metadata[")

    Returns:
        Dictionary with nested structure reconstructed from bracket notation

    Example:
        Input form_data:
        {
            "litellm_metadata[spend_logs_metadata][owner]": "john",
            "litellm_metadata[spend_logs_metadata][team]": "engineering",
            "litellm_metadata[tags]": "production",
            "other_field": "value"
        }

        Output:
        {
            "spend_logs_metadata": {
                "owner": "john",
                "team": "engineering"
            },
            "tags": "production"
        }
    """
    if not form_data:
        return {}

    metadata: Final[dict[str, object]] = {}

    for key, value in form_data.items():
        # Skip keys that don't start with the prefix
        if not isinstance(key, str) or not key.startswith(prefix):
            continue

        # Skip UploadFile objects - they should not be in metadata
        if isinstance(value, UploadFile):
            verbose_proxy_logger.warning("Skipping UploadFile in metadata extraction for key: %s", key)
            continue

        # Extract the nested path from bracket notation
        # Example: "litellm_metadata[spend_logs_metadata][owner]" -> ["spend_logs_metadata", "owner"]
        try:
            # Remove the prefix and strip trailing ']'
            path_string = key.replace(prefix, "").rstrip("]")

            # Split by "][" to get individual path parts
            parts = path_string.split("][")

            if not parts or not parts[0]:
                verbose_proxy_logger.warning("Invalid metadata key format (empty path): %s", key)
                continue

            # Navigate/create nested dictionary structure
            current = metadata
            for part in parts[:-1]:
                if not isinstance(current, dict):
                    verbose_proxy_logger.warning(
                        "Cannot create nested path - intermediate value is not a dict at: %s", part
                    )
                    break
                current = current.setdefault(part, {})
            else:
                # Set the final value (only if we didn't break out of the loop)
                if isinstance(current, dict):
                    current[parts[-1]] = value
                else:
                    verbose_proxy_logger.warning("Cannot set value - parent is not a dict for key: %s", key)

        except Exception as e:
            verbose_proxy_logger.error("Error parsing metadata key '%s': %s", key, e)
            continue

    return metadata


def get_tags_from_request_body(request_body: Mapping[str, object]) -> list[str]:
    """
    Extract tags from request body metadata.

    Args:
        request_body: The request body dictionary

    Returns:
        List of tag names (strings), empty list if no valid tags found
    """
    metadata_variable_name: Final = get_metadata_variable_name_from_kwargs(request_body)
    metadata = request_body.get(metadata_variable_name)
    # metadata can arrive as a JSON string from multipart/form-data or extra_body;
    # coerce defensively so .get() below never raises AttributeError.
    if isinstance(metadata, str):
        decoded: Final = decode_json_within_nesting_limit(metadata)
        metadata = (as_str_mapping(decoded.value) if isinstance(decoded, DecodedJson) else None) or {}
    elif not isinstance(metadata, dict):
        metadata = {}
    tags_in_metadata: Final[object] = metadata.get("tags", [])
    tags_in_request_body: Final[object] = request_body.get("tags", [])
    combined_tags: Final[list[str]] = []

    ######################################
    # Only combine tags if they are lists
    ######################################
    if isinstance(tags_in_metadata, list):
        combined_tags.extend(tags_in_metadata)
    if isinstance(tags_in_request_body, list):
        combined_tags.extend(tags_in_request_body)
    ######################################
    return [tag for tag in combined_tags if isinstance(tag, str)]


def populate_request_with_path_params(request_data: dict[str, object], request: Request) -> dict[str, object]:
    """
    Copy FastAPI path params and query params into the request payload so downstream checks
    (e.g. vector store RBAC, organization RBAC) see them the same way as body params.

    Since path_params may not be available during dependency injection,
    we parse the URL path directly for known patterns.

    Args:
        request_data: The request data dictionary to populate
        request: The FastAPI Request object

    Returns:
        dict: Updated request_data with path parameters and query parameters added
    """
    # Add query parameters to request_data (for GET requests, etc.)
    query_params: Final = safe_get_request_query_params(request)
    if query_params:
        for key, value in query_params.items():
            # Don't overwrite existing values from request body
            request_data.setdefault(key, value)

    # Try to get path_params if available (sometimes populated by FastAPI)
    path_params: Final = getattr(request, "path_params", None)
    if isinstance(path_params, dict) and path_params:
        for key, value in path_params.items():
            if key == "vector_store_id":
                request_data.setdefault("vector_store_id", value)
                existing_ids = request_data.get("vector_store_ids")
                if isinstance(existing_ids, list):
                    if value not in existing_ids:
                        existing_ids.append(value)
                else:
                    request_data["vector_store_ids"] = [value]
                continue
            request_data.setdefault(key, value)
        return request_data

    # Fallback: parse the URL path directly to extract vector_store_id
    _add_vector_store_id_from_path(request_data=request_data, request=request)

    return request_data


def _add_vector_store_id_from_path(request_data: dict[str, object], request: Request) -> None:
    """
    Parse the request path to find /vector_stores/{vector_store_id}/... segments.

    When found, ensure both vector_store_id and vector_store_ids are populated.

    Args:
        request_data: The request data dictionary to populate
        request: The FastAPI Request object
    """
    # Inline import — auth_utils participates in a proxy import cycle.
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415

    path: Final = get_request_route(request)
    vector_store_match: Final = re.search(r"/vector_stores/([^/]+)/", path)
    if vector_store_match:
        vector_store_id: Final = vector_store_match.group(1)
        verbose_proxy_logger.debug(
            "populate_request_with_path_params: Extracted vector_store_id=%s from path=%s", vector_store_id, path
        )
        request_data.setdefault("vector_store_id", vector_store_id)
        existing_ids: Final = request_data.get("vector_store_ids")
        if isinstance(existing_ids, list):
            if vector_store_id not in existing_ids:
                existing_ids.append(vector_store_id)
        else:
            request_data["vector_store_ids"] = [vector_store_id]
