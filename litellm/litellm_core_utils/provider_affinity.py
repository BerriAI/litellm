import re
import uuid
from collections.abc import Mapping
from typing import Final

from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    SENT_SESSION_ID_PARAM_KEY,
    SESSION_ID_FROM_TRACE_ID_PARAM_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, is_codex_user_agent

_HTTP_HEADER_NAME_PATTERN: Final = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_FORBIDDEN_AFFINITY_HEADERS: Final = frozenset(
    {
        "api-key",
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "cookie",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "set-cookie",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "www-authenticate",
        "x-api-key",
        "x-goog-api-key",
    }
)


_VENDOR_SESSION_HEADER_PATTERN: Final = re.compile(r"^x-.+-session-id$")
_CODEX_SESSION_HEADERS: Final = ("session-id", "session_id", "thread-id", "conversation_id")
_SESSION_ID_VALUE_PATTERN: Final = re.compile(r"^[a-zA-Z0-9_\-]{8,}$")


def validate_provider_affinity_header_name(header: str) -> str:
    if not _HTTP_HEADER_NAME_PATTERN.fullmatch(header):
        raise ValueError("provider_affinity_header must be a valid HTTP header name")
    if header.lower() in _FORBIDDEN_AFFINITY_HEADERS:
        raise ValueError("provider_affinity_header cannot be an authentication, cookie, or transport header")
    return header


def _get_value(value: object, key: str) -> object | None:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _get_provider_affinity_header_name(litellm_params: object | None, default_header: str | None = None) -> str | None:
    header: Final = _get_value(litellm_params, "provider_affinity_header") if litellm_params is not None else None
    if header is None:
        return default_header
    if not isinstance(header, str):
        raise TypeError("provider_affinity_header must be a string")
    return validate_provider_affinity_header_name(header)


def _metadata_values(litellm_params: object) -> tuple[object, ...]:
    return tuple(
        value for key in ("metadata", "litellm_metadata") if (value := _get_value(litellm_params, key)) is not None
    )


def _non_generated_litellm_session_id(litellm_params: object) -> str | None:
    has_generated_session_id: Final = any(
        _get_value(metadata, SESSION_ID_GENERATED_METADATA_KEY) for metadata in _metadata_values(litellm_params)
    )
    litellm_session_id: Final = _get_value(litellm_params, "litellm_session_id")
    return str(litellm_session_id) if litellm_session_id and not has_generated_session_id else None


def _metadata_session_id(litellm_params: object) -> str | None:
    for metadata in _metadata_values(litellm_params):
        if not _get_value(metadata, SESSION_ID_GENERATED_METADATA_KEY) and (
            value := _get_value(metadata, "session_id")
        ):
            return str(value)
    return None


def get_caller_litellm_session_id(litellm_params: object | None) -> str | None:
    if litellm_params is None or _get_value(litellm_params, SESSION_ID_FROM_TRACE_ID_PARAM_KEY):
        return None
    return _non_generated_litellm_session_id(litellm_params)


def get_requested_session_id(litellm_params: object | None) -> str | None:
    if litellm_params is None:
        return None
    direct_session_id: Final = _get_value(litellm_params, "session_id")
    return str(direct_session_id) if direct_session_id else _metadata_session_id(litellm_params)


def get_stable_session_id(litellm_params: object | None) -> str | None:
    if litellm_params is None:
        return None
    direct_session_id: Final = _get_value(litellm_params, "session_id")
    if direct_session_id:
        return str(direct_session_id)
    return _non_generated_litellm_session_id(litellm_params) or _metadata_session_id(litellm_params)


def _request_headers(source: object) -> Mapping[str, object]:
    return {key.lower(): value for key, value in (as_str_mapping(_get_value(source, "headers")) or {}).items()}


def _session_id_header(headers: Mapping[str, object]) -> str | None:
    """The session header, by the proxy's rules: LiteLLM's own, a vendor's, Codex's, then ``x-session-id``."""
    explicit: Final = headers.get("x-litellm-session-id")
    if isinstance(explicit, str) and explicit:
        return explicit
    codex_headers: Final = _CODEX_SESSION_HEADERS if is_codex_user_agent(str(headers.get("user-agent"))) else ()
    names: Final = (*filter(_VENDOR_SESSION_HEADER_PATTERN.match, headers), *codex_headers, "x-session-id")
    values: Final = (value for name in names if isinstance(value := headers.get(name), str))
    return next(filter(_SESSION_ID_VALUE_PATTERN.match, values), None)


def _resolve_caller_session(
    litellm_params: object, preserving_metadata: tuple[object, ...], trace_ids: tuple[object, ...]
) -> str | None:
    preserved_sessions: Final = (
        _get_value(metadata, CALLER_SESSION_ID_METADATA_KEY) for metadata in preserving_metadata
    )
    resolved: Final = (
        value
        for value in (
            get_caller_litellm_session_id(litellm_params),
            *(
                _get_value(metadata, "session_id")
                for metadata in _metadata_values(litellm_params)
                if not _get_value(metadata, SESSION_ID_GENERATED_METADATA_KEY)
            ),
        )
        if value not in trace_ids
    )
    candidates: Final = (*preserved_sessions, _get_value(litellm_params, "session_id"), *resolved)
    return next((value for value in candidates if isinstance(value, str) and value), None)


def get_caller_session_id(litellm_params: object | None) -> str | None:
    """Resolve a caller conversation without accepting a generated session or a promoted trace id."""
    if litellm_params is None:
        return None
    headers: Final = _request_headers(_get_value(litellm_params, "proxy_server_request"))
    return _resolve_caller_session(
        litellm_params, _metadata_values(litellm_params), (headers.get("x-litellm-trace-id"),)
    )


def get_sent_session_id(litellm_params: object | None) -> str | None:
    """The session the client sent with this request. Unlike ``get_caller_session_id``, a Responses follow-up never
    takes the first turn's session, and calls logged with only their headers are covered."""
    if litellm_params is None:
        return None
    passed_on: Final = _get_value(litellm_params, SENT_SESSION_ID_PARAM_KEY)
    if isinstance(passed_on, str):
        return passed_on or None
    metadata_values: Final = _metadata_values(litellm_params)
    chain_id: Final = _get_value(litellm_params, "litellm_trace_id")
    own_metadata: Final = tuple(
        metadata
        for metadata in metadata_values
        if not (
            _get_value(metadata, CALLER_SESSION_ID_METADATA_KEY) == chain_id
            and _get_value(metadata, PREVIOUS_RESPONSE_IDS_METADATA_KEY)
        )
    )
    request_headers: Final = tuple(
        map(_request_headers, (_get_value(litellm_params, "proxy_server_request"), *metadata_values))
    )
    trace_ids: Final = tuple(headers.get("x-litellm-trace-id") for headers in request_headers)
    return _resolve_caller_session(litellm_params, own_metadata, trace_ids) or next(
        filter(None, map(_session_id_header, request_headers)), None
    )


def sent_session_kwargs(*parent_scopes: object) -> Mapping[str, str]:
    """Tells a sub-call which session the caller sent, or that there was none. Its other session ids can be a trace id,
    and spend logs and other loggers rely on those."""
    return {SENT_SESSION_ID_PARAM_KEY: next(filter(None, map(get_sent_session_id, parent_scopes)), "")}


ANTHROPIC_MESSAGES_PROTOCOL_HEADERS: Final = frozenset({"anthropic-beta", "anthropic-version"})


_OPENCODE_SESSION_HEADER: Final = "x-opencode-session"


def _client_affinity_header_value(litellm_params: object | None, header_name: str) -> str | None:
    proxy_request: Final = _get_value(litellm_params, "proxy_server_request") if litellm_params is not None else None
    client_headers: Final = as_str_mapping(_get_value(proxy_request, "headers"))
    return next(
        (
            value.strip()
            for key, value in (client_headers or {}).items()
            if key.lower() == header_name.lower() and isinstance(value, str) and value.strip()
        ),
        None,
    )


def add_provider_affinity_header(
    headers: Mapping[str, object],
    litellm_params: object | None,
    default_header: str | None = None,
    provider_owned_headers: frozenset[str] = frozenset(),
    *,
    generate_session_id: bool = True,
) -> dict[str, object]:  # mutable-ok: downstream handlers add auth and signing headers
    header_name: Final = _get_provider_affinity_header_name(litellm_params, default_header)
    if header_name is None or header_name.lower() in provider_owned_headers:
        return dict(headers)
    existing_headers: Final = tuple(
        (key, value) for key, value in headers.items() if key.lower() == header_name.lower()
    )
    if any(not isinstance(value, str) or value.strip() for _, value in existing_headers):
        return dict(headers)
    filtered_headers: Final[Mapping[str, object]] = (
        {key: value for key, value in headers.items() if key.lower() != header_name.lower()}
        if existing_headers
        else headers
    )

    is_opencode_session: Final = (
        default_header == _OPENCODE_SESSION_HEADER and header_name.lower() == _OPENCODE_SESSION_HEADER
    )
    provided_session: Final = (
        _client_affinity_header_value(litellm_params, header_name) if is_opencode_session else None
    ) or get_stable_session_id(litellm_params)
    if provided_session is None and (not is_opencode_session or not generate_session_id):
        return dict(filtered_headers)
    session_id: Final = provided_session or str(uuid.uuid4())
    if any(character != "\t" and (character < " " or character == "\x7f") for character in session_id):
        raise ValueError("session_id cannot contain HTTP header control characters")
    if not session_id.isascii():
        raise ValueError("session_id must be ASCII to be sent as a provider affinity header")
    return {**filtered_headers, header_name: session_id}
