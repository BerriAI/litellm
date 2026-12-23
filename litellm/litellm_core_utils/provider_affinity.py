import re
from collections.abc import Mapping
from typing import Final

from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    SESSION_ID_FROM_TRACE_ID_PARAM_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping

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


def _header(source: object, name: str) -> str | None:
    headers: Final = as_str_mapping(_get_value(source, "headers")) or {}
    value: Final = next((value for key, value in headers.items() if key.lower() == name), None)
    return value if isinstance(value, str) and value else None


def get_trace_header(source: object) -> str | None:
    """The ``x-litellm-trace-id`` in a request's or metadata's headers. A sub-call that copies its parent's session id
    has to carry it, since that session id may be this trace id."""
    return _header(source, "x-litellm-trace-id")


def get_caller_session_id(litellm_params: object | None) -> str | None:
    """Resolve a caller conversation without accepting a generated session or a promoted trace id."""
    if litellm_params is None:
        return None
    metadata_values: Final = _metadata_values(litellm_params)
    preserved_session: Final = next(
        (
            value
            for metadata in metadata_values
            if isinstance(value := _get_value(metadata, CALLER_SESSION_ID_METADATA_KEY), str) and value
        ),
        None,
    )
    if preserved_session:
        return preserved_session
    direct_session: Final = _get_value(litellm_params, "session_id")
    if isinstance(direct_session, str) and direct_session:
        return direct_session

    proxy_request: Final = _get_value(litellm_params, "proxy_server_request")
    trace_headers: Final = tuple(get_trace_header(source) for source in (proxy_request, *metadata_values))
    candidates: Final = (
        get_caller_litellm_session_id(litellm_params),
        *(
            _get_value(metadata, "session_id")
            for metadata in metadata_values
            if not _get_value(metadata, SESSION_ID_GENERATED_METADATA_KEY)
        ),
    )
    return next(
        (value for value in candidates if isinstance(value, str) and value and value not in trace_headers), None
    )


def get_sent_session_id(litellm_params: Mapping[str, object]) -> str | None:
    """The session id the caller sent with this request, never the one a continued response takes from its first turn."""
    continues_response: Final = any(
        _get_value(metadata, PREVIOUS_RESPONSE_IDS_METADATA_KEY) is not None
        for metadata in _metadata_values(litellm_params)
    )
    own_metadata: Final = {
        key: {name: value for name, value in metadata.items() if name != CALLER_SESSION_ID_METADATA_KEY}
        for key in ("metadata", "litellm_metadata")
        if continues_response and (metadata := as_str_mapping(litellm_params.get(key))) is not None
    }
    own_params: Final = {**litellm_params, **own_metadata}
    header_sessions: Final = (_header(metadata, "x-litellm-session-id") for metadata in _metadata_values(own_params))
    body: Final = _get_value(litellm_params.get("proxy_server_request"), "body") if continues_response else None
    return get_caller_session_id(own_params) or next(filter(None, header_sessions), None) or get_caller_session_id(body)


ANTHROPIC_MESSAGES_PROTOCOL_HEADERS: Final = frozenset({"anthropic-beta", "anthropic-version"})


def add_provider_affinity_header(
    headers: Mapping[str, object],
    litellm_params: object | None,
    default_header: str | None = None,
    provider_owned_headers: frozenset[str] = frozenset(),
) -> dict[str, object]:  # mutable-ok: downstream handlers add auth and signing headers
    header_name: Final = _get_provider_affinity_header_name(litellm_params, default_header)
    if (
        header_name is None
        or header_name.lower() in provider_owned_headers
        or any(key.lower() == header_name.lower() for key in headers)
    ):
        return dict(headers)

    session_id: Final = get_stable_session_id(litellm_params)
    if session_id is None:
        return dict(headers)
    if any(character != "\t" and (character < " " or character == "\x7f") for character in session_id):
        raise ValueError("session_id cannot contain HTTP header control characters")
    if not session_id.isascii():
        raise ValueError("session_id must be ASCII to be sent as a provider affinity header")
    return {**headers, header_name: session_id}
