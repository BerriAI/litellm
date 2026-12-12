"""
Vertex AI forwards request ``labels`` to Cloud Billing, so proxy identity becomes labels only when the operator sets
``litellm.vertex_request_label_fields``. Identity resolves first and the ``user_api_key_`` prefix is reserved, so a
caller can neither evict nor forge it. Identity and ``spend_logs_metadata`` text is lowercased, every character Google's
label rules disallow becomes ``_``, and it is cut to 63 characters, so an alias like ``AI Platform`` still bills
under a compliant ``ai_platform`` label. An explicit ``labels`` param passes through verbatim. Claude also gets the
``requester_metadata`` keys the setting names, rewritten the same way, cut to 128 UTF-8 bytes, placed after the
operator's labels and capped at 32.
"""

from __future__ import annotations

import base64
import json
import unicodedata
from collections.abc import Iterable, Mapping
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias, TypeVar

from pydantic import TypeAdapter
from typing_extensions import TypeIs  # noqa: TID251  # TypeIs reaches typing only on 3.13

import litellm
from litellm.constants import (
    AGENT_ATTRIBUTION_METADATA_KEYS,
    END_USER_IP_METADATA_KEYS,
    LITELLM_CALL_ID_METADATA_KEYS,
    LITELLM_TRACE_CONTROL_METADATA_FIELDS,
    LOGGING_INTEGRATION_ID_METADATA_KEYS,
)

VERTEX_REQUEST_LABELS_MAX: Final = 64
VERTEX_PARTNER_REQUEST_LABELS_MAX: Final = 32
VERTEX_REQUEST_LABEL_MAX_CHARS: Final = 63
VERTEX_PARTNER_REQUEST_LABEL_MAX_BYTES: Final = 128
VERTEX_REQUEST_LABEL_IDENTITY_PREFIX: Final = "user_api_key_"
VERTEX_REQUEST_LABEL_CLIENT_FIELD: Final = "spend_logs_metadata"
VERTEX_LABELS_HEADER: Final = "X-Vertex-AI-Labels"

_PARTNER_METADATA_TEXT_MAX_CHARS: Final = 256

_METADATA_PARAM_NAMES: Final = ("metadata", "litellm_metadata")
_KEY_START_CATEGORIES: Final = frozenset(("Ll", "Lo"))
_LABEL_CHARACTER_CATEGORIES: Final = frozenset(("Ll", "Lo", "Nd", "Nl", "No"))
_ANY_MAPPING: Final = TypeAdapter(Mapping[object, object])
_ANY_SEQUENCE: Final = TypeAdapter(tuple[object, ...])
_LITELLM_METADATA_KEYS: Final = (
    LITELLM_TRACE_CONTROL_METADATA_FIELDS
    | LITELLM_CALL_ID_METADATA_KEYS
    | frozenset(AGENT_ATTRIBUTION_METADATA_KEYS)
    | LOGGING_INTEGRATION_ID_METADATA_KEYS
    | END_USER_IP_METADATA_KEYS
)

Label: TypeAlias = tuple[str, str]
_HeaderValue = TypeVar("_HeaderValue")


def vertex_request_label_fields() -> tuple[str, ...]:
    configured: Final[object] = litellm.vertex_request_label_fields
    if isinstance(configured, str):
        return (configured,) if configured else ()
    if not isinstance(configured, (list, tuple)):
        return ()
    return tuple(field for field in _ANY_SEQUENCE.validate_python(configured) if isinstance(field, str))


def _is_label_character(character: str) -> bool:
    return character in "_-" or unicodedata.category(character) in _LABEL_CHARACTER_CATEGORIES


def _normalized(text: str) -> str:
    head: Final = text.lower()[:VERTEX_REQUEST_LABEL_MAX_CHARS]
    return "".join(character if _is_label_character(character) else "_" for character in head)


def _normalized_label(key: str, value: str) -> Label | None:
    normalized_key: Final = _normalized(key)
    if not normalized_key or unicodedata.category(normalized_key[0]) not in _KEY_START_CATEGORIES:
        return None
    return normalized_key, _normalized(value)


def _is_reserved(key: str) -> bool:
    return key.strip().lower().startswith(VERTEX_REQUEST_LABEL_IDENTITY_PREFIX)


def _is_mapping(value: object) -> TypeIs[Mapping[object, object]]:  # guard-ok: reads client metadata without copying it
    return isinstance(value, Mapping)


def vertex_metadata_sources(litellm_params: Mapping[str, object]) -> tuple[Mapping[object, object], ...]:
    candidates: Final = (litellm_params.get(name) for name in _METADATA_PARAM_NAMES)
    return tuple(source for source in candidates if _is_mapping(source))


def string_labels(source: object) -> tuple[Label, ...]:
    if not _is_mapping(source):
        return ()
    return tuple((key, value) for key, value in source.items() if isinstance(key, str) and isinstance(value, str))


def _within_partner_bytes(text: str) -> str:
    return text.encode()[:VERTEX_PARTNER_REQUEST_LABEL_MAX_BYTES].decode(errors="ignore")


def _partner_label(key: str, value: str) -> Label | None:
    label: Final = _normalized_label(key[:_PARTNER_METADATA_TEXT_MAX_CHARS], value[:_PARTNER_METADATA_TEXT_MAX_CHARS])
    if label is None or label[0] in _LITELLM_METADATA_KEYS or _is_reserved(label[0]):
        return None
    return _within_partner_bytes(label[0]), _within_partner_bytes(label[1])


def _metadata_label_keys(allowed_fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        field
        for field in dict.fromkeys(allowed_fields)
        if field != VERTEX_REQUEST_LABEL_CLIENT_FIELD and not _is_reserved(field)
    )


def _named_string_pairs(source: object, keys: tuple[str, ...]) -> tuple[Label, ...]:
    if not _is_mapping(source):
        return ()
    pairs: Final = ((key, source.get(key)) for key in keys)
    return tuple((key, value) for key, value in pairs if isinstance(value, str))


def vertex_partner_metadata_labels(
    litellm_params: Mapping[str, object], allowed_fields: tuple[str, ...]
) -> Mapping[str, str]:
    """
    ``requester_metadata`` labels for a partner model, opt-in per key. Only the keys ``allowed_fields`` names besides
    the ``user_api_key_`` identity fields and ``spend_logs_metadata`` are read, matched exactly before any rewrite,
    from ``metadata`` before ``litellm_metadata``. LiteLLM's trace, agent and logging ids, the end user's IP and
    reserved ``user_api_key_`` keys stay out even when named. Each label is rewritten like identity text and cut to the
    128 UTF-8 bytes rawPredict accepts, since rawPredict rejects the whole request with a 400 for one label that breaks
    Google's rules, where Gemini's generateContent accepts it.
    """
    keys: Final = _metadata_label_keys(allowed_fields)
    sources: Final = vertex_metadata_sources(litellm_params) if keys else ()
    candidates: Final = (_named_string_pairs(source.get("requester_metadata"), keys) for source in sources)
    pairs: Final = next((labels for labels in candidates if labels), ())
    rewritten: Final = (_partner_label(key, value) for key, value in pairs)
    kept: Final = tuple(label for label in rewritten if label is not None)
    return MappingProxyType(dict(_first_occurrences(kept, VERTEX_PARTNER_REQUEST_LABELS_MAX)))


def _first_text(sources: tuple[Mapping[object, object], ...], field: str) -> str | None:
    return next((value for source in sources if isinstance(value := source.get(field), str)), None)


def _identity_label(sources: tuple[Mapping[object, object], ...], field: str) -> Label | None:
    value: Final = _first_text(sources, field)
    if value is None or not _is_reserved(field):
        return None
    return _normalized_label(field, value)


def _identity_labels(
    sources: tuple[Mapping[object, object], ...], allowed_fields: tuple[str, ...]
) -> tuple[Label, ...]:
    candidates: Final = (_identity_label(sources, field) for field in allowed_fields)
    return tuple(label for label in candidates if label is not None)


def _spend_logs_labels(sources: tuple[Mapping[object, object], ...]) -> tuple[Label, ...]:
    pairs: Final = chain.from_iterable(
        string_labels(source.get(VERTEX_REQUEST_LABEL_CLIENT_FIELD)) for source in sources
    )
    candidates: Final = (_normalized_label(key, value) for key, value in pairs)
    return tuple(label for label in candidates if label is not None)


def _first_occurrences(labels: tuple[Label, ...], max_labels: int) -> tuple[Label, ...]:
    first_value: Final = dict(reversed(labels))
    keys: Final = tuple(dict.fromkeys(key for key, _ in labels))
    return tuple((key, first_value[key]) for key in keys[:max_labels])


def resolve_vertex_request_labels(
    allowed_fields: tuple[str, ...],
    caller_labels: object,
    litellm_params: Mapping[str, object],
    max_labels: int,
) -> tuple[Label, ...]:
    """
    The labels to send for a Vertex request once ``allowed_fields`` (``vertex_request_label_fields()``) is non-empty.
    Identity comes first, then the caller's string labels minus the reserved prefix, then ``spend_logs_metadata``
    pairs when allowed, each key keeping its first value, up to ``max_labels``.
    """
    sources: Final = vertex_metadata_sources(litellm_params)
    spend_logs: Final = _spend_logs_labels(sources) if VERTEX_REQUEST_LABEL_CLIENT_FIELD in allowed_fields else ()
    client: Final = tuple(label for label in (*string_labels(caller_labels), *spend_logs) if not _is_reserved(label[0]))
    return _first_occurrences((*_identity_labels(sources, allowed_fields), *client), max_labels)


def is_vertex_labels_header(name: str) -> bool:
    return name.lower() == VERTEX_LABELS_HEADER.lower()


def caller_labels_header_names(header_names: Iterable[str]) -> tuple[str, ...]:
    """
    The ``X-Vertex-AI-Labels`` headers a Vertex call that carries ``labels`` in its body drops once
    ``litellm.vertex_request_label_fields`` is set, since a caller-set header would bill beside the resolved labels.
    """
    return tuple(filter(is_vertex_labels_header, header_names)) if vertex_request_label_fields() else ()


def without_caller_labels_header(headers: Mapping[str, _HeaderValue]) -> Mapping[str, _HeaderValue]:
    dropped: Final = caller_labels_header_names(headers)
    return {name: value for name, value in headers.items() if name not in dropped}


def _decoded_labels_header(encoded: object) -> object:
    if not isinstance(encoded, str):
        return None
    try:
        return _ANY_MAPPING.validate_json(base64.b64decode(encoded, validate=True))
    except ValueError:
        return None


def vertex_partner_labels_header(
    allowed_fields: tuple[str, ...],
    caller_labels: object,
    outbound_headers: Mapping[str, object],
    litellm_params: Mapping[str, object],
    metadata_labels: Mapping[str, str] = MappingProxyType({}),
) -> str | None:
    """
    The ``X-Vertex-AI-Labels`` value for a partner model call once ``allowed_fields`` is non-empty. A decodable labels
    header the caller already set stands in for ``caller_labels`` and ``metadata_labels``, as it does with the setting
    off, and the result replaces it. ``metadata_labels`` follow the identity and ``spend_logs_metadata`` labels, so a
    client's metadata can neither change an operator's label nor push it past the cap.
    """
    caller_header: Final = next(
        (value for name, value in outbound_headers.items() if is_vertex_labels_header(name)), None
    )
    decoded_header: Final = _decoded_labels_header(caller_header)
    resolved: Final = resolve_vertex_request_labels(
        allowed_fields,
        caller_labels if decoded_header is None else decoded_header,
        litellm_params,
        VERTEX_PARTNER_REQUEST_LABELS_MAX,
    )
    trailing: Final = () if decoded_header is not None else tuple(metadata_labels.items())
    labels: Final = _first_occurrences((*resolved, *trailing), VERTEX_PARTNER_REQUEST_LABELS_MAX)
    return base64.b64encode(json.dumps(dict(labels)).encode()).decode() if labels else None
