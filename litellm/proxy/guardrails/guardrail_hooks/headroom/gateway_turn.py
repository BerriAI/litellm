from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias, get_args, get_type_hints

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.provider_affinity import get_caller_session_id
from litellm.llms.anthropic.common_utils import merge_anthropic_beta_headers
from litellm.proxy.guardrails.guardrail_hooks.content_text import (
    content_to_text,
    is_all_text_parts,
)
from litellm.types.llms.anthropic import AnthropicOutputConfig
from litellm.types.llms.openai import REASONING_EFFORT
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import HeadroomCompressionMode, HeadroomRequestField
from litellm.types.utils import AppliedRequestField

ROW_KEYS: Final = ("messages", "input")
_REWRITABLE_KEYS: Final = (*ROW_KEYS, "system", "instructions", "tools", "tool_choice")
_SENT_KEYS: Final = (*_REWRITABLE_KEYS, "model", "max_tokens", "max_output_tokens", "stream")
# Where each wire shape carries the effort level (Chat Completions, Responses, Anthropic Messages) and the
# levels that shape takes.
# Every level from lowest to highest; Anthropic's levels are a subset.
_EFFORT_ORDER: Final[tuple[str, ...]] = get_args(REASONING_EFFORT)
_OPENAI_EFFORTS: Final = frozenset(_EFFORT_ORDER)
_EFFORT_LEVELS: Final = {
    "reasoning_effort": _OPENAI_EFFORTS,
    "reasoning": _OPENAI_EFFORTS,
    "output_config": frozenset(get_args(get_type_hints(AnthropicOutputConfig)["effort"])),
}
_EFFORT_KEYS: Final = tuple(_EFFORT_LEVELS)
_ANTHROPIC_BETA: Final = "anthropic-beta"
_TOOL_CREDENTIAL_KEYS: Final = ("authorization", "headers")
_STAT_KEYS: Final = (
    "tokens_before",
    "tokens_after",
    "tokens_saved",
    "tool_tokens_saved",
    "compression_ratio",
    "transforms_applied",
)


@dataclass(frozen=True, slots=True)
class Rewritten:
    body: Mapping[str, object]
    anthropic_beta: str | None
    stats: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Unsupported:
    status_code: int


@dataclass(frozen=True, slots=True)
class Failed:
    error: str
    detail: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class TimedOut:
    detail: Mapping[str, object]


GatewayOutcome: TypeAlias = Rewritten | Unsupported | Failed | TimedOut


def _count(value: object) -> int | float | None:
    return None if isinstance(value, bool) or not isinstance(value, (int, float)) else value


def compression_stats(answer: Mapping[str, object]) -> Mapping[str, object]:
    stats: Final = {key: answer[key] for key in _STAT_KEYS if key in answer}
    before: Final = _count(stats.get("tokens_before"))
    after: Final = _count(stats.get("tokens_after"))
    if "tokens_saved" in stats or before is None or after is None:
        return stats
    return {**stats, "tokens_saved": before - after}


def _without_cache_control(part: object) -> object:
    fields: Final = as_str_mapping(part)
    return part if fields is None else {key: value for key, value in fields.items() if key != "cache_control"}


def _conversation_key(row: Mapping[str, object] | None) -> object:
    content: Final = None if row is None else row.get("content")
    if isinstance(content, str) or is_all_text_parts(content):
        return content_to_text(content)
    parts: Final = as_object_list(content)
    return content if parts is None else [_without_cache_control(part) for part in parts]


def gateway_session_id(
    request: Mapping[str, object],
    rows: Sequence[object],
    model: str | None,
    mode: HeadroomCompressionMode,
    tenant: tuple[object, ...],
) -> str | None:
    """Only the caller's own session id opens a Headroom session, since one key can serve many end users
    whose conversations start alike. Claude Code's subagents reuse their parent's session id, so the first
    user row tells them apart, read without cache_control because clients move it every turn."""
    caller_session: Final = get_caller_session_id(request)
    if not caller_session:
        return None
    user_rows: Final = (fields for fields in map(as_str_mapping, rows) if fields and fields.get("role") == "user")
    identity: Final = json.dumps(
        [
            "headroom-gateway-session-v1",
            tenant,
            request.get("user"),
            caller_session,
            model,
            mode,
            _conversation_key(next(user_rows, None)),
        ],
        sort_keys=True,
        default=str,
    )
    return f"litellm-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:32]}"


def _carries_credentials(tool: object) -> bool:
    fields: Final = as_str_mapping(tool) or {}
    return any(key in fields for key in _TOOL_CREDENTIAL_KEYS)


def carries_tool_credentials(tools: object) -> bool:
    return any(map(_carries_credentials, as_object_list(tools) or ()))


def client_anthropic_beta(request: Mapping[str, object]) -> str | None:
    proxy_request: Final = as_str_mapping(request.get("proxy_server_request"))
    headers: Final = as_str_mapping(proxy_request.get("headers")) if proxy_request else None
    values: Final = (value for name, value in (headers or {}).items() if name.lower() == _ANTHROPIC_BETA)
    return next((value for value in values if isinstance(value, str)), None)


def _effort_level(value: object) -> object | None:
    """The effort level alone, since Headroom only needs the level and never the rest of the caller's object."""
    if isinstance(value, str):
        return value
    fields: Final = as_str_mapping(value) or {}
    return {"effort": fields["effort"]} if "effort" in fields else None


def _sent_efforts(request: Mapping[str, object], fields: frozenset[HeadroomRequestField]) -> Mapping[str, object]:
    levels: Final = (
        (key, _effort_level(request.get(key))) for key in (_EFFORT_KEYS if "reasoning_effort" in fields else ())
    )
    return {key: level for key, level in levels if level is not None}


def gateway_payload(
    request: Mapping[str, object],
    model: str | None,
    mode: HeadroomCompressionMode,
    session_id: str | None,
    client_beta: str | None,
    fields: frozenset[HeadroomRequestField] = frozenset(),
) -> Mapping[str, object]:
    return {
        **{key: request[key] for key in _SENT_KEYS if key in request},
        **_sent_efforts(request, fields),
        **({"model": model} if model else {}),
        "config": {"mode": mode, **({"session_id": session_id} if session_id else {})},
        "gateway": {
            "can_redrive": False,
            "can_relay_response": False,
            "request_headers": {_ANTHROPIC_BETA: client_beta} if client_beta else {},
        },
    }


def _anthropic_beta(headers: object) -> str | None:
    fields: Final = as_str_mapping(headers) or {}
    values: Final = (value for name, value in fields.items() if name.lower() == _ANTHROPIC_BETA)
    return next((value for value in values if isinstance(value, str) and value.strip()), None)


def _error_type(answer: object) -> object:
    error: Final = as_str_mapping((as_str_mapping(answer) or {}).get("error"))
    return error.get("type") if error else None


def read_answer(status_code: int, text: str, answer: object, row_key: str) -> GatewayOutcome:
    if status_code == 503 and _error_type(answer) == "compression_timeout":
        return TimedOut({"status_code": status_code, "body": text[:500]})
    if status_code >= 500 or 300 <= status_code < 400:
        return Failed("Headroom compression service returned an error", {"status_code": status_code, "body": text})
    if status_code >= 400:
        return Unsupported(status_code)
    fields: Final = as_str_mapping(answer)
    if fields is None:
        return Failed("Headroom compression service returned unexpected response shape", {"body": text[:500]})
    if "body" not in fields and "messages" in fields:
        return Unsupported(status_code)
    body: Final = as_str_mapping(fields.get("body"))
    rows: Final = body.get(row_key) if body else None
    if body is None or not isinstance(rows, list) or not rows:
        return Unsupported(status_code)
    return Rewritten(body, _anthropic_beta(fields.get("headers")), compression_stats(fields))


def request_rewrites(
    payload: Mapping[str, object], body: Mapping[str, object]
) -> tuple[Mapping[str, object], tuple[str, ...]]:
    """Headroom leaves out a tool_choice naming a tool it deferred. Any other key it leaves out stays as sent."""
    sent: Final = tuple(key for key in _REWRITABLE_KEYS if key in payload)
    return {key: body[key] for key in sent if key in body}, tuple(
        key for key in sent if key == "tool_choice" and key not in body
    )


def _known_level(levels: frozenset[str], value: object) -> str | None:
    return value if isinstance(value, str) and value in levels else None


def _lowers(sent_level: object, returned_level: str | None) -> bool:
    """Whether ``returned_level`` is below the caller's level. Headroom may lower effort, never raise it, so it never
    spends more than the caller asked for."""
    return (
        returned_level is not None
        and isinstance(sent_level, str)
        and sent_level in _EFFORT_ORDER
        and _EFFORT_ORDER.index(returned_level) < _EFFORT_ORDER.index(sent_level)
    )


def _returned_effort(levels: frozenset[str], sent: object, returned: object) -> object | None:
    """The sent effort value carrying the lower level Headroom returned, or None when there is no lower known level."""
    if isinstance(sent, str):
        level: Final = _known_level(levels, returned)
        return level if _lowers(sent, level) else None
    sent_fields: Final = as_str_mapping(sent) or {}
    returned_level: Final = _known_level(levels, (as_str_mapping(returned) or {}).get("effort"))
    return {**sent_fields, "effort": returned_level} if _lowers(sent_fields.get("effort"), returned_level) else None


def effort_rewrites(request: Mapping[str, object], body: Mapping[str, object]) -> Mapping[str, object]:
    """Headroom may lower the effort level the caller set, never add one, raise it or change the rest of its object."""
    changed: Final = (
        (key, _returned_effort(levels, request[key], body.get(key)))
        for key, levels in _EFFORT_LEVELS.items()
        if key in request
    )
    return {key: value for key, value in changed if value is not None}


def _known_effort(key: str, value: object) -> str | None:
    level: Final = value if isinstance(value, str) else (as_str_mapping(value) or {}).get("effort")
    return _known_level(_EFFORT_LEVELS[key], level)


def efforts_within(efforts: Mapping[str, object], levels: Sequence[str]) -> Mapping[str, object]:
    return {key: value for key, value in efforts.items() if _known_effort(key, value) in levels}


def applied_request_fields(
    request: Mapping[str, object], fields: Mapping[str, object]
) -> Mapping[str, AppliedRequestField]:
    """What a spend log keeps of the fields Headroom changed: model names and known effort levels, never the rest of
    an effort object, whose output format can quote the caller's prompt."""
    return {
        "model" if key == "model" else "reasoning_effort": (
            {"sent": str(request.get(key)), "applied": str(value)}
            if key == "model"
            else {"sent": _known_effort(key, request.get(key)), "applied": _known_effort(key, value)}
        )
        for key, value in fields.items()
    }


def extra_headers_with_beta(existing: object, beta: str | None) -> Mapping[str, object] | None:
    if beta is None:
        return None
    current: Final = as_str_mapping(existing) or {}
    others: Final = {name: value for name, value in current.items() if name.lower() != _ANTHROPIC_BETA}
    return {**others, _ANTHROPIC_BETA: merge_anthropic_beta_headers(_anthropic_beta(current), beta)}
