from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.provider_affinity import get_caller_session_id
from litellm.llms.anthropic.common_utils import merge_anthropic_beta_headers
from litellm.proxy.guardrails.guardrail_hooks.content_text import (
    content_to_text,
    is_all_text_parts,
)
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import HeadroomCompressionMode

ROW_KEYS: Final = ("messages", "input")
_REWRITABLE_KEYS: Final = (*ROW_KEYS, "system", "instructions", "tools", "tool_choice")
_SENT_KEYS: Final = (*_REWRITABLE_KEYS, "model", "max_tokens", "max_output_tokens", "stream")
_ANTHROPIC_BETA: Final = "anthropic-beta"
_OBLIGATION_REDRIVE: Final = "redrive"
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
    redrive_turn_id: str | None = None
    ccr_hashes: tuple[object, ...] = ()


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


def gateway_payload(
    request: Mapping[str, object],
    model: str | None,
    mode: HeadroomCompressionMode,
    session_id: str | None,
    client_beta: str | None,
    can_redrive: bool,
) -> Mapping[str, object]:
    return {
        **{key: request[key] for key in _SENT_KEYS if key in request},
        **({"model": model} if model else {}),
        "config": {"mode": mode, **({"session_id": session_id} if session_id else {})},
        "gateway": {
            "can_redrive": can_redrive,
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
    return Rewritten(
        body,
        _anthropic_beta(fields.get("headers")),
        compression_stats(fields),
        _redrive_turn_id(fields),
        tuple(as_object_list(fields.get("ccr_hashes")) or ()),
    )


def _redrive_turn_id(answer: Mapping[str, object]) -> str | None:
    """The turn Headroom will answer on /v1/compress/response, when it may ask for another model call."""
    turn_id: Final = answer.get("turn_id")
    obligations: Final = as_object_list(answer.get("obligations")) or ()
    return turn_id if isinstance(turn_id, str) and turn_id and _OBLIGATION_REDRIVE in obligations else None


def response_half_payload(turn_id: str, round_no: int, response: Mapping[str, object]) -> Mapping[str, object]:
    usage: Final = response.get("usage")
    return {
        "turn_id": turn_id,
        "round": round_no,
        "status": 200,
        "response": response,
        **({"usage": usage} if isinstance(usage, Mapping) and usage else {}),
    }


@dataclass(frozen=True, slots=True)
class RedriveRequest:
    messages: tuple[Mapping[str, object], ...]
    tools: tuple[Mapping[str, object], ...] | None
    round: int


_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_MESSAGE_ROLES: Final = frozenset(("system", "developer", "user", "assistant", "tool", "function"))


def _round(answer: Mapping[str, object]) -> int | None:
    value: Final = answer.get("round")
    return None if isinstance(value, bool) or not isinstance(value, int) else value


def turn_tools(*tool_lists: object) -> tuple[Mapping[str, object], ...]:
    listed: Final = chain.from_iterable(as_object_list(tools) or () for tools in tool_lists)
    return tuple(tool for tool in map(as_str_mapping, listed) if tool is not None)


def redrive_request(answer: object, allowed_tools: Sequence[Mapping[str, object]]) -> RedriveRequest | None:
    """The provider request Headroom asks for next, or None when the turn is done or the request is malformed.

    A re-drive may offer the model only tools the turn was already sent with, so Headroom's answer cannot add
    a tool that runs elsewhere (an MCP server, a hosted fetch) or carries credentials.
    """
    fields: Final = as_str_mapping(answer) or {}
    request: Final = as_str_mapping(fields.get("request"))
    round_no: Final = _round(fields)
    if fields.get("action") != "redrive" or request is None or round_no is None:
        return None
    tools: Final = request.get("tools")
    try:
        messages: Final = _ROWS.validate_python(request.get("messages"))
        checked_tools: Final = None if tools is None else _ROWS.validate_python(tools)
    except ValidationError:
        return None
    if checked_tools is not None and any(tool not in allowed_tools for tool in checked_tools):
        return None
    if not messages or any(message.get("role") not in _MESSAGE_ROLES for message in messages):
        return None
    return RedriveRequest(messages, checked_tools, round_no)


def _is_client_function_named(tool: object, name: str) -> bool:
    fields: Final = as_str_mapping(tool) or {}
    match fields.get("type"):
        case "function":
            return (as_str_mapping(fields.get("function")) or {}).get("name") == name
        case None | "custom":
            return fields.get("name") == name and as_str_mapping(fields.get("input_schema")) is not None
        case _:
            return False


def _only_client_functions_named(tools: object, name: str) -> bool:
    listed: Final = as_object_list(tools)
    return bool(listed) and all(_is_client_function_named(tool, name) for tool in listed or ())


def request_rewrites(
    payload: Mapping[str, object], body: Mapping[str, object], added_tool: str | None = None
) -> tuple[Mapping[str, object], tuple[str, ...]]:
    """Headroom leaves out a tool_choice naming a tool it deferred. Any other key it leaves out stays as sent.

    A request sent without tools takes Headroom's tools only when they are just ``added_tool``, the tool Headroom
    offers the model to fetch content it cut, defined as a function the client runs.
    """
    sent: Final = tuple(key for key in _REWRITABLE_KEYS if key in payload)
    tools: Final = body.get("tools")
    added: Final = (
        {"tools": tools}
        if added_tool is not None and "tools" not in payload and _only_client_functions_named(tools, added_tool)
        else {}
    )
    return {**{key: body[key] for key in sent if key in body}, **added}, tuple(
        key for key in sent if key == "tool_choice" and key not in body
    )


def extra_headers_with_beta(existing: object, beta: str | None) -> Mapping[str, object] | None:
    if beta is None:
        return None
    current: Final = as_str_mapping(existing) or {}
    others: Final = {name: value for name, value in current.items() if name.lower() != _ANTHROPIC_BETA}
    return {**others, _ANTHROPIC_BETA: merge_anthropic_beta_headers(_anthropic_beta(current), beta)}
