from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol, TypeGuard

import httpx
from fastapi import HTTPException
from httpx import Response as HttpxResponse
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.compression.compress import get_protected_indices
from litellm.constants import HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.prompt_templates.factory import (
    get_attribute_or_key,
    get_tool_calls_from_response,
    group_tool_exchanges,
    has_tool_with_name,
)
from litellm.litellm_core_utils.provider_affinity import get_caller_session_id
from litellm.litellm_core_utils.routing_common_utils import request_user_api_key_auth
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]
    httpxSpecialProvider,
)
from litellm.proxy.guardrails.guardrail_hooks.content_text import (
    assistant_text_from_response,
    content_to_text,
    is_all_text_parts,
    merge_rewritten_text_parts,
)
from litellm.proxy.spend_tracking.compression_savings import HEADROOM_GUARDRAIL_PROVIDER
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.integrations.custom_logger import (
    HEADROOM_INTERCEPTION_PREFIX,
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
    as_converted_stream,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
    HEADROOM_REQUEST_CONTEXT_KEY,
    HeadroomRequestContext,
)
from litellm.types.utils import CallTypes, GenericGuardrailAPIInputs, GuardrailStatus

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
    from litellm.types.guardrails import LitellmParams
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel

BYPASS_HEADER: Final = "x-headroom-bypass"
_STREAM_CONVERTIBLE_CALL_TYPES: Final = frozenset(
    (CallTypes.completion, CallTypes.acompletion, CallTypes.responses, CallTypes.aresponses)
)
# The shared GuardrailCallback client carries no per-call bound, so without this a
# stalled service holds the caller's request and a pooled connection for 600s or more.
_COMPRESS_TIMEOUT_SECONDS: Final = 60.0
HEADROOM_RETRIEVE_TOOL_NAME: Final = "headroom_retrieve"
_HASH_PATTERN: Final = re.compile(r"[a-f0-9]{12,24}")
_HASH_CACHE_TTL_SECONDS: Final = 15 * 60
# The provider request Headroom's gateway turn reads, and the part it may rewrite.
# Everything else in request_data is LiteLLM's own or the client's to keep.
_GATEWAY_REWRITABLE_KEYS: Final = ("messages", "input", "system", "instructions", "tools", "tool_choice")
_GATEWAY_BODY_KEYS: Final = (*_GATEWAY_REWRITABLE_KEYS, "model", "max_tokens", "max_output_tokens", "stream")
# How long a Headroom without the gateway turn is left alone before it's asked again,
# so a rolling upgrade or one old replica doesn't switch the feature off for good.
_GATEWAY_UNSUPPORTED_RETRY_SECONDS: Final = 300.0
_COMPRESS_STAT_KEYS: Final = (
    "tokens_before",
    "tokens_after",
    "tokens_saved",
    "tool_tokens_saved",
    "compression_ratio",
    "transforms_applied",
)
# Narrows the base class's bare-dict ``request_data`` at the boundary so its
# untranslated messages can be read with concrete types (values pass through by
# reference, so this is a shallow top-level reconstruction).
_REQUEST_DATA_ADAPTER: Final = TypeAdapter(dict[str, object])
_DECODED_JSON: Final = TypeAdapter(object)


class _JsonResponse(Protocol):
    def json(self) -> object: ...


class _SupportsGet(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


def _is_str_object_dict(value: object) -> TypeGuard[dict[str, object]]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, dict)


def _is_object_list(value: object) -> TypeGuard[list[object]]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, list)


def _flatten_messages_for_compression(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Collapse all-text list-of-parts content to plain strings for /v1/compress.

    The compression service's transforms only rewrite string content and skip
    the OpenAI list-of-parts shape, which is what every Anthropic-format
    request translates to. Only rows whose parts are ALL text are flattened:
    cache_control breakpoints are positional (each caches the prefix ending
    at its part), so merging text across a non-text part would move a later
    breakpoint to the other side of it. Rows with non-text parts are sent
    unchanged and pass through the service untouched.
    """
    flattened: Final[list[dict[str, object]]] = []
    for msg in messages:
        content = msg.get("content")
        if is_all_text_parts(content):
            text = content_to_text(content)
            if text:
                flattened.append({**msg, "content": text})
                continue
        flattened.append(msg)
    return flattened


def _restore_content_shapes(
    originals: list[dict[str, object]], returned: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Write compressed text back into each original row's content shape.

    Rows are matched positionally; the pairing is only trusted when the
    service kept the row count and every role lines up. If it restructured
    the conversation (e.g. dropped rows), its output is adopted as-is, which
    is the pre-flattening behavior.
    """
    if len(returned) != len(originals):
        return returned
    for orig, ret in zip(originals, returned):
        if orig.get("role") != ret.get("role"):
            return returned
    restored: Final[list[dict[str, object]]] = []
    for orig, ret in zip(originals, returned):
        orig_content = orig.get("content")
        ret_content = ret.get("content")
        if _is_object_list(orig_content) and isinstance(ret_content, str):
            if ret_content == content_to_text(orig_content):
                # Untouched row: keep the exact original parts, including
                # per-part fields like cache_control on later text parts.
                restored.append({**ret, "content": orig_content})
            else:
                restored.append({**ret, "content": merge_rewritten_text_parts(orig_content, ret_content)})
        else:
            restored.append(ret)
    return restored


def _tool_call_name(tool_call: Mapping[str, object]) -> str | None:
    function: Final = tool_call.get("function")
    if not _is_str_object_dict(function):
        return None
    name: Final = function.get("name")
    return name if isinstance(name, str) else None


def _is_retrieve_tool_name(name: str | None) -> bool:
    """Match the retrieve tool whether called directly or via the MCP gateway.

    Server-side the tool is ``headroom_retrieve``; exposed through LiteLLM's MCP
    gateway a client calls it as ``mcp__<server>__headroom_retrieve``.
    """
    return name is not None and (
        name == HEADROOM_RETRIEVE_TOOL_NAME or name.endswith(f"__{HEADROOM_RETRIEVE_TOOL_NAME}")
    )


def _retrieve_call_ids_in_message(message: Mapping[str, object]) -> frozenset[str]:
    if message.get("role") != "assistant":
        return frozenset()
    tool_calls: Final = message.get("tool_calls")
    if not _is_object_list(tool_calls):
        return frozenset()
    return frozenset(
        str(tool_call["id"])
        for tool_call in tool_calls
        if _is_str_object_dict(tool_call) and tool_call.get("id") and _is_retrieve_tool_name(_tool_call_name(tool_call))
    )


def _anthropic_tool_use_retrieve_id(block: object) -> str | None:
    if not _is_str_object_dict(block) or block.get("type") != "tool_use":
        return None
    name: Final = block.get("name")
    call_id: Final = block.get("id")
    if isinstance(name, str) and call_id is not None and _is_retrieve_tool_name(name):
        return str(call_id)
    return None


def _anthropic_retrieve_ids_in_message(message: Mapping[str, object]) -> frozenset[str]:
    content: Final = message.get("content")
    if not _is_object_list(content):
        return frozenset()
    return frozenset(call_id for block in content if (call_id := _anthropic_tool_use_retrieve_id(block)) is not None)


def _responses_retrieve_call_ids(item: Mapping[str, object]) -> frozenset[str]:
    name: Final = item.get("name")
    call_id: Final = item.get("call_id")
    if item.get("type") != "function_call" or not isinstance(name, str) or call_id is None:
        return frozenset()
    return frozenset({str(call_id)}) if _is_retrieve_tool_name(name) else frozenset()


def _raw_retrieve_call_ids(messages: object) -> frozenset[str]:
    """Retrieve-tool call ids read from the request's own, untranslated messages.

    The guardrail otherwise scans an OpenAI-translated view where a tool name
    over 64 chars is truncated to ``{prefix}_{hash}``, which drops the
    ``__headroom_retrieve`` suffix a long ``mcp__<server>__`` prefix pushes past
    the limit. Tool-call ids are never truncated, so pairing the tool result to
    an id read from the original request keeps the match intact. OpenAI
    ``tool_calls``, Anthropic ``tool_use`` blocks and Responses ``function_call``
    items are handled.
    """
    if not _is_object_list(messages):
        return frozenset()
    return frozenset(
        call_id
        for message in messages
        if _is_str_object_dict(message)
        for call_id in _retrieve_call_ids_in_message(message)
        | _anthropic_retrieve_ids_in_message(message)
        | _responses_retrieve_call_ids(message)
    )


def _retrieval_result_indices(
    messages: Sequence[Mapping[str, object]], extra_retrieve_call_ids: frozenset[str] = frozenset()
) -> frozenset[int]:
    """Indices of tool-result rows that carry ``headroom_retrieve`` output.

    When the retrieve tool is exposed to a client that runs its own tool loop
    (the LiteLLM MCP gateway path), the client executes the call and sends the
    recovered original content back as a tool result on the next turn. That
    content is exactly what a prior compression stubbed, so compressing it again
    re-derives the identical content hash: a no-op that strands the model on the
    marker and loops the agent. Hold those rows back so the expansion survives.

    ``extra_retrieve_call_ids`` carries ids recovered from the untruncated
    request so the pairing survives tool-name truncation (see
    ``_raw_retrieve_call_ids``).
    """
    retrieve_call_ids: Final = extra_retrieve_call_ids | frozenset(
        call_id for message in messages for call_id in _retrieve_call_ids_in_message(message)
    )
    if not retrieve_call_ids:
        return frozenset()
    return frozenset(
        index
        for index, message in enumerate(messages)
        if message.get("role") in ("tool", "function") and str(message.get("tool_call_id")) in retrieve_call_ids
    )


def _protected_indices(
    messages: Sequence[Mapping[str, object]], extra_retrieve_call_ids: frozenset[str] = frozenset()
) -> frozenset[int]:
    """Indices headroom must not send to the compression service.

    ``get_protected_indices`` is litellm's own compression policy: the system
    rows, the last user row, the last assistant row. Rows carrying just-retrieved
    ``headroom_retrieve`` output are added so re-compression can't collapse them
    back to the marker they were expanded from. The union is expanded over whole
    tool exchanges the way ``compress()`` expands it, so a protected assistant
    tool call cannot end up answered by a marker standing in for the result the
    model just asked for.

    Every assistant row is then withheld without expanding its tool exchange:
    the service protects assistant text blocks but has no gate for assistant
    strings, and the Anthropic adapter hands assistant blocks over as strings,
    so the model's own earlier tables came back rewritten and it imitated the
    shape. The tool results those turns asked for stay compressible.
    """
    protected: Final = frozenset(get_protected_indices(messages)) | _retrieval_result_indices(
        messages, extra_retrieve_call_ids
    )
    return (
        protected
        | frozenset(
            index
            for group in group_tool_exchanges(messages)
            if any(member in protected for member in group)
            for index in group
        )
        | frozenset(index for index, message in enumerate(messages) if message.get("role") == "assistant")
    )


def _restore_protected_messages(
    messages: Sequence[dict[str, object]],
    compressed: Sequence[dict[str, object]],
    protected_indices: frozenset[int],
) -> Sequence[dict[str, object]]:
    """Put the rows that were held back from compression at their original positions.

    Requires one returned row per row actually sent, which ``_call_compress``
    enforces; a service that changed the row count is treated as a failure
    there, because a reshaped conversation cannot be re-interleaved.
    """
    sent_positions: Final = tuple(index for index in range(len(messages)) if index not in protected_indices)
    compressed_by_index: Final = dict(zip(sent_positions, compressed))
    return [
        messages[index] if index in protected_indices else compressed_by_index[index] for index in range(len(messages))
    ]


def _build_compress_failure_detail(status_code: int, body: str) -> dict[str, object]:
    """Build error details for failed /v1/compress responses.

    Adds troubleshooting hints for known deployment-related errors while
    preserving the upstream status code and response body.
    """
    if status_code == 404:
        return {
            "status_code": status_code,
            "body": body,
            "hint": (
                "The Headroom compression endpoint returned HTTP 404. "
                "Verify that the configured Headroom endpoint is correct and that "
                "the compression endpoint is available. If you are using a "
                "self-hosted deployment, some deployments require enabling remote "
                "compression (for example, HEADROOM_COMPRESS_ALLOW_REMOTE=1)."
            ),
        }
    return {"status_code": status_code, "body": body}


def _read_ccr_hashes(body: Mapping[str, object]) -> frozenset[str]:
    ccr_hashes: Final = body.get("ccr_hashes")
    if not _is_object_list(ccr_hashes):
        return frozenset()
    return frozenset(
        hash_value.lower()
        for hash_value in ccr_hashes
        if isinstance(hash_value, str) and _HASH_PATTERN.fullmatch(hash_value.lower())
    )


@dataclass(frozen=True, slots=True)
class _CompressResult:
    messages: list[dict[str, object]]
    succeeded: bool
    stats: dict[str, object]
    ccr_hashes: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _TurnAnswered:
    answer: Mapping[str, object]
    body: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _TurnUnsupported:
    status_code: int


@dataclass(frozen=True, slots=True)
class _TurnFailed:
    """Headroom was down, or failed under fail_open, so the request goes through as it was."""


def _is_count(value: object) -> TypeGuard[int | float]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _compression_stats(body: Mapping[str, object]) -> Mapping[str, object]:
    """The savings Headroom reported. Spend tracking (extract_compression_saved_tokens)
    reads only tokens_saved, which the service can omit, so it's derived then."""
    stats: Final = {key: body[key] for key in _COMPRESS_STAT_KEYS if key in body}
    before: Final = stats.get("tokens_before")
    after: Final = stats.get("tokens_after")
    if "tokens_saved" in stats or not _is_count(before) or not _is_count(after):
        return stats
    return {**stats, "tokens_saved": before - after}


def _build_headroom_retrieve_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "description": (
                "Retrieve original content that was compressed by Headroom. "
                "Call this when you encounter a compression marker containing a hash."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": "The hex hash from the compression marker.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional search query for BM25-ranked retrieval.",
                    },
                },
                "required": ["hash"],
            },
        },
    }


def _request_tenant(request_data: Mapping[str, object]) -> tuple[object, ...] | None:
    """Who is calling, or None for a request with no caller on it."""
    auth: Final = request_user_api_key_auth(request_data)
    if not isinstance(auth, UserAPIKeyAuth):
        return None
    tenant: Final = (
        ("key", auth.api_key) if auth.api_key else ("principal", auth.org_id, auth.team_id, auth.user_id, auth.agent_id)
    )
    return tenant if any(tenant[1:]) else None


def _session_affinity(request_data: Mapping[str, object]) -> str | None:
    session_id: Final = get_caller_session_id(request_data)
    tenant: Final = _request_tenant(request_data)
    if not session_id or tenant is None:
        return None
    identity: Final = json.dumps(["headroom-affinity-v1", tenant, session_id], separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _without_cache_control(part: object) -> object:
    return {key: value for key, value in part.items() if key != "cache_control"} if _is_str_object_dict(part) else part


def _conversation_identity(row: Mapping[str, object]) -> object:
    """A row as a conversation key. Clients move cache_control between turns, and
    with it can resend the same text as a part list instead of a string."""
    content: Final = row.get("content")
    if isinstance(content, str) or is_all_text_parts(content):
        return content_to_text(content)
    return [_without_cache_control(part) for part in content] if _is_object_list(content) else content


def _gateway_session_id(
    request_data: Mapping[str, object], rows: Sequence[object], model: object, tenant: tuple[object, ...]
) -> str | None:
    """One Headroom session per conversation, or None to stay stateless.

    Headroom replays what it already sent in a session, which keeps the provider's
    prompt cache warm, and turns in one session queue on one lock. So only the
    caller's own session id joins requests into a session: one app key can serve
    many end users whose conversations all start the same way. Claude Code's
    subagents share their parent's session id, and the first user row tells them apart.
    """
    caller_session: Final = get_caller_session_id(request_data)
    if not caller_session:
        return None
    first_user_row: Final = next((row for row in rows if _is_str_object_dict(row) and row.get("role") == "user"), None)
    identity: Final = json.dumps(
        [
            "headroom-session-v2",
            tenant,
            request_data.get("user"),
            caller_session,
            model,
            _conversation_identity(first_user_row) if first_user_row is not None else None,
        ],
        sort_keys=True,
        default=str,
    )
    return f"litellm-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:32]}"


def _client_anthropic_beta(request_data: Mapping[str, object]) -> str | None:
    proxy_request: Final = request_data.get("proxy_server_request")
    headers: Final = proxy_request.get("headers") if _is_str_object_dict(proxy_request) else None
    if not _is_str_object_dict(headers):
        return None
    return next(
        (value for name, value in headers.items() if name.lower() == "anthropic-beta" and isinstance(value, str)),
        None,
    )


def _is_gateway_turn_unsupported(response: HttpxResponse, body: object) -> bool:
    """An older Headroom: it rejects the mode, or answers in the legacy messages-only shape."""
    if response.status_code == 400:
        return "config.mode" in response.text
    return _is_str_object_dict(body) and "messages" in body and "body" not in body


def _json_or_none(response: HttpxResponse) -> object:
    """A 200 answer's JSON body, or None for any other status or a body that isn't JSON."""
    if response.status_code != 200:
        return None
    try:
        return _json_body(response)
    except ValueError:
        return None


def _merged_extra_headers(existing: object, added: object) -> Mapping[str, object] | None:
    """The request's extra headers plus the ones Headroom asks for, anthropic-beta values combined."""
    if not _is_str_object_dict(added) or not added:
        return None
    current: Final = existing if _is_str_object_dict(existing) else {}
    if "anthropic-beta" not in current or "anthropic-beta" not in added:
        return {**current, **added}
    from litellm.llms.anthropic.common_utils import merge_anthropic_beta_headers

    beta: Final = merge_anthropic_beta_headers(str(current["anthropic-beta"]), str(added["anthropic-beta"]))
    return {**current, **added, "anthropic-beta": beta}


def has_headroom_retrieve_tool(tools: object) -> bool:
    return has_tool_with_name(tools, HEADROOM_RETRIEVE_TOOL_NAME)


def _extract_headroom_tool_calls(response: object) -> list[dict[str, object]]:
    return [
        {"id": tc["id"], "type": "function", "name": tc["name"], "arguments": tc["arguments"]}
        for tc in get_tool_calls_from_response(response)
        if tc["name"] == HEADROOM_RETRIEVE_TOOL_NAME
    ]


def _build_assistant_message_from_response(
    response: object,
    retrieved: Sequence[tuple[dict[str, object], str]],
) -> dict[str, object]:
    """Rebuild the chat-completions assistant turn for the retrieval follow-up.

    Only the ``headroom_retrieve`` calls are echoed, each answered by a tool
    result below. Other tool calls made in the same turn are omitted on purpose:
    the follow-up re-runs the model with the recovered content so it re-plans
    them. Echoing them would leave tool_calls with no matching tool result and
    the provider would reject the request.
    """
    return {
        "role": "assistant",
        "content": assistant_text_from_response(response),
        "tool_calls": [
            {
                "id": tool_call.get("id"),
                "type": "function",
                "function": {
                    "name": tool_call.get("name"),
                    "arguments": json.dumps(tool_call.get("arguments", {})),
                },
            }
            for tool_call, _ in retrieved
        ],
    }


def _is_responses_api_response(response: object) -> bool:
    # Real response objects can be plain dicts at runtime (e.g. TypedDict-based
    # response types), so getattr alone would silently miss the key -- use the
    # same dict-or-object accessor as the tool-call extractors.
    return isinstance(get_attribute_or_key(response, "output", None), list)


def _is_anthropic_messages_response(response: object) -> bool:
    return isinstance(get_attribute_or_key(response, "content", None), list)


def _build_anthropic_followup_messages(
    response: object,
    retrieved: list[tuple[dict[str, object], str]],
) -> list[dict[str, object]]:
    """Build Anthropic Messages API follow-up messages for a tool round-trip.

    Anthropic requires the tool_use block to be echoed back in an assistant
    message, paired with a tool_result block in a user message keyed by the
    same tool_use_id -- it does not accept chat-style tool-role messages. Any
    text the model wrote alongside the tool call is preserved, so its reasoning
    survives into the follow-up turn.
    """
    text: Final = assistant_text_from_response(response)
    assistant_message: Final[dict[str, object]] = {
        "role": "assistant",
        "content": ([{"type": "text", "text": text}] if text else [])
        + [
            {
                "type": "tool_use",
                "id": tool_call.get("id"),
                "name": tool_call.get("name"),
                "input": tool_call.get("arguments", {}),
            }
            for tool_call, _ in retrieved
        ],
    }
    user_message: Final[dict[str, object]] = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": tool_call.get("id"), "content": content}
            for tool_call, content in retrieved
        ],
    }
    return [assistant_message, user_message]


def _build_responses_followup_items(
    response: object,
    retrieved: list[tuple[dict[str, object], str]],
) -> list[dict[str, object]]:
    """Build Responses API input items for a tool round-trip.

    The Responses API does not accept chat-style assistant/tool messages as
    follow-up input; it requires the model's function_call to be echoed back
    paired with a function_call_output keyed by the same call_id. Any text the
    model wrote alongside the tool call is preserved.
    """
    text: Final = assistant_text_from_response(response)
    items: Final[list[dict[str, object]]] = [{"role": "assistant", "content": text}] if text else []
    for tool_call, content in retrieved:
        call_id = tool_call.get("id")
        items.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": tool_call.get("name"),
                "arguments": json.dumps(tool_call.get("arguments", {})),
            }
        )
        items.append({"type": "function_call_output", "call_id": call_id, "output": content})
    return items


class HeadroomGuardrail(CustomGuardrail):
    records_own_guardrail_information: ClassVar[bool] = True
    server_fulfilled_tool_names: ClassVar[frozenset[str]] = frozenset({HEADROOM_RETRIEVE_TOOL_NAME})

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        guardrail_name: str | None = None,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,
        default_on: bool = False,
        unreachable_fallback: str | None = None,
        timeout: float | None = None,
        ccr_retrieval: bool = True,
        gateway_turn: bool = True,
        compression_mode: Literal["lossless", "lossy_inline", "lossless_then_lossy"] | None = "lossless",
    ):
        self.headroom_api_base = (api_base or get_secret_str("HEADROOM_API_BASE") or "").rstrip("/")
        if not self.headroom_api_base:
            raise ValueError(
                "Headroom guardrail requires an API base URL. "
                "Set `api_base` in the guardrail config or HEADROOM_API_BASE env var."
            )
        self.headroom_api_key = api_key or get_secret_str("HEADROOM_API_KEY")
        self.headroom_model = model
        self.unreachable_fallback: Literal["fail_closed", "fail_open"] = (
            "fail_open" if unreachable_fallback == "fail_open" else "fail_closed"
        )
        self.gateway_turn = gateway_turn
        self._gateway_turn_retry_at = 0.0
        self.compression_mode = compression_mode
        self.ccr_retrieval = ccr_retrieval
        self.async_handler = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            supported_event_hooks=list(self.get_supported_event_hooks()),
        )
        self.timeout = self._resolve_timeout(timeout)

    def _should_bypass(self, request_data: Mapping[str, object]) -> bool:
        psr: Final = request_data.get("proxy_server_request")
        if not _is_str_object_dict(psr):
            return False
        headers: Final = psr.get("headers")
        if not _is_str_object_dict(headers):
            return False
        value: Final = headers.get(BYPASS_HEADER)
        return str(value).lower() == "true"

    def _request_headers(self, affinity: str | None) -> dict[str, str]:
        headers: Final[dict[str, str]] = {"Content-Type": "application/json"}
        if self.headroom_api_key:
            headers["Authorization"] = f"Bearer {self.headroom_api_key}"
        if affinity is not None:
            headers["x-headroom-affinity"] = affinity
        return headers

    @staticmethod
    def _resolve_timeout(timeout: float | None) -> httpx.Timeout:
        """Budget for one call to the compression service, unset meaning the default.

        Zero, negative and non-finite values are rejected instead of passed through:
        httpx accepts them, and the transport then reads 0 and inf as no deadline at
        all and a negative one as a deadline already past.
        """
        rejected: Final = timeout is not None and not (math.isfinite(timeout) and timeout > 0)
        if rejected:
            verbose_proxy_logger.warning(
                "Headroom: ignoring unusable timeout %s, using %s seconds",
                timeout,
                _COMPRESS_TIMEOUT_SECONDS,
            )
        seconds: Final = _COMPRESS_TIMEOUT_SECONDS if timeout is None or rejected else timeout
        return httpx.Timeout(timeout=seconds, connect=min(seconds, HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS))

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        """Re-resolve the timeout, which the base implementation would otherwise null out."""
        super().update_in_memory_litellm_params(litellm_params)
        self.timeout = self._resolve_timeout(litellm_params.timeout)

    def _handle_compress_failure(
        self,
        messages: list[dict[str, object]],
        error: str,
        detail: dict[str, object],
    ) -> list[dict[str, object]]:
        if self.unreachable_fallback == "fail_open":
            verbose_proxy_logger.critical(
                "Headroom: %s; fail_open configured, forwarding request uncompressed. detail=%s",
                error,
                detail,
            )
            return messages
        raise HTTPException(status_code=502, detail={"error": error, **detail})

    async def _call_compress(
        self,
        messages: list[dict[str, object]],
        model: str | None,
        affinity: str | None,
    ) -> _CompressResult:
        payload: Final[dict[str, object]] = {"messages": messages}
        if model:
            payload["model"] = model
        if self.ccr_retrieval:
            payload["config"] = {"mode": "ccr"}

        response: Final = await self._post_compress(payload, affinity)
        if isinstance(response, str):
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service unreachable",
                    {"detail": response},
                ),
                False,
                {},
            )

        if response.status_code != 200:
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned an error",
                    _build_compress_failure_detail(response.status_code, response.text),
                ),
                False,
                {},
            )

        try:
            body: Final = _json_body(response)
        except ValueError:
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned non-JSON response",
                    {"body": response.text[:500]},
                ),
                False,
                {},
            )
        if not _is_str_object_dict(body):
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned unexpected response shape",
                    {"body": response.text[:500]},
                ),
                False,
                {},
            )

        compressed_messages: Final = body.get("messages")
        if not _is_object_list(compressed_messages):
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service response missing 'messages'",
                    {"body": response.text},
                ),
                False,
                {},
            )

        filtered: Final = [item for item in compressed_messages if _is_str_object_dict(item)]
        if not filtered:
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned empty message list",
                    {"body": response.text},
                ),
                False,
                {},
            )

        if len(filtered) != len(messages):
            # Rows are matched positionally when the never-compressed messages
            # are put back, so a reshaped conversation cannot be applied at all.
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service changed the message count",
                    {"sent": len(messages), "returned": len(filtered)},
                ),
                False,
                {},
            )

        verbose_proxy_logger.debug(
            "Headroom: compressed %s tokens -> %s tokens (ratio %.2f)",
            body.get("tokens_before", "?"),
            body.get("tokens_after", "?"),
            body.get("compression_ratio", 0),
        )

        stats: Final = dict(_compression_stats(body))
        return _CompressResult(filtered, True, stats, _read_ccr_hashes(body))

    async def _post_compress(self, payload: Mapping[str, object], affinity: str | None) -> HttpxResponse | str:
        """Headroom's HTTP answer, or why it could not be reached."""
        try:
            return await self.async_handler.post(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.post is untyped
                url=f"{self.headroom_api_base}/v1/compress",
                json=dict(payload),
                headers=self._request_headers(affinity),
                timeout=self.timeout,
            )
        except httpx.HTTPStatusError as e:
            # AsyncHTTPHandler raises on any non-2xx, and the status decides what happens next.
            return e.response
        except (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError, litellm.Timeout) as e:
            return str(e)

    async def _call_gateway_turn(
        self, payload: Mapping[str, object], affinity: str | None
    ) -> _TurnAnswered | _TurnUnsupported | _TurnFailed:
        """An outage forwards the request as it was. Any other bad answer goes through the configured fallback."""
        first: Final = await self._post_compress(payload, affinity)
        # A 503 means a session's turn lock timed out, and Headroom asks the gateway to retry.
        retry: Final = not isinstance(first, str) and first.status_code == 503
        sent: Final = await self._post_compress(payload, affinity) if retry else first
        if isinstance(sent, str) or sent.status_code >= 500:
            verbose_proxy_logger.critical(
                "Headroom unreachable on the gateway turn, forwarding the request unchanged. detail=%s",
                sent if isinstance(sent, str) else _build_compress_failure_detail(sent.status_code, sent.text),
            )
            return _TurnFailed()
        answer: Final = _json_or_none(sent)
        if _is_gateway_turn_unsupported(sent, answer):
            return _TurnUnsupported(sent.status_code)
        body: Final = answer.get("body") if _is_str_object_dict(answer) else None
        if not _is_str_object_dict(answer) or not _is_str_object_dict(body):
            _ = self._handle_compress_failure(
                [],
                "Headroom compression service returned an error",
                _build_compress_failure_detail(sent.status_code, sent.text),
            )
            return _TurnFailed()
        return _TurnAnswered(answer, body)

    async def _apply_gateway_turn(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: the rewritten request is written back into request_data
    ) -> GenericGuardrailAPIInputs | None:
        """Send Headroom the whole provider request and take back what it rewrites.

        Reads and writes request_data, not the translated inputs: on the Anthropic
        route those are OpenAI-shaped copies, while Headroom's folds and hooks need
        the wire shape. The inputs handed back carry no texts or tools and the same
        structured_messages object, so the translation handlers write nothing over
        the rewritten request.

        None means this request takes the row-subset path: it isn't a caller's live
        request (the auto-router's routing hop passes a throwaway request_data and
        reads the result's structured_messages), or Headroom is too old.
        """
        tenant: Final = _request_tenant(request_data)
        rows: Final = request_data["messages"] if "messages" in request_data else request_data.get("input")
        if tenant is None or "structured_messages" not in inputs or not _is_object_list(rows) or not rows:
            return None

        model: Final = self.headroom_model or request_data.get("model")
        session_id: Final = _gateway_session_id(request_data, rows, model, tenant)
        config: Final = {
            **({"session_id": session_id} if session_id else {}),
            **({"mode": self.compression_mode} if self.compression_mode else {}),
        }
        client_beta: Final = _client_anthropic_beta(request_data)
        payload: Final = {
            **{key: request_data[key] for key in _GATEWAY_BODY_KEYS if key in request_data},
            **({"model": model} if model else {}),
            "config": config,
            "gateway": {
                "can_redrive": False,
                "can_relay_response": False,
                "request_headers": {"anthropic-beta": client_beta} if client_beta else {},
            },
        }
        affinity: Final = _session_affinity(request_data) or session_id
        start_time: Final = time.time()
        outcome: Final = await self._call_gateway_turn(payload, affinity)
        end_time: Final = time.time()
        match outcome:
            case _TurnUnsupported(status_code=status_code):
                self._gateway_turn_retry_at = time.monotonic() + _GATEWAY_UNSUPPORTED_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s has no lossless gateway turn (HTTP %s); using row-subset compression and "
                    "asking again in %d seconds. Upgrade headroom-ai to get it.",
                    self.headroom_api_base,
                    status_code,
                    _GATEWAY_UNSUPPORTED_RETRY_SECONDS,
                )
                return None
            case _TurnFailed():
                self._record_outcome(
                    request_data,
                    "guardrail_failed_to_respond",
                    {"error": "headroom compression unavailable; request forwarded uncompressed"},
                    start_time,
                    end_time,
                )
                return inputs
            case _TurnAnswered(answer=answer, body=body):
                # A key Headroom sent back without was dropped on purpose (a tool_choice naming
                # a tool it deferred, say), so it goes from the request too.
                dropped: Final = tuple(key for key in _GATEWAY_REWRITABLE_KEYS if key in payload and key not in body)
                for key in dropped:
                    _ = request_data.pop(key, None)
                rewrites: Final = {key: body[key] for key in _GATEWAY_REWRITABLE_KEYS if key in body}
                extra_headers: Final = _merged_extra_headers(request_data.get("extra_headers"), answer.get("headers"))
                request_data.update({**rewrites, **({"extra_headers": extra_headers} if extra_headers else {})})
                self._record_outcome(request_data, "success", _compression_stats(answer), start_time, end_time)
        return GenericGuardrailAPIInputs(structured_messages=inputs["structured_messages"])

    def _record_outcome(
        self,
        request_data: dict[str, object],  # mutable-ok: LiteLLM's guardrail logging writes into request_data
        status: GuardrailStatus,
        response: Mapping[str, object],
        start_time: float,
        end_time: float,
    ) -> None:
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=response,
            request_data=request_data,
            guardrail_status=status,
            guardrail_provider=HEADROOM_GUARDRAIL_PROVIDER,
            start_time=start_time,
            end_time=end_time,
            duration=end_time - start_time,
        )
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

    async def _call_retrieve(self, hash_value: str, affinity: str | None, query: str | None = None) -> str:
        params: Final[dict[str, str]] = {}
        if query:
            params["query"] = query

        try:
            raw_response: HttpxResponse = await self.async_handler.get(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.get is untyped
                url=f"{self.headroom_api_base}/v1/retrieve/{hash_value}",
                params=params,
                headers=self._request_headers(affinity),
                timeout=self.timeout,
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError, litellm.Timeout) as e:
            verbose_proxy_logger.warning("Headroom: retrieve failed for hash=%s: %s", hash_value, e)
            return f"[Headroom: retrieval failed for hash={hash_value}]"

        if raw_response.status_code == 404:
            return f"[Headroom: hash={hash_value} not found or expired]"

        if raw_response.status_code != 200:
            verbose_proxy_logger.warning(
                "Headroom: retrieve returned %s for hash=%s",
                raw_response.status_code,
                hash_value,
            )
            return f"[Headroom: retrieval error {raw_response.status_code} for hash={hash_value}]"

        try:
            body: Final = _json_body(raw_response)
        except ValueError:
            return raw_response.text

        if _is_str_object_dict(body):
            original_content: Final = body.get("original_content")
            if isinstance(original_content, str):
                return original_content

        return str(body)

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if input_type != "request":
            return inputs

        request_data.pop(HEADROOM_REQUEST_CONTEXT_KEY, None)
        if self._should_bypass(request_data):
            verbose_proxy_logger.debug("Headroom: %s header set; skipping compression", BYPASS_HEADER)
            return inputs

        if request_data.get("background"):
            verbose_proxy_logger.debug("Headroom: background request; skipping compression")
            return inputs

        if self.gateway_turn and time.monotonic() >= self._gateway_turn_retry_at:
            turned: Final = await self._apply_gateway_turn(inputs, request_data)
            if turned is not None:
                return turned

        structured_messages: Final = inputs.get("structured_messages")
        if not _is_object_list(structured_messages) or not structured_messages:
            return inputs

        messages: Final = [m for m in structured_messages if _is_str_object_dict(m)]
        if not messages:
            return inputs

        # The last user message is the instruction the model is being asked to
        # act on, so replacing it with a marker means the model answers a
        # retrieval result instead of the request. Protected rows are held back
        # from the payload rather than pinned after the fact, so their tokens
        # are not counted as savings we never apply; the Anthropic write-back
        # discards a compressed system prompt outright. Keep it that way unless
        # /v1/compress grows a field for sending the live turn as the retrieval
        # query without compressing it: query-aware compression reads the newest
        # user message, so it is withheld here at some cost to history ranking.
        raw_retrieve_call_ids: Final = _raw_retrieve_call_ids(request_data.get("messages")) | _raw_retrieve_call_ids(
            request_data.get("input")
        )
        protected_indices: Final = _protected_indices(messages, raw_retrieve_call_ids)
        compressible: Final = [m for i, m in enumerate(messages) if i not in protected_indices]
        if not compressible:
            return inputs

        model: Final = self.headroom_model or request_data.get("model")
        start_time: Final = time.time()
        affinity: Final = _session_affinity(request_data)
        result: Final = await self._call_compress(
            messages=_flatten_messages_for_compression(compressible),
            model=model if isinstance(model, str) else None,
            affinity=affinity,
        )
        end_time: Final = time.time()

        if not result.succeeded:
            self._record_outcome(
                request_data,
                "guardrail_failed_to_respond",
                {"error": "headroom compression unavailable; request forwarded uncompressed"},
                start_time,
                end_time,
            )
            # Hand back the caller's own inputs object. Translation handlers
            # detect "the guardrail rewrote the messages" by identity, so
            # returning a rebuilt copy sends an unchanged request through the
            # write-back and restructures it for nothing.
            return inputs

        compressed: Final = _restore_protected_messages(
            messages=messages,
            compressed=_restore_content_shapes(originals=compressible, returned=result.messages),
            protected_indices=protected_indices,
        )

        self._record_outcome(request_data, "success", result.stats, start_time, end_time)

        hashes: Final[frozenset[str]] = result.ccr_hashes if self.ccr_retrieval else frozenset()
        if not hashes:
            return {**inputs, "structured_messages": compressed}  # pyright: ignore[reportReturnType]

        request_data[HEADROOM_REQUEST_CONTEXT_KEY] = HeadroomRequestContext(
            frozenset(hashes), affinity, time.monotonic() + _HASH_CACHE_TTL_SECONDS
        )

        existing_tools: Final = inputs.get("tools")
        retrieve_tool: Final = _build_headroom_retrieve_tool()
        if isinstance(existing_tools, list) and not has_headroom_retrieve_tool(existing_tools):
            merged_tools: list[object] = list(existing_tools) + [retrieve_tool]
        elif existing_tools is None:
            merged_tools = [retrieve_tool]
        else:
            merged_tools = list(existing_tools) if isinstance(existing_tools, list) else [retrieve_tool]

        return {**inputs, "structured_messages": compressed, "tools": merged_tools}  # pyright: ignore[reportReturnType]

    async def async_pre_call_deployment_hook(
        self,
        kwargs: dict[str, object],
        call_type: CallTypes | None,
    ) -> dict[str, object] | None:  # mutable-ok: overrides CustomLogger hook whose contract is a plain dict
        base_result: Final = await super().async_pre_call_deployment_hook(kwargs, call_type)
        if call_type not in _STREAM_CONVERTIBLE_CALL_TYPES:
            return base_result
        effective: Final = kwargs if base_result is None else _REQUEST_DATA_ADAPTER.validate_python(base_result)
        if not effective.get("stream") or effective.get("background"):
            return base_result
        if not has_headroom_retrieve_tool(effective.get("tools")):
            return base_result
        return as_converted_stream(effective, HEADROOM_INTERCEPTION_PREFIX)

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: object,
        tools: object,
        stream: bool,
        custom_llm_provider: str,
        kwargs: object,
    ) -> tuple[bool, dict[str, object]]:
        if not has_headroom_retrieve_tool(tools):
            return False, {}

        tool_calls: Final = _extract_headroom_tool_calls(response)
        if not tool_calls:
            return False, {}

        return True, {"tool_calls": tool_calls}

    async def async_build_agentic_loop_plan(
        self,
        tools: dict,
        model: str,
        messages: list[dict[str, object]],
        response: object,
        anthropic_messages_provider_config: BaseAnthropicMessagesConfig | None,
        anthropic_messages_optional_request_params: dict,
        logging_obj: LiteLLMLoggingObj | None,
        stream: bool,
        kwargs: dict,
    ) -> AgenticLoopPlan:
        tool_calls: Final[list[dict[str, object]]] = tools.get("tool_calls", [])

        context: Final = _REQUEST_DATA_ADAPTER.validate_python(kwargs).get(HEADROOM_REQUEST_CONTEXT_KEY)
        valid_context: Final = (
            context if isinstance(context, HeadroomRequestContext) and context.expires_at > time.monotonic() else None
        )
        valid_hashes: Final[frozenset[str]] = valid_context.issued_hashes if valid_context is not None else frozenset()

        retrieved: Final[list[tuple[dict[str, object], str]]] = []
        for tc in tool_calls:
            arguments = tc.get("arguments", {})
            raw_hash = arguments.get("hash", "") if _is_str_object_dict(arguments) else ""
            hash_value = str(raw_hash).lower()
            query = arguments.get("query") if _is_str_object_dict(arguments) else None
            if hash_value not in valid_hashes:
                verbose_proxy_logger.warning(
                    "Headroom CCR: rejecting hash=%s not produced by current request compression",
                    hash_value,
                )
                content = f"[Headroom: hash={hash_value} was not produced by the current request]"
            else:
                content = await self._call_retrieve(
                    hash_value=hash_value,
                    affinity=valid_context.affinity if valid_context is not None else None,
                    query=str(query) if query else None,
                )
            verbose_proxy_logger.debug("Headroom CCR: retrieved hash=%s (%d chars)", hash_value, len(content))
            retrieved.append((tc, content))

        if _is_responses_api_response(response):
            follow_up_messages = list(messages) + _build_responses_followup_items(response, retrieved)
        elif _is_anthropic_messages_response(response):
            follow_up_messages = list(messages) + _build_anthropic_followup_messages(response, retrieved)
        else:
            assistant_message: Final = _build_assistant_message_from_response(response, retrieved)
            tool_results: Final = [
                {"role": "tool", "tool_call_id": tc.get("id"), "content": content} for tc, content in retrieved
            ]
            follow_up_messages = list(messages) + [assistant_message] + tool_results

        max_tokens: Final[int | None] = anthropic_messages_optional_request_params.get("max_tokens") or kwargs.get(
            "max_tokens"
        )
        optional_params_without_max_tokens: Final = {
            k: v for k, v in anthropic_messages_optional_request_params.items() if k != "max_tokens"
        }

        full_model_name = model
        if logging_obj is not None:
            model_call_details: Final = require_attributes(
                _DECODED_JSON.validate_python(getattr(logging_obj, "model_call_details", {})), _SupportsGet, "get"
            )
            agentic_params: Final = require_attributes(
                model_call_details.get("agentic_loop_params", {}), _SupportsGet, "get"
            )
            candidate: Final = agentic_params.get("model", model)
            if isinstance(candidate, str) and candidate:
                full_model_name = candidate

        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                model=full_model_name,
                messages=follow_up_messages,
                max_tokens=max_tokens,
                optional_params=optional_params_without_max_tokens,
                kwargs={
                    **{
                        k: v
                        for k, v in _REQUEST_DATA_ADAPTER.validate_python(kwargs).items()
                        if not k.startswith("_headroom") and k != "litellm_logging_obj"
                    },
                    **({HEADROOM_REQUEST_CONTEXT_KEY: valid_context} if valid_context is not None else {}),
                },
            ),
            metadata={"tool_type": "headroom_ccr"},
        )

    @staticmethod
    def get_config_model() -> type[GuardrailConfigModel[object]] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
            HeadroomGuardrailConfigModel,
        )

        return HeadroomGuardrailConfigModel
