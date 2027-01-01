from __future__ import annotations

import hashlib
import json
import math
import operator
import re
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol, TypeGuard

import httpx
from fastapi import HTTPException
from httpx import Response as HttpxResponse
from pydantic import SecretStr, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.compression.compress import get_protected_indices
from litellm.constants import HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS
from litellm.exceptions import UnsupportedParamsError
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.integrations.custom_logger import LITELLM_PACKAGES, CustomLogger, subclass_overrides_hook
from litellm.integrations.custom_logger_v2 import CustomLoggerV2, Field, Hook
from litellm.integrations.custom_logger_v2.legacy import hook_subscribers
from litellm.litellm_core_utils.agentic_loop_settings import DEFAULT_MAX_AGENTIC_LOOPS, validated_max_agentic_loops
from litellm.litellm_core_utils.core_helpers import as_str_mapping, has_attributes, require_attributes
from litellm.litellm_core_utils.prompt_templates.factory import (
    get_attribute_or_key,
    get_tool_calls_from_response,
    group_tool_exchanges,
    has_tool_with_name,
)
from litellm.litellm_core_utils.provider_affinity import get_caller_session_id
from litellm.litellm_core_utils.routing_common_utils import request_user_api_key_auth
from litellm.llms.anthropic.common_utils import verifies_claude_thinking_signatures
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]
    httpxSpecialProvider,
)
from litellm.proxy.guardrails.guardrail_hooks.content_text import (
    assistant_text_from_response,
    content_to_text,
    is_all_text_parts,
    merge_rewritten_text_parts,
)
from litellm.proxy.guardrails.guardrail_hooks.headroom.gateway_turn import (
    ROW_KEYS,
    Failed,
    GatewayOutcome,
    RedriveRequest,
    Rewritten,
    TimedOut,
    Unsupported,
    carries_tool_credentials,
    client_anthropic_beta,
    compression_stats,
    extra_headers_with_beta,
    gateway_payload,
    gateway_session_id,
    read_answer,
    redrive_request,
    request_rewrites,
    response_half_payload,
    turn_tools,
)
from litellm.proxy.guardrails.guardrail_hooks.headroom.messages_turn import messages_answer, redrive_in_answer_shape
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
    HeadroomCompressionMode,
    HeadroomGatewayTurn,
    HeadroomRequestContext,
)
from litellm.types.utils import (
    CallTypes,
    GenericGuardrailAPIInputs,
    GuardrailStatus,
    LlmProviders,
    Message,
    ModelResponse,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
    from litellm.types.guardrails import LitellmParams
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel

BYPASS_HEADER: Final = "x-headroom-bypass"
_STREAM_CONVERTIBLE_CALL_TYPES: Final = frozenset(
    (CallTypes.completion, CallTypes.acompletion, CallTypes.responses, CallTypes.aresponses)
)
_ANTHROPIC_MESSAGES_CALL_TYPES: Final = frozenset((CallTypes.anthropic_messages, CallTypes.aanthropic_messages))
_REDRIVE_CALL_TYPES: Final = frozenset((CallTypes.completion, CallTypes.acompletion)) | _ANTHROPIC_MESSAGES_CALL_TYPES
# What translating an answer or a re-drive between request shapes raises for one it cannot express.
_UNTRANSLATABLE: Final = (ValueError, TypeError, KeyError, AttributeError, litellm.BadRequestError)
# The shared GuardrailCallback client carries no per-call bound, so without this a
# stalled service holds the caller's request and a pooled connection for 600s or more.
_COMPRESS_TIMEOUT_SECONDS: Final = 60.0
HEADROOM_RETRIEVE_TOOL_NAME: Final = "headroom_retrieve"
_REQUEST_INPUT_FIELDS: Final = frozenset((Field.messages, Field.input, Field.tools, Field.deprecated_kwargs))
_THINKING_BLOCK_TYPES: Final = frozenset(("thinking", "redacted_thinking"))
_HASH_PATTERN: Final = re.compile(r"[a-f0-9]{12,24}")
_HASH_CACHE_TTL_SECONDS: Final = 15 * 60
_GATEWAY_TURN_RETRY_SECONDS: Final = 300.0
# Narrows the base class's bare-dict ``request_data`` at the boundary so its
# untranslated messages can be read with concrete types (values pass through by
# reference, so this is a shallow top-level reconstruction).
_REQUEST_DATA_ADAPTER: Final = TypeAdapter(dict[str, object])
_OBJECT_TUPLE_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_DECODED_JSON: Final = TypeAdapter(object)


class _JsonResponse(Protocol):
    def json(self) -> object: ...


class _Dumpable(Protocol):
    def model_dump(self) -> object: ...


class _HasContent(Protocol):
    content: object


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
    return _ccr_hashes(ccr_hashes) if _is_object_list(ccr_hashes) else frozenset()


def _ccr_hashes(listed: Sequence[object]) -> frozenset[str]:
    return frozenset(
        hash_value.lower()
        for hash_value in listed
        if isinstance(hash_value, str) and _HASH_PATTERN.fullmatch(hash_value.lower())
    )


@dataclass(frozen=True, slots=True)
class _CompressResult:
    messages: list[dict[str, object]]
    succeeded: bool
    stats: dict[str, object]
    ccr_hashes: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _GatewayTurnFailed:
    failure: Failed
    start_time: float
    end_time: float


@dataclass(frozen=True, slots=True)
class _Redrive:
    """The next request of a re-driven gateway turn, carried from the loop gate to its plan.

    The loop fingerprints what the gate returns with ``str``; this keeps the request out of it.
    """

    turn: HeadroomGatewayTurn
    request: RedriveRequest

    def __str__(self) -> str:
        return f"headroom-gateway-turn:{self.turn.turn_id}:{self.turn.round}"


def _inspects_input_after(callback: object, headroom: CustomGuardrail, request_data: Mapping[str, object]) -> bool:
    """Whether ``callback`` may still inspect this request's input after Headroom. A re-drive round skips the input
    checks the request already ran, so what Headroom sends in it would go unchecked."""
    if callback is headroom:
        return False
    if isinstance(callback, CustomLoggerV2):
        return type(callback).__module__.partition(".")[0] not in LITELLM_PACKAGES and _v2_pre_call_touches_input(
            callback
        )
    if not isinstance(callback, CustomGuardrail):
        return isinstance(callback, CustomLogger) and (
            subclass_overrides_hook(type(callback), "async_moderation_hook")
            or (callback.enforces_request_content and subclass_overrides_hook(type(callback), "async_pre_call_hook"))
        )
    return callback.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
        request_data, GuardrailEventHooks.during_call
    ) or (
        callback.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
            request_data, GuardrailEventHooks.pre_call
        )
        and not callback.pre_call_hook_ran_or_raised(request_data)
    )


def _v2_pre_call_touches_input(callback: CustomLoggerV2) -> bool:
    """Whether a V2 logger's ``pre_call`` handler reads or rewrites the request's input, the one V2 hook given it."""
    return any(
        (entry.subscription.reads | entry.subscription.writes) & _REQUEST_INPUT_FIELDS
        for entry in hook_subscribers(Hook.pre_call, (callback,)).entries
    )


def _plain_response(response: object) -> Mapping[str, object] | None:
    dumped: Final = response.model_dump() if has_attributes(response, _Dumpable, "model_dump") else response
    return dumped if _is_str_object_dict(dumped) else None


@dataclass(frozen=True, slots=True)
class _Retrieved:
    text: str


@dataclass(frozen=True, slots=True)
class _RetrieveFailed:
    text: str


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


def _agentic_model_name(model: str, logging_obj: object) -> str:
    """The deployment's full model name, which a follow-up call needs to route like the first one."""
    if logging_obj is None:
        return model
    model_call_details: Final = require_attributes(
        _DECODED_JSON.validate_python(getattr(logging_obj, "model_call_details", {})), _SupportsGet, "get"
    )
    agentic_params: Final = require_attributes(model_call_details.get("agentic_loop_params", {}), _SupportsGet, "get")
    candidate: Final = agentic_params.get("model", model)
    return candidate if isinstance(candidate, str) and candidate else model


def _json_or_none(response: HttpxResponse) -> object:
    try:
        return _json_body(response)
    except ValueError:
        return None


def _bridged_from_chat(kwargs: object) -> bool:
    """Whether a chat completion was sent as a Responses call. The gate runs again on it as a chat completion, which
    is the round Headroom answers."""
    logging_obj: Final = kwargs.get("litellm_logging_obj") if _is_str_object_dict(kwargs) else None
    return getattr(logging_obj, "bridged_chat_request", None) is not None


def _request_contexts(request_data: object) -> tuple[HeadroomRequestContext, ...]:
    stored: Final = request_data.get(HEADROOM_REQUEST_CONTEXT_KEY) if _is_str_object_dict(request_data) else None
    if not isinstance(stored, tuple):
        return ()
    return tuple(c for c in _OBJECT_TUPLE_ADAPTER.validate_python(stored) if isinstance(c, HeadroomRequestContext))


def _store_request_contexts(
    request_data: MutableMapping[str, object], contexts: tuple[HeadroomRequestContext, ...]
) -> None:
    if contexts:
        request_data[HEADROOM_REQUEST_CONTEXT_KEY] = contexts
        return
    request_data.pop(HEADROOM_REQUEST_CONTEXT_KEY, None)


def _at_agentic_loop_cap(kwargs: object) -> bool:
    """Whether this call is the last one the agentic loop may follow up (``max_agentic_loops``, default 3)."""
    settings: Final = as_str_mapping(kwargs) or {}
    depth: Final = settings.get("_agentic_loop_depth")
    configured: Final = validated_max_agentic_loops(
        settings.get("max_agentic_loops"), field="litellm_params.max_agentic_loops"
    )
    return (int(depth) if isinstance(depth, (int, str)) else 0) >= (
        DEFAULT_MAX_AGENTIC_LOOPS if configured is None else configured
    )


def _accepts_tool_choice_none(model: str, custom_llm_provider: object) -> bool:
    """Whether a chat target takes ``tool_choice: none``; Bedrock Converse, for one, fails the call with a 400."""
    from litellm.utils import ProviderConfigManager

    try:
        provider: Final = LlmProviders(custom_llm_provider)
    except ValueError:
        return True
    config: Final = ProviderConfigManager.get_provider_chat_config(model=model, provider=provider)
    map_tool_choice: Final = getattr(config, "map_tool_choice_values", None)
    if map_tool_choice is None:
        return True
    try:
        return map_tool_choice(model=model, tool_choice="none", drop_params=False) is not None
    except UnsupportedParamsError:
        return False


def _tool_choice_at_cap(response: object, model: str, custom_llm_provider: object) -> Mapping[str, object]:
    """The ``tool_choice`` that keeps the last call the loop may make from calling a tool, where the target takes one.

    Without one the model may fetch again, and the loop then ends the turn with that answer as a capped loop does.
    """
    if _is_anthropic_messages_response(response):
        return {"tool_choice": {"type": "none"}}
    if _is_responses_api_response(response) or _accepts_tool_choice_none(model, custom_llm_provider):
        return {"tool_choice": "none"}
    return {}


def _tool_name(tool: Mapping[str, object]) -> object:
    function: Final = tool.get("function")
    return function.get("name") if _is_str_object_dict(function) else tool.get("name")


def _tool_choice_for_tools(tool_choice: object, tools: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    """Stop forcing a named tool that a re-drive took out of the call's tools."""
    if not _is_str_object_dict(tool_choice) or tool_choice.get("type") not in ("tool", "function"):
        return {}
    if _tool_name(tool_choice) in {_tool_name(tool) for tool in tools}:
        return {}
    return {"tool_choice": {"type": "auto"} if tool_choice.get("type") == "tool" else "auto"}


def _without_thinking(response: object) -> object:
    """The answer without thinking signed over a round the client never saw, which Claude rejects when replayed."""
    if isinstance(response, ModelResponse):
        for choice in response.choices:
            if _thinking_blocks(choice.message):
                choice.message.thinking_blocks = None
        return response
    if not _is_str_object_dict(response):
        return response
    content: Final = response.get("content")
    if not _is_object_list(content):
        return response
    kept: Final = [block for block in content if not _is_thinking_block(block)]
    return response if len(kept) == len(content) else {**response, "content": kept}


def _thinking_blocks(message: Message) -> object:
    return message.thinking_blocks if hasattr(message, "thinking_blocks") else None


def _chat_thinking_blocks(response: object) -> object:
    if isinstance(response, ModelResponse):
        return _thinking_blocks(response.choices[0].message) if response.choices else None
    choices: Final = response.get("choices") if _is_str_object_dict(response) else None
    first_choice: Final = choices[0] if _is_object_list(choices) and choices else None
    message: Final = first_choice.get("message") if _is_str_object_dict(first_choice) else None
    return message.get("thinking_blocks") if _is_str_object_dict(message) else None


def _response_content(response: object) -> object:
    if has_attributes(response, _HasContent, "content"):
        return response.content
    return response.get("content") if _is_str_object_dict(response) else None


_THINKING_REPLAYING_CALL_TYPES: Final = frozenset(
    (CallTypes.completion, CallTypes.acompletion, CallTypes.anthropic_messages)
)


def _with_thinking_that_survives_the_retrieve_tool(request: Mapping[str, object]) -> Mapping[str, object]:
    """Keeps a Claude model that binds each thinking block to the tools it was written with from rejecting the
    conversation once ``headroom_retrieve`` joins or leaves ``tools``: Claude drops the blocks that no longer match
    when the request's ``thinking`` can say so, and otherwise the replayed blocks are left out, since any turn may
    follow one whose blocks were written with a different set of tools."""
    binding: Final = _thinking_binding(request)
    if binding == "unbound":
        return request
    thinking: Final = request.get("thinking")
    if (
        binding == "takes_drop_block"
        and _is_str_object_dict(thinking)
        and thinking.get("type") in ("enabled", "adaptive")
    ):
        if "block_binding" in thinking:
            return request
        return {**request, "thinking": {**thinking, "block_binding": {"prefix_mismatch_behavior": "drop_block"}}}
    messages: Final = request.get("messages")
    if not _is_object_list(messages):
        return request
    kept: Final = tuple(map(_without_replayed_thinking, messages))
    if all(map(operator.is_, kept, messages)):
        return request
    return {**request, "messages": list(kept)}


def _thinking_binding(request: Mapping[str, object]) -> Literal["unbound", "takes_drop_block", "binds"]:
    """Whether the deployment's model binds replayed thinking to the conversation before it, read from the
    deployment's own ``supports_thinking_block_binding`` first, and whether its provider takes
    ``thinking.block_binding``."""
    from litellm.anthropic_beta_headers_manager import is_beta_header_supported_by_bundled_config
    from litellm.compression.compress import binds_thinking_to_history
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
    from litellm.types.llms.anthropic import ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER

    model: Final = request.get("model")
    provider: Final = request.get("custom_llm_provider")
    sent_provider: Final = provider if isinstance(provider, str) else None
    model_info: Final = as_str_mapping(request.get("model_info")) or {}
    base_model: Final = request.get("base_model") or model_info.get("base_model")
    names: Final = tuple(name for name in (model, base_model) if isinstance(name, str) and name)
    flag: Final = model_info.get("supports_thinking_block_binding")
    binds: Final = flag if isinstance(flag, bool) else any(binds_thinking_to_history(n, sent_provider) for n in names)
    if not binds or not isinstance(model, str):
        return "unbound"
    try:
        _, resolved_provider = resolve_model_and_provider_for_metadata(model=model, custom_llm_provider=sent_provider)
    except BadRequestError:
        return "binds"
    takes: Final = is_beta_header_supported_by_bundled_config(
        ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER, resolved_provider
    )
    return "takes_drop_block" if takes else "binds"


def _without_replayed_thinking(message: object) -> object:
    if not _is_str_object_dict(message) or message.get("role") != "assistant":
        return message
    content: Final = message.get("content")
    kept: Final = [block for block in content if not _is_thinking_block(block)] if _is_object_list(content) else content
    if _is_object_list(kept) and not kept:
        return message
    return {key: value for key, value in {**message, "content": kept}.items() if key != "thinking_blocks"}


def _is_thinking_block(block: object) -> bool:
    return _is_str_object_dict(block) and block.get("type") in _THINKING_BLOCK_TYPES


def _retrieve_hash(tool_call: Mapping[str, object]) -> str:
    arguments: Final = tool_call.get("arguments", {})
    raw_hash: Final = arguments.get("hash", "") if _is_str_object_dict(arguments) else ""
    return str(raw_hash).lower()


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
    the provider would reject the request. The turn's signed thinking blocks are
    kept, as Claude requires on a tool-calling turn while thinking is on.
    """
    thinking_blocks: Final = _chat_thinking_blocks(response)
    return {
        "role": "assistant",
        "content": assistant_text_from_response(response),
        **({"thinking_blocks": thinking_blocks} if thinking_blocks else {}),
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
    survives into the follow-up turn, and so does each thinking block with its signature, which Claude requires
    on an assistant turn that calls a tool while thinking is on.
    """
    text: Final = assistant_text_from_response(response)
    content: Final = _response_content(response)
    thinking: Final = [block for block in content if _is_thinking_block(block)] if _is_object_list(content) else []
    assistant_message: Final[dict[str, object]] = {
        "role": "assistant",
        "content": thinking
        + ([{"type": "text", "text": text}] if text else [])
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
        gateway_turn: bool = False,
        compression_mode: HeadroomCompressionMode = "lossless",
        gateway_turn_redrive: bool = False,
        async_handler: AsyncHTTPHandler | None = None,
        clock: Callable[[], float] = time.monotonic,
        guardrail_id: str | None = None,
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
        if gateway_turn_redrive and not gateway_turn:
            raise ValueError("Headroom guardrail gateway_turn_redrive needs `gateway_turn: true`.")
        if compression_mode == "ccr" and not gateway_turn_redrive:
            raise ValueError(
                "Headroom guardrail compression_mode 'ccr' leaves markers only a re-drive can resolve. "
                "Set `gateway_turn_redrive: true` or pick 'lossless' or 'lossy_inline'."
            )
        self.ccr_retrieval = ccr_retrieval
        self.gateway_turn = gateway_turn
        self.compression_mode: HeadroomCompressionMode = compression_mode
        self.gateway_turn_redrive = gateway_turn_redrive
        self._gateway_turn_retry_at = 0.0
        self._clock = clock
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            supported_event_hooks=list(self.get_supported_event_hooks()),
        )
        self.request_context_owner: Final = guardrail_id or f"{self.guardrail_name}:{self.headroom_api_base}"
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

    @staticmethod
    def _request_headers(affinity: str | None, api_key: str | None) -> dict[str, str]:
        headers: Final[dict[str, str]] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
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

        return _CompressResult(filtered, True, dict(compression_stats(body)), _read_ccr_hashes(body))

    async def _post_compress(
        self, payload: Mapping[str, object], affinity: str | None, path: str = "/v1/compress"
    ) -> HttpxResponse | str:
        try:
            sent: Final[HttpxResponse] = await self.async_handler.post(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.post is untyped
                url=f"{self.headroom_api_base}{path}",
                json=dict(payload),
                headers=self._request_headers(affinity, self.headroom_api_key),
                timeout=self.timeout,
            )
        except httpx.HTTPStatusError as e:
            return e.response
        except (httpx.RequestError, litellm.Timeout) as e:
            return str(e)
        return sent

    async def _gateway_turn(self, payload: Mapping[str, object], affinity: str | None, row_key: str) -> GatewayOutcome:
        first: Final = await self._post_compress(payload, affinity)
        session_busy: Final = not isinstance(first, str) and first.status_code == 503
        sent: Final = await self._post_compress(payload, affinity) if session_busy else first
        if isinstance(sent, str):
            return Failed("Headroom compression service unreachable", {"detail": sent})
        return read_answer(sent.status_code, sent.text, _json_or_none(sent), row_key)

    async def _apply_gateway_turn(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: the rewritten request is written back into request_data
        call_type: str | None,
    ) -> GenericGuardrailAPIInputs | _GatewayTurnFailed | None:
        """Sends Headroom the provider request as the caller sent it and applies the request Headroom returns.

        None sends the request down the row path: a request with no caller is the auto-router's scratch
        request, a Headroom that 4xxs the turn predates it (a 413 rejects only that request), and a guardrail
        scoped away from system or tool rows, or a tool carrying credentials, must not reach Headroom whole. A
        failed turn goes to the row path too, which blocks or forwards it as a failed row call would, without
        calling Headroom again. A turn Headroom timed out compressing twice goes on uncompressed, as Headroom's
        per-message compression answers a timeout. A 4xx, a timed out, or a failed turn sends later requests
        down the row path for a while, so a hung Headroom stalls one request
        per pause instead of every one, and when the pause ends one request tries the turn while the rest wait
        for its answer on the row path. The inputs returned keep the same structured_messages object and carry
        no texts or tools, so no translation handler writes over the rewritten request.
        """
        tenant: Final = _request_tenant(request_data)
        row_key: Final = next((key for key in ROW_KEYS if key in request_data), None)
        rows: Final = request_data.get(row_key) if row_key else None
        if tenant is None or row_key is None or "structured_messages" not in inputs:
            return None
        if not _is_object_list(rows) or not rows:
            return None
        if self._scoped_away_from_rows() or carries_tool_credentials(request_data.get("tools")):
            return None

        configured_model: Final = self.headroom_model or request_data.get("model")
        model: Final = configured_model if isinstance(configured_model, str) else None
        affinity: Final = _session_affinity(request_data)
        redrive_blocker: Final = self._redrive_blocker(request_data, row_key, affinity is not None, call_type)
        can_redrive: Final = redrive_blocker is None
        if self.compression_mode == "ccr" and redrive_blocker is not None:
            verbose_proxy_logger.info(
                "Headroom: compression_mode 'ccr' runs as 'lossless' for this request because %s", redrive_blocker
            )
        mode: Final[HeadroomCompressionMode] = (
            "lossless" if self.compression_mode == "ccr" and not can_redrive else self.compression_mode
        )
        payload: Final = gateway_payload(
            request_data,
            model,
            mode,
            gateway_session_id(request_data, rows, model, mode, tenant),
            client_anthropic_beta(request_data),
            can_redrive,
        )
        if self._gateway_turn_retry_at:
            self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
        start_time: Final = time.time()
        outcome: Final = await self._gateway_turn(payload, affinity, row_key)
        end_time: Final = time.time()
        match outcome:
            case Unsupported(status_code=413):
                self._gateway_turn_retry_at = 0.0
                return None
            case Unsupported(status_code=status_code):
                self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s answered the gateway turn with HTTP %s, so requests use row compression "
                    "for the next %d seconds. headroom-ai 0.44.0 or later serves the gateway turn.",
                    self.headroom_api_base,
                    status_code,
                    _GATEWAY_TURN_RETRY_SECONDS,
                )
                return None
            case Failed(error=error):
                self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s failed the gateway turn (%s), so requests use row compression "
                    "for the next %d seconds.",
                    self.headroom_api_base,
                    error,
                    _GATEWAY_TURN_RETRY_SECONDS,
                )
                return _GatewayTurnFailed(outcome, start_time, end_time)
            case TimedOut(detail=detail):
                self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s timed out compressing the gateway turn, so the request goes on uncompressed "
                    "and requests use row compression for the next %d seconds.",
                    self.headroom_api_base,
                    _GATEWAY_TURN_RETRY_SECONDS,
                )
                self._record_outcome(
                    request_data,
                    "success",
                    {"compression_skipped": True, "skip_reason": "compression_timeout", **detail},
                    start_time,
                    end_time,
                )
                return GenericGuardrailAPIInputs(structured_messages=inputs["structured_messages"])
            case Rewritten(
                body=body, anthropic_beta=anthropic_beta, stats=stats, redrive_turn_id=turn_id, ccr_hashes=hashes
            ):
                self._gateway_turn_retry_at = 0.0
                rewrites, dropped = request_rewrites(
                    payload, body, HEADROOM_RETRIEVE_TOOL_NAME if can_redrive else None
                )
                if can_redrive and turn_id is not None:
                    turn: Final = HeadroomGatewayTurn(
                        turn_id,
                        tools=turn_tools(payload.get("tools"), rewrites.get("tools")),
                        sent_tools=turn_tools(rewrites.get("tools", payload.get("tools"))),
                        is_messages_request=call_type in _ANTHROPIC_MESSAGES_CALL_TYPES,
                    )
                    _store_request_contexts(
                        request_data,
                        (
                            *_request_contexts(request_data),
                            self._new_context(_ccr_hashes(hashes), affinity, turn),
                        ),
                    )
                extra_headers: Final = extra_headers_with_beta(request_data.get("extra_headers"), anthropic_beta)
                for key in dropped:
                    _ = request_data.pop(key, None)
                request_data.update({**rewrites, **({"extra_headers": extra_headers} if extra_headers else {})})
                self._record_outcome(request_data, "success", stats, start_time, end_time)
                return GenericGuardrailAPIInputs(structured_messages=inputs["structured_messages"])

    def _redrive_blocker(
        self, request_data: Mapping[str, object], row_key: str, has_session: bool, call_type: str | None
    ) -> str | None:
        """Why Headroom may not ask for another model call in this turn, or None when it may.

        The agentic loop re-drives chat and Anthropic Messages calls, and Headroom reaches a turn again only
        through a session pinned to its replica. A streamed Messages turn can only be re-driven while LiteLLM
        holds it back for `headroom_retrieve`, which Headroom adds only in 'ccr' mode.
        """
        from litellm.proxy.utils import pipeline_managed_guardrail_names

        if not self.gateway_turn_redrive:
            return "gateway_turn_redrive is off"
        if row_key != "messages":
            return "only chat and Messages requests can be re-driven"
        if call_type is not None and call_type not in _REDRIVE_CALL_TYPES:
            return f"a {call_type} call returns its answer without a re-drive"
        if not has_session:
            return "the request carries no caller session id"
        if request_data.get("stream") and self.compression_mode != "ccr":
            return "a streamed request is re-driven only in 'ccr' mode"
        if pipeline_managed_guardrail_names(request_data, "pre_call") - {self.guardrail_name}:
            return "a policy pipeline runs other input guardrails"
        if any(_inspects_input_after(callback, self, request_data) for callback in litellm.callbacks):
            return "another input check runs after Headroom"
        return None

    def _after_failed_gateway_turn(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: guardrail logging writes into request_data
        turned: _GatewayTurnFailed,
        had_rows_to_compress: bool,
    ) -> GenericGuardrailAPIInputs:
        if had_rows_to_compress:
            _ = self._handle_compress_failure([], turned.failure.error, dict(turned.failure.detail))
        self._record_outcome(
            request_data,
            "guardrail_failed_to_respond",
            {"error": "headroom compression unavailable; request forwarded uncompressed"},
            turned.start_time,
            turned.end_time,
        )
        return inputs

    def _scoped_away_from_rows(self) -> bool:
        return (
            effective_skip_system_message_for_guardrail(self)
            or effective_skip_tool_message_for_guardrail(self)
            or effective_scan_only_tool_results_for_guardrail(self)
        )

    def _record_outcome(
        self,
        request_data: dict[str, object],  # mutable-ok: guardrail logging writes into request_data
        status: GuardrailStatus,
        response: Mapping[str, object],
        start_time: float,
        end_time: float,
    ) -> None:
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=dict(response),
            request_data=request_data,
            guardrail_status=status,
            guardrail_provider=HEADROOM_GUARDRAIL_PROVIDER,
            start_time=start_time,
            end_time=end_time,
            duration=end_time - start_time,
        )
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

    def _retrieve_key(self, context: HeadroomRequestContext) -> str | None:
        if context.owner == self.request_context_owner and context.api_base == self.headroom_api_base:
            return self.headroom_api_key
        return context.api_key.get_secret_value() if context.api_key is not None else None

    async def _call_retrieve(self, hash_value: str, context: HeadroomRequestContext, query: str | None = None) -> str:
        at_compress_address: Final = await self._fetch_retrieve(
            context.api_base, self._retrieve_key(context), context.affinity, hash_value, query
        )
        if (
            isinstance(at_compress_address, _RetrieveFailed)
            and context.owner == self.request_context_owner
            and context.api_base != self.headroom_api_base
        ):
            at_current_address: Final = await self._fetch_retrieve(
                self.headroom_api_base, self.headroom_api_key, context.affinity, hash_value, query
            )
            return at_current_address.text
        return at_compress_address.text

    async def _fetch_retrieve(
        self, api_base: str, api_key: str | None, affinity: str | None, hash_value: str, query: str | None
    ) -> _Retrieved | _RetrieveFailed:
        try:
            raw_response: HttpxResponse = await self.async_handler.get(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.get is untyped
                url=f"{api_base}/v1/retrieve/{hash_value}",
                params={"query": query} if query else {},
                headers=self._request_headers(affinity, api_key),
                timeout=self.timeout,
            )
        except (httpx.RequestError, litellm.Timeout) as e:
            verbose_proxy_logger.warning("Headroom: retrieve failed for hash=%s: %s", hash_value, e)
            return _RetrieveFailed(f"[Headroom: retrieval failed for hash={hash_value}]")

        if raw_response.status_code == 404:
            return _RetrieveFailed(f"[Headroom: hash={hash_value} not found or expired]")

        if raw_response.status_code != 200:
            verbose_proxy_logger.warning(
                "Headroom: retrieve returned %s for hash=%s",
                raw_response.status_code,
                hash_value,
            )
            return _RetrieveFailed(f"[Headroom: retrieval error {raw_response.status_code} for hash={hash_value}]")

        try:
            body: Final = _json_body(raw_response)
        except ValueError:
            return _Retrieved(raw_response.text)

        if _is_str_object_dict(body):
            original_content: Final = body.get("original_content")
            if isinstance(original_content, str):
                return _Retrieved(original_content)

        return _Retrieved(str(body))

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

        other_contexts: Final = tuple(
            c for c in _request_contexts(request_data) if c.owner != self.request_context_owner
        )
        _store_request_contexts(request_data, other_contexts)
        if self._should_bypass(request_data):
            verbose_proxy_logger.debug("Headroom: %s header set; skipping compression", BYPASS_HEADER)
            return inputs

        if request_data.get("background"):
            verbose_proxy_logger.debug("Headroom: background request; skipping compression")
            return inputs

        structured_messages: Final = inputs.get("structured_messages")
        messages: Final = (
            [m for m in structured_messages if _is_str_object_dict(m)] if _is_object_list(structured_messages) else []
        )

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
        turned: Final = (
            await self._apply_gateway_turn(
                inputs,
                request_data,
                logging_obj.call_type if logging_obj is not None else None,
            )
            if self.gateway_turn
            and (compressible or request_data.get("tools"))
            and self._clock() >= self._gateway_turn_retry_at
            else None
        )
        if turned is not None and not isinstance(turned, _GatewayTurnFailed):
            return turned
        if not messages:
            return inputs
        if isinstance(turned, _GatewayTurnFailed):
            return self._after_failed_gateway_turn(inputs, request_data, turned, bool(compressible))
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

        _store_request_contexts(
            request_data,
            (
                *other_contexts,
                self._new_context(hashes, affinity),
            ),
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
        effective: Final = kwargs if base_result is None else _REQUEST_DATA_ADAPTER.validate_python(base_result)
        prepared: Final = (
            _with_thinking_that_survives_the_retrieve_tool(effective)
            if call_type in _THINKING_REPLAYING_CALL_TYPES and self._may_add_retrieve_tool(effective)
            else effective
        )
        if call_type in _STREAM_CONVERTIBLE_CALL_TYPES and self._holds_back_stream(prepared):
            return as_converted_stream(prepared, HEADROOM_INTERCEPTION_PREFIX)
        return base_result if prepared is effective else dict(prepared)

    def _may_add_retrieve_tool(self, request: Mapping[str, object]) -> bool:
        return (
            self.ccr_retrieval or (self.gateway_turn_redrive and self.compression_mode == "ccr")
        ) and self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
            request, GuardrailEventHooks.pre_call
        )

    def _holds_back_stream(self, request: Mapping[str, object]) -> bool:
        return (
            bool(request.get("stream"))
            and not request.get("background")
            and (
                has_headroom_retrieve_tool(request.get("tools"))
                or self._open_turn(_request_contexts(request)) is not None
            )
        )

    def _new_context(
        self, hashes: frozenset[str], affinity: str | None, gateway_turn: HeadroomGatewayTurn | None = None
    ) -> HeadroomRequestContext:
        return HeadroomRequestContext(
            hashes,
            affinity,
            time.monotonic() + _HASH_CACHE_TTL_SECONDS,
            owner=self.request_context_owner,
            api_base=self.headroom_api_base,
            api_key=SecretStr(self.headroom_api_key) if self.headroom_api_key else None,
            gateway_turn=gateway_turn,
        )

    def _open_turn(self, contexts: tuple[HeadroomRequestContext, ...]) -> HeadroomGatewayTurn | None:
        own: Final = self._own_context(contexts)
        return None if own is None else own.gateway_turn

    def _with_own_turn(
        self, contexts: tuple[HeadroomRequestContext, ...], turn: HeadroomGatewayTurn | None
    ) -> tuple[HeadroomRequestContext, ...]:
        return tuple(replace(c, gateway_turn=turn) if c.owner == self.request_context_owner else c for c in contexts)

    def _own_context(self, contexts: tuple[HeadroomRequestContext, ...]) -> HeadroomRequestContext | None:
        return next((c for c in contexts if c.owner == self.request_context_owner), None)

    def _issuer_of(self, context: HeadroomRequestContext) -> HeadroomGuardrail | None:
        if context.owner == self.request_context_owner:
            return self
        registered: Final[Sequence[object]] = litellm.callbacks
        return next(
            (
                callback
                for callback in registered
                if isinstance(callback, HeadroomGuardrail) and callback.request_context_owner == context.owner
            ),
            None,
        )

    async def _answer_retrieve(
        self, tool_call: Mapping[str, object], live_contexts: tuple[HeadroomRequestContext, ...]
    ) -> str:
        hash_value: Final = _retrieve_hash(tool_call)
        context: Final = next((c for c in live_contexts if hash_value in c.issued_hashes), None)
        if context is None:
            verbose_proxy_logger.warning(
                "Headroom CCR: rejecting hash=%s not produced by current request compression",
                hash_value,
            )
            return f"[Headroom: hash={hash_value} was not produced by the current request]"
        arguments: Final = tool_call.get("arguments", {})
        query: Final = arguments.get("query") if _is_str_object_dict(arguments) else None
        answerer: Final = self._issuer_of(context) or self
        content: Final = await answerer._call_retrieve(
            hash_value=hash_value, context=context, query=str(query) if query else None
        )
        verbose_proxy_logger.debug("Headroom CCR: retrieved hash=%s (%d chars)", hash_value, len(content))
        return content

    def _claims_retrieve(self, contexts: tuple[HeadroomRequestContext, ...], called_hashes: frozenset[str]) -> bool:
        own: Final = self._own_context(contexts)
        if own is not None and own.issued_hashes & called_hashes:
            return True
        if any(c.gateway_turn is not None and c is not own and self._issuer_of(c) is not None for c in contexts):
            return False
        return not any(c.issued_hashes & called_hashes and self._issuer_of(c) is not None for c in contexts)

    def answers_tool_calls_at_agentic_loop_cap(self, custom_llm_provider: str, api_surface: str) -> bool:
        """With re-drives on, a retrieve call at the cap is answered and the model asked once more for its answer.

        With them off the turn ends at the cap as it does on main, with no extra billed call.
        """
        return self.gateway_turn_redrive

    async def async_post_agentic_loop_response_hook(
        self, response: object, plan: AgenticLoopPlan, kwargs: Mapping[str, object]
    ) -> object:
        """Drop the answer's thinking when the target binds Claude thinking to the conversation before it.

        The follow-up's thinking is signed over a conversation that holds the hidden retrieval round, so such a model
        rejects the client's next request that replays it, as it does for a streamed follow-up.
        """
        patch: Final = plan.request_patch
        model: Final = patch.model if patch is not None and patch.model else ""
        provider: Final = kwargs.get("custom_llm_provider")
        base_model: Final = kwargs.get("base_model")
        api_base: Final = kwargs.get("api_base")
        names: Final = (model, base_model if isinstance(base_model, str) else "")
        target: Final = {**kwargs, "model": model} if model else kwargs
        if _thinking_binding(target) != "unbound" and any(
            verifies_claude_thinking_signatures(
                provider if isinstance(provider, str) else None,
                name,
                api_base if isinstance(api_base, str) else None,
            )
            for name in names
            if name
        ):
            return _without_thinking(response)
        return response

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
        contexts: Final = _request_contexts(kwargs)
        own: Final = self._own_context(contexts)
        turn: Final = None if own is None else own.gateway_turn
        if turn is not None and _is_responses_api_response(response) and _bridged_from_chat(kwargs):
            return False, {}
        if own is not None and turn is not None and not _at_agentic_loop_cap(kwargs):
            redrive: Final = await self._answer_gateway_turn(
                response, messages, tools, stream, model, custom_llm_provider, turn, own.affinity
            )
            if redrive is not None:
                return True, {"tool_calls": _extract_headroom_tool_calls(response), "headroom_redrive": redrive}
        if not has_headroom_retrieve_tool(tools):
            return False, {}

        tool_calls: Final = _extract_headroom_tool_calls(response)
        if not tool_calls:
            return False, {}

        called_hashes: Final = frozenset(_retrieve_hash(tc) for tc in tool_calls)
        if not self._claims_retrieve(contexts, called_hashes):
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
        redrive: Final = _REQUEST_DATA_ADAPTER.validate_python(tools).get("headroom_redrive")
        request_kwargs: Final = _REQUEST_DATA_ADAPTER.validate_python(kwargs)
        contexts: Final = _request_contexts(request_kwargs)
        if isinstance(redrive, _Redrive):
            return self._gateway_redrive_plan(
                redrive.request,
                self._with_own_turn(contexts, redrive.turn),
                model,
                logging_obj,
                _REQUEST_DATA_ADAPTER.validate_python(anthropic_messages_optional_request_params).get("tool_choice"),
            )
        tool_calls: Final[list[dict[str, object]]] = tools.get("tool_calls", [])

        now: Final = time.monotonic()
        live_contexts: Final = tuple(c for c in self._with_own_turn(contexts, None) if c.expires_at > now)
        retrieved: Final[list[tuple[dict[str, object], str]]] = [
            (tc, await self._answer_retrieve(tc, live_contexts)) for tc in tool_calls
        ]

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
            **{k: v for k, v in anthropic_messages_optional_request_params.items() if k != "max_tokens"},
            **(
                _tool_choice_at_cap(response, model, request_kwargs.get("custom_llm_provider"))
                if _at_agentic_loop_cap(request_kwargs)
                else {}
            ),
        }

        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                model=_agentic_model_name(model, logging_obj),
                messages=follow_up_messages,
                max_tokens=max_tokens,
                optional_params=optional_params_without_max_tokens,
                kwargs={
                    **{
                        k: v
                        for k, v in _REQUEST_DATA_ADAPTER.validate_python(kwargs).items()
                        if not k.startswith("_headroom") and k != "litellm_logging_obj"
                    },
                    **({HEADROOM_REQUEST_CONTEXT_KEY: live_contexts} if live_contexts else {}),
                },
            ),
            metadata={"tool_type": "headroom_ccr"},
            bills_every_round=True,
        )

    async def _answer_gateway_turn(
        self,
        response: object,
        messages: object,
        tools: object,
        stream: bool,
        model: str,
        custom_llm_provider: str,
        turn: HeadroomGatewayTurn,
        affinity: str | None,
    ) -> _Redrive | None:
        """Hand Headroom the model's answer on /v1/compress/response and say whether it wants another call.

        A streamed Anthropic Messages answer is held back only when the request carries ``headroom_retrieve``;
        without it the client already has the whole message, so Headroom is not asked. None means the turn is over:
        Headroom is done, forgot the turn, cannot be reached, or asked for a request that is not valid. An
        unreachable, timed out, or failing Headroom pauses the response half with the request half, so a hung
        Headroom holds up one round per pause, not every round.
        """
        if stream and not has_headroom_retrieve_tool(tools):
            verbose_proxy_logger.warning(
                "Headroom: gateway turn %s streamed to the client without being held back, so it is not re-driven",
                turn.turn_id,
            )
            return None
        try:
            translated: Final = messages_answer(response, turn.tools) if turn.is_messages_request else None
        except _UNTRANSLATABLE:
            verbose_proxy_logger.warning(
                "Headroom: the model's answer to gateway turn %s has no Messages form", turn.turn_id, exc_info=True
            )
            return None
        answer: Final = _plain_response(response) if translated is None else translated
        if answer is None or self._clock() < self._gateway_turn_retry_at:
            return None
        sent: Final = await self._post_compress(
            response_half_payload(turn.turn_id, turn.round, answer), affinity, "/v1/compress/response"
        )
        if isinstance(sent, str) or sent.status_code >= 500:
            self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
        if isinstance(sent, str) or sent.status_code != 200:
            verbose_proxy_logger.warning(
                "Headroom: response half of gateway turn %s round %s failed (%s); the turn is not re-driven",
                turn.turn_id,
                turn.round,
                sent if isinstance(sent, str) else sent.status_code,
            )
            return None
        request: Final = redrive_request(_json_or_none(sent), turn.tools)
        if request is None:
            return None
        next_turn: Final = replace(
            turn, round=request.round, sent_tools=turn.sent_tools if request.tools is None else request.tools
        )
        if translated is None:
            return _Redrive(next_turn, request)
        try:
            return _Redrive(
                next_turn,
                redrive_in_answer_shape(request, turn.sent_tools, response, messages, model, custom_llm_provider),
            )
        except _UNTRANSLATABLE:
            verbose_proxy_logger.warning(
                "Headroom: the re-drive of gateway turn %s cannot be sent to %s", turn.turn_id, model, exc_info=True
            )
            return None

    @staticmethod
    def _gateway_redrive_plan(
        request: RedriveRequest,
        contexts: tuple[HeadroomRequestContext, ...],
        model: str,
        logging_obj: LiteLLMLoggingObj | None,
        tool_choice: object,
    ) -> AgenticLoopPlan:
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                model=_agentic_model_name(model, logging_obj),
                messages=request.messages,
                tools=None if request.tools is None else [dict(tool) for tool in request.tools],
                optional_params={}
                if request.tools is None
                else dict(_tool_choice_for_tools(tool_choice, request.tools)),
                kwargs={HEADROOM_REQUEST_CONTEXT_KEY: contexts},
            ),
            metadata={"tool_type": "headroom_gateway_redrive"},
            bills_every_round=True,
        )

    @staticmethod
    def get_config_model() -> type[GuardrailConfigModel[object]] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
            HeadroomGuardrailConfigModel,
        )

        return HeadroomGuardrailConfigModel
