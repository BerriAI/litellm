"""
Anthropic Message Handler for Unified Guardrails

This module provides a class-based handler for Anthropic-format messages.
The class methods can be overridden for custom behavior.

Pattern Overview:
-----------------
1. Extract text content from messages/responses (both string and list formats)
2. Create async tasks to apply guardrails to each text segment
3. Track mappings to know where each response belongs
4. Apply guardrail responses back to the original structure
"""

import asyncio
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, MutableSequence, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial, reduce
from itertools import chain, filterfalse, groupby, repeat
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeVar, cast, overload, runtime_checkable

from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import ReadOnly, TypedDict, assert_never

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import GuardrailRaisedException
from litellm.litellm_core_utils.core_helpers import (
    SupportsGet,
    as_object_list,
    as_str_mapping,
    is_undecodable_json_object,
    iter_items,
    loads_json_object,
)
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
from litellm.litellm_core_utils.tool_fields import OPENAI_MAX_TOOL_NAME_LENGTH, truncate_tool_name
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_calls,
    claude_code_billing_header_text,
)
from litellm.llms.anthropic.messages.adapters.transformation import (
    LiteLLMAnthropicMessagesAdapter,
    is_anthropic_web_search_tool,
    is_provider_native_tool_dict,
)
from litellm.llms.anthropic.messages.convertible_blocks import (
    is_non_empty_text_block,
    keep_original_fields,
    scannable_tool_result_request,
    tool_result_text_part,
)
from litellm.llms.anthropic.messages.deferred_tools import client_tool_search_name
from litellm.llms.anthropic.messages.native.mcp_gateway_calls import (
    is_surfaced_result,
    with_request_gateway_calls_replayed,
)
from litellm.llms.anthropic.messages.native.utils import filtered_safeguard_results, redacted_stop_details
from litellm.llms.anthropic.messages.stream_assembly import (
    build_complete_streaming_response,
    build_usage_only_response_from_chunks,
)
from litellm.llms.anthropic.messages.utils import (
    has_valid_role,
    message_fields,
    reject_messages_that_are_not_objects,
)
from litellm.llms.base_llm.guardrail_translation.base_translation import (
    BaseTranslation,
    StreamingScanKey,
    StreamTransformSink,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    anthropic_inline_tool_definitions,
    anthropic_mcp_server_name,
    anthropic_tool_name,
    anthropic_tool_names,
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    list_field,
    merge_guardrailed_scoped_messages,
    merge_returned_tools_into_request_tools,
    scoped_structured_message_indices,
    stream_item_field,
    stream_item_fingerprint,
    tool_calls_in_guardrail_scope,
    unappliable_request_rewrite,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX,
    AllAnthropicToolsValues,
    AnthropicMessagesRequest,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionRequest,
    ChatCompletionToolCallChunk,
    ChatCompletionToolParam,
)
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Function,
    GenericGuardrailAPIInputs,
    ModelResponse,
)

if TYPE_CHECKING:
    from fastapi import HTTPException

    from litellm.integrations.custom_guardrail import (
        CustomGuardrail,
        ModifyResponseException,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.anthropic_messages.anthropic_response import (
        AnthropicMessagesResponse,
    )
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


@dataclass(frozen=True, slots=True)
class MessageContentTarget:
    msg_idx: int


@dataclass(frozen=True, slots=True)
class ContentBlockTextTarget:
    msg_idx: int
    content_idx: int


@dataclass(frozen=True, slots=True)
class ToolResultStringTarget:
    msg_idx: int
    content_idx: int


@dataclass(frozen=True, slots=True)
class ToolResultBlockTextTarget:
    msg_idx: int
    content_idx: int
    block_idx: int


@dataclass(frozen=True, slots=True)
class SystemStringTarget:
    pass


@dataclass(frozen=True, slots=True)
class SystemBlockTextTarget:
    block_idx: int


@dataclass(frozen=True, slots=True)
class ToolUseInputTarget:
    msg_idx: int
    content_idx: int


MessageTextTarget = MessageContentTarget | ContentBlockTextTarget | ToolResultStringTarget | ToolResultBlockTextTarget
InputWriteBackTarget = SystemStringTarget | SystemBlockTextTarget | MessageTextTarget


class DeploymentLookup(Protocol):
    def deployments(
        self, model_name: str | None = None, *, team_id: str | None = None
    ) -> Sequence[Mapping[str, object]] | None: ...


def _proxy_deployments() -> DeploymentLookup | None:
    if "litellm.proxy.proxy_server" not in sys.modules:
        return None
    from litellm.proxy.proxy_server import llm_router

    return llm_router.registry() if llm_router is not None else None


def _deployment_consumes_cache_control(deployment: Mapping[str, object]) -> bool:
    deployment_model: Final = (as_str_mapping(deployment.get("litellm_params")) or {}).get("model")
    return isinstance(deployment_model, str) and LiteLLMAnthropicMessagesAdapter.target_consumes_cache_control(
        deployment_model
    )


def _as_str_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    return value


def _content_block_at(blocks: Sequence[object], index: int) -> object:
    return blocks[index]


@runtime_checkable
class _ModelDumpBlock(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


@runtime_checkable
class _TextAttrBlock(Protocol):
    text: str


@runtime_checkable
class _ThinkingAttrBlock(Protocol):
    thinking: str


@runtime_checkable
class _ToolUseAttrBlock(Protocol):
    name: str
    input: Mapping[str, object]


@runtime_checkable
class _WritableMessage(Protocol):
    @overload
    def get(self, key: str, /) -> object | None: ...

    @overload
    def get(self, key: str, default: object, /) -> object: ...

    def __setitem__(self, key: str, value: object, /) -> None: ...


def _as_writable(value: _WritableMessage) -> _WritableMessage:
    return value


class _ContentBlock(Protocol):
    @overload
    def get(self, key: Literal["text"], /) -> str | None: ...

    @overload
    def get(self, key: str, /) -> object: ...

    @overload
    def get(self, key: str, default: object, /) -> object: ...


@dataclass(frozen=True, slots=True)
class ScannedText:
    text: str
    target: InputWriteBackTarget


@dataclass(frozen=True, slots=True)
class ScannedToolCall:
    tool_call: ChatCompletionToolCallChunk
    target: ToolUseInputTarget


@dataclass(frozen=True, slots=True)
class ExtractedInput:
    scanned: tuple[ScannedText, ...]
    images: tuple[str, ...]
    tool_calls: tuple[ScannedToolCall, ...] = ()


EMPTY_EXTRACTED_INPUT: Final = ExtractedInput(scanned=(), images=())


@dataclass(frozen=True, slots=True)
class _ToolCallShape:
    name: str | None
    arguments: str


@dataclass(frozen=True, slots=True)
class _WebSearchString:
    block_idx: int
    result_idx: int | None
    field: str
    value: str


def _thinking_block_text(block: object) -> str | None:
    thinking: Final = stream_item_field(block, "thinking")
    return (
        thinking if stream_item_field(block, "type") == "thinking" and isinstance(thinking, str) and thinking else None
    )


def _thinking_blocks(response_content: Sequence[object]) -> tuple[tuple[object, str], ...]:
    return tuple(
        (block, thinking) for block in response_content if (thinking := _thinking_block_text(block)) is not None
    )


def _write_back_thinking(content_block: object, thinking: str) -> None:
    if isinstance(content_block, _WritableMessage):
        _as_writable(content_block)["thinking"] = thinking
    elif isinstance(content_block, _ThinkingAttrBlock):
        content_block.thinking = thinking  # rebind-ok: the thinking block is the client-visible object rewritten


def _write_back_thinking_rewrites(
    thinking_blocks: Sequence[tuple[object, str]], thinking_texts: Sequence[str], guardrailed: Sequence[str]
) -> None:
    rewrites: Final = MappingProxyType(dict(zip(thinking_texts, guardrailed)))
    for block, thinking in thinking_blocks:
        if rewrites.get(thinking, thinking) != thinking:
            _write_back_thinking(block, rewrites[thinking])


def _legacy_hook_block(block: object) -> object:
    if not isinstance(block, Mapping):
        return block
    fields: Final = _as_str_mapping(block)
    return {**fields, "type": "tool_use"} if fields.get("type") == "server_tool_use" else fields


def _is_web_search_tool(tool: object) -> bool:
    fields: Final = as_str_mapping(tool)
    return fields is not None and is_anthropic_web_search_tool(fields)


def _with_web_search_tools(
    tools: Sequence[object], translated_tools: Sequence[ChatCompletionToolParam]
) -> Sequence[ChatCompletionToolParam]:
    """
    The request's tools as a guardrail sees them: each web search tool as the caller sent it, at its
    position in the request, among the translated tools. The OpenAI translation carries web search as
    `web_search_options` rather than as a tool, so it is absent from `translated_tools`.
    """
    web_search_tools: Final = [
        cast(ChatCompletionToolParam, tool)  # cast-ok: hosted tools reach guardrails in Anthropic format
        for tool in tools
        if _is_web_search_tool(tool)
    ]
    if not web_search_tools:
        return translated_tools
    if len(translated_tools) != len(tools) - len(web_search_tools):
        return [*translated_tools, *web_search_tools]
    translated: Final = iter(translated_tools)
    web_search: Final = iter(web_search_tools)
    return [next(web_search) if _is_web_search_tool(tool) else next(translated) for tool in tools]


def _is_web_search_result_block(block: object) -> bool:
    return isinstance(block, Mapping) and _as_str_mapping(block).get("type") == "web_search_tool_result"


def _web_search_results(block: Mapping[str, object]) -> Iterable[object]:
    return iter_items(block.get("content")) if isinstance(block.get("content"), list) else ()


def _web_search_result_strings(block_idx: int, result_idx: int, result: object) -> tuple[_WebSearchString, ...]:
    fields: Final = as_str_mapping(result)
    if fields is None or fields.get("type") != "web_search_result":
        return ()
    values: Final = ((field, fields.get(field)) for field in ("title", "url"))
    return tuple(
        _WebSearchString(block_idx, result_idx, field, value)
        for field, value in values
        if isinstance(value, str) and value
    )


def _is_server_tool_use(block: Mapping[str, object]) -> bool:
    block_id: Final = block.get("id")
    match block.get("type"):
        case "server_tool_use":
            return True
        case "tool_use":
            return isinstance(block_id, str) and block_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX)
        case _:
            return False


def _web_search_block_strings(
    block_idx: int, block: Mapping[str, object], *, with_query: bool
) -> tuple[_WebSearchString, ...]:
    """The strings a client reads off a native web search block: the ``server_tool_use`` query and each
    ``web_search_tool_result`` result's title and url."""
    match block.get("type"):
        case "server_tool_use" | "tool_use" if with_query and _is_server_tool_use(block):
            tool_input: Final = as_str_mapping(block.get("input"))
            query: Final = None if tool_input is None else tool_input.get("query")
            return (_WebSearchString(block_idx, None, "query", query),) if isinstance(query, str) and query else ()
        case "web_search_tool_result":
            return tuple(
                chain.from_iterable(
                    _web_search_result_strings(block_idx, result_idx, result)
                    for result_idx, result in enumerate(_web_search_results(block))
                )
            )
        case _:
            return ()


def _rewritten_web_search_result(
    result_idx: int, result: object, rewrites: Mapping[tuple[int | None, str], str]
) -> object:
    fields: Final = as_str_mapping(result)
    if fields is None:
        return result
    return {
        **fields,
        **{field: rewrites[(result_idx, field)] for field in ("title", "url") if (result_idx, field) in rewrites},
    }


def _rewritten_web_search_block(
    block: Mapping[str, object], rewrites: Sequence[tuple[_WebSearchString, str]]
) -> Mapping[str, object]:
    by_location: Final = MappingProxyType({(target.result_idx, target.field): value for target, value in rewrites})
    if _is_server_tool_use(block):
        query: Final = by_location.get((None, "query"))
        tool_input: Final = as_str_mapping(block.get("input")) or MappingProxyType({})
        return block if query is None else {**block, "input": {**tool_input, "query": query}}
    if not isinstance(block.get("content"), list):
        return block
    return {
        **block,
        "content": [
            _rewritten_web_search_result(result_idx, result, by_location)
            for result_idx, result in enumerate(_web_search_results(block))
        ],
    }


def _write_back_web_search_block(content_block: object, rewrites: Sequence[tuple[_WebSearchString, str]]) -> None:
    block: Final = as_str_mapping(content_block)
    if block is None or not isinstance(content_block, _WritableMessage):
        return
    rewritten: Final = _rewritten_web_search_block(block, rewrites)
    writable: Final = _as_writable(content_block)
    for key in ("input", "content"):
        if key in rewritten:
            writable[key] = rewritten[key]


def _split_web_search_texts(
    guardrailed: Sequence[str], web_search_count: int, reply_count: int
) -> tuple[Sequence[str], Sequence[str]]:
    split_at: Final = web_search_count if len(guardrailed) == web_search_count + reply_count else 0
    return guardrailed[:split_at], guardrailed[split_at:]


def _split_off_thinking(
    guardrailed: Sequence[str], reply_end: int, thinking_count: int
) -> tuple[Sequence[str], Sequence[str]]:
    if len(guardrailed) != reply_end + thinking_count:
        return guardrailed, ()
    return guardrailed[:reply_end], guardrailed[reply_end:]


def _split_output_texts(
    guardrailed: Sequence[str], web_search_count: int, reply_count: int, thinking_count: int
) -> tuple[Sequence[str], Sequence[str], Sequence[str]]:
    scanned, thinking = _split_off_thinking(guardrailed, web_search_count + reply_count, thinking_count)
    return (*_split_web_search_texts(scanned, web_search_count, reply_count), thinking)


def _split_streamed_texts(
    guardrailed: Sequence[str], web_search_count: int, mcp_count: int, reply_count: int, thinking_count: int
) -> tuple[Sequence[str], Sequence[str], Sequence[str], Sequence[str]]:
    scanned, thinking = _split_off_thinking(guardrailed, web_search_count + mcp_count + reply_count, thinking_count)
    if len(scanned) != web_search_count + mcp_count + reply_count:
        return (*_split_web_search_texts(scanned, web_search_count, reply_count), (), thinking)
    mcp_end: Final = web_search_count + mcp_count
    return scanned[:web_search_count], scanned[mcp_end:], scanned[web_search_count:mcp_end], thinking


def _web_search_rewrites_by_block(
    strings: Sequence[_WebSearchString], guardrailed: Sequence[object]
) -> Mapping[int, tuple[tuple[_WebSearchString, str], ...]]:
    rewrites: Final = tuple(
        (target, value)
        for target, value in zip(strings, guardrailed)
        if isinstance(value, str) and value != target.value
    )
    return MappingProxyType(
        {
            block_idx: tuple(rewrite for rewrite in rewrites if rewrite[0].block_idx == block_idx)
            for block_idx in {target.block_idx for target, _ in rewrites}
        }
    )


def _is_scannable_tool_use(block: Mapping[str, object]) -> bool:
    return (
        block.get("type") in _TOOL_CALL_BLOCK_TYPES
        and isinstance(block.get("id"), str)
        and isinstance(block.get("name"), str)
        and isinstance(block.get("input"), dict)
    )


def _tool_use_name(block: object) -> str | None:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") != "tool_use":
        return None
    return anthropic_tool_name(fields)


def _tool_use_names(message: object) -> tuple[str, ...]:
    return tuple(name for name in map(_tool_use_name, list_field(message, "content")) if name is not None)


@dataclass(frozen=True, slots=True)
class _OriginalToolNames:
    """Caller tool names over the guardrail's limit, keyed by the shortened name the guardrail sees."""

    declared: Mapping[str, str]
    used: Mapping[str, str]


def _restorable_names(names: Iterable[str]) -> Mapping[str, str]:
    listed: Final = tuple(names)
    taken: Final = frozenset(listed)
    shortened: Final = tuple(
        (truncate_tool_name(name), name) for name in listed if len(name) > OPENAI_MAX_TOOL_NAME_LENGTH
    )
    return MappingProxyType({alias: name for alias, name in shortened if alias not in taken})


def _original_tool_names(request: Mapping[str, object]) -> _OriginalToolNames:
    return _OriginalToolNames(
        declared=_restorable_names(chain.from_iterable(map(anthropic_tool_names, list_field(request, "tools")))),
        used=_restorable_names(chain.from_iterable(map(_tool_use_names, list_field(request, "messages")))),
    )


def _restore_tool_use_names(messages: Sequence[object], original_names: Mapping[str, str]) -> None:
    for message in messages:
        for block in list_field(message, "content"):
            if (name := _tool_use_name(block)) is not None and name in original_names and isinstance(block, dict):
                block["name"] = original_names[name]


def _with_original_name(tool: ChatCompletionToolParam, original_names: Mapping[str, str]) -> ChatCompletionToolParam:
    if "function" not in tool:
        return tool
    function: Final = tool["function"]
    fields: Final = as_str_mapping(function)
    name: Final = None if fields is None else fields.get("name")
    original: Final = original_names.get(name) if isinstance(name, str) else None
    if original is None:
        return tool
    return {**tool, "function": {**function, "name": original}}


def _converted_tool(
    anthropic_config: AnthropicConfig, tool: ChatCompletionToolParam, original_names: Mapping[str, str]
) -> AllAnthropicToolsValues | None:
    if _is_web_search_tool(tool):
        return cast(AllAnthropicToolsValues, tool)  # cast-ok: shown to the guardrail in Anthropic format
    return anthropic_config.map_tool_helper(_with_original_name(tool, original_names))[0]


def _converted_tools(
    tools: Sequence[ChatCompletionToolParam], original_names: Mapping[str, str]
) -> tuple[AllAnthropicToolsValues, ...]:
    anthropic_config: Final = AnthropicConfig()
    converted: Final = (_converted_tool(anthropic_config, tool, original_names) for tool in tools)
    return tuple(tool for tool in converted if tool is not None)


def _is_hidden_from_guardrail(tool: object) -> bool:
    fields: Final = as_str_mapping(tool)
    return fields is not None and is_provider_native_tool_dict(fields)


def _is_openai_format_tool(tool: object) -> bool:
    fields: Final = as_str_mapping(tool)
    return fields is not None and fields.get("type") == "function" and "function" in fields


def _is_deferred_tool(tool: object) -> bool:
    fields: Final = as_str_mapping(tool)
    return fields is not None and fields.get("defer_loading") is True


def _without_deferral(tool: object) -> object:
    fields: Final = as_str_mapping(tool)
    if fields is None:
        return tool
    return {key: value for key, value in fields.items() if key != "defer_loading"}


def _loaded_up_front(tools: Sequence[object], removed_tool_search: bool) -> Sequence[object]:
    """
    Deferred tools load only through the tool search tool, and Anthropic rejects a request whose tools
    are all deferred, so when a guardrail removed the search tool or every tool that was not deferred,
    the ones it kept are sent without `defer_loading`.
    """
    if not tools or not (removed_tool_search or all(map(_is_deferred_tool, tools))):
        return tools
    return tuple(map(_without_deferral, tools))


def _as_sent_by_fingerprint(
    shown_tools: Sequence[object], shown_fingerprints: Sequence[str], returned_counts: Mapping[str, int]
) -> Mapping[str, Iterator[object]]:
    """
    The caller's tools the guardrail returned unchanged, keyed by what the guardrail was shown.
    When it returned fewer of an identical-looking group than it was shown, the last ones are kept.
    """
    if len(shown_tools) != len(shown_fingerprints):
        return {}
    by_fingerprint: Final[dict[str, list[object]]] = {}  # mutable-ok: built here, read-only to the caller
    for tool, fingerprint in zip(shown_tools, shown_fingerprints):
        if not _is_openai_format_tool(tool):
            by_fingerprint.setdefault(fingerprint, []).append(tool)
    return {
        fingerprint: iter(tools[max(0, len(tools) - returned_counts.get(fingerprint, 0)) :])
        for fingerprint, tools in by_fingerprint.items()
    }


_NOT_AS_SENT: Final = object()


def _tools_after_guardrail(
    request_tools: Sequence[object],
    shown_fingerprints: Sequence[str],
    returned_tools: Iterable[ChatCompletionToolParam],
    original_names: Mapping[str, str],
) -> list[object]:  # mutable-ok: becomes the request body's tools
    """
    The guardrail's tools in the order it returned them: a tool it left alone as the caller sent it,
    any other converted to Anthropic format. Tools it was never shown go first.
    """
    never_shown: Final = tuple(tool for tool in request_tools if _is_hidden_from_guardrail(tool))
    shown: Final = tuple(tool for tool in request_tools if not _is_hidden_from_guardrail(tool))
    returned: Final = tuple(returned_tools)
    returned_fingerprints: Final = tuple(map(stream_item_fingerprint, returned))
    as_sent: Final = _as_sent_by_fingerprint(shown, shown_fingerprints, Counter(returned_fingerprints))
    anthropic_config: Final = AnthropicConfig()
    matched: Final = tuple(
        next(as_sent.get(fingerprint, iter(())), _NOT_AS_SENT) for fingerprint in returned_fingerprints
    )
    kept: Final = tuple(
        tool
        for tool in (
            _converted_tool(anthropic_config, returned_tool, original_names) if original is _NOT_AS_SENT else original
            for returned_tool, original in zip(returned, matched)
        )
        if tool is not None
    )
    all_as_sent: Final = _NOT_AS_SENT not in matched
    removed_tool_search: Final = client_tool_search_name(shown) is not None and client_tool_search_name(kept) is None
    return [
        *never_shown,
        *(_loaded_up_front(kept, removed_tool_search) if all_as_sent and len(returned) < len(shown) else kept),
    ]


def _scanned_system_text_block_indexes(system: object) -> tuple[int, ...]:
    blocks: Final = as_object_list(system)
    if blocks is None:
        return ()
    first_scanned: Final = 0 if claude_code_billing_header_text(system, only_claude_code_fields=True) is None else 1
    return tuple(
        idx
        for idx, block in enumerate(blocks)
        if idx >= first_scanned and (mapping := as_str_mapping(block)) is not None and mapping.get("type") == "text"
    )


def _scanned_system_text_blocks(system: object) -> tuple[object, ...]:
    """
    The system text blocks a guardrail scans, as the request's own block objects.

    Guardrails that overlap on one request each hold on to the blocks they
    scanned, so a block another guardrail left out or rewrote in the meantime
    never shifts a response onto its neighbour.
    """
    blocks: Final = as_object_list(system) or ()
    return tuple(blocks[idx] for idx in _scanned_system_text_block_indexes(system))


def _write_back_system_block(scanned_blocks: Sequence[object], block_idx: int, response: str) -> None:
    if block_idx >= len(scanned_blocks):
        return
    block: Final = scanned_blocks[block_idx]
    if isinstance(block, dict):
        block["text"] = response


def _system_blocks_a_guardrail_emptied(
    scanned: Sequence[ScannedText], responses: Sequence[str], scanned_blocks: Sequence[object]
) -> frozenset[int]:
    return frozenset(
        id(scanned_blocks[item.target.block_idx])
        for item, response in zip(scanned, responses)
        if isinstance(item.target, SystemBlockTextTarget)
        and item.target.block_idx < len(scanned_blocks)
        and item.text.strip()
        and not response.strip()
    )


def _system_blocks_without(system: object, dropped_block_ids: frozenset[int]) -> Sequence[object] | None:
    blocks: Final = as_object_list(system)
    if blocks is None:
        return None
    return [block for block in blocks if id(block) not in dropped_block_ids]


def _claude_code_billing_header_only(system: object) -> str | Sequence[object] | None:
    billing_header: Final = claude_code_billing_header_text(system, only_claude_code_fields=True)
    blocks: Final = as_object_list(system)
    if billing_header is None:
        return None
    return billing_header if blocks is None else blocks[:1]


def _system_string_after_guardrail(
    system: str, guardrail_response: str
) -> str | list[dict[str, str]]:  # mutable-ok: API message payload
    billing_header: Final = claude_code_billing_header_text(system, only_claude_code_fields=True)
    if billing_header is None:
        return guardrail_response
    if not guardrail_response.strip():
        return billing_header
    return [{"type": "text", "text": billing_header}, {"type": "text", "text": guardrail_response}]


def _string_system_keeping_billing_header(
    system: object, converted_rows: Sequence[Mapping[str, object] | None]
) -> str | list[dict[str, str]] | None:  # mutable-ok: API message payload
    if not isinstance(system, str) or claude_code_billing_header_text(system) is None:
        return None
    contents: Final = tuple(row["content"] for row in converted_rows if row is not None)
    if len(contents) != 1 or not isinstance(only_content := contents[0], str):
        return None
    return _system_string_after_guardrail(system, only_content)


def _write_back_message_text(message: _WritableMessage, target: MessageTextTarget, response: str) -> None:
    content: Final = message.get("content", None)
    if content is None:
        return
    match target:
        case MessageContentTarget():
            if isinstance(content, str):
                message["content"] = response
        case ContentBlockTextTarget(content_idx=content_idx):
            if isinstance(content, list):
                content[content_idx]["text"] = response
        case ToolResultStringTarget(content_idx=content_idx):
            if isinstance(content, list):
                content[content_idx]["content"] = response
        case ToolResultBlockTextTarget(content_idx=content_idx, block_idx=block_idx):
            if isinstance(content, list):
                content[content_idx]["content"][block_idx]["text"] = response
        case _:
            assert_never(target)


def _mcp_tool_result_texts(block: Mapping[str, object]) -> tuple[tuple[int | None, str], ...]:
    content: Final = block.get("content")
    if isinstance(content, str):
        return ((None, content),) if content else ()
    return tuple(
        (nested_idx, text)
        for nested_idx, text in enumerate(map(tool_result_text_part, list_field(block, "content")))
        if text
    )


def _mcp_result_text_targets(blocks: Sequence[Mapping[str, object]]) -> tuple[tuple[int, int | None, str], ...]:
    return tuple(
        chain.from_iterable(
            ((position, nested_idx, text) for nested_idx, text in _mcp_tool_result_texts(block))
            for position, block in enumerate(blocks)
            if block.get("type") == "mcp_tool_result"
        )
    )


def _streamed_mcp_tool_call(block: Mapping[str, object]) -> ChatCompletionMessageToolCall:
    block_id: Final = block.get("id")
    name: Final = block.get("name")
    return ChatCompletionMessageToolCall(
        id=block_id if isinstance(block_id, str) else None,
        type="function",
        function=Function(name=name if isinstance(name, str) else None, arguments=json.dumps(block.get("input"))),
    )


def _with_streamed_input(block: Mapping[str, object], streamed_input: str | None) -> Mapping[str, object]:
    streamed_arguments: Final = _rewritten_tool_use_input(streamed_input) if streamed_input else None
    return block if streamed_arguments is None else {**block, "input": streamed_arguments}


@dataclass(frozen=True, slots=True)
class _StreamedMcpScan:
    blocks: tuple[tuple[int, Mapping[str, object]], ...]
    scanned: tuple[dict[str, object], ...]  # mutable-ok: guardrail rewrites land in these copies
    text_targets: tuple[tuple[int, int | None, str], ...]
    tool_calls: tuple[ChatCompletionMessageToolCall, ...]
    tool_call_shapes: tuple[_ToolCallShape, ...]
    streamed_input_indices: frozenset[int]

    @classmethod
    def of(
        cls, started_blocks: tuple[tuple[int, Mapping[str, object]], ...], streamed_inputs: Mapping[int, str]
    ) -> "_StreamedMcpScan":
        blocks: Final = tuple(
            (index, _with_streamed_input(block, streamed_inputs.get(index))) for index, block in started_blocks
        )
        scanned: Final = tuple(deepcopy(dict(block)) for _, block in blocks)
        tool_calls: Final = tuple(map(_streamed_mcp_tool_call, filter(_is_mcp_tool_use_block, scanned)))
        return cls(
            blocks=blocks,
            scanned=scanned,
            text_targets=_mcp_result_text_targets(scanned),
            tool_calls=tool_calls,
            tool_call_shapes=_tool_call_shapes(tool_calls),
            streamed_input_indices=frozenset(index for index, _ in started_blocks if index in streamed_inputs),
        )


def _is_guardrail_block(failure: BaseException) -> bool:
    from litellm.integrations.custom_guardrail import is_guardrail_intervention

    return isinstance(failure, Exception) and is_guardrail_intervention(failure)


async def _guardrailed_with_texts_alone(
    batched_scan: Awaitable[GenericGuardrailAPIInputs],
    texts_alone: Sequence[str],
    scan: Callable[[GenericGuardrailAPIInputs], Awaitable[GenericGuardrailAPIInputs]],
) -> tuple[GenericGuardrailAPIInputs, tuple[str, ...]]:
    if not texts_alone:
        return await batched_scan, ()
    outcomes: Final = await asyncio.gather(
        batched_scan, *(scan(GenericGuardrailAPIInputs(texts=[text])) for text in texts_alone), return_exceptions=True
    )
    failures: Final = tuple(outcome for outcome in outcomes if isinstance(outcome, BaseException))
    if failures:
        raise next(filter(_is_guardrail_block, failures), failures[0])
    guardrailed: Final = tuple(outcome for outcome in outcomes if not isinstance(outcome, BaseException))
    return guardrailed[0], tuple(
        _only_text(inputs.get("texts"), text) for inputs, text in zip(guardrailed[1:], texts_alone, strict=True)
    )


def _only_text(returned: Sequence[str] | None, original: str) -> str:
    return returned[0] if returned is not None and len(returned) == 1 else original


_StreamedMcpTextScan = Literal["alone", "batched", "unscanned"]


def _is_checked_in_streams(block: Mapping[str, object]) -> bool:
    return block.get("type") != "mcp_tool_result" or is_surfaced_result(block)


def _streamed_mcp_text_scan(block: Mapping[str, object], reads_one_text: bool) -> _StreamedMcpTextScan:
    if not is_surfaced_result(block):
        return "unscanned"
    return "alone" if reads_one_text else "batched"


def _mcp_text_rewrite(text: str, scan: _StreamedMcpTextScan, alone: Iterator[str], batched: Iterator[str]) -> str:
    match scan:
        case "alone":
            return next(alone, text)
        case "batched":
            return next(batched, text)
        case "unscanned":
            return text
        case _:
            assert_never(scan)


def _merged_mcp_rewrites(
    texts: Sequence[str],
    scans: Sequence[_StreamedMcpTextScan],
    alone_rewrites: Sequence[str],
    batched_rewrites: Sequence[str],
) -> tuple[str, ...]:
    alone: Final = iter(alone_rewrites)
    batched: Final = iter(batched_rewrites)
    return tuple(_mcp_text_rewrite(text, scan, alone, batched) for text, scan in zip(texts, scans, strict=True))


def _is_mcp_tool_use_block(block: Mapping[str, object]) -> bool:
    return block.get("type") == "mcp_tool_use"


def _is_surfaced_mcp_result(fields: "tuple[object, Mapping[str, object]] | None") -> bool:
    return fields is not None and is_surfaced_result(fields[1])


def _split_returned_tool_calls(
    returned: Sequence[object] | None, stream_count: int, mcp_count: int
) -> tuple[Sequence[object], Sequence[object]] | None:
    if returned is None or len(returned) != stream_count + mcp_count:
        return None
    return returned[mcp_count:], returned[:mcp_count]


def _write_back_mcp_tool_result_text(block: _WritableMessage, nested_idx: int | None, response: str) -> None:
    content: Final = block.get("content")
    if nested_idx is None:
        if isinstance(content, str):
            block["content"] = response  # rebind-ok: the mcp_tool_result block is the client-visible object rewritten
        return
    nested: Final = list_field(block, "content")
    text_block: Final = nested[nested_idx] if nested_idx < len(nested) else None
    if isinstance(text_block, dict):
        text_block["text"] = response


_TOOL_RESULT_BLOCK_TYPES: Final = frozenset({"tool_result", "mcp_tool_result"})
_TOOL_CALL_BLOCK_TYPES: Final = frozenset({"tool_use", "mcp_tool_use"})
_TOOL_USE_INPUT_ADAPTER: Final = TypeAdapter(dict[str, object])
_REBUILT_TOOL_CALL_BLOCK_TYPES: Final = frozenset({"tool_use", "server_tool_use"})
_MCP_BLOCK_TYPES: Final = frozenset({"mcp_tool_use", "mcp_tool_result"})
_STREAMED_MCP_BLOCKS_PARAM: Final = "anthropic_streamed_mcp_blocks"
_RELEASED_TOOL_USE_STOP: Final = (
    b"event: message_delta\n"
    b'data: {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, '
    b'"usage": {"output_tokens": 0}}\n\n'
)


def _rewritten_tool_use_input(arguments: str) -> Mapping[str, object] | None:
    try:
        return _TOOL_USE_INPUT_ADAPTER.validate_json(arguments)
    except ValidationError:
        return None


def _write_back_tool_use(
    message: _WritableMessage, target: ToolUseInputTarget, shape: _ToolCallShape, rewritten_input: Mapping[str, object]
) -> None:
    blocks: Final = list_field(message, "content")
    _write_back_tool_use_block(
        blocks[target.content_idx] if target.content_idx < len(blocks) else None, shape, rewritten_input
    )


def _write_back_tool_use_block(block: object, shape: _ToolCallShape, rewritten_input: Mapping[str, object]) -> None:
    if isinstance(block, dict):
        block["input"] = rewritten_input  # rebind-ok: the tool_use block is the client-visible object being rewritten
        if shape.name is not None and shape.name != block.get("name"):
            block["name"] = shape.name  # rebind-ok: same in-place rewrite as the input above
        return
    if not isinstance(block, _ToolUseAttrBlock):
        return
    block.input = rewritten_input  # rebind-ok: same in-place rewrite for an object-shaped tool_use block
    if shape.name is not None and shape.name != block.name:
        block.name = shape.name  # rebind-ok: same in-place rewrite as the input above


def _redact_output_safeguard_results(response: object, unchanged_tool_use_ids: frozenset[str]) -> None:
    fields: Final = as_str_mapping(response)
    raw: Final = fields.get("safeguard_results") if fields is not None else None
    if raw is None or not isinstance(response, dict):
        return
    response["safeguard_results"] = filtered_safeguard_results(  # rebind-ok: client-visible response rewrite
        raw, unchanged_tool_use_ids, keep_explanations=False
    )


def _streamed_query_strings(
    tool_call_blocks: Sequence[tuple[int, Mapping[str, object]]], tool_calls: Sequence[_ToolCallShape]
) -> tuple[_WebSearchString, ...]:
    if len(tool_call_blocks) != len(tool_calls):
        return ()
    return tuple(
        chain.from_iterable(
            _web_search_block_strings(
                index, {**block, "input": _rewritten_tool_use_input(tool_call.arguments)}, with_query=True
            )
            for (index, block), tool_call in zip(tool_call_blocks, tool_calls)
        )
    )


def _query_rewrites(strings: Sequence[_WebSearchString], guardrailed: Sequence[object]) -> Mapping[int, str]:
    return MappingProxyType(
        {
            target.block_idx: value
            for target, value in zip(strings, guardrailed)
            if isinstance(value, str) and value != target.value
        }
    )


def _with_query(tool_call: _ToolCallShape, query: str) -> _ToolCallShape:
    arguments: Final = _rewritten_tool_use_input(tool_call.arguments)
    if arguments is None:
        return tool_call
    return _ToolCallShape(name=tool_call.name, arguments=json.dumps({**arguments, "query": query}))


def _with_query_rewrites(
    tool_calls: tuple[_ToolCallShape, ...],
    tool_call_blocks: Sequence[tuple[int, Mapping[str, object]]],
    query_rewrites: Mapping[int, str],
) -> tuple[_ToolCallShape, ...]:
    if not query_rewrites or len(tool_call_blocks) != len(tool_calls):
        return tool_calls
    return tuple(
        _with_query(tool_call, query_rewrites[index]) if index in query_rewrites else tool_call
        for (index, _), tool_call in zip(tool_call_blocks, tool_calls)
    )


@dataclass(frozen=True, slots=True)
class _SSEFieldRewrite:
    """One field of one nested section of a buffered SSE event, rewritten."""

    section: str
    field: str
    value: object


class _SSEEventRewriter(Protocol):
    def __call__(self, event: Mapping[str, object]) -> _SSEFieldRewrite | None: ...


def _rewritten_event(event: Mapping[str, object], rewrite_event: _SSEEventRewriter) -> Mapping[str, object]:
    rewrite: Final = rewrite_event(event)
    section: Final = None if rewrite is None else event.get(rewrite.section)
    if rewrite is None or not isinstance(section, Mapping):
        return event
    return {**event, rewrite.section: {**section, rewrite.field: rewrite.value}}


def _block_delta_rewriter(delta_type: str, field: str, values_by_block: Mapping[int, str]) -> _SSEEventRewriter:
    replacements: Final = MappingProxyType(
        {index: chain((value,), repeat("")) for index, value in values_by_block.items()}
    )

    def rewrite_block_delta(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
        index: Final = event.get("index")
        delta: Final = as_str_mapping(event.get("delta"))
        if event.get("type") != "content_block_delta" or delta is None or delta.get("type") != delta_type:
            return None
        if not isinstance(index, int) or index not in replacements:
            return None
        return _SSEFieldRewrite("delta", field, next(replacements[index]))

    return rewrite_block_delta


def _in_stream_block_order(
    tool_calls: Sequence[ChatCompletionMessageToolCall], blocks: Sequence[tuple[int, Mapping[str, object]]]
) -> tuple[ChatCompletionMessageToolCall, ...]:
    positions: Final = MappingProxyType({block.get("id"): position for position, (_, block) in enumerate(blocks)})
    return tuple(sorted(tool_calls, key=lambda tool_call: positions.get(tool_call.id, len(positions))))


def _tool_call_shapes(tool_calls: Sequence[object]) -> tuple[_ToolCallShape, ...]:
    """The guardrail-visible shape of each tool call, whether the guardrail handed
    back the ``ChatCompletionMessageToolCall`` objects it was given or plain dicts."""
    functions: Final = tuple(stream_item_field(tool_call, "function") for tool_call in tool_calls)
    return tuple(
        _ToolCallShape(
            name=name if isinstance(name := stream_item_field(function, "name"), str) else None,
            arguments=arguments if isinstance(arguments := stream_item_field(function, "arguments"), str) else "",
        )
        for function in functions
    )


@with_config(ConfigDict(extra="ignore", strict=True))
class _SSETextDelta(TypedDict, total=False):
    type: ReadOnly[object]
    text: ReadOnly[str]


@with_config(ConfigDict(extra="ignore", strict=True))
class _SSETextDeltaEvent(TypedDict, total=False):
    delta: ReadOnly[_SSETextDelta]


@with_config(ConfigDict(extra="ignore", strict=True))
class _SSEStopDelta(TypedDict, total=False):
    stop_reason: ReadOnly[object]


@with_config(ConfigDict(extra="ignore", strict=True))
class _SSEStopDeltaEvent(TypedDict, total=False):
    delta: ReadOnly[_SSEStopDelta]


_SSE_TEXT_DELTA_EVENT: Final = TypeAdapter(_SSETextDeltaEvent)
_SSE_STOP_DELTA_EVENT: Final = TypeAdapter(_SSEStopDeltaEvent)
_SSEEventT = TypeVar("_SSEEventT")


def _parse_sse_event(adapter: TypeAdapter[_SSEEventT], event_type: str, data_line: str) -> _SSEEventT | None:
    event: Final = loads_json_object(data_line)
    if event is None:
        verbose_proxy_logger.warning("Skipping a %s SSE event that is not a JSON object", event_type)
        return None
    try:
        return adapter.validate_python(event)
    except ValidationError:
        verbose_proxy_logger.warning("Skipping a %s SSE event with an unexpected shape", event_type)
    return None


def _mapping_type(value: object) -> object:
    mapping: Final = as_str_mapping(value)
    return mapping.get("type") if mapping is not None else None


def _with_valid_roles_only(request: Mapping[str, object]) -> Mapping[str, object]:
    messages: Final = request.get("messages")
    if not isinstance(messages, list):
        return {**request}
    kept: Final = [
        message
        for message in cast(Sequence[object], messages)  # cast-ok: untrusted client payload
        if has_valid_role(message)
    ]
    return {**request, "messages": kept}


def _without_content(message: object) -> object:
    mapping: Final = message_fields(message)
    return message if mapping is None else {**mapping, "content": ""}


def _with_messages_without_valid_role_restored(rewritten: Sequence[object], original: object) -> Sequence[object]:
    if not isinstance(original, list):
        return rewritten
    without_valid_role: Final = tuple(
        (index, _without_content(message))
        for index, message in enumerate(cast(Sequence[object], original))  # cast-ok: untrusted client payload
        if not has_valid_role(message)
    )
    return reduce(
        lambda messages, entry: (*messages[: entry[0]], entry[1], *messages[entry[0] :]),
        without_valid_role,
        tuple(rewritten),
    )


class AnthropicMessagesHandler(BaseTranslation):
    """Process Anthropic messages with guardrails.

    In-sequence system entries are untrusted client input. This handler scans and preserves
    them through guardrail rewrites; downstream provider handling is out of scope.
    """

    delivers_ended_stream_rewrites = True
    assembles_streamed_response = True

    def __init__(self, deployment_lookup: Callable[[], DeploymentLookup | None] = _proxy_deployments):
        super().__init__()
        self.adapter = LiteLLMAnthropicMessagesAdapter()
        self._deployment_lookup: Final = deployment_lookup

    def post_call_hook_response(self, response: object) -> object:
        if not isinstance(response, ModelResponse):
            return response
        translated: Final = self.adapter.translate_openai_response_to_anthropic(response)
        blocks: Final = tuple(map(_legacy_hook_block, translated.get("content") or ()))
        streamed_mcp_blocks: Final = (
            as_object_list(
                (as_str_mapping(stream_item_field(response, "hidden_params")) or {}).get(_STREAMED_MCP_BLOCKS_PARAM)
            )
            or ()
        )
        return {
            **translated,
            "content": [
                *filter(_is_web_search_result_block, blocks),
                *deepcopy(streamed_mcp_blocks),
                *filterfalse(_is_web_search_result_block, blocks),
            ],
        }

    @staticmethod
    def _build_streaming_usage_response(
        responses_so_far: Sequence[object],
        request_data: Mapping[str, object] | None,
    ) -> ModelResponse | None:
        chunks: Final = tuple(response for response in responses_so_far if isinstance(response, (str, bytes)))
        if not chunks:
            return None
        try:
            return build_usage_only_response_from_chunks(
                all_chunks=chunks,
                model=str((request_data or {}).get("model") or ""),
            )
        except (AttributeError, TypeError, ValueError):
            return None

    def build_block_sse_chunks(
        self,
        exc: "ModifyResponseException",
        stream_started: bool = False,
        responses_so_far: Sequence[object] | None = None,
    ) -> list[bytes]:
        """
        Build an Anthropic SSE sequence delivering the guardrail block message
        and terminating the stream cleanly.

        - ``stream_started`` False (buffered / pre-stream): nothing has been
          sent, so emit a complete standalone message (message_start ->
          content_block_* -> message_delta -> message_stop) via
          FakeAnthropicMessagesStreamIterator, the same converter the
          /v1/messages pre-stream block handler uses.
        - ``stream_started`` True (sampling / detect-only end-of-stream): real
          chunks were already sent, so *continue* the in-progress message --
          close the open content block, append the block message as a new text
          block, then end the message. Emitting a second ``message_start`` here
          would make Anthropic clients reject the stream.
        """
        if stream_started:
            return list(self._block_continuation_chunks(exc, responses_so_far or []))
        return self._standalone_block_chunks(exc)

    def build_stream_error_items(
        self,
        exc: "HTTPException",
        responses_so_far: Sequence[object] | None = None,
    ) -> Sequence[object] | None:
        from litellm.proxy.common_request_processing import (
            serialize_http_exception_detail,
        )
        from litellm.proxy.guardrails.anthropic_sse import anthropic_sse_error_frames

        message, _ = serialize_http_exception_detail(exc.detail)
        return tuple(anthropic_sse_error_frames(message))

    def build_block_response(self, exc: "ModifyResponseException") -> "AnthropicMessagesResponse":
        import uuid

        from litellm.llms.base_llm.guardrail_translation.utils import (
            blocked_response_usage,
        )
        from litellm.types.utils import AnthropicMessagesResponse

        return AnthropicMessagesResponse(
            id=f"msg_{uuid.uuid4()}",
            type="message",
            role="assistant",
            content=[{"type": "text", "text": exc.message}],
            model=exc.model,
            stop_reason="end_turn",
            usage=blocked_response_usage(exc.original_response),
        )

    def _standalone_block_chunks(self, exc: "ModifyResponseException") -> list[bytes]:
        from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
            FakeAnthropicMessagesStreamIterator,
        )

        return list(FakeAnthropicMessagesStreamIterator(response=self.build_block_response(exc)))

    def _block_continuation_chunks(
        self, exc: "ModifyResponseException", responses_so_far: Sequence[object]
    ) -> Sequence[bytes]:
        """Continue an already-started message: close the open content block,
        append the block message as a new text block, then end the message --
        without a second message_start."""

        from litellm.llms.base_llm.guardrail_translation.utils import (
            blocked_response_usage,
        )

        def _sse(event_type: str, payload: Mapping[str, object]) -> bytes:
            return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()

        output_tokens: Final = blocked_response_usage(getattr(exc, "original_response", None)).get("output_tokens", 0)
        open_index, max_index = self._content_block_state(responses_so_far)
        new_index: Final = (max_index + 1) if max_index is not None else 0
        chunks: list[bytes] = []
        if open_index is not None and self._is_unsigned_thinking_block(responses_so_far, open_index):
            chunks.append(
                _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": open_index,
                        "delta": {"type": "signature_delta", "signature": ""},
                    },
                )
            )
        if open_index is not None:
            chunks.append(_sse("content_block_stop", {"type": "content_block_stop", "index": open_index}))
        chunks += [
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": new_index,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": new_index,
                    "delta": {"type": "text_delta", "text": exc.message},
                },
            ),
            _sse("content_block_stop", {"type": "content_block_stop", "index": new_index}),
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": output_tokens},
                },
            ),
            _sse("message_stop", {"type": "message_stop"}),
        ]
        return chunks

    @staticmethod
    def _is_unsigned_thinking_block(responses_so_far: Sequence[object], index: int) -> bool:
        events: Final = tuple(
            event
            for event in chain.from_iterable(map(AnthropicMessagesHandler._iter_sse_events, responses_so_far))
            if event.get("index") == index
        )
        return any(
            event.get("type") == "content_block_start" and _mapping_type(event.get("content_block")) == "thinking"
            for event in events
        ) and not any(_mapping_type(event.get("delta")) == "signature_delta" for event in events)

    @staticmethod
    def _content_block_state(
        responses_so_far: Sequence[object],
    ) -> tuple[int | None, int | None]:
        """From the SSE chunks already sent to the client, return (open
        content-block index or None, highest content-block index seen or None).

        A single streamed item may bundle multiple SSE events (raw bytes) or be
        an already-parsed event dict, so every event across every item is
        considered -- matching how ``get_streaming_string_so_far`` reads the
        same stream."""
        open_indices: Final[set[int]] = set()
        max_index: int | None = None
        for item in responses_so_far:
            for data in AnthropicMessagesHandler._iter_sse_events(item):
                event_type = data.get("type")
                index = data.get("index")
                if not isinstance(index, int):
                    continue
                if event_type == "content_block_start":
                    open_indices.add(index)
                    max_index = index if max_index is None else max(max_index, index)
                elif event_type == "content_block_stop":
                    open_indices.discard(index)
        open_index: Final = max(open_indices) if open_indices else None
        return open_index, max_index

    @staticmethod
    def _parse_sse_data_line(raw_line: str) -> tuple[Mapping[str, object], ...]:
        line: Final = raw_line.strip()
        if not line.startswith("data:"):
            return ()
        event: Final = loads_json_object(line[len("data:") :])
        return () if event is None else (event,)

    @staticmethod
    def _stripped_sse_lines(responses_so_far: Sequence[object]) -> Iterator[str]:
        joined: Final = b"".join(item for item in responses_so_far if isinstance(item, (bytes, bytearray)))
        return (line.strip() for line in joined.decode("utf-8", errors="replace").split("\n"))

    @classmethod
    def _has_unreadable_event(cls, responses_so_far: Sequence[object]) -> bool:
        lines: Final = tuple(cls._stripped_sse_lines(responses_so_far))
        data_payloads: Final = tuple(line[len("data:") :] for line in lines if line.startswith("data:"))
        return any(is_undecodable_json_object(payload) for payload in data_payloads) or any(
            sum(line.startswith("data:") for line in event_lines) > 1
            for has_lines, event_lines in groupby(lines, key=bool)
            if has_lines
        )

    @staticmethod
    def _iter_sse_events(item: object) -> Sequence[Mapping[str, object]]:
        """Yield the event-data dicts in one stream chunk.

        Handles both formats this stream can carry (see
        ``get_streaming_string_so_far``): raw SSE ``bytes`` -- which may bundle
        several events separated by a blank line -- and an already-parsed event
        ``dict``."""
        if (event := as_str_mapping(item)) is not None:
            return (event,)
        if not isinstance(item, (bytes, bytearray)):
            return ()
        return tuple(
            event
            for block in item.decode("utf-8", errors="replace").split("\n\n")
            for line in block.split("\n")
            for event in AnthropicMessagesHandler._parse_sse_data_line(line)
        )

    def _translate_to_openai(
        self,
        data: dict,  # mutable-ok: the request body the adapter reads
        *,
        keep_cache_control: bool = False,
        keep_tool_errors: bool = False,
    ) -> ChatCompletionRequest:
        """Translate Anthropic request to OpenAI chat completion format."""
        (
            chat_completion_compatible_request,
            _tool_name_mapping,
        ) = LiteLLMAnthropicMessagesAdapter(
            keep_cache_control=keep_cache_control,
            keep_tool_errors=keep_tool_errors,
            only_claude_code_billing_fields=True,
        ).translate_anthropic_to_openai(
            anthropic_message_request=cast(
                AnthropicMessagesRequest,
                scannable_tool_result_request(_with_valid_roles_only(with_request_gateway_calls_replayed(data))),
            ),
            preserve_midturn_system=True,
        )
        return chat_completion_compatible_request

    def get_structured_messages(
        self, data: dict[str, object], *, keep_tool_errors: bool = False
    ) -> list[AllMessageValues] | None:
        """
        Convert Anthropic messages request data to OpenAI-spec structured messages.

        Uses the Anthropic-to-OpenAI adapter to translate message format.
        """
        messages: Final = data.get("messages")
        if messages is None:
            return None
        chat_completion_compatible_request: Final = self._translate_to_openai(data, keep_tool_errors=keep_tool_errors)
        result: Final = cast(
            list[AllMessageValues],
            chat_completion_compatible_request.get("messages", []),
        )
        return result if result else None

    async def process_input_messages(
        self,
        data: dict,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        *,
        request_data: dict[str, object] | None = None,  # mutable-ok: the request dict guardrails receive
        keep_cache_control: bool = False,
    ) -> Mapping[str, object]:
        """
        Process input messages by applying guardrails to text content. ``request_data`` is what the guardrail sees as
        the request when ``data`` is only its body, e.g. a provider pass-through route that nests the body
        """
        messages: Final = data.get("messages")
        if messages is None:
            return data

        skip_system: Final = effective_skip_system_message_for_guardrail(guardrail_to_apply)
        skip_tool: Final = effective_skip_tool_message_for_guardrail(guardrail_to_apply)
        scan_only_tool_results: Final = effective_scan_only_tool_results_for_guardrail(guardrail_to_apply)

        # The top-level prompt is translated on its own below so it can be hoisted in front of
        # any mid-turn system entries and scanned first, aligned with that structured position.
        body_model: Final = data.get("model")
        request_model: Final = (request_data or {}).get("model")
        model: Final[str] = (
            body_model
            if isinstance(body_model, str) and body_model
            else (request_model if isinstance(request_model, str) else "")
        )
        translation_source: Final = {**{key: value for key, value in data.items() if key != "system"}, "model": model}
        request_fields: Final = _as_str_mapping(data)
        reject_messages_that_are_not_objects(list_field(request_fields, "messages"), model)
        team_id: Final = get_request_team_id(request_data if request_data is not None else request_fields)
        keeps_cache_control: Final = keep_cache_control or self._serves_cache_control(model, team_id)
        chat_completion_compatible_request: Final = self._translate_to_openai(
            translation_source, keep_cache_control=keeps_cache_control
        )

        full_structured_messages: Final = cast(
            list[AllMessageValues],
            chat_completion_compatible_request.get("messages", []),
        )
        has_midturn_system_message: Final = any(
            str(message.get("role") or "").lower() == "system" for message in full_structured_messages
        )
        hoisted_system_message: Final = (
            None if skip_system else self._hoisted_top_level_system_message(request_fields, model, keeps_cache_control)
        )
        if hoisted_system_message is not None:
            full_structured_messages.insert(0, hoisted_system_message)
        # skip_system already excluded the trusted top-level prompt (it is simply not hoisted);
        # in-sequence system entries are untrusted and always stay in scope.
        scoped_message_indices: Final = scoped_structured_message_indices(
            full_structured_messages,
            scan_only_tool_results=scan_only_tool_results,
            skip_system=False,
            skip_tool=skip_tool,
        )
        structured_messages: Final = [full_structured_messages[index] for index in scoped_message_indices]

        tools_to_check: Final[list[ChatCompletionToolParam]] = (
            []
            if scan_only_tool_results
            else [
                tool
                for tool in _with_web_search_tools(
                    list_field(cast(Mapping[str, object], data), "tools"),  # cast-ok: Anthropic request body
                    chat_completion_compatible_request.get("tools", []),
                )
                if not is_provider_native_tool_dict(tool)
            ]
        )

        # Step 1: Extract all text content, images, and tool calls
        scanned_system_blocks: Final = _scanned_system_text_blocks(
            cast(Mapping[str, object], data).get("system")  # cast-ok: Anthropic request body
        )
        top_level_system_scanned: Final = (
            ()
            if hoisted_system_message is None or scan_only_tool_results
            else self._extract_top_level_system_text(hoisted_system_message)
        )
        extracted: Final = tuple(
            self._extract_input_text_and_images(
                message=message,
                msg_idx=msg_idx,
                skip_system_message=skip_system,
                skip_tool_message=skip_tool,
                scan_only_tool_results=scan_only_tool_results,
                include_tool_calls=tool_calls_in_guardrail_scope(guardrail_to_apply),
            )
            for msg_idx, message in enumerate(messages)
        )
        scanned: Final = (
            *top_level_system_scanned,
            *(item for one_message in extracted for item in one_message.scanned),
        )
        texts_to_check: Final = [item.text for item in scanned]
        images_to_check: Final = [image for one_message in extracted for image in one_message.images]
        scanned_tool_calls: Final = tuple(item for one_message in extracted for item in one_message.tool_calls)
        tool_calls_to_check: Final = [item.tool_call for item in scanned_tool_calls]
        pre_guardrail_tool_calls: Final = _tool_call_shapes(tool_calls_to_check)

        # Step 2: Apply guardrail to all texts and tool calls in batch
        if texts_to_check or tool_calls_to_check:
            inputs: Final = GenericGuardrailAPIInputs(texts=texts_to_check)
            if images_to_check:
                inputs["images"] = images_to_check
            if tool_calls_to_check:
                inputs["tool_calls"] = tool_calls_to_check
            if tools_to_check:
                inputs["tools"] = tools_to_check
            request_tools_as_sent: Final = tuple(data.get("tools") or ())
            shown_tool_fingerprints: Final = (
                () if scan_only_tool_results else tuple(map(stream_item_fingerprint, tools_to_check))
            )
            original_structured_messages: Final = structured_messages
            if structured_messages:
                inputs["structured_messages"] = structured_messages
            # Include model information if available
            if model:
                inputs["model"] = model
            original_tool_names: Final = _original_tool_names(
                cast(Mapping[str, object], data)  # cast-ok: Anthropic request body
            )
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=data if request_data is None else request_data,
                input_type="request",
                logging_obj=litellm_logging_obj,
            )

            guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
            guardrailed_tools: Final = guardrailed_inputs.get("tools")
            if guardrailed_tools is not None:
                data["tools"] = (
                    merge_returned_tools_into_request_tools(
                        request_tools=data.get("tools"),
                        returned_tools=_converted_tools(guardrailed_tools, original_tool_names.declared),
                        tool_name=anthropic_tool_name,
                    )
                    if scan_only_tool_results
                    else _tools_after_guardrail(
                        request_tools=request_tools_as_sent,
                        shown_fingerprints=shown_tool_fingerprints,
                        returned_tools=guardrailed_tools,
                        original_names=original_tool_names.declared,
                    )
                )

            guardrailed_structured_messages: Final = guardrailed_inputs.get("structured_messages")
            if (
                guardrailed_structured_messages is not None
                and guardrailed_structured_messages is not original_structured_messages
            ):
                self._write_back_structured_messages(
                    data,
                    guardrailed_structured_messages
                    if guardrail_to_apply.structured_messages_cover_full_request()
                    else merge_guardrailed_scoped_messages(
                        full_messages=full_structured_messages,
                        scoped_indices=scoped_message_indices,
                        guardrailed_scoped=guardrailed_structured_messages,
                    ),
                    hoisted_system_message=hoisted_system_message,
                    preserve_system_messages=has_midturn_system_message,
                    original_tool_names=original_tool_names.used,
                    model=model,
                )
            else:
                if guardrailed_texts and len(guardrailed_texts) != len(scanned):
                    raise unappliable_request_rewrite(guardrail_to_apply.guardrail_name)
                self._apply_guardrail_tool_calls_to_input(
                    messages=messages,
                    scanned_tool_calls=scanned_tool_calls,
                    pre_guardrail_tool_calls=pre_guardrail_tool_calls,
                    returned_tool_calls=guardrailed_inputs.get("tool_calls"),
                    guardrail_name=guardrail_to_apply.guardrail_name,
                )
                # Step 3: Map guardrail responses back to original message structure
                await self._apply_guardrail_responses_to_input(
                    data=data,
                    responses=guardrailed_texts,
                    scanned=scanned,
                    scanned_system_blocks=scanned_system_blocks,
                )

        verbose_proxy_logger.debug("Anthropic Messages: Processed input messages: %s", messages)

        return data

    def _serves_cache_control(self, model: str, team_id: str | None) -> bool:
        if LiteLLMAnthropicMessagesAdapter.target_consumes_cache_control(model):
            return True
        registry: Final = self._deployment_lookup() if model else None
        deployments: Final = registry.deployments(model, team_id=team_id) if registry is not None else None
        return any(map(_deployment_consumes_cache_control, deployments or ()))

    def _hoisted_top_level_system_message(
        self, data: Mapping[str, object], model: str, keep_cache_control: bool
    ) -> AllMessageValues | None:
        """Return the system message produced by translating the top-level prompt."""
        system: Final = data.get("system")
        if not system:
            return None
        probe: Final = self._translate_to_openai(
            {
                "model": model,
                "messages": [],
                "system": system,
            },
            keep_cache_control=keep_cache_control,
        )
        hoisted: Final = probe.get("messages") or []
        return hoisted[0] if hoisted else None

    @staticmethod
    def _extract_top_level_system_text(hoisted_system_message: AllMessageValues) -> tuple[ScannedText, ...]:
        content: Final = hoisted_system_message.get("content")
        if isinstance(content, str):
            return (ScannedText(content, SystemStringTarget()),)
        if not isinstance(content, list):
            return ()
        return tuple(
            ScannedText(text_str, SystemBlockTextTarget(block_idx))
            for block_idx, block in enumerate(content)
            if isinstance(block, dict) and isinstance(text_str := block.get("text"), str)
        )

    @staticmethod
    def _openai_system_message_to_anthropic(
        message: Mapping[str, object],
    ) -> dict[str, object] | None:  # mutable-ok: API message payload
        """Convert an OpenAI system message to the client's Anthropic-shaped entry."""
        content: Final = message.get("content")
        if isinstance(content, str):
            return {"role": "system", "content": content} if content else None
        if not isinstance(content, list):
            return None
        blocks: Final[list[dict[str, object]]] = []  # mutable-ok: API message payload
        for item in cast(Sequence[object], content):  # cast-ok: untrusted client payload
            if (block := as_str_mapping(item)) is None or not is_non_empty_text_block(block):
                continue
            anthropic_block: dict[str, object] = {  # mutable-ok: API message payload
                "type": "text",
                "text": block["text"],
            }
            cache_control = block.get("cache_control")
            if cache_control:
                anthropic_block["cache_control"] = deepcopy(cache_control)
            blocks.append(anthropic_block)
        return {"role": "system", "content": blocks} if blocks else None

    @staticmethod
    def _fold_leading_systems_into_top_level(
        data: dict[str, object],  # mutable-ok: API message payload
        leading_systems: Sequence[object],
        include_existing_system: bool,
    ) -> None:
        """Deliver leading system rows through Anthropic's top-level system param, which rejects them in messages."""
        system: Final = data.get("system")
        existing: Final = system if include_existing_system else _claude_code_billing_header_only(system)
        existing_blocks: Final[list[object]] = (  # mutable-ok: API message payload
            [{"type": "text", "text": existing}]
            if isinstance(existing, str) and existing
            else list(existing)
            if isinstance(existing, list)
            else []
        )
        converted_rows: Final = tuple(
            AnthropicMessagesHandler._openai_system_message_to_anthropic(message)
            for message in leading_systems
            if isinstance(message, dict)
        )
        string_system: Final = (
            None if include_existing_system else _string_system_keeping_billing_header(system, converted_rows)
        )
        if string_system is not None:
            data["system"] = string_system  # rebind-ok: write-back mutates the request payload in place
            return
        folded: Final[list[object]] = existing_blocks + [  # mutable-ok: API message payload
            block
            for row in converted_rows
            if row is not None
            for block in (
                [{"type": "text", "text": row["content"]}] if isinstance(row["content"], str) else row["content"]
            )
        ]
        if folded:
            data["system"] = folded  # rebind-ok: write-back mutates the request payload in place
        else:
            data.pop("system", None)

    @staticmethod
    def _is_hoisted_top_level_system(message: object, hoisted_system_message: object) -> bool:
        """Match the hoisted prompt by identity, or by value after serialization."""
        if hoisted_system_message is None:
            return False
        if message is hoisted_system_message:
            return True
        return (
            isinstance(message, dict) and isinstance(hoisted_system_message, dict) and message == hoisted_system_message
        )

    @staticmethod
    def _is_system(message: object) -> bool:
        """Whether the row is an in-sequence system message."""
        return isinstance(message, dict) and str(message.get("role") or "").lower() == "system"

    @staticmethod
    def _defer_systems_inside_tool_exchanges(
        structured_messages: Sequence[Mapping[str, object]],
    ) -> list[Mapping[str, object]]:
        """Hold a system row until the tool exchange around it completes so the call/result pair converts together."""
        from litellm.litellm_core_utils.prompt_templates.factory import group_tool_exchanges

        non_system_positions: Final[list[int]] = [
            index
            for index, message in enumerate(structured_messages)
            if not AnthropicMessagesHandler._is_system(message)
        ]
        exchange_end_for_start: Final[dict[int, int]] = {
            non_system_positions[group[0]]: non_system_positions[group[-1]]
            for group in group_tool_exchanges([structured_messages[index] for index in non_system_positions])
            if len(group) > 1
        }
        ordered: Final[list[Mapping[str, object]]] = []  # mutable-ok: API message payload
        deferred_systems: Final[list[Mapping[str, object]]] = []  # mutable-ok: API message payload
        open_exchange_end = -1  # rebind-ok: advances to the enclosing exchange's last index
        for index, message in enumerate(structured_messages):
            if AnthropicMessagesHandler._is_system(message) and index < open_exchange_end:
                deferred_systems.append(message)
                continue
            open_exchange_end = exchange_end_for_start.get(index, open_exchange_end)
            ordered.append(message)
            if index >= open_exchange_end and deferred_systems:
                ordered.extend(deferred_systems)
                deferred_systems.clear()
        ordered.extend(deferred_systems)
        return ordered

    @staticmethod
    def _write_back_structured_messages(
        data: dict[str, object],  # mutable-ok: API message payload
        structured_messages: list[AllMessageValues],  # mutable-ok: API message payload
        hoisted_system_message: object = None,
        preserve_system_messages: bool = False,
        *,
        original_tool_names: Mapping[str, str],
        model: str,
    ) -> None:
        """Write a guardrail's structured-message rewrite back without losing corrections."""
        from litellm.litellm_core_utils.prompt_templates.factory import (
            anthropic_messages_pt,
            group_tool_exchanges,
        )

        _is_system: Final = AnthropicMessagesHandler._is_system
        converted: Final[list] = []  # mutable-ok: API message payload

        def _convert_run(run: list) -> None:  # mutable-ok: API message payload
            for group in group_tool_exchanges(run):
                converted.extend(
                    anthropic_messages_pt(
                        messages=[run[index] for index in group],
                        model=model,
                        llm_provider="anthropic",
                        rewrites_tool_use_ids=False,
                    )
                )

        ordered: Final = AnthropicMessagesHandler._defer_systems_inside_tool_exchanges(structured_messages)
        leading_count: Final = next(
            (index for index, message in enumerate(ordered) if not _is_system(message)),
            len(ordered),
        )
        leading_systems: Final = ordered[:leading_count]
        hoisted_in_leading: Final = any(
            AnthropicMessagesHandler._is_hoisted_top_level_system(message, hoisted_system_message)
            for message in leading_systems
        )
        if leading_systems and not (leading_count == 1 and hoisted_in_leading):
            AnthropicMessagesHandler._fold_leading_systems_into_top_level(
                data,
                leading_systems,
                include_existing_system=hoisted_system_message is None,
            )
        run: Final[list] = []  # mutable-ok: API message payload
        hoisted_dropped = hoisted_in_leading  # rebind-ok: flips once the hoisted prompt is dropped
        for message in ordered[leading_count:]:
            if not _is_system(message):
                run.append(message)
                continue
            _convert_run(run)
            run.clear()
            if not hoisted_dropped and AnthropicMessagesHandler._is_hoisted_top_level_system(
                message, hoisted_system_message
            ):
                hoisted_dropped = True
                continue
            if preserve_system_messages:
                anthropic_system = AnthropicMessagesHandler._openai_system_message_to_anthropic(message)
                if anthropic_system is not None:
                    converted.append(anthropic_system)
        _convert_run(run)
        if not any(not _is_system(message) for message in converted):
            converted.extend(anthropic_messages_pt(messages=[], model=model, llm_provider="anthropic"))
        for msg in converted:
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "thinking":
                        block.pop("cache_control", None)
        _restore_tool_use_names(
            cast(Sequence[object], converted),  # cast-ok: Anthropic message payload
            original_tool_names,
        )
        replayed: Final = with_request_gateway_calls_replayed(data)
        data["messages"] = list(
            _with_messages_without_valid_role_restored(
                keep_original_fields(converted, _with_valid_roles_only(replayed).get("messages")),
                replayed.get("messages"),
            )
        )

    @staticmethod
    def _extract_midturn_system_text(
        message: Mapping[str, object],
        msg_idx: int,
    ) -> ExtractedInput:
        """Match the adapter's filtering so positional guardrail write-back stays aligned."""
        content: Final = message.get("content")
        if isinstance(content, str):
            if not content:
                return EMPTY_EXTRACTED_INPUT
            return ExtractedInput(scanned=(ScannedText(content, MessageContentTarget(msg_idx)),), images=())
        if not isinstance(content, list):
            return EMPTY_EXTRACTED_INPUT
        return ExtractedInput(
            scanned=tuple(
                ScannedText(text_str, ContentBlockTextTarget(msg_idx, content_idx))
                for content_idx, content_item in enumerate(content)
                if isinstance(content_item, dict)
                and content_item.get("type") == "text"
                and isinstance(text_str := content_item.get("text"), str)
                and text_str
            ),
            images=(),
        )

    def extract_request_tool_names(self, data: Mapping[str, object]) -> list[str]:
        """Extract every tool name in an Anthropic messages request: tools[].name,
        tools[].function.name for OpenAI-format tools the bridge forwards verbatim, the same for tools a
        tool_addition block defines inline, and mcp_servers[].name, which the Responses bridge sends as the MCP
        tool's server_label."""
        declared_tools: Final = chain(list_field(data, "tools"), anthropic_inline_tool_definitions(data))
        tool_names: Final = chain.from_iterable(map(anthropic_tool_names, declared_tools))
        server_names: Final = (name for name in map(anthropic_mcp_server_name, list_field(data, "mcp_servers")) if name)
        return [*tool_names, *server_names]

    @classmethod
    def _extract_input_text_and_images(
        cls,
        message: Mapping[str, object],
        msg_idx: int,
        skip_system_message: bool = False,
        skip_tool_message: bool = False,
        scan_only_tool_results: bool = False,
        include_tool_calls: bool = True,
    ) -> ExtractedInput:
        """Extract text content and images from a message.

        In-sequence system entries are scanned even when ``skip_system_message`` is set:
        that flag covers only the trusted top-level prompt, which never appears here.
        """
        role: Final = str(message.get("role") or "")
        if role == "system":
            if scan_only_tool_results:
                return EMPTY_EXTRACTED_INPUT
            return cls._extract_midturn_system_text(message=message, msg_idx=msg_idx)
        if skip_tool_message and role.lower() == "tool":
            return EMPTY_EXTRACTED_INPUT

        content: Final = message.get("content", None)
        if isinstance(content, str):
            if scan_only_tool_results:
                return EMPTY_EXTRACTED_INPUT
            return ExtractedInput(scanned=(ScannedText(content, MessageContentTarget(msg_idx)),), images=())
        if not isinstance(content, list):
            return EMPTY_EXTRACTED_INPUT

        blocks: Final = tuple(
            cls._extract_content_block(
                content_item=content_item,
                msg_idx=msg_idx,
                content_idx=content_idx,
                skip_tool_message=skip_tool_message,
                scan_only_tool_results=scan_only_tool_results,
            )
            for content_idx, content_item in enumerate(content)
            if isinstance(content_item, dict)
        )
        tool_use_blocks: Final = (
            ()
            if not include_tool_calls
            else tuple(
                (content_idx, content_item)
                for content_idx, content_item in enumerate(content)
                if isinstance(content_item, dict) and _is_scannable_tool_use(content_item)
            )
        )
        return ExtractedInput(
            scanned=tuple(item for block in blocks for item in block.scanned),
            images=tuple(image for block in blocks for image in block.images),
            tool_calls=tuple(
                ScannedToolCall(
                    tool_call=AnthropicConfig.convert_tool_use_to_openai_format(content_item, tool_call_idx),
                    target=ToolUseInputTarget(msg_idx, content_idx),
                )
                for tool_call_idx, (content_idx, content_item) in enumerate(tool_use_blocks)
            ),
        )

    @classmethod
    def _extract_content_block(
        cls,
        content_item: _ContentBlock,
        msg_idx: int,
        content_idx: int,
        skip_tool_message: bool,
        scan_only_tool_results: bool = False,
    ) -> ExtractedInput:
        if content_item.get("type") in _TOOL_RESULT_BLOCK_TYPES:
            if skip_tool_message:
                return EMPTY_EXTRACTED_INPUT
            return cls._extract_tool_result(content_item=content_item, msg_idx=msg_idx, content_idx=content_idx)

        if scan_only_tool_results:
            return EMPTY_EXTRACTED_INPUT

        text_str: Final[str | None] = content_item.get("text")
        return ExtractedInput(
            scanned=(
                () if text_str is None else (ScannedText(text_str, ContentBlockTextTarget(msg_idx, content_idx)),)
            ),
            images=cls._image_sources(content_item) if content_item.get("type") == "image" else (),
        )

    @classmethod
    def _extract_tool_result(
        cls,
        content_item: SupportsGet,
        msg_idx: int,
        content_idx: int,
    ) -> ExtractedInput:
        tool_result_content: Final = content_item.get("content")

        if isinstance(tool_result_content, str):
            return ExtractedInput(
                scanned=(ScannedText(tool_result_content, ToolResultStringTarget(msg_idx, content_idx)),),
                images=(),
            )
        if not isinstance(tool_result_content, list):
            return EMPTY_EXTRACTED_INPUT

        blocks: Final = tuple(
            (block_idx, block) for block_idx, block in enumerate(tool_result_content) if isinstance(block, dict)
        )
        return ExtractedInput(
            scanned=tuple(
                ScannedText(block["text"], ToolResultBlockTextTarget(msg_idx, content_idx, block_idx))
                for block_idx, block in blocks
                if isinstance(block.get("text"), str)
            ),
            images=tuple(
                image for _, block in blocks if block.get("type") == "image" for image in cls._image_sources(block)
            ),
        )

    @staticmethod
    def _image_sources(block: SupportsGet) -> tuple[str, ...]:
        """Normalize an Anthropic image block into strings a guardrail can read.

        base64 becomes a data URI so the format travels with the payload, which is what
        the OpenAI path already puts in this field. A file source yields nothing: those
        bytes live behind the Files API and this extractor has no client to fetch them.
        """
        source: Final = block.get("source")
        if not isinstance(source, Mapping):
            return ()

        source_type: Final = source.get("type")
        if source_type == "url":
            url: Final = source.get("url")
            return (url,) if isinstance(url, str) and url else ()

        data: Final = source.get("data")
        if not isinstance(data, str) or not data:
            return ()
        media_type: Final = source.get("media_type")
        if isinstance(media_type, str) and media_type:
            return (f"data:{media_type};base64,{data}",)
        return (data,)

    async def _apply_guardrail_responses_to_input(
        self,
        data: dict[str, object],  # mutable-ok: API message payload
        responses: Sequence[str],
        scanned: tuple[ScannedText, ...],
        scanned_system_blocks: Sequence[object],
    ) -> None:
        """
        Apply guardrail responses back to the top-level system prompt and the input messages.
        """
        raw_messages: Final = data.get("messages")
        messages: Final[Sequence[_WritableMessage]] = raw_messages if isinstance(raw_messages, list) else ()
        for item, guardrail_response in zip(scanned, responses):
            match item.target:
                case SystemStringTarget():
                    if isinstance(system := data.get("system"), str):
                        data["system"] = _system_string_after_guardrail(system, guardrail_response)
                case SystemBlockTextTarget(block_idx=block_idx):
                    _write_back_system_block(scanned_system_blocks, block_idx, guardrail_response)
                case (
                    MessageContentTarget()
                    | ContentBlockTextTarget()
                    | ToolResultStringTarget()
                    | ToolResultBlockTextTarget() as message_target
                ):
                    _write_back_message_text(messages[message_target.msg_idx], message_target, guardrail_response)
                case _:
                    assert_never(item.target)
        emptied_system_blocks: Final = _system_blocks_a_guardrail_emptied(scanned, responses, scanned_system_blocks)
        if emptied_system_blocks:
            remaining_system: Final = _system_blocks_without(data.get("system"), emptied_system_blocks)
            if remaining_system:
                data["system"] = remaining_system  # rebind-ok: write-back mutates the request payload in place
            else:
                data.pop("system", None)

    @staticmethod
    def _apply_guardrail_tool_calls_to_input(
        messages: Sequence[_WritableMessage],
        scanned_tool_calls: tuple[ScannedToolCall, ...],
        pre_guardrail_tool_calls: tuple[_ToolCallShape, ...],
        returned_tool_calls: Sequence[object] | None,
        guardrail_name: str | None,
    ) -> None:
        post_guardrail_tool_calls: Final = _tool_call_shapes(
            returned_tool_calls
            if returned_tool_calls is not None and len(returned_tool_calls) == len(pre_guardrail_tool_calls)
            else tuple(item.tool_call for item in scanned_tool_calls)
        )
        rewritten: Final = tuple(
            (item, after, _rewritten_tool_use_input(after.arguments))
            for item, before, after in zip(scanned_tool_calls, pre_guardrail_tool_calls, post_guardrail_tool_calls)
            if before != after
        )
        applicable: Final = tuple(
            (item, after, rewritten_input) for item, after, rewritten_input in rewritten if rewritten_input is not None
        )
        if len(applicable) != len(rewritten):
            raise unappliable_request_rewrite(guardrail_name)
        for item, after, rewritten_input in applicable:
            _write_back_tool_use(messages[item.target.msg_idx], item.target, after, rewritten_input)

    async def process_output_response(
        self,
        response: "AnthropicMessagesResponse",
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,
    ) -> "AnthropicMessagesResponse":
        """
        Process output response by applying guardrails to text content and tool calls, and to thinking text when the
        guardrail scans output reasoning.

        Args:
            response: Anthropic MessagesResponse object
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata to pass to guardrails

        Returns:
            Modified response with guardrail applied to content

        Response Format Support:
            - List content: response.content = [
                {"type": "text", "text": "text here"},
                {"type": "tool_use", "id": "...", "name": "...", "input": {...}},
                ...
            ]
        """
        texts_to_check: Final[list[str]] = []
        images_to_check: Final[list[str]] = []
        tool_calls_to_check: Final[list[ChatCompletionToolCallChunk]] = []
        task_mappings: Final[list[tuple[int, int | None]]] = []

        response_content: Final = self._get_response_content(response)
        if not response_content:
            return response
        thinking_blocks: Final = (
            _thinking_blocks(response_content) if guardrail_to_apply.scans_output_reasoning(request_data or {}) else ()
        )
        thinking_texts: Final = tuple(dict.fromkeys(thinking for _, thinking in thinking_blocks))

        # Step 1: Extract all text content and tool calls from response
        self._extract_from_content_blocks(
            response_content,
            texts_to_check,
            images_to_check,
            task_mappings,
            tool_calls_to_check,
        )
        block_fields: Final = tuple(map(self._output_block_fields, response_content))
        web_search_strings: Final = tuple(
            chain.from_iterable(
                _web_search_block_strings(content_idx, fields[1], with_query=True)
                for content_idx, fields in enumerate(block_fields)
                if fields is not None
            )
        )
        surfaced_order: Final = tuple(
            idx
            for idx, (content_idx, _) in enumerate(task_mappings)
            if _is_surfaced_mcp_result(block_fields[content_idx])
        )
        alone_order: Final = () if guardrail_to_apply.scans_each_text_separately() else surfaced_order
        batched_surfaced_count: Final = len(surfaced_order) - len(alone_order)
        alone_texts: Final = tuple(texts_to_check[idx] for idx in alone_order)
        alone_mappings: Final = [task_mappings[idx] for idx in alone_order]
        batched_order: Final = (
            *surfaced_order[:batched_surfaced_count],
            *(idx for idx in range(len(texts_to_check)) if idx not in surfaced_order),
        )
        scanned_texts: Final = [texts_to_check[idx] for idx in batched_order]
        scanned_mappings: Final = [task_mappings[idx] for idx in batched_order]

        texts_to_scan: Final = [*(target.value for target in web_search_strings), *scanned_texts, *thinking_texts]

        # Step 2: Apply guardrail to all texts in batch
        if texts_to_scan or alone_texts or tool_calls_to_check:
            request_data = self._prepare_request_data(
                request_data,
                response,
                user_api_key_dict,
                key="response",
            )

            inputs: Final = self._build_guardrail_inputs(
                texts_to_scan,
                images_to_check,
                tool_calls_to_check,
                response,
            )
            pre_guardrail_tool_calls: Final = _tool_call_shapes(tool_calls_to_check)
            scan: Final = partial(
                guardrail_to_apply.apply_guardrail,
                request_data=request_data,
                input_type="response",
                logging_obj=litellm_logging_obj,
            )
            guardrailed_inputs, alone_rewrites = await _guardrailed_with_texts_alone(
                scan(inputs=inputs), alone_texts, lambda alone_inputs: scan(inputs=alone_inputs)
            )

            web_search_rewrites, reply_rewrites, thinking_rewrites = _split_output_texts(
                guardrailed_inputs.get("texts", []), len(web_search_strings), len(scanned_texts), len(thinking_texts)
            )
            surfaced_unmatched: Final = batched_surfaced_count > 0 and len(reply_rewrites) < len(scanned_mappings)
            rewritten_mappings: Final = (
                scanned_mappings[batched_surfaced_count:] if surfaced_unmatched else scanned_mappings
            )

            # Step 3: Map guardrail responses back to original response structure
            await self._apply_guardrail_responses_to_output(
                response=response,
                responses=list(reply_rewrites[: len(rewritten_mappings)] if surfaced_unmatched else reply_rewrites),
                task_mappings=rewritten_mappings,
            )
            await self._apply_guardrail_responses_to_output(
                response=response,
                responses=list(alone_rewrites),
                task_mappings=alone_mappings,
            )
            self._write_back_web_search_strings(
                response_content, _web_search_rewrites_by_block(web_search_strings, web_search_rewrites)
            )
            unchanged_tool_use_ids: Final = self._write_back_output_tool_calls(
                response_content,
                scanned_tool_calls=tool_calls_to_check,
                pre_guardrail_tool_calls=pre_guardrail_tool_calls,
                returned_tool_calls=guardrailed_inputs.get("tool_calls"),
                guardrail_name=guardrail_to_apply.guardrail_name,
            )
            if unchanged_tool_use_ids is not None:
                _redact_output_safeguard_results(response, unchanged_tool_use_ids)
            _write_back_thinking_rewrites(thinking_blocks, thinking_texts, thinking_rewrites)

        verbose_proxy_logger.debug("Anthropic Messages: Processed output response: %s", response)

        return response

    async def process_output_streaming_response(
        self,
        responses_so_far: list[Any],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,
        stream_transform_sink: StreamTransformSink | None = None,
        deliver_ended_stream_rewrites: bool = False,
    ) -> Sequence[object]:
        """
        Process output streaming response by applying guardrails to text content.

        Get the string so far, check the apply guardrail to the string so far, and return the list of responses so far.
        With ``deliver_ended_stream_rewrites``, a stream whose guardrail rewrote the text gets the rewrite
        written back across the buffered chunks (full rewritten text in the first ``text_delta``, the rest blanked),
        whether or not the stream ever reported a ``stop_reason``. An ended stream also sends a guardrail that scans
        output reasoning each thinking block's text, and a rewrite of it lands the same way in that block's
        ``thinking_delta`` events, its signature untouched.
        """
        from litellm.integrations.custom_guardrail import ModifyResponseException

        if self._has_unreadable_event(responses_so_far):
            raise GuardrailRaisedException(
                guardrail_name=guardrail_to_apply.guardrail_name,
                message="The guardrail could not read an event in the upstream stream, so it cannot check the response",
                should_wrap_with_default_message=False,
            )
        has_ended: Final = self._check_streaming_has_ended(responses_so_far)
        if has_ended:
            # build the model response from the responses_so_far
            built_response: Final = build_complete_streaming_response(
                all_chunks=responses_so_far,
                litellm_logging_obj=cast("LiteLLMLoggingObj", litellm_logging_obj),
                model="",
            )

            # Check if model_response is valid and has choices before accessing
            if built_response is not None and hasattr(built_response, "choices") and built_response.choices:
                model_response: Final = cast(ModelResponse, built_response)
                first_choice: Final = cast(Choices, model_response.choices[0])
                tool_call_blocks: Final = self._streamed_content_blocks(
                    responses_so_far, _REBUILT_TOOL_CALL_BLOCK_TYPES
                )
                tool_calls_list: Final = _in_stream_block_order(
                    (
                        *anthropic_server_tool_calls(first_choice.message),
                        *cast(list[ChatCompletionMessageToolCall], first_choice.message.tool_calls or []),
                    ),
                    tool_call_blocks,
                )
                string_so_far = first_choice.message.content
                pre_guardrail_tool_calls: Final = _tool_call_shapes(tool_calls_list or ())
                guardrail_inputs: Final = GenericGuardrailAPIInputs()
                leading_texts: Final = (string_so_far,) if isinstance(string_so_far, str) and string_so_far else ()
                streamed_query_strings: Final = _streamed_query_strings(tool_call_blocks, pre_guardrail_tool_calls)
                streamed_result_strings: Final = self._streamed_web_search_result_strings(responses_so_far)
                streamed_web_search_strings: Final = (*streamed_result_strings, *streamed_query_strings)
                mcp_scan: Final = _StreamedMcpScan.of(
                    self._streamed_content_blocks(responses_so_far, _MCP_BLOCK_TYPES),
                    self._streamed_delta_strings(responses_so_far, "input_json_delta", "partial_json"),
                )
                mcp_texts: Final = tuple(text for _, _, text in mcp_scan.text_targets)
                reads_one_text: Final = not guardrail_to_apply.scans_each_text_separately()
                text_scans: Final[tuple[_StreamedMcpTextScan, ...]] = tuple(
                    _streamed_mcp_text_scan(mcp_scan.scanned[position], reads_one_text)
                    for position, _, _ in mcp_scan.text_targets
                )
                alone_texts: Final = tuple(text for text, scan in zip(mcp_texts, text_scans) if scan == "alone")
                batched_mcp_texts: Final = tuple(text for text, scan in zip(mcp_texts, text_scans) if scan == "batched")
                streamed_thinking: Final[Mapping[int, str]] = (
                    self._streamed_thinking(responses_so_far)
                    if (
                        guardrail_to_apply.scans_output_reasoning(request_data or {})
                        if deliver_ended_stream_rewrites
                        else guardrail_to_apply.scans_output_reasoning_in_block_only_streams(request_data or {})
                    )
                    else MappingProxyType({})
                )
                thinking_texts: Final = tuple(dict.fromkeys(streamed_thinking.values()))
                texts_to_check: Final = [
                    *(target.value for target in streamed_web_search_strings),
                    *batched_mcp_texts,
                    *leading_texts,
                    *thinking_texts,
                ]
                if texts_to_check or alone_texts:
                    guardrail_inputs["texts"] = texts_to_check
                if tool_calls_list or mcp_scan.tool_calls:
                    guardrail_inputs["tool_calls"] = [*mcp_scan.tool_calls, *tool_calls_list]
                if mcp_scan.scanned:
                    model_response.hidden_params = {
                        **(as_str_mapping(stream_item_field(model_response, "hidden_params")) or {}),
                        _STREAMED_MCP_BLOCKS_PARAM: [*filter(_is_checked_in_streams, mcp_scan.scanned)],
                    }

                try:
                    prepared_request_data = self._prepare_request_data(
                        request_data,
                        model_response,
                        user_api_key_dict,
                        key="response",
                    )
                    scan: Final = partial(
                        guardrail_to_apply.apply_guardrail,
                        request_data=prepared_request_data,
                        input_type="response",
                        logging_obj=litellm_logging_obj,
                    )
                    _guardrailed_inputs, alone_rewrites = await _guardrailed_with_texts_alone(
                        scan(inputs=guardrail_inputs), alone_texts, lambda alone_inputs: scan(inputs=alone_inputs)
                    )
                except ModifyResponseException as e:
                    if e.original_response is None:
                        e.original_response = built_response or self._build_streaming_usage_response(
                            responses_so_far, request_data
                        )
                    raise
                web_search_rewrites, reply_rewrites, batched_mcp_rewrites, thinking_rewrites = _split_streamed_texts(
                    _guardrailed_inputs.get("texts") or [],
                    len(streamed_web_search_strings),
                    len(batched_mcp_texts),
                    len(leading_texts),
                    len(thinking_texts),
                )
                mcp_text_rewrites: Final = _merged_mcp_rewrites(
                    mcp_texts, text_scans, alone_rewrites, batched_mcp_rewrites
                )
                returned_tool_calls: Final = _split_returned_tool_calls(
                    as_object_list(_guardrailed_inputs.get("tool_calls")),
                    len(pre_guardrail_tool_calls),
                    len(mcp_scan.tool_calls),
                )
                if (
                    deliver_ended_stream_rewrites
                    and isinstance(string_so_far, str)
                    and string_so_far
                    and reply_rewrites
                    and reply_rewrites[0] != string_so_far
                ):
                    self._write_ended_stream_text_rewrite(
                        responses_so_far,
                        reply_rewrites[0],
                        guardrail_name=guardrail_to_apply.guardrail_name or "unknown",
                    )
                if deliver_ended_stream_rewrites:
                    self._write_ended_stream_thinking_rewrites(
                        responses_so_far,
                        streamed_thinking,
                        MappingProxyType(dict(zip(thinking_texts, thinking_rewrites))),
                    )
                    self._write_ended_stream_web_search_rewrites(
                        responses_so_far,
                        _web_search_rewrites_by_block(streamed_result_strings, web_search_rewrites),
                    )
                    self._write_ended_stream_mcp_rewrites(
                        responses_so_far,
                        mcp_scan,
                        mcp_text_rewrites,
                        returned_tool_calls[1] if returned_tool_calls is not None else None,
                        guardrail_to_apply.guardrail_name,
                    )
                if deliver_ended_stream_rewrites:
                    self._write_ended_stream_tool_call_rewrites(
                        responses_so_far,
                        pre_guardrail_tool_calls=pre_guardrail_tool_calls,
                        post_guardrail_tool_calls=_with_query_rewrites(
                            _tool_call_shapes(
                                returned_tool_calls[0] if returned_tool_calls is not None else tool_calls_list
                            ),
                            tool_call_blocks,
                            _query_rewrites(
                                streamed_query_strings, web_search_rewrites[len(streamed_result_strings) :]
                            ),
                        ),
                        guardrail_name=guardrail_to_apply.guardrail_name or "unknown",
                    )
            else:
                verbose_proxy_logger.debug("Skipping output guardrail - model response has no choices")
            return responses_so_far

        string_so_far = self.get_streaming_string_so_far(responses_so_far)
        try:
            prepared_request_data = self._prepare_request_data(
                request_data,
                responses_so_far,
                user_api_key_dict,
                key="responses",
            )
            _guardrailed_inputs = await guardrail_to_apply.apply_guardrail(
                inputs={"texts": [string_so_far]},
                request_data=prepared_request_data,
                input_type="response",
                logging_obj=litellm_logging_obj,
            )
        except ModifyResponseException as e:
            if e.original_response is None:
                e.original_response = self._build_streaming_usage_response(responses_so_far, request_data)
            raise
        unended_texts: Final = _guardrailed_inputs.get("texts")
        if deliver_ended_stream_rewrites and unended_texts and tuple(unended_texts) != (string_so_far,):
            self._write_ended_stream_text_rewrite(
                responses_so_far,
                unended_texts[0],
                guardrail_name=guardrail_to_apply.guardrail_name or "unknown",
            )
        return responses_so_far

    def _prepare_request_data(
        self,
        request_data: dict[str, object] | None,
        response: object,
        user_api_key_dict: "UserAPIKeyAuth | None",
        key: str,
    ) -> dict[str, object]:
        """Ensure request_data has the response/responses_so_far key and metadata."""
        if request_data is None:
            request_data = {key: response}
        else:
            if key not in request_data:
                request_data[key] = response

        if "litellm_metadata" not in request_data:
            user_metadata: Final = self.transform_user_api_key_dict_to_metadata(user_api_key_dict)
            if user_metadata:
                request_data["litellm_metadata"] = user_metadata
        return request_data

    @staticmethod
    def _write_back_web_search_strings(
        response_content: Sequence[object],
        rewrites_by_block: Mapping[int, tuple[tuple[_WebSearchString, str], ...]],
    ) -> None:
        for block_idx, rewrites in rewrites_by_block.items():
            _write_back_web_search_block(_content_block_at(response_content, block_idx), rewrites)

    @classmethod
    def _write_back_output_tool_calls(
        cls,
        response_content: Sequence[object],
        *,
        scanned_tool_calls: Sequence[object],
        pre_guardrail_tool_calls: tuple[_ToolCallShape, ...],
        returned_tool_calls: Sequence[object] | None,
        guardrail_name: str | None,
    ) -> frozenset[str] | None:
        post_guardrail_tool_calls: Final = _tool_call_shapes(
            returned_tool_calls
            if isinstance(returned_tool_calls, list) and len(returned_tool_calls) == len(pre_guardrail_tool_calls)
            else scanned_tool_calls
        )
        tool_use_blocks: Final = tuple(
            (block, fields[1].get("id"))
            for block in response_content
            if (fields := cls._output_block_fields(block)) is not None and fields[0] in _TOOL_CALL_BLOCK_TYPES
        )
        if len(tool_use_blocks) != len(pre_guardrail_tool_calls):
            return None
        rewrites: Final = tuple(
            (position, after, _rewritten_tool_use_input(after.arguments))
            for position, (before, after) in enumerate(zip(pre_guardrail_tool_calls, post_guardrail_tool_calls))
            if before != after
        )
        if not rewrites:
            return None
        if any(rewritten_input is None for _, _, rewritten_input in rewrites):
            raise unappliable_request_rewrite(guardrail_name)
        for position, after, rewritten_input in rewrites:
            if rewritten_input is not None:
                _write_back_tool_use_block(tool_use_blocks[position][0], after, rewritten_input)
        rewritten_positions: Final = frozenset(position for position, _, _ in rewrites)
        return frozenset(
            tool_use_id
            for position, (_, tool_use_id) in enumerate(tool_use_blocks)
            if position not in rewritten_positions and isinstance(tool_use_id, str)
        )

    @staticmethod
    def _get_response_content(response: object) -> Sequence[object]:
        """Extract content list from a dict or object response."""
        if isinstance(response, dict):
            return response.get("content", []) or []
        elif hasattr(response, "content"):
            return getattr(response, "content", None) or []
        return []

    def _extract_from_content_blocks(
        self,
        response_content: Sequence[object],
        texts_to_check: list[str],
        images_to_check: list[str],
        task_mappings: list[tuple[int, int | None]],
        tool_calls_to_check: list["ChatCompletionToolCallChunk"],
    ) -> None:
        """Extract text, images, and tool calls from content blocks."""
        for content_idx, content_block in enumerate(response_content):
            fields = self._output_block_fields(content_block)
            if fields is None:
                continue
            block_type, block_dict = fields

            if block_type in ("text", "tool_use", "mcp_tool_use", "mcp_tool_result"):
                self._extract_output_text_and_images(
                    content_block=block_dict,
                    content_idx=content_idx,
                    texts_to_check=texts_to_check,
                    images_to_check=images_to_check,
                    task_mappings=task_mappings,
                    tool_calls_to_check=tool_calls_to_check,
                )

    @staticmethod
    def _output_block_fields(content_block: object) -> "tuple[object, Mapping[str, object]] | None":
        if isinstance(content_block, dict):
            block_dict: Final = _as_str_mapping(content_block)
            return block_dict.get("type"), block_dict
        if not hasattr(content_block, "type"):
            return None
        block_type: Final = getattr(content_block, "type", None)
        if isinstance(content_block, _ModelDumpBlock):
            return block_type, content_block.model_dump()
        return block_type, {
            "type": block_type,
            "text": getattr(content_block, "text", None),
        }

    @staticmethod
    def _build_guardrail_inputs(
        texts_to_check: list[str],
        images_to_check: list[str],
        tool_calls_to_check: list["ChatCompletionToolCallChunk"],
        response: object,
    ) -> "GenericGuardrailAPIInputs":
        """Build GenericGuardrailAPIInputs with optional images, tool calls, model."""
        inputs: Final = GenericGuardrailAPIInputs(texts=texts_to_check)
        if images_to_check:
            inputs["images"] = images_to_check
        if tool_calls_to_check:
            inputs["tool_calls"] = tool_calls_to_check
        response_model = None
        if isinstance(response, dict):
            response_model = response.get("model")
        elif hasattr(response, "model"):
            response_model = getattr(response, "model", None)
        if response_model:
            inputs["model"] = response_model
        return inputs

    @classmethod
    def _write_ended_stream_text_rewrite(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        rewritten_text: str,
        guardrail_name: str,
    ) -> None:
        """Deliver an ended-stream guardrail text rewrite by rewriting the
        buffered chunks in place: the first ``text_delta`` carries the full
        rewritten text and every later one is blanked, leaving the surrounding
        message and content-block framing untouched. A buffer with no
        ``text_delta`` has nowhere to carry the rewrite, so the pipeline
        executor discards it and releases the original chunks."""

        def is_text_delta(event: Mapping[str, object]) -> bool:
            delta: Final = event.get("delta")
            return (
                event.get("type") == "content_block_delta"
                and isinstance(delta, Mapping)
                and delta.get("type") == "text_delta"
            )

        if not any(is_text_delta(event) for item in responses_so_far for event in cls._iter_sse_events(item)):
            from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

            raise UndeliverableStreamRewrite(
                guardrail_name, "the buffered stream carries no text_delta event to land the text rewrite on"
            )
        replacements: Final = chain((rewritten_text,), repeat(""))

        def rewrite_text_delta(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
            if not is_text_delta(event):
                return None
            return _SSEFieldRewrite("delta", "text", next(replacements))

        cls._rewrite_ended_stream_events(responses_so_far, rewrite_text_delta)
        cls._redact_ended_stream_message_delta(
            responses_so_far, kept_tool_use_ids=frozenset(cls._streamed_tool_use_ids(responses_so_far).values())
        )

    @classmethod
    def _write_ended_stream_tool_call_rewrites(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        *,
        pre_guardrail_tool_calls: tuple[_ToolCallShape, ...],
        post_guardrail_tool_calls: tuple[_ToolCallShape, ...],
        guardrail_name: str,
    ) -> None:
        """Deliver ended-stream guardrail tool-call rewrites by rewriting the
        buffered chunks in place: the rebuilt response lists tool calls in the
        order of the stream's ``tool_use`` and ``server_tool_use`` blocks, so the nth
        rewritten call lands on the nth block, its first ``input_json_delta`` carrying the full rewritten
        arguments, every later one blanked, and ``content_block_start`` carrying the
        rewritten name. Blocks that do not line up with the rebuilt tool calls make
        the rewrite undeliverable, so the pipeline executor discards it and releases
        the original chunks."""
        if post_guardrail_tool_calls == pre_guardrail_tool_calls:
            return
        block_indices: Final = tuple(
            index for index, _ in cls._streamed_content_blocks(responses_so_far, _REBUILT_TOOL_CALL_BLOCK_TYPES)
        )
        if len(block_indices) != len(post_guardrail_tool_calls):
            from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

            raise UndeliverableStreamRewrite(
                guardrail_name,
                f"the guardrail returned {len(post_guardrail_tool_calls)} tool calls for a stream that carried "
                f"{len(block_indices)} tool_use or server_tool_use blocks",
            )
        rewrites_by_block: Final = MappingProxyType(
            {
                index: after
                for index, before, after in zip(block_indices, pre_guardrail_tool_calls, post_guardrail_tool_calls)
                if after != before
            }
        )
        rewrite_input_delta: Final = _block_delta_rewriter(
            "input_json_delta",
            "partial_json",
            MappingProxyType({index: rewrite.arguments for index, rewrite in rewrites_by_block.items()}),
        )

        def rewrite_tool_use(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
            index: Final = event.get("index")
            if not isinstance(index, int) or index not in rewrites_by_block:
                return None
            match event.get("type"):
                case "content_block_start":
                    name: Final = rewrites_by_block[index].name
                    if name is None:
                        return None
                    return _SSEFieldRewrite("content_block", "name", name)
                case "content_block_delta":
                    return rewrite_input_delta(event)
                case _:
                    return None

        cls._rewrite_ended_stream_events(responses_so_far, rewrite_tool_use)
        streamed_tool_use_ids: Final = cls._streamed_tool_use_ids(responses_so_far)
        cls._redact_ended_stream_message_delta(
            responses_so_far,
            kept_tool_use_ids=frozenset(
                tool_use_id for index, tool_use_id in streamed_tool_use_ids.items() if index not in rewrites_by_block
            ),
        )

    @classmethod
    def _streamed_thinking(cls, responses_so_far: Sequence[object]) -> Mapping[int, str]:
        thinking_by_block: Final = cls._streamed_delta_strings(responses_so_far, "thinking_delta", "thinking")
        return MappingProxyType({index: thinking for index, thinking in thinking_by_block.items() if thinking})

    @classmethod
    def _write_ended_stream_thinking_rewrites(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        streamed_thinking: Mapping[int, str],
        rewrites: Mapping[str, str],
    ) -> None:
        rewritten_blocks: Final = MappingProxyType(
            {
                index: rewrites[thinking]
                for index, thinking in streamed_thinking.items()
                if rewrites.get(thinking, thinking) != thinking
            }
        )
        if rewritten_blocks:
            cls._rewrite_ended_stream_events(
                responses_so_far, _block_delta_rewriter("thinking_delta", "thinking", rewritten_blocks)
            )

    @classmethod
    def _streamed_web_search_result_strings(cls, responses_so_far: Sequence[object]) -> tuple[_WebSearchString, ...]:
        events: Final = chain.from_iterable(cls._iter_sse_events(item) for item in responses_so_far)
        result_blocks: Final = (
            (index, block)
            for event in events
            if event.get("type") == "content_block_start"
            and isinstance(index := event.get("index"), int)
            and (block := as_str_mapping(event.get("content_block"))) is not None
        )
        return tuple(
            chain.from_iterable(
                _web_search_block_strings(index, block, with_query=False) for index, block in result_blocks
            )
        )

    @classmethod
    def _write_ended_stream_web_search_rewrites(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        rewrites_by_block: Mapping[int, tuple[tuple[_WebSearchString, str], ...]],
    ) -> None:
        """Deliver ended-stream guardrail rewrites of web search result titles and urls into the
        ``content_block_start`` that carries each whole ``web_search_tool_result`` block."""
        if not rewrites_by_block:
            return

        def rewrite_result_block(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
            index: Final = event.get("index")
            block: Final = as_str_mapping(event.get("content_block"))
            rewrites: Final = rewrites_by_block.get(index) if isinstance(index, int) else None
            if event.get("type") != "content_block_start" or block is None or rewrites is None:
                return None
            return _SSEFieldRewrite(
                "content_block", "content", _rewritten_web_search_block(block, rewrites).get("content")
            )

        cls._rewrite_ended_stream_events(responses_so_far, rewrite_result_block)

    @classmethod
    def _streamed_content_blocks(
        cls, responses_so_far: Sequence[object], block_types: frozenset[str]
    ) -> tuple[tuple[int, Mapping[str, object]], ...]:
        events: Final = chain.from_iterable(cls._iter_sse_events(item) for item in responses_so_far)
        return tuple(
            (index, block)
            for event in events
            if event.get("type") == "content_block_start"
            and (block := as_str_mapping(event.get("content_block"))) is not None
            and isinstance(block_type := block.get("type"), str)
            and block_type in block_types
            and isinstance(index := event.get("index"), int)
        )

    @classmethod
    def _streamed_delta_strings(
        cls, responses_so_far: Sequence[object], delta_type: str, field: str
    ) -> Mapping[int, str]:
        events: Final = chain.from_iterable(cls._iter_sse_events(item) for item in responses_so_far)
        partials: Final = tuple(
            (index, part)
            for event in events
            if event.get("type") == "content_block_delta"
            and isinstance(index := event.get("index"), int)
            and (delta := as_str_mapping(event.get("delta"))) is not None
            and delta.get("type") == delta_type
            and isinstance(part := delta.get(field), str)
        )
        parts_by_index: Final = defaultdict[int, list[str]](list)
        for index, partial_json in partials:
            parts_by_index[index].append(partial_json)
        return MappingProxyType({index: "".join(parts) for index, parts in parts_by_index.items()})

    @classmethod
    def _write_ended_stream_mcp_rewrites(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        mcp_scan: _StreamedMcpScan,
        text_rewrites: Sequence[str],
        returned_tool_calls: Sequence[object] | None,
        guardrail_name: str | None,
    ) -> None:
        for (position, nested_idx, _), text_rewrite in zip(mcp_scan.text_targets, text_rewrites):
            _write_back_mcp_tool_result_text(_as_writable(mcp_scan.scanned[position]), nested_idx, text_rewrite)
        cls._write_back_output_tool_calls(
            mcp_scan.scanned,
            scanned_tool_calls=mcp_scan.tool_calls,
            pre_guardrail_tool_calls=mcp_scan.tool_call_shapes,
            returned_tool_calls=returned_tool_calls,
            guardrail_name=guardrail_name,
        )
        rewritten_blocks: Final = tuple(
            (index, before, after)
            for (index, before), after in zip(mcp_scan.blocks, mcp_scan.scanned)
            if after != before
        )
        if not rewritten_blocks:
            return
        cls._write_ended_stream_mcp_block_rewrites(
            responses_so_far,
            MappingProxyType({index: after for index, _, after in rewritten_blocks}),
            mcp_scan.streamed_input_indices,
        )
        streamed_input_rewrites: Final = MappingProxyType(
            {
                index: json.dumps(after.get("input"))
                for index, before, after in rewritten_blocks
                if index in mcp_scan.streamed_input_indices and after.get("input") != before.get("input")
            }
        )
        if streamed_input_rewrites:
            cls._rewrite_ended_stream_events(
                responses_so_far, _block_delta_rewriter("input_json_delta", "partial_json", streamed_input_rewrites)
            )

    @classmethod
    def _write_ended_stream_mcp_block_rewrites(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        scanned_blocks_by_index: Mapping[int, Mapping[str, object]],
        streamed_input_indices: frozenset[int],
    ) -> None:
        def rewrite_field(field: str) -> _SSEEventRewriter:
            def rewrite_block(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
                index: Final = event.get("index")
                block: Final = as_str_mapping(event.get("content_block"))
                scanned: Final = scanned_blocks_by_index.get(index) if isinstance(index, int) else None
                if event.get("type") != "content_block_start" or block is None or scanned is None:
                    return None
                if field == "input" and index in streamed_input_indices:
                    return None
                return (
                    None
                    if block.get(field) == scanned.get(field)
                    else _SSEFieldRewrite("content_block", field, scanned.get(field))
                )

            return rewrite_block

        for field in ("name", "input", "content"):
            cls._rewrite_ended_stream_events(responses_so_far, rewrite_field(field))

    @classmethod
    def _streamed_tool_use_ids(cls, responses_so_far: Sequence[object]) -> Mapping[int, str]:
        """The id of each buffered ``tool_use`` block, by its content block index."""
        events: Final = chain.from_iterable(cls._iter_sse_events(item) for item in responses_so_far)
        tool_use_blocks: Final = (
            (event.get("index"), block)
            for event in events
            if event.get("type") == "content_block_start"
            and (block := as_str_mapping(event.get("content_block"))) is not None
            and block.get("type") == "tool_use"
        )
        return MappingProxyType(
            {
                index: tool_use_id
                for index, block in tool_use_blocks
                if isinstance(index, int) and isinstance(tool_use_id := block.get("id"), str)
            }
        )

    @classmethod
    def _redact_ended_stream_message_delta(
        cls,
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        *,
        kept_tool_use_ids: frozenset[str],
    ) -> None:
        """Hold the buffered ``message_delta`` to the rules a re-emitted rewrite follows: a verdict survives
        only for a tool call delivered unchanged, and no free-text ``explanation`` describes the text the
        guardrail rewrote."""

        def rewrite_stop_details(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
            delta: Final = as_str_mapping(event.get("delta")) if event.get("type") == "message_delta" else None
            if delta is None or "stop_details" not in delta:
                return None
            return _SSEFieldRewrite(
                "delta", "stop_details", redacted_stop_details(delta["stop_details"], keep_explanations=False)
            )

        def rewrite_safeguard_results(event: Mapping[str, object]) -> _SSEFieldRewrite | None:
            delta: Final = as_str_mapping(event.get("delta")) if event.get("type") == "message_delta" else None
            if delta is None or "safeguard_results" not in delta:
                return None
            return _SSEFieldRewrite(
                "delta",
                "safeguard_results",
                filtered_safeguard_results(delta["safeguard_results"], kept_tool_use_ids, keep_explanations=False),
            )

        cls._rewrite_ended_stream_events(responses_so_far, rewrite_stop_details)
        cls._rewrite_ended_stream_events(responses_so_far, rewrite_safeguard_results)

    @staticmethod
    def _rewrite_ended_stream_events(
        responses_so_far: MutableSequence[object],  # mutable-ok: rewrites the caller's buffered chunks in place
        rewrite_event: _SSEEventRewriter,
    ) -> None:
        """Replace every buffered event ``rewrite_event`` returns a rewrite for, in
        both chunk formats this stream carries (parsed event dicts and raw SSE
        bytes), leaving every other event and the framing untouched."""
        rewritten_items: Final = tuple(
            AnthropicMessagesHandler._rewrite_buffered_item(item, rewrite_event) for item in responses_so_far
        )
        responses_so_far[:] = rewritten_items  # rebind-ok: delivers the rewrites into the caller's buffer

    @staticmethod
    def _rewrite_buffered_item(item: object, rewrite_event: _SSEEventRewriter) -> object:
        if (event := as_str_mapping(item)) is not None:
            return _rewritten_event(event, rewrite_event)
        if isinstance(item, (bytes, bytearray)):
            return AnthropicMessagesHandler._rewrite_sse_events(bytes(item), rewrite_event)
        return item

    @staticmethod
    def _rewrite_sse_events(sse_bytes: bytes, rewrite_event: _SSEEventRewriter) -> bytes:
        """Rewrite the data lines of one SSE chunk that ``rewrite_event`` rewrites,
        leaving all other events and framing byte-identical."""
        try:
            decoded: Final = sse_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return sse_bytes
        return "\n\n".join(
            "\n".join(AnthropicMessagesHandler._rewrite_sse_line(line, rewrite_event) for line in block.split("\n"))
            for block in decoded.split("\n\n")
        ).encode("utf-8")

    @staticmethod
    def _rewrite_sse_line(line: str, rewrite_event: _SSEEventRewriter) -> str:
        if not line.startswith("data:"):
            return line
        event: Final = loads_json_object(line[len("data:") :])
        if not isinstance(event, dict):
            return line
        rewritten: Final = _rewritten_event(event, rewrite_event)
        return line if rewritten is event else "data: " + json.dumps(rewritten)

    def get_streaming_scan_key(self, responses_so_far: Sequence[object]) -> StreamingScanKey | None:
        if self._has_unreadable_event(responses_so_far):
            return None
        stream_ended: Final = self._check_streaming_has_ended(responses_so_far)
        tool_use_fingerprints: Final = self._streamed_tool_use_fingerprints(responses_so_far)
        streamed_text: Final = self.get_streaming_string_so_far(responses_so_far)
        result_strings: Final = self._streamed_web_search_result_strings(responses_so_far) if stream_ended else ()
        mcp_blocks: Final = self._streamed_content_blocks(responses_so_far, _MCP_BLOCK_TYPES) if stream_ended else ()
        return StreamingScanKey(
            texts=(*(target.value for target in result_strings), streamed_text),
            tool_calls=(*tool_use_fingerprints, *(stream_item_fingerprint(block) for _, block in mcp_blocks))
            if stream_ended
            else (),
            stream_ended=stream_ended,
            tool_calls_in_flight=bool(tool_use_fingerprints) and not stream_ended,
        )

    def released_stream_as_ended(self, responses_so_far: Sequence[object]) -> tuple[object, ...]:
        released_key: Final = self.get_streaming_scan_key(responses_so_far)
        if released_key is None or not released_key.tool_calls_in_flight:
            return tuple(responses_so_far)
        return (*responses_so_far, _RELEASED_TOOL_USE_STOP)

    def starts_client_tool_call(self, item: object) -> bool:
        return bool(self._streamed_tool_use_fingerprints((item,)))

    def split_whole_stream_frames(self, carried: object | None, item: object) -> tuple[object | None, object | None]:
        """Native ``/v1/messages`` relays raw transport reads, so an SSE event can arrive split across two."""
        from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames

        if not isinstance(item, bytes):
            return item, carried
        whole, rest = split_complete_sse_frames((carried if isinstance(carried, bytes) else b"") + item)
        return whole or None, rest or None

    @classmethod
    def _streamed_tool_use_fingerprints(cls, responses_so_far: Sequence[object]) -> tuple[str, ...]:
        return tuple(
            stream_item_fingerprint(block)
            for item in responses_so_far
            for event in cls._iter_sse_events(item)
            if event.get("type") == "content_block_start"
            and isinstance(block := event.get("content_block"), Mapping)
            and block.get("type") == "tool_use"
        )

    def get_streaming_string_so_far(self, responses_so_far: Sequence[object]) -> str:
        """
        Parse streaming responses and extract accumulated text content.

        Handles two formats:
        1. Raw bytes in SSE (Server-Sent Events) format from Anthropic API
        2. Parsed dict objects (for backwards compatibility)

        SSE format example:
            b'event: content_block_delta\\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" curious"}}\\n\\n'

        Dict format example:
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "text_delta",
                    "text": " curious"
                }
            }
        """
        text_so_far = ""
        for response in responses_so_far:
            # Handle raw bytes in SSE format
            if isinstance(response, bytes):
                text_so_far += self._extract_text_from_sse(response)
            # Handle already-parsed dict format
            elif isinstance(response, dict):
                delta = response.get("delta") if response.get("delta") else None
                if delta and delta.get("type") == "text_delta":
                    text = delta.get("text", "")
                    if text:
                        text_so_far += text
        return text_so_far

    def _extract_text_from_sse(self, sse_bytes: bytes) -> str:
        """
        Extract text content from Server-Sent Events (SSE) format.

        Args:
            sse_bytes: Raw bytes in SSE format

        Returns:
            Accumulated text from all content_block_delta events
        """
        text = ""
        try:
            # Decode bytes to string
            sse_string: Final = sse_bytes.decode("utf-8")

            # Split by double newline to get individual events
            events: Final = sse_string.split("\n\n")

            for event in events:
                if not event.strip():
                    continue

                # Parse event lines
                lines = event.strip().split("\n")
                event_type = None
                data_line = None

                for line in lines:
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        data_line = line[5:].strip()

                # Only process content_block_delta events
                if event_type == "content_block_delta" and data_line:
                    data = _parse_sse_event(_SSE_TEXT_DELTA_EVENT, event_type, data_line)
                    delta: _SSETextDelta = {} if data is None else data.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text += delta.get("text", "")

        except Exception as e:
            verbose_proxy_logger.error("Error extracting text from SSE: %s", e)

        return text

    def _check_streaming_has_ended(self, responses_so_far: Sequence[object]) -> bool:
        """
        Check if streaming response has ended by looking for non-null stop_reason.

        Handles two formats:
        1. Raw bytes in SSE (Server-Sent Events) format from Anthropic API
        2. Parsed dict objects (for backwards compatibility)

        SSE format example:
            b'event: message_delta\\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},...}\\n\\n'

        Dict format example:
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": "tool_use",
                    "stop_sequence": null
                }
            }

        Returns:
            True if stop_reason is set to a non-null value, indicating stream has ended
        """
        for response in responses_so_far:
            # Handle raw bytes in SSE format
            if isinstance(response, bytes):
                try:
                    # Decode bytes to string
                    sse_string = response.decode("utf-8")

                    # Split by double newline to get individual events
                    events = sse_string.split("\n\n")

                    for event in events:
                        if not event.strip():
                            continue

                        # Parse event lines
                        lines = event.strip().split("\n")
                        event_type = None
                        data_line = None

                        for line in lines:
                            if line.startswith("event:"):
                                event_type = line[6:].strip()
                            elif line.startswith("data:"):
                                data_line = line[5:].strip()

                        # Check for message_delta event with stop_reason
                        if event_type == "message_delta" and data_line:
                            data = _parse_sse_event(_SSE_STOP_DELTA_EVENT, event_type, data_line)
                            delta: _SSEStopDelta = {} if data is None else data.get("delta", {})
                            stop_reason: object = delta.get("stop_reason")
                            if stop_reason is not None:
                                return True

                except Exception as e:
                    verbose_proxy_logger.error("Error checking streaming end in SSE: %s", e)

            # Handle already-parsed dict format
            elif isinstance(response, dict):
                if response.get("type") == "message_delta":
                    delta = response.get("delta", {})
                    stop_reason = delta.get("stop_reason")
                    if stop_reason is not None:
                        return True

        return False

    def _has_text_content(self, response: "AnthropicMessagesResponse") -> bool:
        """
        Check if response has any text content to process.

        Override this method to customize text content detection.
        """
        if isinstance(response, dict):
            response_content = response.get("content", [])
        else:
            response_content = getattr(response, "content", None) or []

        if not response_content:
            return False
        for content_block in response_content:
            # Check if this is a text block by checking the 'type' field
            if isinstance(content_block, dict) and content_block.get("type") == "text":
                content_text = content_block.get("text")
                if content_text and isinstance(content_text, str):
                    return True
        return False

    def _extract_output_text_and_images(
        self,
        content_block: Mapping[str, object],
        content_idx: int,
        texts_to_check: list[str],
        images_to_check: list[str],
        task_mappings: list[tuple[int, int | None]],
        tool_calls_to_check: list[ChatCompletionToolCallChunk] | None = None,
    ) -> None:
        """
        Extract text content, images, and tool calls from a response content block.

        Override this method to customize text/image/tool extraction logic.
        """
        content_type: Final = content_block.get("type")

        # Extract text content
        if content_type == "text":
            content_text: Final = content_block.get("text")
            if content_text and isinstance(content_text, str):
                # Simple string content
                texts_to_check.append(content_text)
                task_mappings.append((content_idx, None))

        elif content_type == "mcp_tool_result":
            nested_texts: Final = _mcp_tool_result_texts(content_block)
            texts_to_check.extend(text for _, text in nested_texts)
            task_mappings.extend((content_idx, nested_idx) for nested_idx, _ in nested_texts)

        # Extract tool calls
        elif content_type in _TOOL_CALL_BLOCK_TYPES and isinstance(content_block, dict):
            tool_call: Final = AnthropicConfig.convert_tool_use_to_openai_format(
                anthropic_tool_content=content_block,
                index=content_idx,
            )
            if tool_calls_to_check is None:
                tool_calls_to_check = []
            tool_calls_to_check.append(tool_call)

    async def _apply_guardrail_responses_to_output(
        self,
        response: "AnthropicMessagesResponse",
        responses: list[str],
        task_mappings: list[tuple[int, int | None]],
    ) -> None:
        """
        Apply guardrail responses back to output response.

        Override this method to customize how responses are applied.
        """
        for task_idx, guardrail_response in enumerate(responses):
            mapping = task_mappings[task_idx]
            content_idx = mapping[0]

            # Handle both dict and object responses
            response_content: Sequence[object] = []
            if isinstance(response, dict):
                response_content = response.get("content", []) or []
            elif hasattr(response, "content"):
                content = getattr(response, "content", None)
                response_content = content or []
            else:
                continue

            if not response_content:
                continue

            # Get the content block at the index
            if content_idx >= len(response_content):
                continue

            content_block = _content_block_at(response_content, content_idx)

            # Verify it's a text block and update the text field
            # Handle both dict and Pydantic object content blocks
            if isinstance(content_block, dict):
                block = _as_writable(content_block)
                if block.get("type") == "text":
                    block["text"] = guardrail_response
                elif block.get("type") == "mcp_tool_result":
                    _write_back_mcp_tool_result_text(block, mapping[1], guardrail_response)
            elif hasattr(content_block, "type") and getattr(content_block, "type", None) == "text":
                # Update Pydantic object's text attribute
                if isinstance(content_block, _TextAttrBlock):
                    content_block.text = guardrail_response
