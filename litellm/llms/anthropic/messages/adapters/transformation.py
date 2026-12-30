import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias, TypeVar, cast

from pydantic import JsonValue, TypeAdapter

import litellm
from litellm._uuid import uuid
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_items,
    normalize_drop_params,
    require_attributes,
)
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.hidden_params import fireworks_provider_headers_hidden_params, get_hidden_params
from litellm.litellm_core_utils.tool_fields import truncate_tool_name
from litellm.llms.anthropic.chat.transformation import AnthropicConfig, openai_service_tier
from litellm.llms.anthropic.common_utils import (
    claude_code_billing_header_text,
    system_without_claude_code_billing_header,
)
from litellm.llms.anthropic.messages.convertible_blocks import tool_result_text_part
from litellm.llms.anthropic.messages.deferred_tools import is_deferred, routed_deferred_tools_mode
from litellm.llms.anthropic.messages.utils import (
    KNOWN_REASONING_EFFORTS,
    REASONING_EFFORT_OFF,
    RESPONSES_API_PROVIDERS,
    ClientEffort,
    deployment_base_model,
    is_between_tool_calls,
    is_reasoning_auto_summary_enabled,
    json_copy_or_original,
    local_model_name,
    maps_bare_output_effort,
    model_excludes_effort,
    normalize_reasoning_effort_value,
    object_mapping,
    openai_strict_json_schema,
    prompt_cache_key_from_user_id,
    reasoning_off_level,
    reject_malformed_anthropic_tool_choice,
    thinking_off_switch,
    unset_reasoning_effort,
)
from litellm.llms.bedrock.common_utils import (
    bedrock_capability_model,
    get_bedrock_base_model,
    is_bedrock_application_inference_profile_arn,
    strip_bedrock_routing_prefix,
)
from litellm.responses.bridge_check import chat_target_accepts_reasoning_summary, resolved_openai_api_host
from litellm.responses.utils import auto_reasoning_summary

PROVIDERS_PROXYING_AN_UNKNOWN_BACKEND: Final = frozenset({"litellm_proxy"})
PROVIDERS_SPEAKING_OPENAIS_API_AT_ANY_HOST: Final = frozenset({"openai", "custom_openai", "aiohttp_openai"})
HOSTS_WHOSE_OPENAI_COMPATIBLE_API_REJECTS_PROMPT_CACHE_KEY: Final = frozenset(
    {"api.groq.com", "generativelanguage.googleapis.com"}
)
PROVIDERS_SERVED_BY_THE_MISTRAL_CHAT_CONFIG: Final = frozenset({"mistral", "codestral"})
_COMPACTION_BLOCK: Final = TypeAdapter(dict[str, JsonValue])


def _optional_attr(source: object, name: str) -> object:
    return getattr(source, name, None)


def _as_string_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    return None


def _tool_use_id(tool_call_id: str | None) -> str:
    return (tool_call_id or "").split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0] or str(uuid.uuid4())


def _object_sequence(value: object) -> Sequence[object] | None:
    return value if isinstance(value, (list, tuple)) else None


def _server_tool_blocks(message: object) -> tuple[Mapping[str, object], ...]:
    server_tool_calls: Final = anthropic_server_tool_call_params(message)
    if not server_tool_calls:
        return ()
    fields: Final = _as_string_mapping(_optional_attr(message, "provider_specific_fields")) or {}
    return tuple(
        convert_to_anthropic_tool_invoke(
            server_tool_calls,
            web_search_results=_object_sequence(fields.get("web_search_results")),
            tool_results=_object_sequence(fields.get("tool_results")),
            server_tool_call_ids=frozenset(tool_call["id"] for tool_call in server_tool_calls),
        )
    )


def _compaction_blocks(provider_specific_fields: object) -> tuple[Mapping[str, object], ...]:
    fields: Final = _as_string_mapping(provider_specific_fields)
    raw_blocks: Final = _object_sequence(fields.get("compaction_blocks") if fields is not None else None)
    return (
        tuple(
            block
            for raw_block in raw_blocks
            if (block := _as_string_mapping(raw_block)) is not None and block.get("type") == "compaction"
        )
        if raw_blocks is not None
        else ()
    )


_ANTHROPIC_TOOL_SCHEMA_KEYS: Final = frozenset(
    {"name", "type", "input_schema", "description", "cache_control", "strict"}
)


def _is_openai_function_tool(tool: Mapping[str, object]) -> bool:
    return tool.get("type") == "function" and "function" in tool


def is_provider_native_tool_dict(tool: Mapping[str, object]) -> bool:
    if len(tool) != 1:
        return False
    key, value = next(iter(tool.items()))
    return key not in _ANTHROPIC_TOOL_SCHEMA_KEYS and isinstance(value, dict)


def is_anthropic_web_search_tool(tool: Mapping[str, object]) -> bool:
    tool_type: Final = tool.get("type", "")
    return (isinstance(tool_type, str) and tool_type.startswith("web_search")) or (
        tool.get("name", "") == "web_search" and "input_schema" not in tool
    )


from openai.types.chat.chat_completion_chunk import Choice as OpenAIStreamingChoice

from litellm.litellm_core_utils.prompt_templates.common_utils import (
    anthropic_inline_document,
    is_pdf_file_part,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    THOUGHT_SIGNATURE_SEPARATOR,
    convert_to_anthropic_tool_invoke,
    text_split_at_thinking_blocks,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    with_prompt_cache_breakpoint,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    gemini_thought_signature,
    is_real_gemini_thought_signature,
    reasoning_content_from_thinking_blocks,
    thinking_blocks_with_encrypted_reasoning,
    thought_signature_of_block,
    tool_call_thought_signature,
)
from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
    parse_tool_call_arguments,
)
from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import (
    anthropic_image_source_to_openai_url,
)
from litellm.litellm_core_utils.reasoning_effort_utils import (
    ANTHROPIC_DEFAULT_EFFORT,
    reasoning_effort_from_thinking,
    reasoning_effort_from_thinking_silently,
    requested_reasoning_effort_or,
    warn_dropped_reasoning,
)
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_call_params,
    eager_input_streaming_flag,
    is_empty_unsigned_thinking_block,
    strip_encrypted_reasoning_blocks_from_anthropic_messages,
)
from litellm.llms.anthropic.messages.context_management import (
    PolyfillResult,
)
from litellm.llms.anthropic.messages.native.mid_conversation_system import (
    convert_mid_conversation_system_turns,
    is_system_role_message,
)
from litellm.llms.anthropic.messages.native.utils import (
    anthropic_refusal_stop_details,
    anthropic_stop_reason,
    refusal_reply_text,
    refusal_stop_details,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_HOSTED_TOOLS,
    AllAnthropicPassThroughMessageValues,
    AllAnthropicToolsValues,
    AnthropicFinishReason,
    AnthropicMessagesRequest,
    AnthropicMessagesSystemMessageParam,
    AnthropicMessagesToolChoice,
    AnthropicResponseContentBlockRedactedThinking,
    AnthropicResponseContentBlockText,
    AnthropicResponseContentBlockThinking,
    AnthropicResponseContentBlockToolUse,
    AnthropicThinkingParam,
    AppliedEdit,
    ContentBlockDelta,
    ContentJsonBlockDelta,
    ContentTextBlockDelta,
    ContentThinkingBlockDelta,
    ContentThinkingSignatureBlockDelta,
    ContextManagementResponse,
    MessageBlockDelta,
    MessageDelta,
    ServerToolUsage,
    StreamingContentBlockDeltaType,
    UsageDelta,
    UsageIteration,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
    AnthropicUsage,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionFileObject,
    ChatCompletionFileObjectFile,
    ChatCompletionImageObject,
    ChatCompletionImageUrlObject,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionRequest,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolChoiceFunctionParam,
    ChatCompletionToolChoiceObjectParam,
    ChatCompletionToolChoiceValues,
    ChatCompletionToolMessage,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
    ChatCompletionToolReferenceObject,
    ChatCompletionUserMessage,
    ToolMessageContentPart,
)
from litellm.types.utils import Choices, LlmProviders, Message, ModelResponse, StreamingChoices, Usage
from litellm.utils import supports_mid_conversation_system

from .streaming_iterator import AnthropicSSEStream, AnthropicStreamWrapper

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
    from litellm.llms.anthropic.messages.safeguards import SafeguardsEvaluator
    from litellm.types.llms.anthropic import ContentBlockContentBlockDict

ToolResultContent: TypeAlias = str | list[ToolMessageContentPart]


class _CarriesUsage(Protocol):
    @property
    def usage(self) -> Usage: ...


def target_keeps_claude_code_billing_header(
    model: str | None, custom_llm_provider: str | None, base_model: str | None = None
) -> bool:
    if custom_llm_provider != "bedrock" or model is None:
        return False
    names_no_model: Final = is_bedrock_application_inference_profile_arn(model)
    if names_no_model and base_model is None:
        return True
    capability_model: Final = get_bedrock_base_model(bedrock_capability_model(model, base_model))
    return capability_model.startswith("anthropic.claude") or (
        names_no_model and _cost_map_lists_as_anthropic(capability_model)
    )


def _cost_map_lists_as_anthropic(base_model: str) -> bool:
    entry: Final = GetModelCostMap.loaded_model_cost_map().get(base_model.removeprefix("anthropic/"))
    return entry is not None and entry.get("litellm_provider") == "anthropic"


def _billing_header_as_own_block(system: str, *, only_claude_code_fields: bool) -> str | Sequence[object]:
    """Bedrock drops a whole text block that starts with the billing header, so the instructions need their own."""
    header: Final = claude_code_billing_header_text(system, only_claude_code_fields=only_claude_code_fields)
    instructions: Final = system.partition("\n")[2]
    if header is None or not instructions.strip():
        return system
    return [{"type": "text", "text": header}, {"type": "text", "text": instructions}]


def _system_sent_to_target(
    system: object,
    model: str,
    custom_llm_provider: str | None,
    base_model: str | None,
    *,
    only_claude_code_fields: bool = False,
) -> str | Sequence[object] | None:
    if not target_keeps_claude_code_billing_header(model, custom_llm_provider, base_model):
        return system_without_claude_code_billing_header(system, only_claude_code_fields=only_claude_code_fields)
    if isinstance(system, str):
        return _billing_header_as_own_block(system, only_claude_code_fields=only_claude_code_fields)
    return as_object_list(system)


def target_supports_mid_conversation_system(model: str | None, custom_llm_provider: str | None) -> bool:
    if not model:
        return False
    return supports_mid_conversation_system(model=model, custom_llm_provider=custom_llm_provider)


@dataclass(frozen=True, slots=True)
class ChatRouteInputs:
    tools: Sequence[Mapping[str, object]] | None = None
    reasoning_effort: str | Mapping[str, object] | None = None
    api_base: str | None = None
    thinking: Mapping[str, object] | None = None
    reasoning_summary: object | None = None


_NO_ROUTE_INPUTS: Final = ChatRouteInputs()


def _inferred_provider(model: str) -> str | None:
    try:
        return litellm.utils.get_llm_provider(model=model)[1]
    except Exception:
        return None


def _registered_model_info(model: str, custom_llm_provider: str) -> Mapping[str, object] | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:
        return None


def openai_thinking_routes_to_responses(
    model: str | None,
    custom_llm_provider: str | None,
    thinking: Mapping[str, object] | None,
    deployment_model_info: Mapping[str, object] | None = None,
    api_base: str | None = None,
) -> bool:
    from litellm.responses.bridge_check import openai_compatible_backend_is_pinned_to_chat

    if not model or thinking is None or thinking.get("type") != "enabled":
        return False
    provider: Final = custom_llm_provider if custom_llm_provider is not None else _inferred_provider(model)
    if provider != "openai":
        return False
    model_info: Final = _registered_model_info(model, provider)
    if openai_compatible_backend_is_pinned_to_chat(model, api_base, deployment_model_info, model_info or {}):
        return False
    return model_info is None or model_info.get("supports_reasoning") is not False


def _reasoning_effort_level(reasoning_effort: str | Mapping[str, object] | None) -> object:
    return reasoning_effort.get("effort") if isinstance(reasoning_effort, Mapping) else reasoning_effort


def _keeps_encrypted_reasoning_for_responses(
    model: str | None,
    custom_llm_provider: str | None,
    deployment_model_info: Mapping[str, object] | None,
    route: ChatRouteInputs,
) -> bool:
    from litellm.llms.bedrock.common_utils import bedrock_request_bridges_to_responses
    from litellm.responses.bridge_check import chat_completion_ends_in_responses_api

    if model and bedrock_request_bridges_to_responses(
        custom_llm_provider,
        model,
        {"tools": route.tools, "reasoning_effort": _reasoning_effort_level(route.reasoning_effort)},
        None,
        deployment_model_info,
    ):
        return True
    return openai_thinking_routes_to_responses(
        model, custom_llm_provider, route.thinking, deployment_model_info, route.api_base
    ) or chat_completion_ends_in_responses_api(
        model,
        custom_llm_provider,
        deployment_model_info,
        tools=route.tools,
        reasoning_effort=route.reasoning_effort,
        reasoning_summary=route.reasoning_summary,
        api_base=route.api_base,
    )


def derived_cache_key_meets_a_chat_endpoint_that_refuses_it(
    model: str | None,
    custom_llm_provider: str | None,
    deployment_model_info: Mapping[str, object] | None,
    route: ChatRouteInputs,
) -> bool:
    return (
        custom_llm_provider in PROVIDERS_SPEAKING_OPENAIS_API_AT_ANY_HOST
        and resolved_openai_api_host(route.api_base) in HOSTS_WHOSE_OPENAI_COMPATIBLE_API_REJECTS_PROMPT_CACHE_KEY
        and not _keeps_encrypted_reasoning_for_responses(model, custom_llm_provider, deployment_model_info, route)
    )


def _keeps_gemini_thought_signatures(
    model: str | None,
    custom_llm_provider: str | None,
) -> bool:
    provider: Final = (
        custom_llm_provider if custom_llm_provider is not None else (_inferred_provider(model) if model else None)
    )
    if provider == "gemini":
        return True
    if provider in ("vertex_ai", "vertex_ai_beta"):
        return bool(model and "gemini" in model.lower())
    return False


def _anthropic_thinking_blocks(source: object) -> tuple[Mapping[str, object], ...]:
    return thinking_blocks_with_encrypted_reasoning(
        getattr(source, "thinking_blocks", None),
        getattr(source, "reasoning_items", None),
    )


def _anthropic_thinking_content(
    thinking_block: Mapping[str, object],
) -> tuple[dict[str, object], ...]:  # mutable-ok: blocks of the response content
    if thinking_block.get("type") == "thinking":
        if is_empty_unsigned_thinking_block(thinking_block):
            return ()
        thinking_value: Final = thinking_block.get("thinking", "")
        signature_value: Final = thinking_block.get("signature", "")
        return (
            AnthropicResponseContentBlockThinking(
                type="thinking",
                thinking=(str(thinking_value) if thinking_value is not None else ""),
                signature=(str(signature_value) if signature_value is not None else ""),
            ).model_dump(),
        )
    if thinking_block.get("type") == "redacted_thinking":
        data_value: Final = thinking_block.get("data", "")
        return (
            AnthropicResponseContentBlockRedactedThinking(
                type="redacted_thinking",
                data=str(data_value) if data_value is not None else "",
            ).model_dump(),
        )
    return ()


def _text_content(text: str) -> tuple[dict[str, object], ...]:  # mutable-ok: blocks of the response content
    return (AnthropicResponseContentBlockText(type="text", text=text).model_dump(),) if text else ()


def _thinking_and_text_content(
    message: Message,
    has_compaction: bool,
    *,
    raw_gemini_signature: str | None = None,
    has_tool_calls: bool = False,
) -> tuple[dict[str, object], ...]:  # mutable-ok: blocks of the response content
    """
    A thinking block written after text carries ``text_offset``, so the text is
    split there and each block goes back where the model wrote it.
    """
    thinking_blocks: Final = _anthropic_thinking_blocks(message)
    server_tool_blocks: Final = tuple(dict(block) for block in _server_tool_blocks(message))
    written: Final = text_split_at_thinking_blocks(message.content, thinking_blocks)
    if written is not None:
        return (
            *chain.from_iterable(
                (*_text_content(text), *(_anthropic_thinking_content(block) if block is not None else ()))
                for text, block in written[:-1]
            ),
            *server_tool_blocks,
            *_text_content(written[-1][0]),
        )
    thinking: Final = _render_anthropic_thinking_blocks(
        thinking_blocks,
        _optional_attr(message, "reasoning_content"),
        raw_gemini_signature,
        has_tool_calls=has_tool_calls,
    )
    text: Final = (
        (AnthropicResponseContentBlockText(type="text", text=message.content).model_dump(),)
        if message.content is not None and (message.content != "" or not has_compaction)
        else ()
    )
    return (*thinking, *server_tool_blocks, *text)


def _streamed_thinking_blocks(delta: object) -> tuple[Mapping[str, object], ...]:
    return tuple(block for item in attribute_items(delta, "thinking_blocks") if (block := as_str_mapping(item)))


def _last_real_gemini_signature(signatures: object) -> str | None:
    items: Final = as_object_list(signatures)
    if items is None:
        return None
    return next(
        (sig for sig in reversed(items) if isinstance(sig, str) and is_real_gemini_thought_signature(sig)),
        None,
    )


def _with_thought_signature_on_first_tool_call(
    tool_calls: Sequence[ChatCompletionAssistantToolCall],
    thought_signature: str,
) -> list[ChatCompletionAssistantToolCall]:  # mutable-ok: ChatCompletionAssistantMessage.tool_calls expects list
    if not tool_calls or tool_call_thought_signature(tool_calls[0], id_separator=THOUGHT_SIGNATURE_SEPARATOR):
        return list(tool_calls)
    first: Final = tool_calls[0]
    existing_fields: Final = _as_string_mapping(first["function"].get("provider_specific_fields")) or {}
    updated_function: Final[ChatCompletionToolCallFunctionChunk] = {
        **first["function"],
        "provider_specific_fields": {**existing_fields, "thought_signature": thought_signature},
    }
    updated_first: Final[ChatCompletionAssistantToolCall] = {
        **first,
        "function": updated_function,
    }
    return [updated_first, *tool_calls[1:]]


def _render_single_anthropic_thinking_block(
    thinking_block: Mapping[str, object],
    *,
    raw_gemini_signature: str | None,
    override_signature: str | None = None,
) -> dict[str, object] | None:  # mutable-ok: Anthropic content block dict
    block_type: Final = thinking_block.get("type")
    if block_type == "thinking":
        thinking_value: Final = thinking_block.get("thinking", "")
        raw_sig_value: Final = thinking_block.get("signature", "")
        sig_str: Final = str(raw_sig_value) if raw_sig_value is not None else ""
        resolved_signature: Final = (
            override_signature
            if override_signature is not None
            else gemini_thought_signature(sig_str)
            if raw_gemini_signature is not None and sig_str == raw_gemini_signature
            else sig_str
        )
        return AnthropicResponseContentBlockThinking(
            type="thinking",
            thinking=(str(thinking_value) if thinking_value is not None else ""),
            signature=resolved_signature,
        ).model_dump()
    if block_type == "redacted_thinking":
        data_value: Final = thinking_block.get("data", "")
        return AnthropicResponseContentBlockRedactedThinking(
            type="redacted_thinking",
            data=str(data_value) if data_value is not None else "",
        ).model_dump()
    return None


def _render_anthropic_thinking_blocks(
    signed_thinking_blocks: Sequence[Mapping[str, object]],
    reasoning_content: object,
    raw_gemini_signature: str | None,
    *,
    has_tool_calls: bool,
) -> tuple[dict[str, object], ...]:  # mutable-ok: Anthropic content block dicts
    wrapped_gemini_sig: Final = (
        gemini_thought_signature(raw_gemini_signature) if raw_gemini_signature is not None else None
    )
    kept_blocks: Final = tuple(block for block in signed_thinking_blocks if not is_empty_unsigned_thinking_block(block))
    if kept_blocks:
        already_carries_gemini: Final = wrapped_gemini_sig is not None and any(
            block.get("type") == "thinking" and block.get("signature") in (raw_gemini_signature, wrapped_gemini_sig)
            for block in kept_blocks
        )
        last_thinking_idx: Final = (
            next(
                (idx for idx in range(len(kept_blocks) - 1, -1, -1) if kept_blocks[idx].get("type") == "thinking"),
                None,
            )
            if wrapped_gemini_sig is not None and not already_carries_gemini
            else None
        )
        rendered: Final = tuple(
            rendered_block
            for idx, block in enumerate(kept_blocks)
            if (
                rendered_block := _render_single_anthropic_thinking_block(
                    block,
                    raw_gemini_signature=raw_gemini_signature,
                    override_signature=wrapped_gemini_sig if idx == last_thinking_idx else None,
                )
            )
            is not None
        )
        should_append_redacted: Final = not already_carries_gemini and last_thinking_idx is None and has_tool_calls
        if wrapped_gemini_sig is not None and should_append_redacted:
            return (
                *rendered,
                AnthropicResponseContentBlockRedactedThinking(
                    type="redacted_thinking", data=wrapped_gemini_sig
                ).model_dump(),
            )
        return rendered
    if isinstance(reasoning_content, str) and reasoning_content:
        return (
            AnthropicResponseContentBlockThinking(
                type="thinking",
                thinking=reasoning_content,
                signature=wrapped_gemini_sig if wrapped_gemini_sig is not None else "",
            ).model_dump(),
        )
    if wrapped_gemini_sig is not None and has_tool_calls:
        return (
            AnthropicResponseContentBlockRedactedThinking(
                type="redacted_thinking",
                data=wrapped_gemini_sig,
            ).model_dump(),
        )
    return ()


def _chat_tool_param(
    function_chunk: ChatCompletionToolParamFunctionChunk, tool: object, keeps_deferral: bool = False
) -> ChatCompletionToolParam:
    eager_input_streaming: Final = eager_input_streaming_flag(tool)
    tool_param: Final = (
        ChatCompletionToolParam(type="function", function=function_chunk)
        if eager_input_streaming is None
        else ChatCompletionToolParam(
            type="function", function=function_chunk, eager_input_streaming=eager_input_streaming
        )
    )
    if keeps_deferral and is_deferred(as_str_mapping(tool) or {}):
        return {**tool_param, "defer_loading": True}
    return tool_param


class AnthropicAdapter:
    def __init__(self) -> None:
        pass

    def translate_completion_input_params(self, kwargs: Mapping[str, object]) -> ChatCompletionRequest | None:
        """
        Translate Anthropic request params to OpenAI format.

        - translate params, where needed
        - pass rest, as is

        Note: Use translate_completion_input_params_with_tool_mapping() if you need
        the tool name mapping for restoring original names in responses.
        """
        from litellm.responses.bridge_check import empty_user_turn_for_model_turn_end

        route_params: Final = MappingProxyType({**kwargs})
        caller_messages: Final = as_object_list(route_params.get("messages"))
        custom_llm_provider: Final = route_params.get("custom_llm_provider")
        result, _ = self.translate_completion_input_params_with_tool_mapping(
            kwargs,
            drop_params=litellm.drop_params is True or normalize_drop_params(kwargs.get("drop_params")) is True,
        )
        if result is None:
            return None
        return {
            **result,
            "messages": [
                *result["messages"],
                *empty_user_turn_for_model_turn_end(
                    as_str_mapping(caller_messages[-1]) if caller_messages else None,
                    result["messages"],
                    result["model"],
                    custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                    route_params,
                ),
            ],
        }

    def translate_completion_input_params_with_tool_mapping(
        self,
        kwargs,
        *,
        custom_llm_provider: str | None = None,
        api_base: str | None = None,
        deployment_model_info: Mapping[str, object] | None = None,
        reasoning_summary: object | None = None,
        drop_params: bool = True,
        translate_bare_output_effort: bool = False,
        default_effort: str | None = None,
    ) -> tuple[ChatCompletionRequest | None, dict[str, str]]:
        """
        Translate Anthropic request params to OpenAI format, returning tool name mapping.

        This method handles truncation of tool names that exceed OpenAI's 64-character
        limit. The mapping allows restoring original names when translating responses.

        Returns:
            Tuple of (openai_request, tool_name_mapping)
            - tool_name_mapping maps truncated tool names back to original names
        """

        #########################################################
        # Validate required params
        #########################################################
        model: Final = kwargs.pop("model")
        messages: Final = kwargs.pop("messages")
        if not model:
            raise ValueError("Bad Request: model is required for Anthropic Messages Request")
        if not messages:
            raise litellm.MalformedRequestFieldError(
                message="messages: at least one message with content is required",
                model=model if isinstance(model, str) else None,
                llm_provider=custom_llm_provider,
                body={"type": "invalid_request_error", "param": "messages"},
            )

        #########################################################
        # Created Typed Request Body
        #########################################################
        request_body: Final = AnthropicMessagesRequest(model=model, messages=messages, **kwargs)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict

        (
            translated_body,
            tool_name_mapping,
        ) = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
            anthropic_message_request=request_body,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            deployment_model_info=deployment_model_info,
            reasoning_summary=reasoning_summary,
            drop_params=drop_params,
            report_reasoning_drops=True,
            translate_bare_output_effort=translate_bare_output_effort,
            default_effort=default_effort,
        )

        return translated_body, tool_name_mapping

    def translate_completion_output_params(
        self,
        response: ModelResponse,
        tool_name_mapping: dict[str, str] | None = None,
        polyfill_result: PolyfillResult | None = None,
    ) -> AnthropicMessagesResponse | None:
        """
        Translate OpenAI response to Anthropic format.

        Args:
            response: The OpenAI ModelResponse
            tool_name_mapping: Optional mapping of truncated tool names to original names.
                              Used to restore original names for tools that exceeded
                              OpenAI's 64-char limit.
            polyfill_result: PolyfillResult from context_management polyfill.
        """
        return LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
            response=response,
            tool_name_mapping=tool_name_mapping,
            polyfill_result=polyfill_result,
        )

    def translate_completion_output_params_streaming(
        self,
        completion_stream: Any,
        model: str,
        tool_name_mapping: dict[str, str] | None = None,
        polyfill_result: PolyfillResult | None = None,
        is_async: bool = True,
        litellm_logging_obj: "LiteLLMLoggingObject | None" = None,
        safeguards_evaluator: "SafeguardsEvaluator | None" = None,
        completion_request: Mapping[str, object] | None = None,
    ) -> AsyncIterator[bytes] | Iterator[bytes] | None:
        """
        Translate OpenAI streaming response to Anthropic format.

        Args:
            completion_stream: The OpenAI streaming response
            model: The model name
            tool_name_mapping: Optional mapping of truncated tool names to original names.
            polyfill_result: PolyfillResult from context_management polyfill.
            is_async: When ``True`` (default, for back-compat with existing
                async callers) returns an ``AsyncIterator[bytes]``. When
                ``False`` returns a sync ``Iterator[bytes]`` so sync callers
                (e.g. ``litellm.anthropic.messages.create(stream=True)`` via
                the sync handler) don't get back an async iterator they
                can't iterate without an event loop.
        """
        applied_edits: Final = polyfill_result.applied_edits_for_response() if polyfill_result else None
        compaction_block: Final = polyfill_result.compaction_block if polyfill_result is not None else None
        iterations_usage: Final = polyfill_result.iterations_usage if polyfill_result is not None else None
        anthropic_wrapper: Final = AnthropicStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            tool_name_mapping=tool_name_mapping,
            applied_edits=applied_edits,
            compaction_block=compaction_block,
            iterations_usage=iterations_usage,
            litellm_logging_obj=litellm_logging_obj,
            safeguards_evaluator=safeguards_evaluator,
            completion_request=completion_request,
        )
        # Return the SSE-wrapped version for proper event formatting.
        if is_async:
            return AnthropicSSEStream(anthropic_wrapper, fireworks_provider_headers_hidden_params(completion_stream))
        return anthropic_wrapper.anthropic_sse_wrapper()


_BlockT = TypeVar("_BlockT", bound=Mapping[str, object])


_CLAUDE_OVER_REASONING_EFFORT_PROVIDERS: Final = frozenset({LlmProviders.KYMA.value})
UNRESOLVED_ARN_EFFORT_WITHOUT_THINKING_WARNING: Final = (
    "Dropping `output_config.effort` for model=%s: an application inference profile ARN does not name its model, "
    "so LiteLLM cannot tell whether it takes an effort without a `thinking` block. Set `base_model` on the "
    "deployment (for example `us.anthropic.claude-opus-4-8`) to send it."
)
EFFORT_UNSUPPORTED_WITHOUT_THINKING_WARNING: Final = (
    "Dropping `output_config.effort` for model=%s: the model does not take an effort parameter."
)


class LiteLLMAnthropicMessagesAdapter:
    def __init__(
        self,
        *,
        keep_cache_control: bool = False,
        keep_tool_errors: bool = False,
        only_claude_code_billing_fields: bool = False,
    ) -> None:
        self.keep_cache_control: Final = keep_cache_control
        self.keep_tool_errors: Final = keep_tool_errors
        self.only_claude_code_billing_fields: Final = only_claude_code_billing_fields

    ### FOR [BETA] `/v1/messages` endpoint support

    def _extract_signature_from_tool_call(self, tool_call: object) -> str | None:
        """
        Extract signature from a tool call's provider_specific_fields.
        Only checks provider_specific_fields, not thinking blocks.
        """
        return tool_call_thought_signature(tool_call, require_real=False)

    def _streamed_tool_call_signature(self, tool_call_id: str, tool_call: object) -> str | None:
        id_parts: Final = tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)
        return id_parts[1] if len(id_parts) > 1 else self._extract_signature_from_tool_call(tool_call)

    def _extract_signature_from_tool_use_content(self, content: Mapping[str, object]) -> str | None:
        """
        Extract signature from a tool_use content block's provider_specific_fields.
        """
        provider_specific_fields: Final = _as_string_mapping(content.get("provider_specific_fields", {}))
        if provider_specific_fields:
            signature: Final = provider_specific_fields.get("signature")
            return signature if isinstance(signature, str) else None
        return None

    def _add_cache_control_if_applicable(
        self,
        source: object,
        target: object,
        model: str | None,
    ) -> None:
        """
        Extract cache_control from source and add to target if it should be preserved.

        This method accepts an unconstrained type to support both regular dicts and
        TypedDict objects. TypedDict objects (like ChatCompletionTextObject,
        ChatCompletionImageObject, etc.) are dicts at runtime but have specific types at
        type-check time, so the widest parameter type works with both.

        Args:
            source: Dict or TypedDict containing potential cache_control field
            target: Dict or TypedDict to add cache_control to
            model: Model name to check if cache_control should be preserved
        """
        # TypedDict objects are dicts at runtime, so .get() works
        source_mapping: Final = as_str_mapping(source)
        cache_control: Final = (
            source_mapping.get("cache_control")
            if isinstance(source_mapping, dict)
            else getattr(source, "cache_control", None)
        )
        if cache_control and (self.keep_cache_control or (model and self.target_consumes_cache_control(model))):
            # TypedDict objects support dict operations at runtime
            # Use type ignore consistent with codebase pattern (see anthropic/chat/transformation.py:432)
            if isinstance(target, dict):
                target["cache_control"] = cache_control
            else:
                # Fallback for non-dict objects (shouldn't happen in practice)
                cast(dict[str, object], target)["cache_control"] = cache_control

    @staticmethod
    def _add_prompt_cache_breakpoint_if_present(source: object, target: _BlockT) -> _BlockT:
        source_mapping: Final = as_str_mapping(source)
        if isinstance(source_mapping, dict) and "prompt_cache_breakpoint" in source_mapping:
            return with_prompt_cache_breakpoint(target, source_mapping["prompt_cache_breakpoint"])
        return target

    def translatable_anthropic_params(self) -> list[str]:
        """
        Which anthropic params, we need to translate to the openai format.
        """
        return [
            "messages",
            "metadata",
            "system",
            "tool_choice",
            "tools",
            "thinking",
            "output_format",
            "output_config",
            "stop_sequences",
            "service_tier",
        ]

    def _is_web_search_tool(self, tool: Mapping[str, object]) -> bool:
        return is_anthropic_web_search_tool(tool)

    def translate_anthropic_messages_to_openai(
        self,
        messages: list[AllAnthropicPassThroughMessageValues],
        model: str | None = None,
        *,
        custom_llm_provider: str | None = None,
        deployment_model_info: Mapping[str, object] | None = None,
        preserve_midturn_system: bool = False,
        route: ChatRouteInputs = _NO_ROUTE_INPUTS,
    ) -> list[AllMessageValues]:
        new_messages: Final[list[AllMessageValues]] = []
        keeps_gemini: Final = _keeps_gemini_thought_signatures(model, custom_llm_provider)
        replayable_messages: Final = strip_encrypted_reasoning_blocks_from_anthropic_messages(
            messages,
            keep_encrypted_reasoning=_keeps_encrypted_reasoning_for_responses(
                model, custom_llm_provider, deployment_model_info, route
            ),
            keep_gemini_thought_signatures=keeps_gemini,
        )
        leading_count: Final = next(
            (i for i, m in enumerate(replayable_messages) if not is_system_role_message(m)),
            len(replayable_messages),
        )
        trailing_messages: Final = replayable_messages[leading_count:]
        keeps_midturn_system: Final = (
            preserve_midturn_system
            or not any(is_system_role_message(m) for m in trailing_messages)
            or target_supports_mid_conversation_system(model, custom_llm_provider)
        )
        ordered_messages: Final = (
            replayable_messages
            if keeps_midturn_system
            else (*replayable_messages[:leading_count], *convert_mid_conversation_system_turns(trailing_messages))
        )
        for m in ordered_messages:
            user_message: ChatCompletionUserMessage | None = None
            tool_message_list: list[ChatCompletionToolMessage] = []
            new_user_content_list: list[
                ChatCompletionTextObject | ChatCompletionImageObject | ChatCompletionFileObject
            ] = []
            if m["role"] == "system":
                system_message = self._translate_midturn_system_message_to_openai(m, model)
                if system_message is not None:
                    new_messages.append(system_message)
                continue
            ## USER MESSAGE ##
            if m["role"] == "user":
                ## translate user message
                message_content = m.get("content")
                if message_content and isinstance(message_content, str):
                    user_message = ChatCompletionUserMessage(role="user", content=message_content)
                elif message_content and isinstance(message_content, list):
                    for content in message_content:
                        if content.get("type") == "text":
                            text_obj = ChatCompletionTextObject(type="text", text=content.get("text", ""))
                            self._add_cache_control_if_applicable(content, text_obj, model)
                            new_user_content_list.append(
                                self._add_prompt_cache_breakpoint_if_present(content, text_obj)
                            )
                        elif content.get("type") == "image":
                            # Convert Anthropic image format to OpenAI format
                            source = content.get("source", {})
                            openai_image_url = self._translate_anthropic_image_to_openai(cast(dict, source))

                            if openai_image_url:
                                image_url_obj = ChatCompletionImageUrlObject(url=openai_image_url)
                                image_obj = ChatCompletionImageObject(type="image_url", image_url=image_url_obj)
                                self._add_cache_control_if_applicable(content, image_obj, model)
                                new_user_content_list.append(
                                    self._add_prompt_cache_breakpoint_if_present(content, image_obj)
                                )
                        elif content.get("type") == "document":
                            doc_obj = self._translate_anthropic_document_to_openai(content)
                            if doc_obj is not None:
                                self._add_cache_control_if_applicable(content, doc_obj, model)
                                new_user_content_list.append(doc_obj)
                        elif content.get("type") == "tool_result":
                            tool_result = self._tool_message(content)
                            self._add_cache_control_if_applicable(content, tool_result, model)
                            tool_message_list.append(tool_result)

            if len(tool_message_list) > 0:
                new_messages.extend(tool_message_list)

            if user_message is not None:
                new_messages.append(user_message)

            if len(new_user_content_list) > 0:
                new_messages.append({"role": "user", "content": new_user_content_list})

            ## ASSISTANT MESSAGE ##
            assistant_message_str: str | None = None
            assistant_content_list: list[ChatCompletionTextObject] = []  # For content blocks with cache_control
            has_cache_control_in_text = False
            tool_calls: list[ChatCompletionAssistantToolCall] = []
            thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] = []
            text_written = 0
            recovered_thought_signatures: list[str] = []  # mutable-ok: collected per assistant message
            if m["role"] == "assistant":
                if isinstance(m.get("content"), str):
                    assistant_message_str = str(m.get("content", ""))
                elif isinstance(m.get("content"), list):
                    content_items = cast(  # cast-ok: untrusted client payload
                        list[str | dict[str, object]], m.get("content", [])
                    )
                    for content in content_items:
                        if isinstance(content, str):
                            assistant_message_str = str(content)
                        elif isinstance(content, dict):
                            if content.get("type") == "text":
                                text_block: ChatCompletionTextObject = {
                                    "type": "text",
                                    "text": content.get("text", ""),
                                }
                                self._add_cache_control_if_applicable(content, text_block, model)
                                if "cache_control" in text_block:
                                    has_cache_control_in_text = True
                                assistant_content_list.append(text_block)
                                text_written += len(text_block["text"])
                            elif content.get("type") == "tool_use":
                                # Truncate tool name for OpenAI's 64-char limit
                                tool_name = truncate_tool_name(content.get("name", ""))
                                function_chunk: ChatCompletionToolCallFunctionChunk = {
                                    "name": tool_name,
                                    "arguments": json.dumps(content.get("input", {})),
                                }
                                signature = (
                                    self._extract_signature_from_tool_use_content(content)
                                    if keeps_gemini or (model is None and custom_llm_provider is None)
                                    else None
                                )

                                if signature:
                                    provider_specific_fields: dict[str, object] = (
                                        function_chunk.get("provider_specific_fields") or {}
                                    )
                                    provider_specific_fields["thought_signature"] = signature
                                    function_chunk["provider_specific_fields"] = provider_specific_fields

                                tool_call = ChatCompletionAssistantToolCall(
                                    id=str(content.get("id", "")),
                                    type="function",
                                    function=function_chunk,
                                )
                                self._add_cache_control_if_applicable(content, tool_call, model)
                                tool_calls.append(tool_call)
                            elif content.get("type") == "thinking":
                                # Anthropic's schema has no cache_control on thinking or
                                # redacted_thinking blocks, and anthropic_messages_pt replays
                                # these verbatim at content[0], so carrying one here (or
                                # inventing an empty one) is a guaranteed 400 on the way back.
                                raw_thinking = content.get("thinking")
                                thinking_text = str(raw_thinking) if raw_thinking is not None else ""
                                gemini_sig = thought_signature_of_block(content) if keeps_gemini else None
                                if gemini_sig is not None:
                                    recovered_thought_signatures.append(gemini_sig)
                                if gemini_sig is None or thinking_text:
                                    raw_signature = content.get("signature")
                                    thinking_block = ChatCompletionThinkingBlock(
                                        type="thinking",
                                        thinking=thinking_text,
                                        signature=str(raw_signature) if raw_signature is not None else "",
                                    )
                                    thinking_blocks.append(
                                        {**thinking_block, "text_offset": text_written}
                                        if text_written
                                        else thinking_block
                                    )
                            elif content.get("type") == "redacted_thinking":
                                gemini_redacted_sig = thought_signature_of_block(content) if keeps_gemini else None
                                if gemini_redacted_sig is not None:
                                    recovered_thought_signatures.append(gemini_redacted_sig)
                                else:
                                    raw_data = content.get("data")
                                    redacted_thinking_block = ChatCompletionRedactedThinkingBlock(
                                        type="redacted_thinking",
                                        data=str(raw_data) if raw_data is not None else "",
                                    )
                                    thinking_blocks.append(
                                        {**redacted_thinking_block, "text_offset": text_written}
                                        if text_written
                                        else redacted_thinking_block
                                    )

            if (
                assistant_message_str is not None
                or len(assistant_content_list) > 0
                or len(tool_calls) > 0
                or len(thinking_blocks) > 0
            ):
                # Use list format if any text block has cache_control, otherwise use string
                if has_cache_control_in_text and len(assistant_content_list) > 0:
                    assistant_content: str | Sequence[ChatCompletionTextObject] | None = assistant_content_list
                elif len(assistant_content_list) > 0 and not has_cache_control_in_text:
                    # Concatenate text blocks into string when no cache_control
                    assistant_content = "".join(block.get("text", "") for block in assistant_content_list)
                else:
                    assistant_content = assistant_message_str

                assistant_message = ChatCompletionAssistantMessage(
                    role="assistant",
                    content=assistant_content,
                    thinking_blocks=(thinking_blocks if len(thinking_blocks) > 0 else None),
                )
                if len(tool_calls) > 0:
                    assistant_message["tool_calls"] = (
                        _with_thought_signature_on_first_tool_call(tool_calls, recovered_thought_signatures[-1])
                        if recovered_thought_signatures
                        else tool_calls
                    )
                if len(thinking_blocks) > 0:
                    assistant_message["thinking_blocks"] = thinking_blocks
                reasoning_content = reasoning_content_from_thinking_blocks(thinking_blocks)
                if reasoning_content:
                    assistant_message["reasoning_content"] = reasoning_content
                new_messages.append(assistant_message)

        return new_messages

    @staticmethod
    def translate_anthropic_thinking_to_reasoning_effort(
        thinking: AnthropicThinkingParam,
        *,
        model: str,
        drop_params: bool = True,
        report_reasoning_drops: bool = False,
    ) -> str | None:
        """
        Translate Anthropic's thinking parameter to OpenAI's reasoning_effort.

        Anthropic thinking format: {'type': 'enabled'|'disabled', 'budget_tokens': int}
        OpenAI reasoning_effort: 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'default'

        ``budget_tokens`` is bucketed via the shared
        ``reasoning_effort_from_thinking_budget`` thresholds.
        """
        if not isinstance(thinking, dict):
            return None

        thinking_type: Final = thinking.get("type", "disabled")

        if thinking_type == "disabled":
            return "none"
        elif thinking_type == "enabled":
            if report_reasoning_drops:
                return reasoning_effort_from_thinking(thinking, model=model, drop_params=drop_params)
            return reasoning_effort_from_thinking_silently(thinking, drop_params=drop_params)
        elif thinking_type == "adaptive":
            return ANTHROPIC_DEFAULT_EFFORT

        return None

    @staticmethod
    def is_anthropic_claude_model(model: str) -> bool:
        """
        Check if the model is an Anthropic Claude model that supports the thinking parameter.

        Returns True for:
        - anthropic/* models
        - bedrock/*anthropic* models (including converse)
        - vertex_ai/*claude* models
        """
        model_lower: Final = model.lower()
        return "anthropic" in model_lower or "claude" in model_lower

    @staticmethod
    def is_bedrock_arn_model(model: str) -> bool:
        """
        Check if the model string is a Bedrock ARN, such as an Application
        Inference Profile (e.g. arn:aws:bedrock:us-east-1:123:application-inference-profile/id).

        These ARNs contain neither "anthropic" nor "claude", so is_anthropic_claude_model
        cannot identify them even though, on the /v1/messages endpoint, they point at Claude.
        Match ":bedrock:" in the ARN service field so another service's ARN that merely names
        bedrock in a resource (arn:aws:sagemaker:.../my-bedrock-endpoint) is not matched.
        """
        model_lower: Final = model.lower()
        return "arn:" in model_lower and ":bedrock:" in model_lower

    @classmethod
    def _is_bedrock_claude_target(cls, model: str) -> bool:
        is_bedrock_route: Final = model.startswith(("bedrock/", "converse/", "invoke/"))
        return cls.is_bedrock_arn_model(model) or (is_bedrock_route and cls.is_anthropic_claude_model(model))

    @classmethod
    def target_consumes_cache_control(cls, model: str) -> bool:
        from litellm.llms.bedrock.common_utils import bedrock_model_known_to_accept_cache_points

        return (
            cls.is_anthropic_claude_model(model)
            or cls.is_bedrock_arn_model(model)
            or "gemini" in model.lower()
            or bedrock_model_known_to_accept_cache_points(model)
        )

    @staticmethod
    def translate_thinking_for_model(
        thinking: AnthropicThinkingParam,
        model: str,
    ) -> dict[str, object]:
        """
        Translate Anthropic thinking parameter based on the target model.

        For Claude/Anthropic models: returns {'thinking': <original_thinking>}
            - Preserves exact budget_tokens value

        For non-Claude models: returns {'reasoning_effort': <mapped_value>}
            - Converts thinking to reasoning_effort to avoid UnsupportedParamsError

        Args:
            thinking: Anthropic thinking dict with 'type' and 'budget_tokens'
            model: The target model name

        Returns:
            Dict with either 'thinking' or 'reasoning_effort' key
        """
        if LiteLLMAnthropicMessagesAdapter.is_anthropic_claude_model(
            model
        ) or LiteLLMAnthropicMessagesAdapter.is_bedrock_arn_model(model):
            return {"thinking": thinking}
        else:
            reasoning_effort: Final = LiteLLMAnthropicMessagesAdapter.translate_anthropic_thinking_to_reasoning_effort(
                thinking, model=model
            )
            if reasoning_effort:
                return {
                    "reasoning_effort": LiteLLMAnthropicMessagesAdapter._apply_reasoning_summary_wrapping(
                        reasoning_effort, thinking, model, None
                    )
                }
            return {}

    @staticmethod
    def _apply_reasoning_summary_wrapping(
        reasoning_effort: str,
        thinking: Mapping[str, object],
        model: str,
        custom_llm_provider: str | None,
    ) -> str | Mapping[str, object]:
        """
        Apply the reasoning_effort/summary wrapping rules shared by every
        thinking->reasoning_effort translation path.

        Disabled thinking always stays a plain string - there's no reasoning
        trace to summarize, and non-Claude providers (e.g. Fireworks) expect
        reasoning_effort as a plain string, not a summary dict.
        """
        thinking_type: Final = thinking.get("type") if isinstance(thinking, dict) else None
        if thinking_type == "disabled" or reasoning_effort == REASONING_EFFORT_OFF:
            return reasoning_effort

        summary: Final = thinking.get("summary") if isinstance(thinking, dict) else None
        if summary:
            return {"effort": reasoning_effort, "summary": summary}
        if is_reasoning_auto_summary_enabled():
            return {"effort": reasoning_effort, "summary": auto_reasoning_summary(model, custom_llm_provider)}
        return reasoning_effort

    def translate_anthropic_tool_choice_to_openai(
        self, tool_choice: AnthropicMessagesToolChoice
    ) -> ChatCompletionToolChoiceValues:
        reject_malformed_anthropic_tool_choice(tool_choice)
        match tool_choice["type"]:
            case "any":
                return "required"
            case "auto":
                return "auto"
            case "tool":
                truncated_name: Final = truncate_tool_name(tool_choice.get("name", ""))
                tc_function_param: Final = ChatCompletionToolChoiceFunctionParam(name=truncated_name)
                return ChatCompletionToolChoiceObjectParam(type="function", function=tc_function_param)
            case "none":
                return "none"

    def translate_anthropic_tools_to_openai(
        self, tools: list[AllAnthropicToolsValues], model: str | None = None, keeps_deferral: bool = False
    ) -> tuple[list[ChatCompletionToolParam], dict[str, str]]:
        """
        Translate Anthropic tools to OpenAI format.

        Returns:
            Tuple of (translated_tools, tool_name_mapping)
            - tool_name_mapping maps truncated names back to original names
              for tools that exceeded OpenAI's 64-char limit
        """
        new_tools: Final[list[ChatCompletionToolParam]] = []
        tool_name_mapping: Final[dict[str, str]] = {}
        # "type" is the Anthropic tool type (e.g. "custom"); it must not be
        # merged into the OpenAI function `parameters` schema below, or it
        # overwrites the real parameters.type ("object") and the provider
        # rejects the request. See #30557.
        mapped_tool_params: Final = [
            "name",
            "input_schema",
            "description",
            "custom",
            "cache_control",
            "strict",
            "type",
            "eager_input_streaming",
            "defer_loading",
        ]

        for idx, tool in enumerate(json_copy_or_original(tool) for tool in tools):
            # Check if this is an Anthropic-native tool that should be kept as-is
            tool_type = tool.get("type", "")
            if any(tool_type.startswith(t.value) for t in ANTHROPIC_HOSTED_TOOLS):
                # Keep Anthropic-native tools in their original format
                new_tools.append(tool)
                continue

            if _is_openai_function_tool(tool) or is_provider_native_tool_dict(tool):
                new_tools.append(cast(ChatCompletionToolParam, tool))  # cast-ok: passed through verbatim to provider
                continue

            raw_name = tool.get("name")
            if raw_name is None or (isinstance(raw_name, str) and not str(raw_name).strip()):
                original_name = f"litellm_unnamed_tool_{idx}"
            else:
                original_name = str(raw_name)
            truncated_name = truncate_tool_name(original_name)

            # Store mapping if name was truncated
            if truncated_name != original_name:
                tool_name_mapping[truncated_name] = original_name

            function_chunk = ChatCompletionToolParamFunctionChunk(
                name=truncated_name,
            )
            if "input_schema" in tool:
                function_chunk["parameters"] = tool["input_schema"]
            if "description" in tool:
                function_chunk["description"] = tool["description"]
            if "strict" in tool:
                function_chunk["strict"] = bool(tool["strict"])

            for k, v in tool.items():
                if k not in mapped_tool_params:  # pass additional computer kwargs
                    function_chunk.setdefault("parameters", {}).update({k: v})
            tool_param = _chat_tool_param(function_chunk, tool, keeps_deferral)
            self._add_cache_control_if_applicable(tool, tool_param, model)
            new_tools.append(tool_param)

        return new_tools, tool_name_mapping

    def translate_anthropic_output_format_to_openai(self, output_format: object) -> dict[str, object] | None:
        """
        Translate Anthropic's output_format to OpenAI's response_format.

        Anthropic output_format: {"type": "json_schema", "schema": {...}}
        OpenAI response_format: {"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}

        Args:
            output_format: Anthropic output_format dict with 'type' and 'schema'

        Returns:
            OpenAI-compatible response_format dict, or None if invalid
        """
        output_format_object: Final = object_mapping(output_format)
        if output_format_object is None or output_format_object.get("type") != "json_schema":
            return None

        schema: Final = output_format_object.get("schema")
        if not schema:
            return None

        return {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "schema": openai_strict_json_schema(schema),
                "strict": True,
            },
        }

    def _translate_midturn_system_message_to_openai(
        self,
        message: AnthropicMessagesSystemMessageParam,
        model: str | None,
    ) -> ChatCompletionSystemMessage | None:
        """Translate an in-sequence system entry without changing its role or position."""
        content: Final = message.get("content")
        if isinstance(content, str):
            return ChatCompletionSystemMessage(role="system", content=content) if content else None
        if not isinstance(content, list):
            return None
        text_parts: Final[list[ChatCompletionTextObject]] = []  # mutable-ok: API message payload
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "text":  # pyright: ignore[reportUnnecessaryIsInstance]  # untrusted client payload
                continue
            text = block.get("text")
            if not text:
                continue
            text_obj = ChatCompletionTextObject(type="text", text=text)
            self._add_cache_control_if_applicable(block, text_obj, model)
            text_parts.append(self._add_prompt_cache_breakpoint_if_present(block, text_obj))
        return ChatCompletionSystemMessage(role="system", content=text_parts) if text_parts else None

    def _add_system_message_to_messages(
        self,
        new_messages: list[AllMessageValues],
        anthropic_message_request: AnthropicMessagesRequest,
        custom_llm_provider: str | None,
        base_model: str | None = None,
    ) -> None:
        """Add system message to messages list if present in request."""
        if "system" not in anthropic_message_request:
            return
        system_content: Final = _system_sent_to_target(
            anthropic_message_request["system"],
            anthropic_message_request["model"],
            custom_llm_provider,
            base_model,
            only_claude_code_fields=self.only_claude_code_billing_fields,
        )
        if not system_content:
            return
        # Handle system as string or array of content blocks
        if isinstance(system_content, str):
            new_messages.insert(
                0,
                ChatCompletionSystemMessage(role="system", content=system_content),
            )
        elif isinstance(system_content, list):
            # Convert Anthropic system content blocks to OpenAI format
            openai_system_content: Final[list[dict[str, object]]] = []
            model_name: Final = anthropic_message_request.get("model", "")
            for block in (as_str_mapping(raw_block) for raw_block in system_content):
                if block is not None and block.get("type") == "text":
                    text_block: dict[str, object] = {
                        "type": "text",
                        "text": block.get("text", ""),
                    }
                    self._add_cache_control_if_applicable(block, text_block, model_name)
                    openai_system_content.append(self._add_prompt_cache_breakpoint_if_present(block, text_block))
            if openai_system_content:
                new_messages.insert(
                    0,
                    ChatCompletionSystemMessage(role="system", content=openai_system_content),
                )

    @staticmethod
    def supports_prompt_cache_key(
        prompt_cache_key: str, model: str | None, custom_llm_provider: str | None, api_base: str | None
    ) -> bool:
        if not model or not custom_llm_provider:
            return False
        if custom_llm_provider in PROVIDERS_PROXYING_AN_UNKNOWN_BACKEND:
            return False
        supported_params: Final = litellm.get_supported_openai_params(
            model=model, custom_llm_provider=custom_llm_provider
        )
        if "prompt_cache_key" not in (supported_params or ()):
            return False
        if custom_llm_provider not in PROVIDERS_SERVED_BY_THE_MISTRAL_CHAT_CONFIG:
            return True
        _, _, _, resolved_api_base = litellm.get_llm_provider(
            model=model, custom_llm_provider=custom_llm_provider, api_base=api_base
        )
        mistral_config: Final = litellm.MistralConfig()
        return mistral_config.takes_prompt_cache_key_value(
            prompt_cache_key
        ) and mistral_config.accepts_prompt_cache_key_at(resolved_api_base)

    @staticmethod
    def _target_declares_reasoning_effort(
        model: str, custom_llm_provider: str | None, *, base_model: str | None = None
    ) -> bool:
        """Whether the target declares ``reasoning_effort`` among its supported params.

        A Claude-family target is recognized by name, which says nothing about the carrier the
        provider serving it accepts: Snowflake serves Claude over the Anthropic dialect and
        declares ``thinking`` alone, so storing the tier there raises before the request reaches
        the wire.

        Without a resolved provider the tier stays behind, which is what this bridge sent before
        it carried one at all. Reading the declaration from the model's own prefix instead would
        resolve the provider through a lookup that runs an OAuth device flow for two of them, and
        this runs inside a logging callback as well as on the request path.

        Unlike ``supports_prompt_cache_key`` this does not exclude a provider that proxies an
        unknown backend, because that provider declares this param and forwards it to a proxy
        that resolves the real target itself, where a derived cache key has no such guarantee.
        """
        if not model or not custom_llm_provider:
            return False
        supported_params: Final = litellm.get_supported_openai_params(
            model=model, custom_llm_provider=custom_llm_provider, base_model=base_model
        )
        return "reasoning_effort" in (supported_params or ())

    def _translate_metadata_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
        *,
        custom_llm_provider: str | None = None,
        api_base: str | None = None,
    ) -> None:
        """Translate metadata fields from Anthropic request to OpenAI request."""
        if "metadata" in anthropic_message_request:
            metadata: Final = anthropic_message_request["metadata"]
            if metadata and "user_id" in metadata:
                new_kwargs["user"] = metadata["user_id"]
                prompt_cache_key: Final = prompt_cache_key_from_user_id(metadata["user_id"])
                if prompt_cache_key is not None and self.supports_prompt_cache_key(
                    prompt_cache_key, anthropic_message_request.get("model"), custom_llm_provider, api_base
                ):
                    new_kwargs["prompt_cache_key"] = prompt_cache_key

        if "litellm_metadata" in anthropic_message_request:
            # metadata will be passed to litellm.acompletion(), it's a litellm_param
            new_kwargs["metadata"] = anthropic_message_request.pop("litellm_metadata")

    def _translate_tool_choice_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
    ) -> None:
        """Translate Anthropic tool_choice to OpenAI format."""
        if "tool_choice" not in anthropic_message_request:
            return
        tool_choice: Final = anthropic_message_request["tool_choice"]
        if not tool_choice:
            return
        new_kwargs["tool_choice"] = self.translate_anthropic_tool_choice_to_openai(
            tool_choice=cast(AnthropicMessagesToolChoice, tool_choice)
        )

    def _translate_stop_sequences_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
    ) -> None:
        if "stop_sequences" not in anthropic_message_request:
            return
        stop_sequences: Final = anthropic_message_request["stop_sequences"]
        if not stop_sequences:
            return
        new_kwargs["stop"] = stop_sequences

    def _translate_tools_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
        keeps_deferral: bool = False,
    ) -> dict[str, str]:
        """Translate tools and extract web_search_options when needed."""
        if "tools" not in anthropic_message_request:
            return {}

        tools: Final = anthropic_message_request["tools"]
        if not tools:
            return {}

        web_search_tools: Final[list[AllAnthropicToolsValues]] = []
        regular_tools: Final[list[AllAnthropicToolsValues]] = []
        for tool in tools:
            cast_tool = cast(dict[str, object], tool)
            if self._is_web_search_tool(cast_tool):
                web_search_tools.append(cast(AllAnthropicToolsValues, tool))
            else:
                regular_tools.append(cast(AllAnthropicToolsValues, tool))

        if web_search_tools:
            new_kwargs["web_search_options"] = {}

        if not regular_tools:
            return {}

        translated_tools, tool_name_mapping = self.translate_anthropic_tools_to_openai(
            tools=regular_tools,
            model=new_kwargs.get("model"),
            keeps_deferral=keeps_deferral,
        )
        new_kwargs["tools"] = translated_tools
        return tool_name_mapping

    @classmethod
    def _is_claude_target(cls, model: str, custom_llm_provider: str | None) -> bool:
        return (
            cls.is_anthropic_claude_model(model) or cls.is_bedrock_arn_model(model)
        ) and custom_llm_provider not in _CLAUDE_OVER_REASONING_EFFORT_PROVIDERS

    @staticmethod
    def _bare_output_effort(
        output_effort: object, model: str, custom_llm_provider: str | None, deployment_model_info: object
    ) -> str | None:
        return (
            output_effort
            if isinstance(output_effort, str)
            and maps_bare_output_effort(model, custom_llm_provider, deployment_model_info=deployment_model_info)
            else None
        )

    @staticmethod
    def _without_thought_output(
        reasoning_effort: str, model: str, custom_llm_provider: str | None
    ) -> str | Mapping[str, object]:
        return (
            {"effort": reasoning_effort, "summary": None}
            if reasoning_effort != REASONING_EFFORT_OFF
            and chat_target_accepts_reasoning_summary(model, custom_llm_provider)
            else reasoning_effort
        )

    @staticmethod
    def _supported_effort_or(
        fallback: str | None,
        requested: object,
        *,
        param: str,
        model: str,
        excludes_effort: Callable[[str], bool],
        normalize_effort: Callable[[str], str],
        drop_params: bool,
        report_drops: bool,
    ) -> str | None:
        effort: Final = requested_reasoning_effort_or(fallback, requested)
        if effort is None or effort == fallback:
            return effort
        normalized: Final = normalize_effort(effort)
        drop_reason: Final = (
            None
            if not drop_params
            else "no reasoning API defines it"
            if effort not in KNOWN_REASONING_EFFORTS
            else "its model cost map entry does not list it"
            if excludes_effort(normalized)
            else None
        )
        if drop_reason is not None and report_drops:
            warn_dropped_reasoning(param, normalized, model, drop_reason, drop_params_gated=True)
        return fallback if drop_reason is not None else normalized

    @staticmethod
    def _between_tools_reasoning_effort(
        anthropic_message_request: Mapping[str, object], effort: str | None
    ) -> str | None:
        return effort if is_between_tool_calls(anthropic_message_request) else REASONING_EFFORT_OFF

    @staticmethod
    def _client_effort(anthropic_message_request: Mapping[str, object]) -> str | None:
        output_config: Final = as_str_mapping(anthropic_message_request.get("output_config"))
        effort: Final = output_config.get("effort") if output_config is not None else None
        return effort if isinstance(effort, str) and effort else None

    @classmethod
    def _effort_support(
        cls,
        model: str,
        custom_llm_provider: str | None,
        deployment_model_info: object,
        *,
        drop_params: bool,
        report_drops: bool,
    ) -> partial[str | None]:
        return partial(
            cls._supported_effort_or,
            model=model,
            excludes_effort=partial(
                model_excludes_effort,
                model=model,
                custom_llm_provider=custom_llm_provider,
                deployment_model_info=deployment_model_info,
            ),
            normalize_effort=partial(
                normalize_reasoning_effort_value,
                model=model,
                custom_llm_provider=custom_llm_provider,
                deployment_model_info=deployment_model_info,
            ),
            drop_params=drop_params,
            report_drops=report_drops,
        )

    @classmethod
    def drops_deployment_effort(
        cls,
        anthropic_message_request: Mapping[str, object],
        model: str,
        *,
        custom_llm_provider: str | None,
        deployment_model_info: object,
        drop_params: bool,
        default_effort: str | None,
    ) -> bool:
        thinking: Final = as_str_mapping(anthropic_message_request.get("thinking"))
        thinking_type: Final = thinking.get("type") if thinking is not None else None
        takes_deployment_effort: Final = thinking_type == "adaptive" or (
            thinking_type == "between_tools"
            and custom_llm_provider in RESPONSES_API_PROVIDERS
            and is_between_tool_calls(anthropic_message_request)
        )
        return (
            default_effort is not None
            and takes_deployment_effort
            and cls._client_effort(anthropic_message_request) is None
            and not cls._is_claude_target(model, custom_llm_provider)
            and cls._effort_support(
                model, custom_llm_provider, deployment_model_info, drop_params=drop_params, report_drops=False
            )(None, default_effort, param="reasoning_effort")
            is None
        )

    def _translate_thinking_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
        *,
        custom_llm_provider: str | None = None,
        drop_params: bool = True,
        report_reasoning_drops: bool = False,
        translate_bare_output_effort: bool = False,
        deployment_model_info: object = None,
        default_effort: str | None = None,
    ) -> None:
        """Translate Anthropic thinking to either thinking or reasoning_effort.

        A Claude-family target keeps ``thinking`` verbatim, since every bridged provider serving one
        speaks that param, except Kyma, which serves Claude over the OpenAI dialect and takes only
        ``reasoning_effort``, so its Claude models get the non-Claude mapping. Carrying its adaptive effort tier alongside takes two different params,
        because the two are not interchangeable at the provider mapping below.

        Bedrock takes ``output_config`` directly (see ``_translate_output_config_to_openai``), which
        attaches the tier and leaves ``thinking`` alone. Another bridged Claude target takes
        ``reasoning_effort`` if it declares that param,
        and used to be sent no tier at all, so an adaptive request arrived byte-identical whichever
        effort the caller asked for. That tier stays a plain string there, since the summary it
        would otherwise be wrapped with already travels inside the forwarded ``thinking`` block,
        and the wrapped dict is rejected outright by some of these providers.

        A target declaring neither carrier keeps its bare ``thinking`` block. Being Claude-family
        is a fact about the model, not about the params the provider in front of it accepts, so
        the tier is offered only where the target says it is taken.

        ``reasoning_effort`` is not a substitute for ``output_config`` on the Bedrock side: an
        application inference profile ARN resolves to neither, so the tier is dropped, and providers
        that rebuild ``output_config`` from it overwrite a caller-set ``thinking.display`` doing so.
        An adaptive request with no tier stays untouched either way, so the provider's own default
        still applies.
        """
        model: Final = new_kwargs.get("model", "")
        output_config: Final = anthropic_message_request.get("output_config")
        output_effort: Final = output_config.get("effort") if isinstance(output_config, dict) else None
        thinking: Final = anthropic_message_request.get("thinking")
        is_claude_target: Final = self._is_claude_target(model, custom_llm_provider)

        if thinking and is_claude_target:
            new_kwargs["thinking"] = thinking
            if self._is_bedrock_claude_target(model):
                return
            if not self._target_declares_reasoning_effort(model, custom_llm_provider):
                return

        thinking_type: Final = thinking.get("type") if isinstance(thinking, dict) else None
        is_between_tools: Final = isinstance(thinking_type, str) and thinking_type == "between_tools"
        declared_effort: Final = output_effort if thinking_type == "adaptive" else None
        if is_claude_target and not declared_effort:
            return

        mirrors_responses_bridge: Final = custom_llm_provider in RESPONSES_API_PROVIDERS
        supported_effort_or: Final = self._effort_support(
            model,
            custom_llm_provider,
            deployment_model_info,
            drop_params=drop_params,
            report_drops=report_reasoning_drops,
        )
        unset_effort: Final = partial(
            supported_effort_or,
            (
                unset_reasoning_effort(model, custom_llm_provider, deployment_model_info=deployment_model_info)
                if default_effort is None
                else None
            ),
            default_effort,
            param="reasoning_effort",
        )
        thinking_effort: Final = (
            self.translate_anthropic_thinking_to_reasoning_effort(
                cast(AnthropicThinkingParam, thinking),
                model=model,
                drop_params=drop_params,
                report_reasoning_drops=report_reasoning_drops,
            )
            if thinking and thinking_type not in ("adaptive", "between_tools")
            else None
        )
        reasoning_effort: Final = declared_effort or (
            self._between_tools_reasoning_effort(
                anthropic_message_request, self._client_effort(anthropic_message_request) or unset_effort()
            )
            if is_between_tools and mirrors_responses_bridge
            else unset_effort()
            if thinking_type == "adaptive"
            else supported_effort_or(thinking_effort, output_effort, param="output_config.effort")
            if thinking_type == "enabled"
            else thinking_effort
            if thinking
            else supported_effort_or(
                None,
                self._bare_output_effort(output_effort, model, custom_llm_provider, deployment_model_info),
                param="output_config.effort",
            )
            if translate_bare_output_effort
            and self._target_declares_reasoning_effort(
                local_model_name(model, custom_llm_provider),
                custom_llm_provider,
                base_model=deployment_base_model(deployment_model_info),
            )
            else None
        )
        if not reasoning_effort:
            return

        effort_sent: Final = (
            reasoning_effort
            if is_claude_target
            else self._without_thought_output(reasoning_effort, model, custom_llm_provider)
            if not thinking
            else self._apply_reasoning_summary_wrapping(
                reasoning_effort, cast(dict[str, object], thinking), model, custom_llm_provider
            )
        )
        off_switch: Final = thinking_off_switch(anthropic_message_request)
        target_effort: Final = (
            reasoning_off_level(
                model,
                custom_llm_provider,
                deployment_model_info=deployment_model_info,
                drop_params=drop_params,
                between_tools=off_switch == "between_tools",
            )
            if mirrors_responses_bridge and off_switch is not None and effort_sent == REASONING_EFFORT_OFF
            else effort_sent
        )
        if target_effort is None or target_effort is ClientEffort.DROPPED:
            return
        new_kwargs["reasoning_effort"] = target_effort

    def _translate_output_config_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
        custom_llm_provider: str | None,
        deployment_model_info: Mapping[str, object] | None,
        translate_bare_output_effort: bool,
    ) -> None:
        """Forward the effort-bearing part of ``output_config`` to a Bedrock Claude target.

        Bedrock Converse takes the tier in ``output_config`` with or without a ``thinking`` block, so
        it travels on its own instead of only alongside ``thinking``. ``format`` stays behind, since
        ``_translate_output_format_to_openai`` carries it as ``response_format``. Without ``thinking``
        only ``effort`` goes and the other keys (``task_budget``) stay behind, and only through the
        ``bedrock`` provider, since an ARN-named model on another
        (``litellm_proxy``) never got it there. It also goes only when ``translate_bare_output_effort``
        says the deployment pins no ``reasoning_effort``, since that pin outranks a bare client effort
        here as on every other target.

        Without ``thinking`` the effort also goes only to a model known to take it. Clients like Claude
        Code send it with ``thinking`` off, and to model names they don't recognize, and the effort was
        always dropped there, so a model without effort support or a profile ARN that names no model
        keeps that drop instead of turning those requests into Bedrock 400s.
        """
        if "output_config" not in anthropic_message_request or not self._is_bedrock_claude_target(new_kwargs["model"]):
            return

        output_config: Final = anthropic_message_request["output_config"]
        if not isinstance(output_config, dict):
            return

        has_thinking: Final = bool(anthropic_message_request.get("thinking"))
        if not has_thinking and (custom_llm_provider != "bedrock" or not translate_bare_output_effort):
            return
        effort_config: Final = {
            k: v for k, v in output_config.items() if k == "effort" or (has_thinking and k != "format")
        }
        if not effort_config:
            return
        model: Final = new_kwargs["model"]
        unsupported_effort_warning: Final = (
            None if has_thinking else self._bedrock_effort_unsupported_warning(model, deployment_model_info)
        )
        if unsupported_effort_warning is not None:
            litellm.verbose_logger.warning(unsupported_effort_warning, model)
            return
        new_kwargs["output_config"] = effort_config  # rebind-ok: out-param store like its sibling translators

    @staticmethod
    def _bedrock_effort_unsupported_warning(
        model: str, deployment_model_info: Mapping[str, object] | None
    ) -> str | None:
        capability_model: Final = strip_bedrock_routing_prefix(
            bedrock_capability_model(model, deployment_base_model(deployment_model_info))
        )
        if is_bedrock_application_inference_profile_arn(capability_model):
            return UNRESOLVED_ARN_EFFORT_WITHOUT_THINKING_WARNING
        takes_effort: Final = AnthropicConfig.model_supports_effort_param(
            capability_model, "bedrock"
        ) or AnthropicConfig.is_adaptive_thinking_model(capability_model, "bedrock")
        return None if takes_effort else EFFORT_UNSUPPORTED_WITHOUT_THINKING_WARNING

    def _translate_output_format_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
    ) -> None:
        """Translate Anthropic structured-output config to OpenAI ``response_format``.

        Accepts either the legacy top-level ``output_format`` field OR the
        newer ``output_config.format`` (sub-key on ``output_config``) so that
        both shapes flow through to non-Anthropic backends as
        ``response_format``. Without the ``output_config.format`` branch,
        callers using the new Anthropic Structured Outputs API would have
        their schema silently dropped on the adapter path — only the legacy
        top-level ``output_format`` was being mapped.

        ``output_format`` takes precedence when both are provided.
        """
        output_format: object = anthropic_message_request.get("output_format")
        if not output_format:
            output_config: Final = anthropic_message_request.get("output_config")
            if isinstance(output_config, dict):
                output_format = output_config.get("format")
        if not output_format:
            return
        response_format: Final = self.translate_anthropic_output_format_to_openai(output_format=output_format)
        if response_format:
            new_kwargs["response_format"] = response_format

    def _copy_untranslated_anthropic_params(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        new_kwargs: ChatCompletionRequest,
    ) -> None:
        """Copy through anthropic params that do not require translation."""
        translatable_params: Final = self.translatable_anthropic_params()
        for k, v in anthropic_message_request.items():
            if k not in translatable_params:  # pass remaining params as is
                new_kwargs[k] = v

    def translate_anthropic_to_openai(
        self,
        anthropic_message_request: AnthropicMessagesRequest,
        *,
        custom_llm_provider: str | None = None,
        api_base: str | None = None,
        deployment_model_info: Mapping[str, object] | None = None,
        reasoning_summary: object | None = None,
        preserve_midturn_system: bool = False,
        drop_params: bool = True,
        report_reasoning_drops: bool = False,
        translate_bare_output_effort: bool = False,
        default_effort: str | None = None,
    ) -> tuple[ChatCompletionRequest, dict[str, str]]:
        """
        This is used by the beta Anthropic Adapter, for translating anthropic `/v1/messages` requests to the openai format.

        Returns:
            Tuple of (openai_request, tool_name_mapping)
            - tool_name_mapping maps truncated tool names back to original names
              for tools that exceeded OpenAI's 64-char limit
        """
        # Debug: Processing Anthropic message request
        tool_name_mapping: dict[str, str] = {}

        messages_list: Final[list[AllAnthropicPassThroughMessageValues]] = cast(
            list[AllAnthropicPassThroughMessageValues],
            anthropic_message_request["messages"],
        )
        new_kwargs: Final[ChatCompletionRequest] = {
            "model": anthropic_message_request["model"],
            "messages": [],
        }
        ## CONVERT METADATA (user_id + litellm metadata)
        self._translate_metadata_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
        )
        ## CONVERT TOOL CHOICE
        self._translate_tool_choice_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
        )
        ## CONVERT TOOLS
        tool_name_mapping = self._translate_tools_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
            keeps_deferral=routed_deferred_tools_mode(
                deployment_model_info, custom_llm_provider, anthropic_message_request["model"], api_base
            )
            == "passthrough",
        )
        ## CONVERT THINKING
        self._translate_thinking_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
            custom_llm_provider=custom_llm_provider,
            drop_params=drop_params,
            report_reasoning_drops=report_reasoning_drops,
            translate_bare_output_effort=translate_bare_output_effort,
            deployment_model_info=deployment_model_info,
            default_effort=default_effort,
        )
        self._translate_output_config_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
            custom_llm_provider=custom_llm_provider,
            deployment_model_info=deployment_model_info,
            translate_bare_output_effort=translate_bare_output_effort,
        )
        ## CONVERT ANTHROPIC MESSAGES TO OPENAI, after tools and thinking pick the route
        route: Final = ChatRouteInputs(
            tools=new_kwargs.get("tools"),
            reasoning_effort=new_kwargs.get("reasoning_effort"),
            api_base=api_base,
            thinking=anthropic_message_request.get("thinking"),
            reasoning_summary=reasoning_summary,
        )
        new_messages: Final = self.translate_anthropic_messages_to_openai(
            messages=messages_list,
            model=anthropic_message_request.get("model"),
            custom_llm_provider=custom_llm_provider,
            deployment_model_info=deployment_model_info,
            preserve_midturn_system=preserve_midturn_system,
            route=route,
        )
        if "prompt_cache_key" in new_kwargs and derived_cache_key_meets_a_chat_endpoint_that_refuses_it(
            new_kwargs["model"], custom_llm_provider, deployment_model_info, route
        ):
            del new_kwargs["prompt_cache_key"]
        ## ADD SYSTEM MESSAGE TO MESSAGES
        self._add_system_message_to_messages(
            new_messages, anthropic_message_request, custom_llm_provider, deployment_base_model(deployment_model_info)
        )
        new_kwargs["messages"] = new_messages
        ## CONVERT STOP_SEQUENCES
        self._translate_stop_sequences_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
        )
        ## CONVERT OUTPUT_FORMAT to RESPONSE_FORMAT
        self._translate_output_format_to_openai(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
        )
        if "service_tier" in anthropic_message_request and anthropic_message_request["service_tier"] is not None:
            new_kwargs["service_tier"] = openai_service_tier(anthropic_message_request["service_tier"])
        self._copy_untranslated_anthropic_params(
            anthropic_message_request=anthropic_message_request,
            new_kwargs=new_kwargs,
        )

        return new_kwargs, tool_name_mapping

    def _translate_anthropic_image_to_openai(self, image_source: Mapping[str, str]) -> str | None:
        """
        Translate Anthropic image source format to OpenAI-compatible image URL.

        Anthropic supports two image source formats:
        1. Base64: {"type": "base64", "media_type": "image/jpeg", "data": "..."}
        2. URL: {"type": "url", "url": "https://..."}

        Returns the properly formatted image URL string, or None if invalid format.
        """
        if not isinstance(image_source, dict):
            return None
        return anthropic_image_source_to_openai_url(image_source)

    def _tool_message(self, block: object) -> ChatCompletionToolMessage:
        fields: Final = as_str_mapping(block) or {}
        is_error: Final = fields.get("is_error")
        tool_call_id: Final = tool_use_id if isinstance(tool_use_id := fields.get("tool_use_id"), str) else ""
        content: Final = self._tool_result_content(fields.get("content"))
        if self.keep_tool_errors and isinstance(is_error, bool):
            return ChatCompletionToolMessage(role="tool", tool_call_id=tool_call_id, content=content, is_error=is_error)
        return ChatCompletionToolMessage(role="tool", tool_call_id=tool_call_id, content=content)

    def _tool_result_content(self, raw_content: object) -> ToolResultContent:
        if isinstance(raw_content, str):
            return raw_content
        if not isinstance(raw_content, list):
            return ""
        items: Final = cast(Sequence[object], raw_content)  # cast-ok: untrusted client payload
        parts: Final = tuple(part for part in (self._tool_result_part(item) for item in items) if part is not None)
        match parts:
            case ():
                return ""
            case ({"type": "text", "text": str(text)},):
                return text
            case _:
                return list(parts)

    def _tool_result_part(self, item: object) -> ToolMessageContentPart | None:
        if isinstance(item, str):
            return ChatCompletionTextObject(type="text", text=item)
        if not isinstance(item, dict):
            return None
        block: Final = cast(Mapping[str, object], item)  # cast-ok: untrusted client payload
        match block.get("type"):
            case "text":
                text: Final = tool_result_text_part(block)
                return None if text is None else ChatCompletionTextObject(type="text", text=text)
            case "image":
                return self._source_image_url_part(block.get("source"))
            case "document":
                return self._tool_result_document_part(block)
            case "tool_reference":
                return ChatCompletionToolReferenceObject(
                    type="tool_reference", tool_name=str(block.get("tool_name") or "")
                )
            case _:
                return None

    def _tool_result_document_part(
        self, document: Mapping[str, object]
    ) -> ChatCompletionFileObject | ChatCompletionImageObject | None:
        part: Final = self._translate_anthropic_document_to_openai(document)
        if part is None or part["type"] == "image_url" or is_pdf_file_part(part):
            return part
        return self._source_image_url_part(document.get("source"))

    def _translate_anthropic_document_to_openai(
        self, document: Mapping[str, object]
    ) -> ChatCompletionFileObject | ChatCompletionImageObject | None:
        inline_document: Final = anthropic_inline_document(document)
        if inline_document is None:
            return self._source_image_url_part(document.get("source"))
        return ChatCompletionFileObject(
            type="file",
            file=ChatCompletionFileObjectFile(filename=inline_document.filename, file_data=inline_document.file_data),
        )

    def _source_image_url_part(self, image_source: object) -> ChatCompletionImageObject | None:
        if not isinstance(image_source, dict):
            return None
        openai_image_url = self._translate_anthropic_image_to_openai(image_source)
        if not openai_image_url:
            return None
        return ChatCompletionImageObject(type="image_url", image_url=ChatCompletionImageUrlObject(url=openai_image_url))

    def _gemini_thought_signature_from_message(self, message: object) -> str | None:
        for tool_call in _object_sequence(_optional_attr(message, "tool_calls")) or ():
            sig = tool_call_thought_signature(tool_call, id_separator=THOUGHT_SIGNATURE_SEPARATOR)
            if sig is not None:
                return sig
        fields: Final = _as_string_mapping(_optional_attr(message, "provider_specific_fields"))
        return _last_real_gemini_signature(fields.get("thought_signatures")) if fields is not None else None

    def _translate_openai_content_to_anthropic(
        self,
        choices: list[Choices],
        tool_name_mapping: dict[str, str] | None = None,
    ) -> list[dict[str, object]]:
        new_content: Final[list[dict[str, object]]] = []
        for choice, compaction_blocks in (
            (choice, _compaction_blocks(_optional_attr(choice.message, "provider_specific_fields")))
            for choice in choices
        ):
            new_content.extend(dict(_COMPACTION_BLOCK.validate_python(block)) for block in compaction_blocks)
            new_content.extend(
                _thinking_and_text_content(
                    choice.message,
                    bool(compaction_blocks),
                    raw_gemini_signature=self._gemini_thought_signature_from_message(choice.message),
                    has_tool_calls=bool(choice.message.tool_calls),
                )
            )
            if (refusal_text := refusal_reply_text(choice.message)) is not None:
                new_content.append(AnthropicResponseContentBlockText(type="text", text=refusal_text).model_dump())
            # Handle tool calls (in parallel to text content)
            if choice.message.tool_calls is not None and len(choice.message.tool_calls) > 0:
                for tool_call in choice.message.tool_calls:
                    # Extract signature from provider_specific_fields only
                    signature = self._extract_signature_from_tool_call(tool_call)

                    provider_specific_fields = {}
                    if signature:
                        provider_specific_fields["signature"] = signature

                    # Restore original tool name if it was truncated
                    truncated_name = tool_call.function.name or ""
                    original_name = (
                        tool_name_mapping.get(truncated_name, truncated_name) if tool_name_mapping else truncated_name
                    )

                    tool_use_block = AnthropicResponseContentBlockToolUse.model_validate(
                        {
                            "type": "tool_use",
                            "id": _tool_use_id(tool_call.id),
                            "name": original_name,
                            "input": parse_tool_call_arguments(
                                tool_call.function.arguments,
                                tool_name=original_name,
                                context="Anthropic pass-through adapter",
                            ),
                        }
                    )
                    # Add provider_specific_fields if signature is present
                    if provider_specific_fields:
                        tool_use_block.provider_specific_fields = provider_specific_fields
                    new_content.append(tool_use_block.model_dump(exclude_none=True))

        return new_content

    def _translate_openai_finish_reason_to_anthropic(self, openai_finish_reason: str) -> AnthropicFinishReason:
        if openai_finish_reason == "stop":
            return "end_turn"
        elif openai_finish_reason == "length":
            return "max_tokens"
        elif openai_finish_reason == "tool_calls":
            return "tool_use"
        elif openai_finish_reason in ["content_filter", "refusal"]:
            return "refusal"
        return "end_turn"

    @staticmethod
    def _positive_int(value: object) -> int:
        if isinstance(value, bool):
            return 0
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, float) and value.is_integer() and value > 0:
            return int(value)
        return 0

    @classmethod
    def _first_positive_usage_value(cls, usage: Usage, field_names: tuple[str, ...]) -> int:
        for field_name in field_names:
            value = cls._positive_int(getattr(usage, field_name, None))
            if value > 0:
                return value
        return 0

    @classmethod
    def _first_positive_prompt_tokens_detail_value(cls, usage: Usage, field_names: tuple[str, ...]) -> int:
        prompt_tokens_details: Final = _optional_attr(usage, "prompt_tokens_details")
        if prompt_tokens_details is None:
            return 0

        details_mapping: Final = as_str_mapping(prompt_tokens_details)
        for field_name in field_names:
            if isinstance(details_mapping, dict):
                value = cls._positive_int(details_mapping.get(field_name))
            else:
                value = cls._positive_int(_optional_attr(prompt_tokens_details, field_name))
            if value > 0:
                return value
        return 0

    @classmethod
    def _get_cache_read_input_tokens(cls, usage: Usage) -> int:
        explicit_value = cls._first_positive_usage_value(usage, ("cache_read_input_tokens", "_cache_read_input_tokens"))
        if explicit_value > 0:
            return explicit_value
        return cls._first_positive_prompt_tokens_detail_value(usage, ("cached_tokens",))

    @classmethod
    def _get_cache_creation_input_tokens(cls, usage: Usage) -> int:
        explicit_value: Final = cls._first_positive_usage_value(
            usage, ("cache_creation_input_tokens", "_cache_creation_input_tokens")
        )
        if explicit_value > 0:
            return explicit_value
        return cls._first_positive_prompt_tokens_detail_value(usage, ("cache_creation_tokens", "cache_write_tokens"))

    @classmethod
    def _get_web_search_request_count(cls, usage: Usage) -> int:
        from litellm.cost.shared.web_search_requests import get_web_search_requests_from_usage

        from_server_tool_use: Final = cls._positive_int(get_web_search_requests_from_usage(usage))
        if from_server_tool_use > 0:
            return from_server_tool_use
        return cls._first_positive_prompt_tokens_detail_value(usage, ("web_search_requests",))

    @classmethod
    def translate_openai_usage_to_anthropic_usage_delta(cls, usage: Usage) -> UsageDelta:
        cache_read_input_tokens: Final = cls._get_cache_read_input_tokens(usage)
        cache_creation_input_tokens: Final = cls._get_cache_creation_input_tokens(usage)
        web_search_requests: Final = cls._get_web_search_request_count(usage)
        input_tokens: Final = max(
            (usage.prompt_tokens or 0) - cache_read_input_tokens - cache_creation_input_tokens,
            0,
        )

        usage_delta: Final = UsageDelta(
            input_tokens=input_tokens,
            output_tokens=usage.completion_tokens or 0,
        )
        if cache_creation_input_tokens > 0:
            usage_delta["cache_creation_input_tokens"] = cache_creation_input_tokens
        if cache_read_input_tokens > 0:
            usage_delta["cache_read_input_tokens"] = cache_read_input_tokens
        if web_search_requests > 0:
            return UsageDelta(
                **usage_delta,
                server_tool_use=ServerToolUsage(web_search_requests=web_search_requests),
            )
        return usage_delta

    _translate_openai_usage_to_anthropic_usage_delta = translate_openai_usage_to_anthropic_usage_delta

    @classmethod
    def translate_openai_usage_to_anthropic_usage(cls, usage: Usage) -> AnthropicUsage:
        return cast(
            AnthropicUsage,
            cls.translate_openai_usage_to_anthropic_usage_delta(usage),
        )

    _translate_openai_usage_to_anthropic_usage = translate_openai_usage_to_anthropic_usage

    def translate_openai_response_to_anthropic(
        self,
        response: ModelResponse,
        tool_name_mapping: dict[str, str] | None = None,
        polyfill_result: PolyfillResult | None = None,
    ) -> AnthropicMessagesResponse:
        """
        Translate OpenAI response to Anthropic format.

        Args:
            response: The OpenAI ModelResponse
            tool_name_mapping: Optional mapping of truncated tool names to original names.
                              Used to restore original names for tools that exceeded
                              OpenAI's 64-char limit.
            polyfill_result: PolyfillResult from context_management polyfill.
        """
        ## translate content block
        anthropic_content: Final = self._translate_openai_content_to_anthropic(
            choices=response.choices,
            tool_name_mapping=tool_name_mapping,
        )
        refusal_text: Final = next(
            (text for choice in response.choices if (text := refusal_reply_text(choice.message)) is not None),
            None,
        )
        claude_refusal_stop_details: Final = next(
            (
                details
                for choice in response.choices
                if (details := anthropic_refusal_stop_details(choice.message)) is not None
            ),
            None,
        )

        if polyfill_result is not None and polyfill_result.compaction_block is not None:
            anthropic_content.insert(0, polyfill_result.compaction_block)

        ## extract finish reason
        openai_finish_reason: Final = response.choices[0].finish_reason if response.choices else "stop"
        translated_finish_reason: Final = (
            "pause_turn"
            if response.choices and anthropic_stop_reason(response.choices[0].message) == "pause_turn"
            else self._translate_openai_finish_reason_to_anthropic(openai_finish_reason=openai_finish_reason)
        )
        anthropic_finish_reason: Final = (
            "compaction"
            if len(anthropic_content) == 1 and anthropic_content[0].get("type") == "compaction"
            else "refusal"
            if refusal_text is not None and translated_finish_reason != "max_tokens"
            else translated_finish_reason
        )
        # extract usage
        usage: Final = require_attributes(response, _CarriesUsage, "usage").usage
        message_usage: Final = self.translate_openai_usage_to_anthropic_usage(usage)
        polyfill_iterations: Final = polyfill_result.iterations_usage if polyfill_result is not None else None
        anthropic_usage: Final[AnthropicUsage] = (
            TypeAdapter(AnthropicUsage).validate_python(
                MappingProxyType(
                    {
                        **message_usage,
                        "iterations": (
                            *polyfill_iterations,
                            UsageIteration(
                                type="message",
                                input_tokens=message_usage.get("input_tokens", 0),
                                output_tokens=usage.completion_tokens or 0,
                            ),
                        ),
                    }
                )
            )
            if polyfill_iterations is not None
            else message_usage
        )

        translated_obj: Final = AnthropicMessagesResponse(
            id=response.id,
            type="message",
            role="assistant",
            model=response.model or "unknown-model",
            stop_sequence=None,
            usage=anthropic_usage,
            content=anthropic_content,
            stop_reason=anthropic_finish_reason,
            stop_details=(
                (claude_refusal_stop_details or refusal_stop_details(refusal_text))
                if anthropic_finish_reason == "refusal"
                else None
            ),
        )

        applied_edits: Final = polyfill_result.applied_edits_for_response() if polyfill_result else None
        if applied_edits:
            translated_obj["context_management"] = ContextManagementResponse(applied_edits=list(applied_edits))

        return translated_obj

    def translate_streaming_openai_chunk_to_anthropic_content_block(
        self, choices: list[OpenAIStreamingChoice | StreamingChoices]
    ) -> tuple[
        Literal["text", "tool_use", "thinking", "redacted_thinking"],
        "ContentBlockContentBlockDict",
    ]:
        from litellm.types.llms.anthropic import TextBlock

        for choice in choices:
            if (
                choice.delta.tool_calls is not None
                and len(choice.delta.tool_calls) > 0
                and choice.delta.tool_calls[0].function is not None
            ):
                raw_id = choice.delta.tool_calls[0].id or str(uuid.uuid4())
                tool_name = choice.delta.tool_calls[0].function.name or ""
                thought_sig = self._streamed_tool_call_signature(raw_id, choice.delta.tool_calls[0])
                tool_block: dict[str, object] = {
                    "type": "tool_use",
                    "id": _tool_use_id(raw_id),
                    "name": tool_name,
                    "input": {},
                }
                if thought_sig:
                    tool_block["provider_specific_fields"] = {
                        "signature": thought_sig,
                    }
                return "tool_use", cast("ContentBlockContentBlockDict", tool_block)
            elif (choice.delta.content is not None and len(choice.delta.content) > 0) or refusal_reply_text(
                choice.delta
            ) is not None:
                return "text", TextBlock(type="text", text="")
            elif isinstance(choice, StreamingChoices) and (thinking_blocks := _streamed_thinking_blocks(choice.delta)):
                thinking_block = thinking_blocks[0]
                if thinking_block["type"] == "redacted_thinking":
                    redacted_data = thinking_block.get("data")
                    return "redacted_thinking", ChatCompletionRedactedThinkingBlock(
                        type="redacted_thinking",
                        data=redacted_data if isinstance(redacted_data, str) else "",
                    )
                if thinking_block["type"] == "thinking":
                    thinking = thinking_block.get("thinking") or ""
                    signature = thinking_block.get("signature") or ""

                    assert isinstance(thinking, str)
                    assert isinstance(signature, str)

                    return "thinking", ChatCompletionThinkingBlock(
                        type="thinking", thinking=thinking if signature else "", signature=signature
                    )
            # OpenAI-compatible reasoning backends (e.g. vLLM/SGLang reasoning
            # parsers) populate ``reasoning_content`` without ``thinking_blocks``.
            # ``Delta`` deletes the ``thinking_blocks`` attribute when unset, so the
            # branch above is skipped entirely; open a ``thinking`` block here so the
            # matching ``thinking_delta`` stream is not emitted into a text block.
            elif isinstance(choice, StreamingChoices) and getattr(choice.delta, "reasoning_content", None):
                return "thinking", ChatCompletionThinkingBlock(type="thinking", thinking="", signature="")

        return "text", TextBlock(type="text", text="")

    _translate_streaming_openai_chunk_to_anthropic_content_block = (
        translate_streaming_openai_chunk_to_anthropic_content_block
    )

    def _translate_streaming_openai_chunk_to_anthropic(
        self, choices: list[OpenAIStreamingChoice | StreamingChoices]
    ) -> tuple[
        StreamingContentBlockDeltaType,
        ContentTextBlockDelta | ContentJsonBlockDelta | ContentThinkingBlockDelta | ContentThinkingSignatureBlockDelta,
    ]:
        text: str = ""
        reasoning_content: str = ""
        reasoning_signature: str = ""
        partial_json: str | None = None
        for choice in choices:
            if choice.delta.content is not None and len(choice.delta.content) > 0:
                text += choice.delta.content
            if choice.delta.tool_calls:
                partial_json = ""
                for tool in choice.delta.tool_calls:
                    if tool.function is not None and tool.function.arguments is not None:
                        partial_json = (partial_json or "") + tool.function.arguments
            elif isinstance(choice, StreamingChoices) and (thinking_blocks := _streamed_thinking_blocks(choice.delta)):
                for thinking_block in thinking_blocks:
                    if thinking_block["type"] == "thinking":
                        thinking = thinking_block.get("thinking") or ""
                        signature = thinking_block.get("signature") or ""

                        assert isinstance(thinking, str)
                        assert isinstance(signature, str)

                        reasoning_content += thinking
                        reasoning_signature += signature
            # Handle reasoning_content when thinking_blocks is not present
            # This handles providers like OpenRouter that return reasoning_content
            elif isinstance(choice, StreamingChoices) and hasattr(choice.delta, "reasoning_content"):
                if choice.delta.reasoning_content is not None:
                    reasoning_content += choice.delta.reasoning_content

        if partial_json is not None:
            return "input_json_delta", ContentJsonBlockDelta(type="input_json_delta", partial_json=partial_json)
        elif reasoning_signature:
            return "signature_delta", ContentThinkingSignatureBlockDelta(
                type="signature_delta", signature=reasoning_signature
            )
        elif reasoning_content:
            return "thinking_delta", ContentThinkingBlockDelta(type="thinking_delta", thinking=reasoning_content)
        else:
            refusal_text: Final = "".join(
                refusal for choice in choices if (refusal := refusal_reply_text(choice.delta)) is not None
            )
            return "text_delta", ContentTextBlockDelta(type="text_delta", text=text + refusal_text)

    def translate_streaming_openai_response_to_anthropic(
        self,
        response: ModelResponse,
        current_content_block_index: int,
        applied_edits: list[AppliedEdit] | None = None,
    ) -> ContentBlockDelta | MessageBlockDelta:
        ## base case - final chunk w/ finish reason
        if response.choices[0].finish_reason is not None:
            delta: Final = MessageDelta(
                stop_reason=self._translate_openai_finish_reason_to_anthropic(response.choices[0].finish_reason),
            )
            if getattr(response, "usage", None) is not None:
                litellm_usage_chunk: Usage | None = response.usage
            else:
                response_hidden_params: Final = get_hidden_params(response)
                litellm_usage_chunk = (
                    Usage.model_validate(response_hidden_params["usage"])
                    if response_hidden_params is not None and "usage" in response_hidden_params
                    else None
                )
            if litellm_usage_chunk is not None:
                usage_delta = self.translate_openai_usage_to_anthropic_usage_delta(litellm_usage_chunk)
            else:
                usage_delta = UsageDelta(input_tokens=0, output_tokens=0)
            message_block: Final = MessageBlockDelta(
                type="message_delta",
                delta=delta,
                usage=usage_delta,
            )
            if applied_edits:
                message_block["context_management"] = ContextManagementResponse(applied_edits=list(applied_edits))
            return message_block
        (
            type_of_content,
            content_block_delta,
        ) = self._translate_streaming_openai_chunk_to_anthropic(choices=response.choices)
        return ContentBlockDelta(
            type="content_block_delta",
            index=current_content_block_index,
            delta=content_block_delta,
        )
