"""
Handler for transforming /chat/completions api requests to litellm.responses requests
"""

import hashlib
import io
import json
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, count
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypedDict, TypeVar, Union, cast

from openai.types.responses.custom_tool_param import CustomToolParam
from openai.types.responses.response_input_param import (
    FunctionCallOutput,
    ResponseCustomToolCallOutputParam,
    ResponseCustomToolCallParam,
)
from openai.types.responses.tool_choice_allowed_param import ToolChoiceAllowedParam
from openai.types.responses.tool_choice_custom_param import ToolChoiceCustomParam
from openai.types.responses.tool_choice_function_param import ToolChoiceFunctionParam
from openai.types.responses.tool_param import FunctionToolParam
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly

import litellm
from litellm import ModelResponse
from litellm._logging import verbose_logger
from litellm.completion_extras.litellm_responses_transformation.history import (
    PHASE_FIELD,
    Phase,
    UnknownPhase,
    message_item_phase,
    output_commentary,
    output_commentary_annotations,
    output_message_text,
    persistent_reasoning_fields,
    reasoning_input_item,
    replay_fields,
    replay_items,
    requested_phase,
)
from litellm.integrations.anthropic_cache_control_hook import (
    AnthropicCacheControlHook,
    routed_model_info,
    supports_openai_prompt_cache_breakpoint,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    parse_allowed_tools_tool_choice,
    responses_allowed_tools_tool_choice,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    drops_unsupported_params,
    has_attributes,
    iter_items,
    require_attributes,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params, get_or_create_hidden_params
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    COMMENTARY_FIELDS,
    is_unrendered_block_without_text,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    prompt_cache_breakpoint_with_readable_mode,
    whole_prompt_cache_breakpoint_or_none,
    with_prompt_cache_breakpoint,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    REASONING_ORIGIN_PREFIX,
    responses_reasoning_items_from_thinking_blocks,
    thinking_blocks_from_reasoning_items,
)
from litellm.litellm_core_utils.reasoning_effort_utils import (
    requests_persistent_reasoning,
    with_persistent_reasoning_requirements,
    without_persistent_reasoning_items,
)
from litellm.litellm_core_utils.tool_fields import drop_policy, qualified_member_name
from litellm.llms.azure_ai.common_utils import AZURE_ENTRA_LITELLM_PARAM_KEYS
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.bridges.completion_transformation import (
    CompletionTransformationBridge,
)
from litellm.llms.base_llm.guardrail_translation.utils import message_commentary
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.llms.custom_httpx.stream_close import aclose_if_supported, close_if_supported
from litellm.llms.vertex_ai.responses.transformation import is_vertex_muse_model
from litellm.responses.additional_tools import additional_tools_in_input
from litellm.responses.instructions_length import with_long_instructions_in_input
from litellm.responses.litellm_completion_transformation.tool_search import is_anthropic_tool_search_chat_tool
from litellm.responses.sse_output_recovery import (
    parse_sse_json_chunk,
    record_output_item_chunk,
    record_output_text_chunk,
)
from litellm.responses.utils import (
    FillsMissingUsageCounts,
    ResponseAPILoggingUtils,
    ResponsesAPIRequestUtils,
    ignores_persistent_reasoning,
    normalize_responses_api_stream_options,
    opt_in_auto_reasoning_summary,
    responses_api_response_typed_where_valid,
)
from litellm.types.llms.openai import (
    ChatCompletionAnnotation,
    ChatCompletionReasoningItem,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolParamFunctionChunk,
    Reasoning,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from litellm.types.utils import (
    CallTypes,
    Delta,
    GenericStreamingChunk,
    LlmProviders,
    ModelResponseStream,
    StreamingChoices,
)

if TYPE_CHECKING:
    from openai.types.responses import ResponseInputImageParam, ResponseOutputItem
    from openai.types.responses.response_text_config_param import (
        ResponseTextConfigParam as ResponseText,
    )
    from pydantic import BaseModel

    from litellm import LiteLLMLoggingObj
    from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
    from litellm.types.llms.openai import (
        ALL_RESPONSES_API_TOOL_PARAMS,
        AllMessageValues,
        ChatCompletionFileObject,
        ChatCompletionImageObject,
        ChatCompletionToolReferenceObject,
        OpenAIMessageContentListBlock,
    )
    from litellm.types.utils import Choices, Message


_CHAT_COMPLETION_FIELDS: Final = frozenset((*ModelResponse.model_fields, "usage"))
_HIDDEN_RESPONSES_FIELDS: Final = frozenset(
    (
        *ResponsesAPIResponse.model_fields,
        "background",
        "completed_at",
        "conversation",
        "max_tool_calls",
        "prompt",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "top_logprobs",
    )
)


def _bridged_prompt_cache_breakpoint(marker: object, drop_params: bool, target_trims_breakpoints: bool) -> object:
    if target_trims_breakpoints:
        return prompt_cache_breakpoint_with_readable_mode(marker, drop_params)
    return whole_prompt_cache_breakpoint_or_none(marker) if drop_params else marker


def _strip_prompt_cache_breakpoint_from_content_block(value: object) -> object:
    if not isinstance(value, dict):
        return value
    content_block: Final = cast(dict[str, object], value)  # cast-ok: isinstance confirms the content block is a mapping
    return {key: item for key, item in content_block.items() if key != "prompt_cache_breakpoint"}


def _strip_prompt_cache_breakpoints_from_content(value: object) -> object:
    if isinstance(value, list):
        list_content: Final = cast(list[object], value)  # cast-ok: isinstance confirms a list of content blocks
        return [_strip_prompt_cache_breakpoint_from_content_block(item) for item in list_content]
    if isinstance(value, tuple):
        tuple_content: Final = cast(tuple[object, ...], value)  # cast-ok: isinstance confirms a tuple of content blocks
        return tuple(_strip_prompt_cache_breakpoint_from_content_block(item) for item in tuple_content)
    return _strip_prompt_cache_breakpoint_from_content_block(value)


def _strip_prompt_cache_breakpoints_from_item(value: object) -> object:
    if not isinstance(value, dict):
        return value
    input_item: Final = cast(dict[str, object], value)  # cast-ok: isinstance confirms a Responses input item mapping
    return {
        key: _strip_prompt_cache_breakpoints_from_content(item) if key in ("content", "output") else item
        for key, item in input_item.items()
        if key != "prompt_cache_breakpoint"
    }


def _strip_prompt_cache_breakpoints(input_items: list[object]) -> list[object]:
    return [_strip_prompt_cache_breakpoints_from_item(item) for item in input_items]


def _is_audio_input_part(part: object) -> bool:
    if not isinstance(part, dict):
        return False
    content_part: Final = cast(dict[str, object], part)  # cast-ok: isinstance confirms a content block mapping
    return content_part.get("type") == "input_audio"


def _breakpoint_of(part: object) -> object:
    if not isinstance(part, dict):
        return None
    content_part: Final = cast(dict[str, object], part)  # cast-ok: isinstance confirms a content block mapping
    return content_part.get("prompt_cache_breakpoint")


def _pending_audio_breakpoint(pending: object, part: object) -> object:
    if not _is_audio_input_part(part):
        return None
    return pending if pending is not None else _breakpoint_of(part)


def _carried_breakpoints(content: Sequence[object]) -> tuple[object, ...]:
    seeded_from_the_end: Final = chain((None,), reversed(content))
    pending_after_each: Final = tuple(accumulate(seeded_from_the_end, _pending_audio_breakpoint))
    return tuple(reversed(pending_after_each[:-1]))


def _with_carried_breakpoint(part: object, marker: object) -> object:
    if marker is None or not isinstance(part, dict) or _breakpoint_of(part) is not None:
        return part
    kept_part: Final = cast(dict[str, object], part)  # cast-ok: isinstance confirms a content block mapping
    return {**kept_part, "prompt_cache_breakpoint": marker}


def _without_audio_input_parts_in_content(value: object) -> object:
    if not isinstance(value, list):
        return value
    content: Final = cast(list[object], value)  # cast-ok: isinstance confirms a list of content blocks
    if not any(_is_audio_input_part(part) for part in content):
        return value
    return [
        _with_carried_breakpoint(part, marker)
        for part, marker in zip(content, _carried_breakpoints(content))
        if not _is_audio_input_part(part)
    ]


def _without_audio_input_parts_in_item(value: object) -> object:
    if not isinstance(value, dict):
        return value
    input_item: Final = cast(dict[str, object], value)  # cast-ok: isinstance confirms a Responses input item mapping
    return {
        key: _without_audio_input_parts_in_content(item) if key in ("content", "output") else item
        for key, item in input_item.items()
    }


def _without_audio_input_parts(input_items: list[object]) -> list[object]:
    return [_without_audio_input_parts_in_item(item) for item in input_items]


def _effort_with_requested_summary(nested_effort: object, top_level_effort: object) -> object:
    match top_level_effort, nested_effort:
        case {"summary": str() as summary}, str() as effort:
            return {"effort": effort, "summary": summary}
        case {"summary": str() as summary}, Mapping() as reasoning if "summary" not in reasoning:
            return {**reasoning, "summary": summary}
        case _:
            return nested_effort


_CHAT_PARAMS_RENAMED_BY_THE_BRIDGE: Final = frozenset(
    {"max_completion_tokens", "max_tokens", "reasoning_effort", "verbosity"}
)
_LIFTED_EXTRA_BODY_PARAMS: Final = _CHAT_PARAMS_RENAMED_BY_THE_BRIDGE.union(
    ResponsesAPIOptionalRequestParams.__annotations__
)
_RESERVED_EXTRA_BODY_PARAMS: Final = frozenset({"conversation", "input", "model"})
_AZURE_PROVIDERS: Final = frozenset({"azure", "azure_ai"})
_AZURE_AUTH_EXTRA_BODY_PARAMS: Final = AZURE_ENTRA_LITELLM_PARAM_KEYS | frozenset({"azure_ad_token_provider"})
_REASONING_PARAMS: Final = frozenset({"reasoning", "reasoning_effort"})


def _extra_body_params_to_lift(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    extra_body: Final = as_str_mapping(optional_params.get("extra_body")) or {}
    top_level_effort: Final = optional_params.get("reasoning_effort")
    return {
        key: _effort_with_requested_summary(value, top_level_effort) if key == "reasoning_effort" else value
        for key, value in extra_body.items()
        if key in _LIFTED_EXTRA_BODY_PARAMS
    }


def _text_fields(key: str, value: object) -> Mapping[str, object] | None:
    match key:
        case "verbosity":
            return MappingProxyType({"verbosity": value})
        case "text":
            return as_str_mapping(value)
        case _:
            return None


def _null_reasoning_replaces_persistent_effort(optional_params: Mapping[str, object]) -> bool:
    return (
        "reasoning" in optional_params
        and optional_params["reasoning"] is None
        and requests_persistent_reasoning(optional_params.get("reasoning_effort"))
    )


def _last_reasoning_param(optional_params: Mapping[str, object]) -> tuple[str, object] | None:
    reasoning_params: Final = tuple(
        (key, value) for key, value in optional_params.items() if key in _REASONING_PARAMS and value is not None
    )
    return reasoning_params[-1] if reasoning_params else None


_VERTEX_CREDENTIAL_PARAMS: Final = MappingProxyType(
    {
        "vertex_project": ("vertex_project", "vertex_ai_project"),
        "vertex_location": ("vertex_location", "vertex_ai_location"),
        "vertex_credentials": ("vertex_credentials", "vertex_ai_credentials"),
    }
)


def _first_non_empty(params: Mapping[str, object], names: tuple[str, ...]) -> object:
    return next((params[name] for name in names if params.get(name)), None)


def _vertex_credential_params(
    model: str, custom_llm_provider: str | None, optional_params: Mapping[str, object]
) -> Mapping[str, object]:
    if custom_llm_provider != LlmProviders.VERTEX_AI.value or not is_vertex_muse_model(model):
        return {}
    found: Final = {
        name: _first_non_empty(optional_params, aliases) for name, aliases in _VERTEX_CREDENTIAL_PARAMS.items()
    }
    return {name: value for name, value in found.items() if value is not None}


def _served_provider(litellm_params: Mapping[str, object]) -> str | None:
    custom_llm_provider: Final = litellm_params.get("custom_llm_provider")
    return custom_llm_provider if isinstance(custom_llm_provider, str) else None


def _is_a_bedrock_turn_of_reasoning_alone(
    status: object, output_items: Sequence[object], litellm_params: Mapping[str, object]
) -> bool:
    """Bedrock's OpenAI models can finish a turn with reasoning and no answer, which Converse returns as an
    empty message, so the bridge returns the same instead of failing a request Converse serves."""
    return (
        _served_provider(litellm_params) == "bedrock"
        and status == "completed"
        and len(_reasoning_items_from_output_items(output_items)) == len(output_items)
    )


_HISTORY_REPLAY_PROVIDERS: Final = frozenset({"openai", "azure"})
_SYSTEM_INPUT_PROVIDERS: Final = frozenset({"openai", "azure", "azure_ai", "bedrock_mantle"})
_PREVIOUS_RESPONSE_ID_UNSUPPORTED: Final = (
    "`previous_response_id` is only supported on the Responses API (`/v1/responses`). Continue the stored "
    "response there, or send the earlier turns in `messages`."
)


def replays_responses_history(provider: str | None) -> bool:
    return provider in _HISTORY_REPLAY_PROVIDERS


def _supports_audio_input(model: str, litellm_params: Mapping[str, object]) -> bool:
    provider: Final = _served_provider(litellm_params)
    base_model: Final = litellm_params.get("base_model")
    return litellm.supports_audio_input(model=model, custom_llm_provider=provider) or (
        isinstance(base_model, str)
        and bool(base_model)
        and litellm.supports_audio_input(model=base_model, custom_llm_provider=provider)
    )


class _PromptCacheRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    prompt_cache_options: object = None


def _reads_prompt_cache_breakpoints(
    model: str, litellm_params: Mapping[str, object], prompt_cache_options: object
) -> bool:
    provider: Final = _served_provider(litellm_params)
    api_base: Final = litellm_params.get("api_base") or litellm_params.get("base_url")
    base_model: Final = litellm_params.get("base_model")
    model_info: Final = routed_model_info(litellm_params.get("model_info"))
    named_models: Final = (model, base_model) if isinstance(base_model, str) and base_model else (model,)
    return any(
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            name, provider, api_base, prompt_cache_options, model_info
        )
        for name in named_models
    )


_PROVIDERS_CACHING_WITHOUT_BREAKPOINTS: Final = frozenset({LlmProviders.BEDROCK_MANTLE.value})


def _mention_json(items: Sequence[object]) -> bool:
    """Whether the text of these Responses input messages holds the word json_object requires."""
    contents: Final = [mapping.get("content") for item in items if (mapping := as_str_mapping(item)) is not None]
    parts: Final = list(chain.from_iterable(as_object_list(content) or [content] for content in contents))
    texts: Final = [part if isinstance(part, str) else (as_str_mapping(part) or {}).get("text") for part in parts]
    return any(isinstance(text, str) and "json" in text.lower() for text in texts)


def _is_system(message: Mapping[str, object]) -> bool:
    return message.get("role") == "system"


def _text_only(content: object) -> str | None:
    blocks: Final = as_object_list(content)
    if blocks is None:
        return None
    texts: Final = [
        text
        for block in blocks
        if (mapping := as_str_mapping(block)) is not None
        and mapping.get("type") == "text"
        and isinstance(text := mapping.get("text"), str)
    ]
    return "\n".join(texts) if len(texts) == len(blocks) else None


def _leading_system_text_as_strings(messages: Sequence["AllMessageValues"]) -> Sequence["AllMessageValues"]:
    """The messages with each leading system message made of text blocks carrying that text as a string,
    since only string system content is sent as ``instructions``."""
    leading_system_count: Final = next(
        (index for index, message in enumerate(messages) if not _is_system(message)), len(messages)
    )
    return [
        *(_system_text_as_string(message) for message in messages[:leading_system_count]),
        *messages[leading_system_count:],
    ]


def _system_text_as_string(message: "AllMessageValues") -> "AllMessageValues":
    fields: Final = as_str_mapping(message)
    text: Final = _text_only(fields.get("content")) if fields is not None else None
    if fields is None or text is None:
        return message
    return cast("AllMessageValues", {**fields, "content": text})  # cast-ok: same message with string content


def _is_system_string(message: Mapping[str, object]) -> bool:
    return _is_system(message) and isinstance(message.get("content", ""), str)


def _drops_audio_input(model: str, litellm_params: Mapping[str, object]) -> bool:
    if not (litellm_params.get("drop_params") or litellm.drop_params):
        return False
    return not _supports_audio_input(model, litellm_params)


def responses_provider_metadata(response_fields: Mapping[str, object] | None) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: value
            for key, value in (response_fields.items() if response_fields else ())
            if value is not None and key not in _CHAT_COMPLETION_FIELDS and key not in _HIDDEN_RESPONSES_FIELDS
        }
    )


def _upstream_response_id(response_id: str | None) -> str | None:
    if response_id is None:
        return None
    return ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(response_id)


class _ReasoningSummaryText(TypedDict):
    type: str
    text: str


class _ReasoningText(TypedDict):
    type: ReadOnly[Literal["reasoning_text"]]
    text: ReadOnly[str]


class _BuiltReasoningItem(TypedDict):
    type: Literal["reasoning"]
    id: str
    encrypted_content: str | None
    summary: Sequence[_ReasoningSummaryText]
    content: ReadOnly[NotRequired[Sequence[_ReasoningText]]]


def _reasoning_part_text(part: object) -> str | None:
    mapping: Final = as_str_mapping(part)
    text: Final[object] = mapping.get("text") if mapping is not None else getattr(part, "text", None)
    return text if isinstance(text, str) and text else None


_REASONING_PARTS: Final = TypeAdapter(tuple[object, ...])


def _reasoning_text_parts(content_raw: object) -> tuple[_ReasoningText, ...]:
    if not isinstance(content_raw, (list, tuple)):
        return ()
    return tuple(
        _ReasoningText(type="reasoning_text", text=text)
        for part in _REASONING_PARTS.validate_python(content_raw)
        if (text := _reasoning_part_text(part)) is not None
    )


def serves_anthropic_messages(logging_obj: object) -> bool:
    return attribute_or_none(logging_obj, "call_type") == CallTypes.anthropic_messages.value


def _get_reasoning_items(
    msg: "AllMessageValues",
) -> list[ChatCompletionReasoningItem]:
    """Extract reasoning_items from a message dict with proper typing."""
    items: Final = msg.get("reasoning_items")
    if items:
        return items
    return []


_THINKING_PART_TYPES: Final = frozenset({"thinking", "redacted_thinking"})


def _is_thinking_part(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    return fields is not None and fields.get("type") in _THINKING_PART_TYPES and "text" not in fields


def _is_replayed_as_reasoning(part: object, role: str) -> bool:
    return role == "assistant" and _is_thinking_part(part)


def _is_reasoning_item_without_text(part: object) -> bool:
    """A Responses API reasoning item replayed in message content, which has no content part to be sent as."""
    fields: Final = as_str_mapping(part) or {}
    return fields.get("type") == "reasoning" and not fields.get("text")


def _thinking_parts_in_content(msg: object) -> tuple[object, ...]:
    content: Final = (as_str_mapping(msg) or {}).get("content")
    return tuple(part for part in as_object_list(content) or () if _is_thinking_part(part))


def _reasoning_input_items(msg: "AllMessageValues") -> list[dict[str, object]]:  # mutable-ok: API message payload
    """Reasoning input items for an assistant message.

    Stored reasoning items win because they carry an id the Responses API minted; thinking
    blocks are the fallback for turns that arrived over another API surface.
    """
    items: Final = _get_reasoning_items(msg)
    stored: Final = [_reasoning_item_to_response_input(item) for item in items]
    if stored:
        return stored
    blocks: Final = cast(  # cast-ok: untyped client json
        "Iterable[ChatCompletionThinkingBlock]", msg.get("thinking_blocks") or ()
    )
    parts: Final = cast(  # cast-ok: untyped client json
        "Iterable[ChatCompletionThinkingBlock]", _thinking_parts_in_content(msg)
    )
    replayed: Final = responses_reasoning_items_from_thinking_blocks(
        blocks
    ) or responses_reasoning_items_from_thinking_blocks(parts)
    return [dict(item) for item in replayed]


def _build_reasoning_item(
    item_id: str,
    encrypted_content: str | None,
    summary_raw: Iterable[object] | None,
    content_raw: object = None,
) -> _BuiltReasoningItem:
    """Build a ChatCompletionReasoningItem-shaped dict from raw response data.

    Handles both pydantic objects (attribute access) and plain dicts.
    """
    summary: Final[list[_ReasoningSummaryText]] = []
    for s in summary_raw or []:
        if isinstance(s, dict):
            summary.append({"type": s.get("type", "summary_text"), "text": s.get("text", "")})
        else:
            summary.append(
                {
                    "type": getattr(s, "type", "summary_text"),
                    "text": getattr(s, "text", ""),
                }
            )
    content: Final = _reasoning_text_parts(content_raw)
    built: Final[_BuiltReasoningItem] = {
        "id": item_id,
        "type": "reasoning",
        "encrypted_content": encrypted_content,
        "summary": summary,
    }
    return {**built, "content": content} if content else built


def _reasoning_item_from_output_item(item: object, *, keeps_raw_text: bool = False) -> _BuiltReasoningItem | None:
    from openai.types.responses import ResponseReasoningItem

    if isinstance(item, ResponseReasoningItem):
        return _build_reasoning_item(
            item_id=item.id,
            encrypted_content=getattr(item, "encrypted_content", None),
            summary_raw=item.summary,
            content_raw=item.content if keeps_raw_text else None,
        )
    content_raw: Final = (as_str_mapping(item) or {}).get("content") if keeps_raw_text else None
    if isinstance(item, dict) and item.get("type") == "reasoning":
        return _build_reasoning_item(
            item_id=item.get("id", ""),
            encrypted_content=item.get("encrypted_content"),
            summary_raw=item.get("summary"),
            content_raw=content_raw,
        )
    return None


def _reasoning_items_from_output_items(
    output_items: Sequence[object], *, keeps_raw_text: bool = False
) -> tuple[_BuiltReasoningItem, ...]:
    return tuple(
        reasoning_item
        for reasoning_item in (
            _reasoning_item_from_output_item(item, keeps_raw_text=keeps_raw_text) for item in output_items
        )
        if reasoning_item is not None
    )


_REASONING_ORIGIN_PREFIX: Final = REASONING_ORIGIN_PREFIX


@dataclass(frozen=True, slots=True)
class ReasoningReplayTarget:
    origin: str | None


def reasoning_origin_for(provider: str | None, model: str) -> str | None:
    if provider != "bedrock":
        return None
    from litellm.llms.bedrock.common_utils import get_bedrock_base_model

    return f"{_REASONING_ORIGIN_PREFIX}bedrock/{get_bedrock_base_model(model)}:"


def _tool_reference_as_text(part: object) -> object:
    match part:
        case {"type": "tool_reference", "tool_name": str() as tool_name}:
            return {"type": "text", "text": tool_name}
        case _:
            return part


def _tool_message_with_tool_references_as_text(msg: Mapping[str, object]) -> Mapping[str, object]:
    content: Final = msg.get("content")
    if msg.get("role") != "tool" or not isinstance(content, list):
        return msg
    parts: Final = cast("list[object]", content)  # cast-ok: isinstance leaves the part type unknown
    return {**msg, "content": [_tool_reference_as_text(part) for part in parts]}


def _tool_references_as_text(messages: Sequence["AllMessageValues"]) -> tuple["AllMessageValues", ...]:
    return cast(  # cast-ok: each message keeps its fields, and only tool content parts change
        'tuple["AllMessageValues", ...]', tuple(_tool_message_with_tool_references_as_text(msg) for msg in messages)
    )


def _with_reasoning_origin(output_items: Sequence[object], origin: str | None) -> Sequence[object]:
    if origin is None:
        return output_items
    return tuple(_reasoning_output_item_with_origin(item, origin) for item in output_items)


def _reasoning_output_item_with_origin(item: object, origin: str) -> object:
    from openai.types.responses import ResponseReasoningItem

    if isinstance(item, ResponseReasoningItem):
        return (
            item.model_copy(update={"encrypted_content": f"{origin}{item.encrypted_content}"})
            if item.encrypted_content
            else item
        )
    if not isinstance(item, dict):
        return item
    fields: Final = cast(dict[str, object], item)  # cast-ok: provider JSON item, keys forwarded verbatim
    encrypted_content: Final = fields.get("encrypted_content")
    if fields.get("type") != "reasoning" or not isinstance(encrypted_content, str) or not encrypted_content:
        return fields
    return {**fields, "encrypted_content": f"{origin}{encrypted_content}"}


def _replayable_reasoning_item(
    item: Mapping[str, object], target: ReasoningReplayTarget
) -> Mapping[str, object] | None:
    encrypted_content: Final = item.get("encrypted_content")
    if not isinstance(encrypted_content, str) or not encrypted_content:
        return item
    if target.origin is None:
        return None if encrypted_content.startswith(_REASONING_ORIGIN_PREFIX) else item
    if not encrypted_content.startswith(target.origin):
        return None
    return {**item, "encrypted_content": encrypted_content.removeprefix(target.origin)}


def _replayable_items(
    items: Sequence[Mapping[str, object]], target: ReasoningReplayTarget | None
) -> Sequence[Mapping[str, object]]:
    if target is None:
        return items
    return tuple(kept for item in items if (kept := _replayable_reasoning_item(item, target)) is not None)


_TOOL_SEARCH_ITEM_TYPES: Final = frozenset({"tool_search_call", "tool_search_output"})
_TOOL_SEARCH_REPLAY_ITEM_TYPES: Final = frozenset({"reasoning", *_TOOL_SEARCH_ITEM_TYPES})
_TOOL_SEARCH_ITEMS_KEY: Final = "tool_search_items"


_DECODED_JSON: Final = TypeAdapter(object)


def _json_field(value: object, key: str) -> object:
    return cast(Mapping[str, object], value).get(key) if isinstance(value, dict) else None  # cast-ok: untyped JSON


def _tool_search_replay_item(item: object) -> Mapping[str, object] | None:
    raw: Final[object] = item.model_dump(exclude_unset=True) if isinstance(item, BaseModel) else item
    if not isinstance(raw, dict):
        return None
    fields: Final = cast(dict[str, object], raw)  # cast-ok: provider JSON item, keys forwarded verbatim
    if fields.get("type") not in _TOOL_SEARCH_REPLAY_ITEM_TYPES:
        return None
    return {key: value for key, value in fields.items() if value is not None}


def _tool_search_items_from_output_items(output_items: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(output_items, list):
        return ()
    entries: Final = cast(Sequence[object], output_items)  # cast-ok: each entry is re-validated
    items: Final = tuple(item for item in (_tool_search_replay_item(entry) for entry in entries) if item is not None)
    last_search: Final = max(
        (index for index, item in enumerate(items) if item.get("type") in _TOOL_SEARCH_ITEM_TYPES), default=-1
    )
    return items[: last_search + 1]


def _tool_search_provider_fields(
    items: Sequence[Mapping[str, object]],
) -> dict[str, object] | None:  # mutable-ok: Message.provider_specific_fields is typed as a dict
    return {_TOOL_SEARCH_ITEMS_KEY: [dict(item) for item in items]} if items else None


def _tool_search_input_items(msg: object) -> tuple[Mapping[str, object], ...]:
    return _tool_search_items_from_output_items(
        _json_field(_json_field(msg, "provider_specific_fields"), _TOOL_SEARCH_ITEMS_KEY)
    )


def carries_tool_search_items(provider_specific_fields: object) -> bool:
    return bool(_json_field(provider_specific_fields, _TOOL_SEARCH_ITEMS_KEY))


def _tool_definition_name(tool: object) -> tuple[str, ...]:
    name: Final = _json_field(tool, "server_label" if _json_field(tool, "type") == "mcp" else "name")
    return (name,) if isinstance(name, str) else ()


def _namespace_members(tool: object) -> Sequence[object]:
    members: Final = _json_field(tool, "tools")
    if _json_field(tool, "type") != "namespace" or not isinstance(members, list):
        return (tool,)
    return cast(Sequence[object], members)  # cast-ok: untyped JSON, each member re-checked


def _loaded_tools(item: Mapping[str, object]) -> Sequence[object]:
    tools: Final = item.get("tools")
    if item.get("type") != "tool_search_output" or not isinstance(tools, list):
        return ()
    return cast(Sequence[object], tools)  # cast-ok: untyped JSON, each tool re-checked


def _json_list(value: object) -> Sequence[object] | None:
    return cast(Sequence[object], value) if isinstance(value, list) else None  # cast-ok: untyped JSON


def _message_loaded_tools(message: object) -> Iterator[object]:
    loaded: Final = chain.from_iterable(_loaded_tools(item) for item in _tool_search_input_items(message))
    return chain.from_iterable(_namespace_members(tool) for tool in loaded)


def replayed_tool_search_tools(request: object) -> tuple[object, ...]:
    messages: Final = _json_list(_json_field(request, "messages")) or ()
    return tuple(chain.from_iterable(_message_loaded_tools(message) for message in messages))


def replayed_tool_search_tool_names(request: object) -> tuple[str, ...]:
    return tuple(chain.from_iterable(_tool_definition_name(tool) for tool in replayed_tool_search_tools(request)))


def _top_level_namespaces(request: object) -> Iterator[object]:
    tools: Final = _json_list(_json_field(request, "tools")) or ()
    return (tool for tool in tools if _json_field(tool, "type") == "namespace")


def _member_and_qualified_names(tool: object) -> tuple[str, ...]:
    names: Final = tuple(chain.from_iterable(_tool_definition_name(member) for member in _namespace_members(tool)))
    namespace: Final = _json_field(tool, "name") if _json_field(tool, "type") == "namespace" else None
    qualified: Final = (
        tuple(qualified_member_name(namespace, name) for name in names) if isinstance(namespace, str) else ()
    )
    return (*names, *qualified)


def nested_tool_member_names(request: object) -> tuple[str, ...]:
    tools: Final = (*_top_level_namespaces(request), *additional_tools_in_input(_json_field(request, "input")))
    return tuple(chain.from_iterable(_member_and_qualified_names(tool) for tool in tools))


def _loads_any_tool(message: object, names: frozenset[str]) -> bool:
    loaded_names: Final = chain.from_iterable(_tool_definition_name(tool) for tool in _message_loaded_tools(message))
    return any(name in names for name in loaded_names)


def _without_tool_search_items(message: object) -> object:
    fields: Final = _json_field(message, "provider_specific_fields")
    if not isinstance(fields, dict):
        return message
    kept: Final = {
        key: value
        for key, value in cast(Mapping[str, object], fields).items()  # cast-ok: untyped JSON
        if key != _TOOL_SEARCH_ITEMS_KEY
    }
    return {**cast(Mapping[str, object], message), "provider_specific_fields": kept}  # cast-ok: dict checked above


def without_tool_search_items_loading(
    request: object, names: frozenset[str]
) -> list[object] | None:  # mutable-ok: request messages stay a list for every downstream handler
    messages: Final = _json_list(_json_field(request, "messages"))
    if messages is None:
        return None
    return [_without_tool_search_items(message) if _loads_any_tool(message, names) else message for message in messages]


def _effective_tools(request: object) -> Sequence[object]:
    override: Final = _json_list(_json_field(_json_field(request, "extra_body"), "tools"))
    return override if override is not None else (_json_list(_json_field(request, "tools")) or ())


def _requests_tool_search(request: object) -> bool:
    return any(_json_field(tool, "type") == "tool_search" for tool in _effective_tools(request))


def _reasoning_ids(items: Sequence[Mapping[str, object]]) -> frozenset[str]:
    ids: Final = (item.get("id") for item in items if item.get("type") == "reasoning")
    return frozenset(item_id for item_id in ids if isinstance(item_id, str))


def _note_input_items(msg: "AllMessageValues", replay_openai_history: bool) -> tuple[Mapping[str, object], ...]:
    note: Final = message_commentary(msg)
    if note is None:
        return ()
    phase: Final[Mapping[str, object]] = {PHASE_FIELD: "commentary"} if replay_openai_history else {}
    return ({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note}], **phase},)


def _assistant_replay_items(
    msg: "AllMessageValues",
    replay_tool_search: bool,
    replay_to: ReasoningReplayTarget | None,
    replay_openai_history: bool,
) -> tuple[Mapping[str, object], ...]:
    stored_search: Final = _tool_search_input_items(msg) if replay_tool_search else ()
    searched: Final = (
        stored_search
        if replay_to is None
        else tuple(kept for item in stored_search if (kept := _replayable_reasoning_item(item, replay_to)) is not None)
    )
    searched_reasoning_ids: Final = _reasoning_ids(stored_search)
    reasoning: Final = (item for item in _reasoning_input_items(msg) if item.get("id") not in searched_reasoning_ids)
    replayable: Final = (
        reasoning
        if replay_to is None
        else (kept for item in reasoning if (kept := _replayable_reasoning_item(item, replay_to)) is not None)
    )
    return (*searched, *replayable, *_note_input_items(msg, replay_openai_history))


def _as_chat_reasoning_items(
    reasoning_items: Sequence[_BuiltReasoningItem | ChatCompletionReasoningItem],
) -> list[ChatCompletionReasoningItem] | None:
    if not reasoning_items:
        return None
    return cast(list[ChatCompletionReasoningItem], list(reasoning_items))


def _with_stream_block_index(
    block: Mapping[str, object],
    index: int,
    summary_streamed: bool,
) -> ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock:
    if block.get("type") == "redacted_thinking":
        data: Final = block.get("data")
        return ChatCompletionRedactedThinkingBlock(
            type="redacted_thinking",
            data=data if isinstance(data, str) else "",
            index=index,
        )
    thinking: Final = block.get("thinking")
    signature: Final = block.get("signature")
    return ChatCompletionThinkingBlock(
        type="thinking",
        thinking=thinking if isinstance(thinking, str) and not summary_streamed else "",
        signature=signature if isinstance(signature, str) else None,
        index=index,
    )


class _StreamEvent(Protocol):
    def get(self, key: str, /) -> object: ...


def _stream_output_index(chunk: _StreamEvent) -> int | None:
    output_index: Final = chunk.get("output_index")
    return output_index if isinstance(output_index, int) and not isinstance(output_index, bool) else None


def _completed_commentary_annotations(chunk: _StreamEvent) -> tuple[Mapping[str, object], ...]:
    response: Final = as_str_mapping(chunk.get("response")) or {}
    return output_commentary_annotations(as_object_list(response.get("output")) or ())


def _stream_content_index(chunk: _StreamEvent) -> int:
    content_index: Final = chunk.get("content_index")
    return content_index if isinstance(content_index, int) and not isinstance(content_index, bool) else 0


_CONTENT_PART_TEXT_EVENTS: Final = (
    ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA.value,
    ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED.value,
)
_TOOL_CALL_ITEM_TYPES: Final = ("function_call", "custom_tool_call")
_TOOL_ARGUMENTS_DELTA_EVENTS: Final = (
    ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA.value,
    ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA.value,
)
_USAGE_BEARING_EVENT_TYPES: Final = ("response.completed", "response.incomplete")


_STREAM_ITEM: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _tool_item_arguments(raw_item: object) -> str | None:
    try:
        item: Final = _STREAM_ITEM.validate_python(raw_item)
    except ValidationError:
        return None
    if item.get("type") not in _TOOL_CALL_ITEM_TYPES:
        return None
    arguments: Final = item.get("input") if item.get("type") == "custom_tool_call" else item.get("arguments")
    return arguments if isinstance(arguments, str) and arguments else None


def _starts_streaming_tool_arguments(chunk: _StreamEvent) -> bool:
    event_type: Final = _responses_event_type(chunk)
    if event_type in _TOOL_ARGUMENTS_DELTA_EVENTS:
        return bool(chunk.get("delta"))
    if event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED.value:
        return bool(_tool_item_arguments(chunk.get("item")) or chunk.get("arguments"))
    return False


def _complete_tool_arguments(chunk: _StreamEvent) -> str | None:
    event_type: Final = _responses_event_type(chunk)
    if event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE.value:
        return _tool_item_arguments(chunk.get("item"))
    if event_type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE.value:
        arguments: Final = chunk.get("arguments")
        return arguments if isinstance(arguments, str) and arguments else None
    if event_type == ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DONE.value:
        tool_input: Final = chunk.get("input")
        return tool_input if isinstance(tool_input, str) and tool_input else None
    return None


def _tool_arguments_stream_chunk(arguments: str, tool_call_index: int) -> "ModelResponseStream":
    from litellm.types.utils import ChatCompletionToolCallChunk, Delta, ModelResponseStream, StreamingChoices

    return ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    tool_calls=[
                        ChatCompletionToolCallChunk(
                            id=None,
                            index=tool_call_index,
                            type="function",
                            function=ChatCompletionToolCallFunctionChunk(name=None, arguments=arguments),
                        )
                    ]
                ),
                finish_reason=None,
            )
        ]
    )


def _reasoning_done_thinking_blocks(
    item: Mapping[str, object],
    output_index: int | None,
    summary_streamed: bool,
) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
    index: Final = output_index if output_index is not None else 0
    return tuple(
        _with_stream_block_index(block, index, summary_streamed)
        for block in thinking_blocks_from_reasoning_items((item,))
    )


def _reasoning_done_stream_chunk(
    chunk: _StreamEvent,
    summary_streamed_outputs: frozenset[int | None],
    reasoning_origin: str | None = None,
) -> ModelResponseStream | None:
    event_type: Final = chunk.get("type")
    event_name: Final = (
        event_type.value
        if isinstance(event_type, ResponsesAPIStreamEvents)
        else event_type
        if isinstance(event_type, str)
        else None
    )
    if event_name != ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE:
        return None
    untagged_item: Final = as_str_mapping(chunk.get("item"))
    if untagged_item is None or untagged_item.get("type") != "reasoning":
        return None
    item: Final = (
        untagged_item
        if reasoning_origin is None
        else as_str_mapping(_reasoning_output_item_with_origin(dict(untagged_item), reasoning_origin)) or untagged_item
    )
    output_index: Final = _stream_output_index(chunk)
    signed_blocks: Final = _reasoning_done_thinking_blocks(item, output_index, output_index in summary_streamed_outputs)
    if not signed_blocks:
        return None
    return ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(thinking_blocks=list(signed_blocks)),
                finish_reason=None,
            )
        ]
    )


def _shift_annotation(annotation: Mapping[str, object], offset: int) -> ChatCompletionAnnotation:
    shifted: Final = {
        key: value + offset if key in ("start_index", "end_index") and isinstance(value, int) else value
        for key, value in annotation.items()
    }
    return cast(ChatCompletionAnnotation, shifted)


def _message_annotations(message: "Message") -> Sequence[ChatCompletionAnnotation]:
    annotations: Sequence[ChatCompletionAnnotation] | None = getattr(message, "annotations", None)
    return annotations or ()


def _message_reasoning_content(message: "Message") -> str | None:
    reasoning_content: str | None = getattr(message, "reasoning_content", None)
    return reasoning_content


def _message_reasoning_items(message: "Message") -> Sequence[ChatCompletionReasoningItem]:
    reasoning_items: Sequence[ChatCompletionReasoningItem] | None = getattr(message, "reasoning_items", None)
    return reasoning_items or ()


def _shifted_annotations(messages: Sequence["Message"], offsets: Sequence[int]) -> Iterator[ChatCompletionAnnotation]:
    for message, offset in zip(messages, offsets):
        for annotation in _message_annotations(message):
            yield _shift_annotation(annotation, offset)


def _fold_choices_into_one(
    choices: Sequence["Choices"],
    tool_calls: Sequence[Mapping[str, object]],
    trailing_reasoning_content: str | None,
    trailing_reasoning_items: Sequence[_BuiltReasoningItem],
    tool_search_items: Sequence[Mapping[str, object]],
    output_items: Sequence[object],
    structured_output: bool = False,
) -> "Choices":
    """Clients that only read choices[0] must still see every text and tool call.

    Under a structured ``response_format`` each answer item is a complete document, so ``content``
    is the first one, and progress notes before it still go to ``commentary``.
    """
    from litellm.types.utils import Choices, Message

    messages: Final = tuple(choice.message for choice in choices)
    answers: Final = tuple(m for m in messages if m.content and requested_phase(m) != "commentary")
    content_messages: Final = (
        answers[:1]
        if structured_output and answers
        else tuple(m for m in messages if requested_phase(m) != "commentary")
        if answers
        else messages
    )
    texts: Final = tuple(str(message.content or "") for message in content_messages)
    visible_indices: Final = tuple(index for index, text in enumerate(texts) if text)
    paragraph_starts: Final = frozenset(
        index
        for previous, index in zip(visible_indices, visible_indices[1:])
        if requested_phase(content_messages[index]) == "commentary"
        and (content_messages[index].provider_specific_fields or {}).get("responses_output_index")
        != (content_messages[previous].provider_specific_fields or {}).get("responses_output_index")
    )
    separators: Final = tuple("\n\n" if index in paragraph_starts else "" for index in range(len(texts)))
    ends: Final = tuple(accumulate(len(separator) + len(text) for separator, text in zip(separators, texts)))
    offsets: Final = tuple(end - len(text) for end, text in zip(ends, texts))
    commentary: Final = output_commentary(output_items)
    annotations: Final = tuple(_shifted_annotations(content_messages, offsets))
    commentary_annotations: Final = output_commentary_annotations(output_items) if commentary else ()
    reasoning_contents: Final = (*(_message_reasoning_content(m) for m in messages), trailing_reasoning_content)
    reasoning_items: Final = (
        *chain.from_iterable(_message_reasoning_items(m) for m in messages),
        *trailing_reasoning_items,
    )
    return Choices(
        message=Message(
            role=messages[0].role if messages else "assistant",
            content="".join(separator + text for separator, text in zip(separators, texts)) if messages else None,
            annotations=list(annotations) or None,
            tool_calls=list(tool_calls) or None,
            reasoning_content=" ".join(value for value in reasoning_contents if value) or None,
            reasoning_items=_as_chat_reasoning_items(reasoning_items),
            provider_specific_fields={
                **(_tool_search_provider_fields(tool_search_items) or {}),
                **({"commentary": commentary} if commentary else {}),
                **({"commentary_annotations": list(commentary_annotations)} if commentary_annotations else {}),
            }
            or None,
        ),
        finish_reason="tool_calls" if tool_calls else "stop",
        index=0,
    )


def _with_replay_fields(
    choice: "Choices", output_items: Sequence[object], *, completed: bool, structured_output: bool
) -> "Choices":
    carried: Final = {**(choice.message.provider_specific_fields or {}), **persistent_reasoning_fields(output_items)}
    carrying: Final = choice.message.model_copy(update={"provider_specific_fields": carried or None})
    fields: Final = {
        **carried,
        **replay_fields(output_items, carrying, completed=completed, first_message_only=structured_output),
    }
    message: Final = choice.message.model_copy(update={"provider_specific_fields": fields or None})
    return choice.model_copy(update={"message": message})


_STREAMED_OUTPUT_ITEMS: Final[TypeAdapter[tuple[Mapping[str, object], ...]]] = TypeAdapter(
    tuple[Mapping[str, object], ...]
)


def completed_stream_history(
    output_payload: object,
    tool_search_fields: Mapping[str, object] | None,
    *,
    completed: bool,
    structured_output: bool,
    notes_in_content: bool,
) -> dict[str, object] | None:  # mutable-ok: Delta.provider_specific_fields is typed as a dict
    items: Final = _STREAMED_OUTPUT_ITEMS.validate_python(output_payload)
    commentary: Final = "" if notes_in_content else output_commentary(items)
    annotations: Final = output_commentary_annotations(items) if commentary else ()
    provider_fields: Final = {
        **(tool_search_fields or {}),
        **persistent_reasoning_fields(items),
        **({"commentary": commentary} if commentary else {}),
        **({"commentary_annotations": list(annotations)} if annotations else {}),
    }
    calls: Final = tuple(item for item in items if item.get("type") in ("function_call", "custom_tool_call"))
    streamed_message: Final = {
        "role": "assistant",
        "content": output_message_text(items, first_message_only=structured_output, notes_in_content=notes_in_content),
        "tool_calls": [tool_call_dict_from_output_item(call, index) for index, call in enumerate(calls)],
        "reasoning_items": list(_reasoning_items_from_output_items(items)),
        "provider_specific_fields": provider_fields,
    }
    fields: Final = {
        **provider_fields,
        **replay_fields(items, streamed_message, completed=completed, first_message_only=structured_output),
    }
    return fields or None


def _assistant_phase_field(msg: object, replay_openai_history: bool, drop_params: bool) -> Mapping[str, object]:
    match requested_phase(msg) if replay_openai_history else None:
        case None:
            return {}
        case UnknownPhase(value=value) if drop_params:
            verbose_logger.debug("Chat provider: dropping assistant phase=%r under drop_params", value)
            return {}
        case UnknownPhase(value=value):
            raise litellm.UnsupportedParamsError(
                message=f"phase must be 'commentary' or 'final_answer', got {value!r}. "
                "To drop it, set `litellm.drop_params=True` or pass `drop_params=True`."
            )
        case phase:
            return {PHASE_FIELD: phase}


_UNFINISHED_RUN_STATUSES: Final = frozenset({"queued", "in_progress"})


def requests_background_run(params: Mapping[str, object]) -> bool:
    extra_body: Final = as_str_mapping(params.get("extra_body")) or {}
    return any(
        value is not None and value is not False for value in (params.get("background"), extra_body.get("background"))
    )


_BACKGROUND_RUN_FIELDS: Final = frozenset({"background", "background_options"})
_BACKGROUND_OPTIONS_FIELD: Final = frozenset({"background_options"})


def _without_fields(
    optional_params: Mapping[str, object], fields: frozenset[str]
) -> dict[str, object]:  # mutable-ok: completion's optional_params, which the Responses bridge takes
    kept: Final = {key: value for key, value in optional_params.items() if key not in fields}
    extra_body: Final = as_str_mapping(optional_params.get("extra_body"))
    if extra_body is None or fields.isdisjoint(extra_body):
        return kept
    return {**kept, "extra_body": {key: value for key, value in extra_body.items() if key not in fields}}


def without_background(
    optional_params: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: completion's optional_params, which the Responses bridge takes
    return _without_fields(optional_params, _BACKGROUND_RUN_FIELDS)


def without_dropped_background_for_responses(params: Mapping[str, object]) -> Mapping[str, object]:
    if not drop_policy(params).drops("background"):
        return params
    return _without_fields(
        params, _BACKGROUND_RUN_FIELDS if requests_background_run(params) else _BACKGROUND_OPTIONS_FIELD
    )


def without_dropped_background_for_chat(params: Mapping[str, object]) -> Mapping[str, object]:
    if not drop_policy(params).drops("background"):
        return params
    return without_background(params)


_DROP_BACKGROUND_HINT: Final = (
    "To drop it, pass `additional_drop_params=['background']`, set `litellm.drop_params=True`, "
    "or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
)


def unretrievable_background_run(
    model: str, custom_llm_provider: str | None, *, started: bool = False
) -> litellm.UnsupportedParamsError:
    outcome: Final = (
        "The provider started a background run and answered with a response id"
        if started
        else "Unless the call streams live, a background run answers with a response id"
    )
    return litellm.UnsupportedParamsError(
        model=model,
        llm_provider=custom_llm_provider,
        message=(
            f"LiteLLM does not support parameters: ['background'], for model={model} outside the Responses API. "
            f"{outcome} that only the Responses API can retrieve. {_DROP_BACKGROUND_HINT}"
        ),
    )


def reject_background_on_messages(model: str, params: Mapping[str, object]) -> None:
    if not requests_background_run(params) or drop_policy(params).drops("background"):
        return
    provider_hint: Final = params.get("custom_llm_provider")
    raise litellm.UnsupportedParamsError(
        model=model,
        llm_provider=provider_hint if isinstance(provider_hint, str) else litellm.get_llm_provider(model=model)[1],
        message=(
            f"/v1/messages does not support parameters: ['background'], for model={model}. "
            "A background run answers with a response id the Anthropic Messages API has no way to retrieve. "
            f"{_DROP_BACKGROUND_HINT}"
        ),
    )


def _responses_event_type(chunk: _StreamEvent) -> object:
    event_type: Final = chunk.get("type")
    return event_type.value if isinstance(event_type, ResponsesAPIStreamEvents) else event_type


class _TypedPayload(BaseModel):
    """The ``type`` discriminator of a response_format dict or a Responses output item."""

    model_config = ConfigDict(frozen=True, extra="ignore")
    type: str | None = None


_TYPED_PAYLOAD: Final = TypeAdapter(_TypedPayload)


def _payload_type(payload: object) -> str | None:
    try:
        return _TYPED_PAYLOAD.validate_python(payload).type
    except ValidationError:
        return None


def _is_message_item_done(chunk: _StreamEvent) -> bool:
    if _responses_event_type(chunk) != ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE.value:
        return False
    return _payload_type(chunk.get("item")) == "message"


def is_structured_output_request(optional_params: Mapping[str, object]) -> bool:
    return _payload_type(optional_params.get("response_format")) in ("json_schema", "json_object")


_ToolChoiceT = TypeVar("_ToolChoiceT")


def _map_incomplete_reason_to_finish_reason(incomplete_reason: str | None) -> Literal["length", "content_filter"]:
    if incomplete_reason == "content_filter":
        return "content_filter"
    return "length"


def _input_file_from_file_value(file_value: object) -> dict[str, object]:
    if not isinstance(file_value, dict):
        return {"type": "input_file"}
    file_dict: Final = cast("dict[str, object]", file_value)  # cast-ok: runtime dict checked
    return {
        "type": "input_file",
        **{key: file_dict[key] for key in ("file_id", "file_data", "filename") if key in file_dict},
    }


def _incomplete_reason_from_response_payload(response_payload: object) -> str | None:
    if not isinstance(response_payload, Mapping):
        return None
    incomplete_details: Final = response_payload.get("incomplete_details")
    if not isinstance(incomplete_details, Mapping):
        return None
    reason: Final = incomplete_details.get("reason")
    return reason if isinstance(reason, str) else None


def _incomplete_reason_from_response(raw_response: ResponsesAPIResponse) -> str | None:
    details: Final[object] = raw_response.incomplete_details
    if isinstance(details, Mapping):
        return _incomplete_reason_from_response_payload({"incomplete_details": details})
    reason: Final[object] = getattr(details, "reason", None)
    return reason if isinstance(reason, str) else None


class _ChatToolCallDict(ChatCompletionToolCallChunk, total=False):
    provider_specific_fields: Mapping[str, object]


_CALL_ID_LIMITED_ITEM_TYPES: Final = frozenset(
    ("function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output")
)
_MAX_CALL_ID_LENGTH: Final = 64


def _call_id(item: object) -> str | None:
    match item:
        case {"call_id": str() as call_id}:
            return call_id
        case _:
            return None


def _overlong_tool_call_id(item: object) -> str | None:
    match item:
        case {"type": str() as item_type, "call_id": str() as call_id} if (
            item_type in _CALL_ID_LIMITED_ITEM_TYPES and len(call_id) > _MAX_CALL_ID_LENGTH
        ):
            return call_id
        case _:
            return None


def _call_id_candidates(call_id: str) -> Iterator[str]:
    return (
        hashlib.sha256((f"{attempt}:{call_id}" if attempt else call_id).encode("utf-8", "surrogatepass")).hexdigest()
        for attempt in count()
    )


def _call_id_replacements(items: Sequence[object], overlong: Sequence[str]) -> Mapping[str, str]:
    taken: Final = {
        call_id for call_id in map(_call_id, items) if call_id is not None and len(call_id) <= _MAX_CALL_ID_LENGTH
    }

    def claim(call_id: str) -> str:
        replacement: Final = next(candidate for candidate in _call_id_candidates(call_id) if candidate not in taken)
        taken.add(replacement)
        return replacement

    return MappingProxyType({call_id: claim(call_id) for call_id in overlong})


def _with_replaced_call_id(item: object, replacements: Mapping[str, str]) -> object:
    call_id: Final = _overlong_tool_call_id(item)
    if call_id is None:
        return item
    fields: Final = cast(Mapping[str, object], item)  # cast-ok: matched a JSON input item above
    return {**fields, "call_id": replacements[call_id]}


def bounded_call_id_fields(request: Mapping[str, object]) -> Mapping[str, object]:
    items: Final = as_object_list(request.get("input"))
    if items is None:
        return MappingProxyType({})
    overlong: Final = tuple(sorted({call_id for call_id in map(_overlong_tool_call_id, items) if call_id is not None}))
    if not overlong:
        return MappingProxyType({})
    replacements: Final = _call_id_replacements(items, overlong)
    return MappingProxyType({"input": [_with_replaced_call_id(item, replacements) for item in items]})


def tool_call_dict_from_output_item(
    item: Mapping[str, Any], index: int, *, include_namespace: bool = False
) -> _ChatToolCallDict:
    """Convert a ``function_call`` or ``custom_tool_call`` output item dict to a chat
    completions tool_call dict. Custom (grammar/freeform) tool calls carry their raw
    string payload in ``input`` rather than ``arguments``; both map to
    ``function.arguments`` so chat clients (e.g. Cursor agent mode) receive them like
    any other tool call. The single conversion rule shared by the non-streaming
    accumulator and the streaming ``output_item.added`` branch."""
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    item_type: Final[object] = item.get("type")
    is_custom: Final = item_type == "custom_tool_call"
    arguments: Final = (item.get("input") if is_custom else item.get("arguments")) or ""
    name: Final = item.get("name") or ("custom_tool" if is_custom else "")
    function_chunk: Final = ChatCompletionToolCallFunctionChunk(name=name, arguments=arguments)
    tool_call_dict: Final = _ChatToolCallDict(
        id=LiteLLMCompletionResponsesConfig.tool_call_id_from_responses_item(item.get("id"), item.get("call_id")),
        type="function",
        function=function_chunk,
        index=index,
    )
    raw_provider_fields: Final[object] = item.get("provider_specific_fields")
    if isinstance(raw_provider_fields, dict):
        provider_specific_fields = raw_provider_fields
    elif raw_provider_fields and hasattr(raw_provider_fields, "__dict__"):
        provider_specific_fields = vars(raw_provider_fields)
    else:
        provider_specific_fields = None
    namespace: Final = item.get("namespace") if include_namespace else None
    merged_provider_fields: Final = {
        **(provider_specific_fields or {}),
        **({"namespace": namespace} if isinstance(namespace, str) else {}),
    }
    if merged_provider_fields:
        tool_call_dict["provider_specific_fields"] = merged_provider_fields
        function_chunk["provider_specific_fields"] = merged_provider_fields
    return tool_call_dict


def _tool_call_namespace(tool_call: object) -> str | None:
    top_level: Final = _json_field(_json_field(tool_call, "provider_specific_fields"), "namespace")
    function_fields: Final = _json_field(_json_field(tool_call, "function"), "provider_specific_fields")
    nested: Final = _json_field(function_fields, "namespace")
    return top_level if isinstance(top_level, str) else nested if isinstance(nested, str) else None


def _flat_responses_tool_choice(choice_type: str, name: str) -> ToolChoiceFunctionParam | ToolChoiceCustomParam:
    if choice_type == "custom":
        return ToolChoiceCustomParam(type="custom", name=name)
    return ToolChoiceFunctionParam(type="function", name=name)


def _reasoning_item_to_response_input(
    r_item: ChatCompletionReasoningItem,
) -> dict[str, object]:
    """Convert a stored ChatCompletionReasoningItem back to a Responses API input item.

    An item without an id is sent without one: the Responses API accepts that and
    verifies the encrypted content on its own, while it rejects any id it did not mint.
    """
    return dict(reasoning_input_item(r_item.get("id"), r_item.get("summary"), r_item.get("encrypted_content")))


def _requested_defer_loading(tool: Mapping[str, object], function_tool: Mapping[str, object]) -> object:
    tool_level: Final = tool.get("defer_loading")
    return tool_level if tool_level is not None else function_tool.get("defer_loading")


def _defer_loading_field(
    tool: Mapping[str, object],
    function_tool: Mapping[str, object],
    *,
    tool_search: Literal["hosted", "client", "absent"],
    drop_params: bool,
) -> Mapping[str, bool]:
    defer_loading: Final = _requested_defer_loading(tool, function_tool)
    if defer_loading is None or (defer_loading is False and tool_search == "absent"):
        return {}
    if tool_search == "client":
        verbose_logger.debug(
            "Chat provider: dropping defer_loading=%r beside a client-executed tool_search", defer_loading
        )
        return {}
    if isinstance(defer_loading, bool) and tool_search == "hosted":
        return {"defer_loading": defer_loading}
    if drop_params:
        verbose_logger.debug("Chat provider: dropping defer_loading=%r under drop_params", defer_loading)
        return {}
    problem: Final = (
        'defer_loading needs a {"type": "tool_search"} tool in the same request'
        if isinstance(defer_loading, bool)
        else f"defer_loading must be a boolean, got {defer_loading!r}"
    )
    raise litellm.UnsupportedParamsError(
        message=f"{problem}. To drop it, set `litellm.drop_params=True` or pass `drop_params=True`."
    )


def _without_dropped_defer_loading(
    tool: Mapping[str, object], *, tool_search: Literal["hosted", "client", "absent"], drop_params: bool
) -> Mapping[str, object]:
    if tool.get("type") != "function" or "defer_loading" not in tool:
        return tool
    kept: Final = _defer_loading_field(tool, {}, tool_search=tool_search, drop_params=drop_params)
    return {**{key: value for key, value in tool.items() if key != "defer_loading"}, **kept}


class _ModelDumpable(Protocol):
    def model_dump(self) -> object: ...


class _LegacyDictable(Protocol):
    def dict(self) -> object: ...


class LiteLLMResponsesTransformationHandler(CompletionTransformationBridge):
    """
    Handler for transforming /chat/completions api requests to litellm.responses requests
    """

    def __init__(self):
        pass

    def _normalize_tool_choice_for_responses_api(
        self, tool_choice: _ToolChoiceT
    ) -> (
        _ToolChoiceT
        | ToolChoiceFunctionParam
        | ToolChoiceCustomParam
        | ToolChoiceAllowedParam
        | Literal["auto", "none", "required"]
    ):
        """Chat tool_choice nests the name under function/custom; Responses API expects top-level name."""
        if not isinstance(tool_choice, dict):
            return tool_choice
        choice_type: Final = tool_choice.get("type")
        if isinstance(choice_type, str) and choice_type in ("auto", "none", "required"):
            return choice_type
        if choice_type == "allowed_tools":
            parsed: Final = parse_allowed_tools_tool_choice(
                cast(  # cast-ok: widening an untyped dict to object is always sound, the helper validates it with pydantic
                    object, tool_choice
                )
            )
            flat: Final = responses_allowed_tools_tool_choice(parsed) if parsed is not None else None
            if flat is not None:
                return flat
        if choice_type not in ("function", "custom"):
            return tool_choice
        if isinstance(tool_choice.get("name"), str) and tool_choice.get("name"):
            # Return only Responses shape so stray chat ``function``/``custom`` keys are not sent upstream.
            return _flat_responses_tool_choice(choice_type, tool_choice["name"])
        nested: Final = tool_choice.get(choice_type)
        if isinstance(nested, dict):
            nested_name: Final = nested.get("name")
            if isinstance(nested_name, str) and nested_name:
                return _flat_responses_tool_choice(choice_type, nested_name)
        return tool_choice

    def _handle_raw_dict_response_item(self, item: Mapping[str, object], index: int) -> tuple["Choices | None", int]:
        """
        Handle raw dict response items from Responses API (e.g., GPT-5 Codex format).

        Args:
            item: Raw dict response item with 'type' field
            index: Current choice index

        Returns:
            Tuple of (Choice object or None, updated index)
        """
        from litellm.types.utils import Choices

        item_type: Final = item.get("type")

        # Ignore reasoning items for now
        if item_type == "reasoning":
            return None, index

        # Handle message items with output_text content
        if item_type == "message":
            content_list: Final = _DECODED_JSON.validate_python(item.get("content", []))
            for content_item in iter_items(content_list):
                if isinstance(content_item, dict):
                    content_type = content_item.get("type")
                    if content_type == "output_text":
                        response_text = content_item.get("text", "")
                        # Extract annotations from content if present
                        annotations = LiteLLMResponsesTransformationHandler._convert_annotations_to_chat_format(
                            content_item.get("annotations", None)
                        )
                        choice = Choices(
                            message={
                                "role": item.get("role", "assistant"),
                                "content": response_text if response_text else "",
                                "annotations": annotations,
                                "provider_specific_fields": {"phase": item.get("phase")},
                            },
                            finish_reason="stop",
                            index=index,
                        )
                        return choice, index + 1

        # function_call / custom_tool_call dicts are intercepted and accumulated by
        # _convert_response_output_to_choices before this callback is reached

        # Unknown or unsupported type
        return None, index

    def convert_chat_completion_messages_to_responses_api(
        self,
        messages: Sequence["AllMessageValues"],
        *,
        drop_params: bool = False,
        target_trims_breakpoints: bool = True,
        keep_prompt_cache_breakpoints: bool = False,
        keep_system_order: bool = False,
        preserve_system_instructions: bool = True,
        replay_tool_search: bool = False,
        include_namespace: bool = False,
        replay_to: ReasoningReplayTarget | None = None,
        replay_openai_history: bool = False,
    ) -> tuple[list[object], str | None]:
        converted_input_items, instructions = self._convert_chat_completion_messages_to_responses_input(
            messages,
            drop_params=drop_params,
            target_trims_breakpoints=target_trims_breakpoints,
            keep_system_order=keep_system_order,
            preserve_system_instructions=preserve_system_instructions,
            replay_tool_search=replay_tool_search,
            include_namespace=include_namespace,
            replay_to=replay_to,
            replay_openai_history=replay_openai_history,
        )
        return (
            converted_input_items
            if keep_prompt_cache_breakpoints
            else _strip_prompt_cache_breakpoints(converted_input_items),
            instructions,
        )

    def _convert_chat_completion_messages_to_responses_input(
        self,
        messages: Sequence["AllMessageValues"],
        *,
        drop_params: bool = False,
        target_trims_breakpoints: bool = True,
        keep_system_order: bool = False,
        preserve_system_instructions: bool = True,
        replay_tool_search: bool = False,
        include_namespace: bool = False,
        replay_to: ReasoningReplayTarget | None = None,
        replay_openai_history: bool = False,
    ) -> tuple[list[object], str | None]:
        input_items: Final[list[object]] = []
        instructions: str | None = None
        replayed_turns: Final = tuple(
            replay_items(msg, replay_tool_search=replay_tool_search) if replay_openai_history else None
            for msg in messages
        )
        replayed_custom_call_ids: Final = frozenset(
            chain.from_iterable(turn.custom_call_ids for turn in replayed_turns if turn is not None)
        )
        custom_tool_call_ids: Final = replayed_custom_call_ids | frozenset(
            tool_call["id"]
            for msg in messages
            if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list)
            for tool_call in msg.get("tool_calls") or ()
            if isinstance(tool_call, dict)
            and not tool_call.get("function")
            and isinstance(tool_call.get("custom"), dict)
        )

        joins_instructions: Final = _is_system_string if keep_system_order else _is_system
        leading_system_count: Final = next(
            (index for index, msg in enumerate(messages) if not joins_instructions(msg)),
            len(messages),
        )

        for index, msg in enumerate(messages):
            role = msg.get("role")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls")
            tool_call_id = msg.get("tool_call_id")

            if (replayed_turn := replayed_turns[index]) is not None:
                input_items.extend(_replayable_items(replayed_turn.items, replay_to))
            elif role == "system":
                if preserve_system_instructions and isinstance(content, str) and index < leading_system_count:
                    if instructions:
                        # Concatenate multiple system prompts with a space
                        instructions = f"{instructions} {content}"
                    else:
                        instructions = content
                else:
                    input_items.append(
                        {
                            "type": "message",
                            "role": role,
                            "content": self._convert_content_to_responses_format(
                                content,
                                role,
                                drop_params=drop_params,
                                target_trims_breakpoints=target_trims_breakpoints,
                            ),
                        }
                    )
            elif role == "tool":
                tool_output: str | list[dict[str, object]]
                if content is None:
                    tool_output = ""
                elif isinstance(content, list):
                    tool_output = self._convert_content_to_responses_format(
                        content,
                        "user",
                        drop_params=drop_params,
                        target_trims_breakpoints=target_trims_breakpoints,
                    )
                else:
                    tool_output = content if isinstance(content, str) else str(content)
                if tool_call_id in custom_tool_call_ids:
                    input_items.append(
                        ResponseCustomToolCallOutputParam(
                            type="custom_tool_call_output",
                            call_id=tool_call_id,
                            output=tool_output,
                        )
                    )
                else:
                    input_items.append(
                        FunctionCallOutput(
                            type="function_call_output",
                            call_id=tool_call_id,
                            output=tool_output,
                        )
                    )
            elif role == "assistant" and tool_calls and isinstance(tool_calls, list):
                input_items.extend(_assistant_replay_items(msg, replay_tool_search, replay_to, replay_openai_history))
                if content:
                    input_items.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": self._convert_content_to_responses_format(
                                content,
                                "assistant",
                                drop_params=drop_params,
                                target_trims_breakpoints=target_trims_breakpoints,
                            ),
                            **_assistant_phase_field(msg, replay_openai_history, drop_params),
                        }
                    )
                for tool_call in tool_calls:
                    function = tool_call.get("function")
                    custom = tool_call.get("custom")
                    if function:
                        input_tool_call: dict[str, object] = {
                            "type": "function_call",
                            "call_id": tool_call["id"],
                        }
                        if "name" in function:
                            input_tool_call["name"] = function["name"]
                        if "arguments" in function:
                            input_tool_call["arguments"] = function["arguments"]
                        if include_namespace and (
                            namespace := _tool_call_namespace(cast(object, tool_call))  # cast-ok: untyped
                        ):
                            input_tool_call["namespace"] = namespace
                        input_items.append(input_tool_call)
                    elif isinstance(custom, dict):
                        input_items.append(
                            ResponseCustomToolCallParam(
                                type="custom_tool_call",
                                call_id=tool_call["id"],
                                name=custom.get("name", ""),
                                input=custom.get("input", ""),
                            )
                        )
                    else:
                        raise ValueError(f"tool call not supported: {tool_call}")
            elif content is not None:
                if role == "assistant":
                    input_items.extend(
                        _assistant_replay_items(msg, replay_tool_search, replay_to, replay_openai_history)
                    )
                input_items.append(
                    {
                        "type": "message",
                        "role": role,
                        "content": self._convert_content_to_responses_format(
                            content,
                            cast(str, role),
                            drop_params=drop_params,
                            target_trims_breakpoints=target_trims_breakpoints,
                        ),
                        **_assistant_phase_field(msg, replay_openai_history and role == "assistant", drop_params),
                    }
                )
            elif role == "assistant":
                input_items.extend(_assistant_replay_items(msg, replay_tool_search, replay_to, replay_openai_history))

        return input_items, instructions

    def _map_optional_params_to_responses_api_request(
        self,
        optional_params: dict,
        responses_api_request: "ResponsesAPIOptionalRequestParams",
        drop_params: bool = False,
        model: str | None = None,
        custom_llm_provider: str | None = None,
    ) -> None:
        """Map optional_params into responses_api_request (mutates in place)."""
        for key, value in optional_params.items():
            if value is None or key in _REASONING_PARAMS:
                continue
            if key in ("max_tokens", "max_completion_tokens"):
                responses_api_request["max_output_tokens"] = value
            elif key == "tools" and value is not None:
                responses_api_request["tools"] = self._convert_tools_to_responses_format(
                    cast(list[dict[str, object]], value), drop_params=drop_params
                )
            elif key == "response_format":
                text_format = self._transform_response_format_to_text_format(value)
                if text_format:
                    responses_api_request["text"] = self._merge_text(responses_api_request, text_format)
            elif (
                text_fields := _text_fields(key, value)  # pyright: ignore[reportUnknownArgumentType]  # untyped value
            ) is not None:
                responses_api_request["text"] = self._merge_text(responses_api_request, text_fields)
            elif key == "tool_choice":
                responses_api_request["tool_choice"] = self._normalize_tool_choice_for_responses_api(value)
            elif key == "stream_options":
                stream_options = normalize_responses_api_stream_options(value)
                if stream_options is not None:
                    responses_api_request["stream_options"] = stream_options
            elif key in ResponsesAPIOptionalRequestParams.__annotations__:
                responses_api_request[key] = value
            elif key == "web_search_options":
                self._add_web_search_tool(responses_api_request, value)
        reasoning: Final = self._responses_reasoning(optional_params, model, custom_llm_provider)
        if reasoning is not None:
            responses_api_request["reasoning"] = reasoning

    def _responses_reasoning(
        self, optional_params: Mapping[str, object], model: str | None = None, custom_llm_provider: str | None = None
    ) -> Reasoning | None:
        if _null_reasoning_replaces_persistent_effort(optional_params):
            return None
        match _last_reasoning_param(optional_params):
            case ("reasoning_effort", reasoning_effort):
                return self.map_reasoning_effort(reasoning_effort, model, custom_llm_provider)
            case (_, reasoning):
                return cast(Reasoning, reasoning)  # cast-ok: the client's reasoning object is forwarded verbatim
            case None:
                return None

    def sent_reasoning_effort(self, optional_params: Mapping[str, object]) -> str | None:
        lifted: Final = {
            **{key: value for key, value in optional_params.items() if key != "extra_body"},
            **_extra_body_params_to_lift(optional_params),
        }
        match self._responses_reasoning(lifted):
            case {"effort": str(effort)}:
                return effort
            case _:
                return None

    @staticmethod
    def _merge_text(
        responses_api_request: "ResponsesAPIOptionalRequestParams", update: Mapping[str, object]
    ) -> "ResponseText":
        existing: Final = cast(  # cast-ok: text field is a ResponseText | dict[str, Any] | None union
            "dict[str, object]",
            dict(responses_api_request).get("text") or {},
        )
        return cast(  # cast-ok: merged mapping is a valid ResponseText shape
            "ResponseText",
            {**existing, **update},
        )

    def _build_sanitized_litellm_params(self, litellm_params: Mapping[str, object]) -> dict[str, object]:
        """Build sanitized litellm_params with merged metadata."""
        responses_optional_param_keys: Final = set(ResponsesAPIOptionalRequestParams.__annotations__.keys())
        sanitized: Final[dict[str, object]] = {
            key: value for key, value in litellm_params.items() if key not in responses_optional_param_keys
        }
        legacy_metadata: Final = litellm_params.get("metadata")
        existing_litellm_metadata: Final = litellm_params.get("litellm_metadata")
        merged_litellm_metadata: Final[dict[str, object]] = {}
        if isinstance(legacy_metadata, dict):
            merged_litellm_metadata.update(legacy_metadata)
        if isinstance(existing_litellm_metadata, dict):
            merged_litellm_metadata.update(existing_litellm_metadata)
        if merged_litellm_metadata:
            sanitized["litellm_metadata"] = merged_litellm_metadata
        else:
            sanitized.pop("litellm_metadata", None)
        return sanitized

    def _merge_responses_api_request_into_request_data(
        self,
        request_data: dict[str, object],
        responses_api_request: "ResponsesAPIOptionalRequestParams",
    ) -> None:
        """Add non-None values from responses_api_request into request_data."""
        for key, value in responses_api_request.items():
            if value is None:
                continue
            if key == "user" and isinstance(value, str):
                # OpenAI API requires user param to be max 64 chars - truncate if longer
                if len(value) <= 64:
                    request_data["user"] = value
                else:
                    request_data["user"] = value[:64]
            else:
                request_data[key] = value

    def transform_request(
        self,
        model: str,
        messages: list["AllMessageValues"],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
        litellm_logging_obj: "LiteLLMLoggingObj",
        client: object | None = None,
    ) -> dict[str, object]:
        request_params: Final = cast("Mapping[str, object]", optional_params)  # cast-ok: untyped dict
        sent_params: Final = (
            request_params,
            as_str_mapping(request_params.get("extra_body")) or {},
            litellm_params,
            as_str_mapping(litellm_params.get("extra_body")) or {},
        )
        if any(params.get("previous_response_id") is not None for params in sent_params):
            raise litellm.UnsupportedParamsError(
                message=_PREVIOUS_RESPONSE_ID_UNSUPPORTED, model=model, llm_provider=_served_provider(litellm_params)
            )
        preserve_system_instructions: Final = any(params.get("truncation") == "auto" for params in sent_params)
        sent_extra_body: Final = request_params.get("extra_body")
        if sent_extra_body and as_str_mapping(sent_extra_body) is None:
            if not (litellm_params.get("drop_params") or litellm.drop_params):
                raise litellm.UnsupportedParamsError(
                    message=(
                        f"extra_body must be a JSON object, got {type(sent_extra_body).__name__}. "
                        "To drop it, set `litellm.drop_params=True` or pass `drop_params=True`."
                    ),
                    model=model,
                    llm_provider=_served_provider(litellm_params),
                )
            verbose_logger.debug("Chat provider: dropping extra_body=%r under drop_params", sent_extra_body)
        optional_params = dict(self._extract_extra_body_params(optional_params))
        provider: Final = _served_provider(litellm_params)
        base_model: Final = litellm_params.get("base_model")
        model_info: Final = routed_model_info(litellm_params.get("model_info"))
        named_models: Final = (model, base_model) if isinstance(base_model, str) and base_model else (model,)
        on_bedrock_responses: Final = (
            provider == LlmProviders.BEDROCK.value and litellm.BedrockOpenAIResponsesConfig.supports_model(model)
        )
        system_prompt_changed: Final = (
            on_bedrock_responses
            and litellm.BedrockOpenAIResponsesConfig.system_prompt_changed_since_last_turn(messages)
        )
        supports_system_input: Final = provider in _SYSTEM_INPUT_PROVIDERS or (
            on_bedrock_responses and not system_prompt_changed
        )
        source_messages: Final = list(_leading_system_text_as_strings(messages)) if system_prompt_changed else messages
        supports_prompt_cache_breakpoint: Final = any(
            supports_openai_prompt_cache_breakpoint(name, provider, model_info) for name in named_models
        )
        renames_cache_control: Final = (
            supports_prompt_cache_breakpoint
            and provider not in _PROVIDERS_CACHING_WITHOUT_BREAKPOINTS
            and _reads_prompt_cache_breakpoints(
                model, litellm_params, _PromptCacheRequest.model_validate(optional_params).prompt_cache_options
            )
        )
        bridged_messages: Final = (
            [
                AnthropicCacheControlHook.cache_control_as_prompt_cache_breakpoints(message)
                for message in source_messages
            ]
            if renames_cache_control
            else source_messages
        )
        marked_a_system_string: Final = any(
            _is_system_string(message) and not _is_system_string(bridged)
            for message, bridged in zip(source_messages, bridged_messages, strict=True)
        )
        converted_input_items, converted_instructions = self.convert_chat_completion_messages_to_responses_api(
            _tool_references_as_text(bridged_messages) if provider == "bedrock" else bridged_messages,
            drop_params=bool(litellm_params.get("drop_params") or litellm.drop_params),
            target_trims_breakpoints=drops_unsupported_params(litellm_params.get("drop_params")),
            keep_prompt_cache_breakpoints=supports_prompt_cache_breakpoint,
            keep_system_order=marked_a_system_string,
            preserve_system_instructions=preserve_system_instructions or not supports_system_input,
            replay_tool_search=_requests_tool_search(cast(object, optional_params)),  # cast-ok: upcast
            include_namespace=True,
            replay_to=ReasoningReplayTarget(origin=reasoning_origin_for(provider, model)),
            replay_openai_history=replays_responses_history(provider),
        )
        # Keep the system text in input instead of instructions when the Responses API needs it there.
        # It rejects an empty input, and json_object requires the word "json" in input, ignoring instructions.
        typed_optional_params: Final = cast("Mapping[str, object]", optional_params)  # cast-ok: untyped dict
        # A changed Bedrock system prompt stays in instructions when the conversation already has the word.
        system_goes_in_input: Final = converted_instructions is not None and (
            not converted_input_items
            or (
                _payload_type(typed_optional_params.get("response_format")) == "json_object"
                and not (system_prompt_changed and _mention_json(converted_input_items))
            )
        )
        target_input_items: Final = (
            _without_audio_input_parts(converted_input_items)
            if _drops_audio_input(model, litellm_params)
            else converted_input_items
        )
        input_items: Final = (
            [
                {
                    "type": "message",
                    "role": "system",
                    "content": [{"type": "input_text", "text": converted_instructions}],
                },
                *target_input_items,
            ]
            if system_goes_in_input
            else target_input_items
        )
        instructions: Final = None if system_goes_in_input else converted_instructions

        # Build responses API request using the reverse transformation logic
        responses_api_request: Final = ResponsesAPIOptionalRequestParams()

        self._map_optional_params_to_responses_api_request(
            optional_params,
            responses_api_request,
            drop_params=bool(litellm_params.get("drop_params") or litellm.drop_params),
            model=model,
            custom_llm_provider=_served_provider(litellm_params),
        )

        caller_instructions: Final = responses_api_request.get("instructions")
        if instructions:
            responses_api_request["instructions"] = (
                f"{instructions}\n{caller_instructions}" if caller_instructions else instructions
            )

        stream: Final = optional_params.get("stream") or litellm_params.get("stream", False)
        verbose_logger.debug("Chat provider: Stream parameter: %s", stream)

        # Ensure stream is properly set in the request
        if stream:
            responses_api_request["stream"] = True

        # Convert back to responses API format for the actual request

        api_model: Final = model

        sanitized_litellm_params: Final = self._build_sanitized_litellm_params(litellm_params)

        request_data: Final = {
            "model": api_model,
            "input": input_items,
            "litellm_logging_obj": litellm_logging_obj,
            **sanitized_litellm_params,
            **_vertex_credential_params(model, _served_provider(litellm_params), typed_optional_params),
            "client": client,
        }

        verbose_logger.debug("Chat provider: Final request model=%s, input_items=%s", api_model, len(input_items))

        self._merge_responses_api_request_into_request_data(request_data, responses_api_request)

        remaining_extra_body: Final = as_str_mapping(typed_optional_params.get("extra_body"))
        existing_extra_body: Final = as_str_mapping(request_data.get("extra_body"))
        if remaining_extra_body or existing_extra_body:
            is_azure: Final = provider in _AZURE_PROVIDERS or (
                provider is None and model.startswith(("azure/", "azure_ai/"))
            )
            blocked_extra_body_params: Final = _RESERVED_EXTRA_BODY_PARAMS | (
                _AZURE_AUTH_EXTRA_BODY_PARAMS if is_azure else frozenset[str]()
            )
            merged_extra_body: Final = {
                key: value
                for key, value in {**(existing_extra_body or {}), **(remaining_extra_body or {})}.items()
                if key not in blocked_extra_body_params
            }
            if merged_extra_body:
                request_data["extra_body"] = merged_extra_body
            else:
                request_data.pop("extra_body", None)

        if headers:
            request_data["extra_headers"] = headers

        return dict(
            with_long_instructions_in_input(
                without_persistent_reasoning_items(request_data)
                if ignores_persistent_reasoning(model, provider)
                else with_persistent_reasoning_requirements(request_data)
            )
        )

    @staticmethod
    def _convert_response_output_to_choices(
        output_items: Sequence[object],
        handle_raw_dict_callback: Callable[..., tuple["Choices | None", int]] | None = None,
        structured_output: bool = False,
        replay_openai_history: bool = False,
        completed: bool = False,
        keeps_every_reasoning_item: bool = False,
    ) -> list["Choices"]:
        """
        Convert Responses API output items to chat completion choices.

        Args:
            output_items: List of items from ResponsesAPIResponse.output
            handle_raw_dict_callback: Optional callback for handling raw dict items
            structured_output: The chat request carried a json response_format, so only the
                first answer item becomes content
            replay_openai_history: Record the output's item sequence for the next turn
            completed: The response finished, so its item sequence is whole
            keeps_every_reasoning_item: Keep each reasoning item before an answer, not only the last

        Returns:
            List of Choices objects
        """
        from openai.types.responses import (
            ResponseFunctionToolCall,
            ResponseOutputMessage,
            ResponseReasoningItem,
        )

        try:
            from openai.types.responses.response_output_item import (
                ResponseApplyPatchToolCall,
            )
        except ImportError:
            ResponseApplyPatchToolCall = None

        from litellm.types.utils import Choices, Message

        choices: Final[list[Choices]] = []
        index = 0
        reasoning_content: str | None = None
        pending_reasoning_items: tuple[_BuiltReasoningItem, ...] = ()

        # Collect all tool calls to put them in a single choice
        # (Chat Completions API expects all tool calls in one message)
        accumulated_tool_calls: Final[list[Mapping[str, object]]] = []
        tool_call_index = 0

        for output_position, item in enumerate(output_items):
            if isinstance(item, ResponseReasoningItem):
                pending_reasoning_items = (
                    *(pending_reasoning_items if replay_openai_history or keeps_every_reasoning_item else ()),
                    _build_reasoning_item(
                        item_id=item.id,
                        encrypted_content=getattr(item, "encrypted_content", None),
                        summary_raw=item.summary,
                        content_raw=item.content if keeps_every_reasoning_item else None,
                    ),
                )
                reasoning_content = " ".join(
                    s["text"]
                    for s in chain.from_iterable(built["summary"] for built in pending_reasoning_items)
                    if s.get("text")
                )

            elif isinstance(item, ResponseOutputMessage):
                for content in item.content:
                    response_text = getattr(content, "text", "")
                    # Extract annotations from content if present
                    raw_annotations = getattr(content, "annotations", None)
                    annotations = LiteLLMResponsesTransformationHandler._convert_annotations_to_chat_format(
                        raw_annotations
                    )
                    msg = Message(
                        role=item.role,
                        content=response_text if response_text else "",
                        reasoning_content=reasoning_content,
                        annotations=annotations,
                        provider_specific_fields={
                            "phase": getattr(item, "phase", None),
                            "responses_output_index": output_position,
                        },
                        reasoning_items=cast(
                            list[ChatCompletionReasoningItem] | None,
                            (list(pending_reasoning_items) or None),
                        ),
                    )

                    choices.append(
                        Choices(
                            message=msg,
                            finish_reason="stop",
                            index=index,
                        )
                    )

                    reasoning_content = None  # flush
                    pending_reasoning_items = ()  # flush
                    index += 1

            elif isinstance(item, ResponseFunctionToolCall):
                from litellm.responses.litellm_completion_transformation.transformation import (
                    LiteLLMCompletionResponsesConfig,
                )

                tool_call_dict = (
                    LiteLLMCompletionResponsesConfig.convert_response_function_tool_call_to_chat_completion_tool_call(
                        tool_call_item=item,
                        index=tool_call_index,
                    )
                )
                accumulated_tool_calls.append(tool_call_dict)
                tool_call_index += 1

            elif ResponseApplyPatchToolCall is not None and isinstance(item, ResponseApplyPatchToolCall):
                from litellm.responses.litellm_completion_transformation.transformation import (
                    LiteLLMCompletionResponsesConfig,
                )

                tool_call_dict = (
                    LiteLLMCompletionResponsesConfig.convert_apply_patch_tool_call_to_chat_completion_tool_call(
                        tool_call_item=item,
                        index=tool_call_index,
                    )
                )
                accumulated_tool_calls.append(tool_call_dict)
                tool_call_index += 1

            elif isinstance(item, (dict, BaseModel)):
                # Raw dict items (e.g., from GPT-5 Codex) and pydantic items matching no
                # openai SDK class above: typed ResponseCustomToolCall and litellm's own
                # GenericResponseOutputItem from the completion bridge both land here
                raw_item = item if isinstance(item, dict) else item.model_dump()
                if raw_item.get("type") in ("function_call", "custom_tool_call"):
                    # Tool calls accumulate into the single trailing tool_calls choice
                    # like the typed branches above; a choice per call would hide every
                    # call after choices[0] from chat clients
                    accumulated_tool_calls.append(
                        tool_call_dict_from_output_item(raw_item, tool_call_index, include_namespace=True)
                    )
                    tool_call_index += 1
                elif handle_raw_dict_callback is not None:
                    choice, index = handle_raw_dict_callback(item=raw_item, index=index)
                    if choice is not None:
                        choices.append(
                            choice.model_copy(
                                update={
                                    "message": choice.message.model_copy(
                                        update={
                                            "provider_specific_fields": {
                                                **(choice.message.provider_specific_fields or {}),
                                                "responses_output_index": output_position,
                                            }
                                        }
                                    )
                                }
                            )
                        )
            else:
                pass  # don't fail request if item in list is not supported

        tool_search_items: Final = _tool_search_items_from_output_items(output_items)
        if not choices and not accumulated_tool_calls:
            if not tool_search_items:
                return choices
            return [
                LiteLLMResponsesTransformationHandler._build_empty_choice(
                    output_items,
                    "stop",
                    tool_search_items=tool_search_items,
                    keeps_raw_reasoning_text=keeps_every_reasoning_item,
                )
            ]
        folded: Final = _fold_choices_into_one(
            choices=choices,
            tool_calls=accumulated_tool_calls,
            trailing_reasoning_content=reasoning_content,
            trailing_reasoning_items=pending_reasoning_items,
            tool_search_items=tool_search_items,
            output_items=output_items,
            structured_output=structured_output,
        )
        if not replay_openai_history:
            return [folded]
        return [_with_replay_fields(folded, output_items, completed=completed, structured_output=structured_output)]

    @staticmethod
    def _build_empty_choice(
        output_items: Sequence[object],
        finish_reason: Literal["stop", "length", "content_filter"],
        tool_search_items: Sequence[Mapping[str, object]] = (),
        keeps_raw_reasoning_text: bool = False,
    ) -> "Choices":
        from litellm.types.utils import Choices, Message

        reasoning_items: Final = _reasoning_items_from_output_items(
            output_items, keeps_raw_text=keeps_raw_reasoning_text
        )
        reasoning_content: Final = " ".join(
            summary_block["text"]
            for reasoning_item in reasoning_items
            for summary_block in reasoning_item["summary"]
            if summary_block.get("text")
        )
        message: Final = Message(
            content=None if tool_search_items else "",
            reasoning_content=reasoning_content if reasoning_content else None,
            reasoning_items=_as_chat_reasoning_items(reasoning_items),
            provider_specific_fields=_tool_search_provider_fields(tool_search_items),
        )
        return Choices(message=message, finish_reason=finish_reason, index=0)

    @classmethod
    def _extract_output_from_completed_event(cls, parsed_chunk: Mapping[str, object]) -> list[dict[str, object]] | None:
        response_payload: Final = parsed_chunk.get("response")
        if not isinstance(response_payload, dict):
            return None
        response_output: Final = response_payload.get("output")
        if not isinstance(response_output, list) or len(response_output) == 0:
            return None
        return cast(list[dict[str, object]], response_output)

    @classmethod
    def _recover_output_items_from_raw_sse(cls, raw_sse: str | None) -> list[dict[str, object]]:
        if not raw_sse or not isinstance(raw_sse, str):
            return []

        recovered_output_items: Final[dict[int, dict[str, object]]] = {}
        recovered_text_only_items: Final[dict[int, dict[str, object]]] = {}

        for chunk in split_sse_lines(raw_sse):
            parsed_chunk = parse_sse_json_chunk(chunk)
            if parsed_chunk is None:
                continue

            event_type = parsed_chunk.get("type")

            if event_type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED:
                recovered_output = cls._extract_output_from_completed_event(parsed_chunk)
                if recovered_output is not None:
                    return recovered_output
                continue

            if event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE:
                record_output_item_chunk(
                    parsed_chunk=parsed_chunk,
                    output_items=recovered_output_items,
                )
                continue

            if event_type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE:
                record_output_text_chunk(
                    parsed_chunk=parsed_chunk,
                    output_items=recovered_output_items,
                    text_only_items=recovered_text_only_items,
                )
                continue

        # Merge text-only items into the recovered output items. Real
        # OUTPUT_ITEM_DONE events take precedence at any given output_index,
        # but text-only items at indices without a matching OUTPUT_ITEM_DONE
        # must still be preserved (e.g. multi-output responses where some
        # indices only emitted OUTPUT_TEXT_DONE).
        merged_items: Final[dict[int, dict[str, object]]] = {**recovered_text_only_items}
        merged_items.update(recovered_output_items)

        if merged_items:
            return [item for _, item in sorted(merged_items.items())]

        return []

    @classmethod
    def _recover_output_items_from_logging(cls, logging_obj: object) -> list[dict[str, object]]:
        model_call_details: Final = getattr(logging_obj, "model_call_details", {}) or {}
        original_response: Final = model_call_details.get("original_response")
        return cls._recover_output_items_from_raw_sse(original_response)

    def transform_response(
        self,
        model: str,
        raw_response: "BaseModel",
        model_response: "ModelResponse",
        logging_obj: object,
        request_data: dict[str, object],
        messages: list["AllMessageValues"],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: object,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> "ModelResponse":
        """Transform Responses API response to chat completion response"""
        if not isinstance(raw_response, ResponsesAPIResponse):
            raise ValueError(f"Unexpected response type: {type(raw_response)}")
        return self._chat_response(
            model=model,
            raw_response=responses_api_response_typed_where_valid(raw_response),
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

    def _chat_response(
        self,
        model: str,
        raw_response: ResponsesAPIResponse,
        model_response: "ModelResponse",
        logging_obj: object,
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> "ModelResponse":
        if raw_response.error is not None:
            raise ValueError(f"Error in response: {raw_response.error}")

        output_items = raw_response.output
        if len(output_items) == 0:
            recovered_output_items: Final[list[ResponseOutputItem | dict[str, object]]] = [
                *self._recover_output_items_from_logging(logging_obj)
            ]
            if recovered_output_items:
                output_items = recovered_output_items
                raw_response.output = recovered_output_items
                verbose_logger.warning(
                    "Recovered empty Responses API output from raw SSE for model=%s",
                    model,
                )

        # Convert response output to choices using the static helper
        tagged_output_items: Final = _with_reasoning_origin(
            output_items, reasoning_origin_for(_served_provider(litellm_params), model)
        )
        choices: Final = self._convert_response_output_to_choices(
            output_items=tagged_output_items,
            handle_raw_dict_callback=self._handle_raw_dict_response_item,
            structured_output=is_structured_output_request(optional_params),
            replay_openai_history=replays_responses_history(_served_provider(litellm_params)),
            completed=raw_response.status == "completed",
            keeps_every_reasoning_item=serves_anthropic_messages(logging_obj),
        )

        incomplete_reason: Final = _incomplete_reason_from_response(raw_response)
        response_is_incomplete: Final = raw_response.status == "incomplete" or incomplete_reason is not None

        if len(choices) == 0 and not response_is_incomplete:
            if raw_response.status in _UNFINISHED_RUN_STATUSES and requests_background_run(request_data):
                raise unretrievable_background_run(
                    model,
                    _served_provider(litellm_params),
                    started=True,
                )
            if not _is_a_bedrock_turn_of_reasoning_alone(raw_response.status, tagged_output_items, litellm_params):
                raise ValueError(f"Unknown items in responses API response: {output_items}")
            choices.append(
                self._build_empty_choice(
                    tagged_output_items,
                    "stop",
                    keeps_raw_reasoning_text=serves_anthropic_messages(logging_obj),
                )
            )

        if response_is_incomplete:
            incomplete_finish_reason: Final = _map_incomplete_reason_to_finish_reason(incomplete_reason)
            if len(choices) == 0:
                choices.append(
                    self._build_empty_choice(
                        tagged_output_items,
                        incomplete_finish_reason,
                        keeps_raw_reasoning_text=serves_anthropic_messages(logging_obj),
                    )
                )
            else:
                for choice in choices:
                    choice.finish_reason = incomplete_finish_reason

        setattr(model_response, "choices", choices)

        model_response.model = model

        setattr(
            model_response,
            "usage",
            ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(raw_response.usage),
        )

        model_response.id = _upstream_response_id(raw_response.id) or raw_response.id
        for key, value in responses_provider_metadata(raw_response.model_extra).items():
            setattr(model_response, key, value)

        # Preserve hidden params from the ResponsesAPIResponse, especially the headers
        # which contain important provider information like x-request-id
        raw_response_hidden_params: Final = get_hidden_params(raw_response) or {}
        if raw_response_hidden_params:
            model_response_hidden_params: Final = get_or_create_hidden_params(model_response)
            # Merge the raw_response hidden params with model_response hidden params
            # Preserve existing keys in model_response but add/override with raw_response params
            for key, value in raw_response_hidden_params.items():
                if key == "additional_headers" and key in model_response_hidden_params:
                    existing_additional_headers = model_response_hidden_params.get("additional_headers", {})
                    merged_headers = {
                        **cast(  # cast-ok: preserve mapping operations on dynamic response metadata
                            "dict[str, object]", value
                        ),
                        **cast(  # cast-ok: preserve mapping operations on dynamic response metadata
                            "dict[str, object]", existing_additional_headers
                        ),
                    }
                    model_response_hidden_params[key] = merged_headers
                else:
                    model_response_hidden_params[key] = value

        return model_response

    def get_model_response_iterator(
        self,
        streaming_response: Union[Iterator[str], AsyncIterator[str], "ModelResponse", "BaseModel"],
        sync_stream: bool,
        json_mode: bool | None = False,
        structured_output: bool = False,
        reasoning_origin: str | None = None,
        replays_openai_history: bool = False,
        streams_reasoning_signatures: bool = False,
    ) -> BaseModelResponseIterator:
        return OpenAiResponsesToChatCompletionStreamIterator(
            streaming_response,
            sync_stream,
            json_mode,
            structured_output=structured_output,
            reasoning_origin=reasoning_origin,
            replays_openai_history=replays_openai_history,
            streams_reasoning_signatures=streams_reasoning_signatures,
        )

    def _convert_content_str_to_input_text(self, content: str, role: str) -> dict[str, object]:
        if role in ("user", "system", "developer", "tool"):
            return {"type": "input_text", "text": content}
        else:
            return {"type": "output_text", "text": content}

    def _convert_content_to_responses_format_image(
        self, content: "ChatCompletionImageObject", role: str
    ) -> "ResponseInputImageParam":
        from openai.types.responses import ResponseInputImageParam

        content_image_url: Final = content.get("image_url")
        actual_image_url: str | None = None
        detail: Literal["low", "high", "auto"] | None = None

        if isinstance(content_image_url, str):
            actual_image_url = content_image_url
        elif isinstance(content_image_url, dict):
            actual_image_url = content_image_url.get("url")
            detail = cast(
                Literal["low", "high", "auto"] | None,
                content_image_url.get("detail"),
            )

        if actual_image_url is None:
            raise ValueError(f"Invalid image URL: {content_image_url}")

        image_param: Final = ResponseInputImageParam(image_url=actual_image_url, detail="auto", type="input_image")

        if detail:
            image_param["detail"] = detail

        return image_param

    def _convert_content_to_responses_format(
        self,
        content: str
        | list[object]
        | Iterable[
            Union[
                "OpenAIMessageContentListBlock",
                "ChatCompletionThinkingBlock",
                "ChatCompletionRedactedThinkingBlock",
                "ChatCompletionToolReferenceObject",
            ]
        ]
        | None,
        role: str,
        drop_params: bool = False,
        target_trims_breakpoints: bool = True,
    ) -> list[dict[str, object]]:
        """Convert chat completion content to responses API format"""
        from litellm.types.llms.openai import ChatCompletionImageObject

        verbose_logger.debug("Chat provider: Converting content to responses format - input type: %s", type(content))

        if content is None:
            return [self._convert_content_str_to_input_text("", role)]
        elif isinstance(content, str):
            result = [self._convert_content_str_to_input_text(content, role)]
            verbose_logger.debug("Chat provider: String content -> %s", result)
            return result
        elif isinstance(content, list):
            result = []
            for i, item in enumerate(content):
                verbose_logger.debug("Chat provider: Processing content item %s: %s = %s", i, type(item), item)
                if isinstance(item, str):
                    converted = self._convert_content_str_to_input_text(item, role)
                    result.append(converted)
                    verbose_logger.debug("Chat provider:   -> %s", converted)
                elif (
                    is_unrendered_block_without_text(item)
                    or _is_replayed_as_reasoning(item, role)
                    or _is_reasoning_item_without_text(item)
                ):
                    verbose_logger.debug("Chat provider:   block has no text to render; skipped")
                elif isinstance(item, dict):
                    # Handle multimodal content
                    original_type = item.get("type")
                    if original_type == "text":
                        converted = with_prompt_cache_breakpoint(
                            self._convert_content_str_to_input_text(item.get("text", ""), role),
                            _bridged_prompt_cache_breakpoint(
                                item.get("prompt_cache_breakpoint"), drop_params, target_trims_breakpoints
                            ),
                        )
                        result.append(converted)
                        verbose_logger.debug("Chat provider:   text -> %s", converted)
                    elif original_type == "image_url":
                        # Map to responses API image format
                        converted = with_prompt_cache_breakpoint(
                            cast(
                                dict,
                                self._convert_content_to_responses_format_image(
                                    cast(ChatCompletionImageObject, item), role
                                ),
                            ),
                            _bridged_prompt_cache_breakpoint(
                                item.get("prompt_cache_breakpoint"), drop_params, target_trims_breakpoints
                            ),
                        )
                        result.append(converted)
                        verbose_logger.debug("Chat provider:   image_url -> %s", converted)
                    elif original_type == "input_audio":
                        converted = with_prompt_cache_breakpoint(
                            {"type": "input_audio", "input_audio": item.get("input_audio")},
                            _bridged_prompt_cache_breakpoint(
                                item.get("prompt_cache_breakpoint"), drop_params, target_trims_breakpoints
                            ),
                        )
                        result.append(converted)
                        verbose_logger.debug("Chat provider:   input_audio -> %s", converted)
                    else:
                        # Try to map other types to responses API format
                        item_type = original_type or "input_text"
                        if item_type == "image":
                            converted = {"type": "input_image", **item}
                            result.append(converted)
                            verbose_logger.debug("Chat provider:   image -> %s", converted)
                        elif item_type == "file":
                            converted = with_prompt_cache_breakpoint(
                                _input_file_from_file_value(
                                    cast("ChatCompletionFileObject", item).get("file"),  # cast-ok: type tag checked
                                ),
                                _bridged_prompt_cache_breakpoint(
                                    item.get("prompt_cache_breakpoint"), drop_params, target_trims_breakpoints
                                ),
                            )
                            result.append(converted)
                            verbose_logger.debug("Chat provider:   file -> %s", converted)
                        elif item_type == "tool_reference":
                            verbose_logger.debug(
                                "Chat provider:   tool_reference has no responses API equivalent; skipped"
                            )
                        elif item_type in [
                            "input_text",
                            "input_image",
                            "output_text",
                            "refusal",
                            "input_file",
                            "computer_screenshot",
                            "summary_text",
                        ]:
                            # Already in responses API format
                            result.append(item)
                            verbose_logger.debug("Chat provider:   passthrough -> %s", item)
                        else:
                            # Default to input_text for unknown types
                            converted = with_prompt_cache_breakpoint(
                                self._convert_content_str_to_input_text(str(item.get("text", item)), role),
                                _bridged_prompt_cache_breakpoint(
                                    item.get("prompt_cache_breakpoint"), drop_params, target_trims_breakpoints
                                ),
                            )
                            result.append(converted)
                            verbose_logger.debug("Chat provider:   unknown(%s) -> %s", original_type, converted)
            verbose_logger.debug("Chat provider: Final converted content: %s", result)
            return result
        else:
            result = [self._convert_content_str_to_input_text(str(content), role)]
            verbose_logger.debug("Chat provider: Other content type -> %s", result)
            return result

    def _convert_tools_to_responses_format(
        self, tools: list[dict[str, object]], drop_params: bool = False
    ) -> list["ALL_RESPONSES_API_TOOL_PARAMS"]:
        """Convert chat completion tools to responses API tools format"""
        tool_search: Final[Literal["hosted", "client", "absent"]] = (
            "client"
            if any(tool.get("type") == "tool_search" and tool.get("execution") == "client" for tool in tools)
            else "hosted"
            if any(tool.get("type") == "tool_search" or is_anthropic_tool_search_chat_tool(tool) for tool in tools)
            else "absent"
        )
        responses_tools: Final[list[ALL_RESPONSES_API_TOOL_PARAMS]] = []
        for tool in tools:
            # convert function tool from chat completion to responses API format
            if tool.get("type") == "function" and isinstance(function_payload := tool.get("function"), dict):
                function_tool = cast(ChatCompletionToolParamFunctionChunk, function_payload)  # cast-ok: client tool
                responses_tools.append(
                    FunctionToolParam(
                        name=function_tool["name"],
                        parameters=function_tool.get("parameters"),
                        strict=function_tool.get("strict"),
                        type="function",
                        description=function_tool.get("description"),
                        **_defer_loading_field(tool, function_tool, tool_search=tool_search, drop_params=drop_params),
                    )
                )
            elif tool.get("type") == "custom" and isinstance(custom_payload := tool.get("custom"), dict):
                from litellm.litellm_core_utils.prompt_templates.common_utils import (
                    convert_custom_tool_format_to_responses_shape,
                )

                flat_custom = CustomToolParam(type="custom", name=custom_payload.get("name", ""))
                if custom_payload.get("description") is not None:
                    flat_custom["description"] = custom_payload["description"]
                if isinstance(custom_payload.get("format"), dict):
                    flat_custom["format"] = convert_custom_tool_format_to_responses_shape(custom_payload["format"])
                responses_tools.append(flat_custom)
            else:
                responses_tools.append(
                    _without_dropped_defer_loading(tool, tool_search=tool_search, drop_params=drop_params)
                )

        return cast(list["ALL_RESPONSES_API_TOOL_PARAMS"], responses_tools)

    def _extract_extra_body_params(self, optional_params: Mapping[str, object]) -> Mapping[str, object]:
        """
        Extract extra_body from optional_params and separate supported Responses API params
        from unsupported ones. Supported params are moved to top-level optional_params,
        unsupported params remain in extra_body.
        """
        lifted: Final = _extra_body_params_to_lift(optional_params)
        extra_body: Final = as_str_mapping(optional_params.get("extra_body")) or {}
        remaining: Final = {
            key: value
            for key, value in extra_body.items()
            if key not in lifted and key not in _RESERVED_EXTRA_BODY_PARAMS
        }
        return {
            **{key: value for key, value in optional_params.items() if key != "extra_body"},
            **lifted,
            **({"extra_body": remaining} if remaining else {}),
        }

    def map_reasoning_effort(
        self, reasoning_effort: object, model: str | None = None, custom_llm_provider: str | None = None
    ) -> Reasoning:
        # If dict is passed, convert it directly to Reasoning object
        if isinstance(reasoning_effort, dict):
            return Reasoning(
                **cast(Reasoning, reasoning_effort)  # cast-ok: dict is forwarded verbatim to the provider
            )

        summary: Final = opt_in_auto_reasoning_summary(model, custom_llm_provider)
        return (
            Reasoning(effort=reasoning_effort)
            if summary is None
            else Reasoning(effort=reasoning_effort, summary=summary)
        )

    _map_reasoning_effort = map_reasoning_effort

    def _add_web_search_tool(
        self,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        web_search_options: object,
    ) -> None:
        """
        Add web search tool to responses API request.

        Args:
            responses_api_request: The responses API request dict to modify
            web_search_options: Web search configuration (dict or other value)
        """
        if "tools" not in responses_api_request or responses_api_request["tools"] is None:
            responses_api_request["tools"] = []

        # Get the tools list with proper type narrowing
        tools = responses_api_request["tools"]
        if tools is None:
            tools = []
            responses_api_request["tools"] = tools

        web_search_tool: Final[dict[str, object]] = {"type": "web_search"}
        if isinstance(web_search_options, dict):
            web_search_tool.update(web_search_options)

        # Cast to Any to match the expected union type for tools list items
        tools.append(cast(Any, web_search_tool))

    def transform_response_format_to_text_format(self, response_format: object) -> "ResponseText | None":
        return self._transform_response_format_to_text_format(response_format)

    def _transform_response_format_to_text_format(self, response_format: object) -> "ResponseText | None":
        """
        Transform Chat Completion response_format parameter to Responses API text.format parameter.

        Chat Completion response_format structure:
        {
            "type": "json_schema",
            "json_schema": {
                "name": "schema_name",
                "schema": {...},
                "strict": True
            }
        }

        Responses API text parameter structure:
        {
            "format": {
                "type": "json_schema",
                "name": "schema_name",
                "schema": {...},
                "strict": True
            }
        }
        """
        if not response_format:
            return None

        if isinstance(response_format, dict):
            format_type: Final = response_format.get("type")

            if format_type == "json_schema":
                json_schema: Final = response_format.get("json_schema", {})
                return {
                    "format": {
                        "type": "json_schema",
                        "name": json_schema.get("name", "response_schema"),
                        "schema": json_schema.get("schema", {}),
                        "strict": json_schema.get("strict", False),
                    }
                }
            elif format_type == "json_object":
                return {"format": {"type": "json_object"}}
            elif format_type == "text":
                return {"format": {"type": "text"}}

        return None

    @staticmethod
    def _convert_annotations_to_chat_format(
        annotations: Iterable[object] | None,
    ) -> list[ChatCompletionAnnotation] | None:
        """
        Convert annotations from Responses API to Chat Completions format.

        Annotations are already in compatible format between both APIs,
        so we just need to convert Pydantic models to dicts.
        """
        if not annotations:
            return None

        result: Final[list[ChatCompletionAnnotation]] = []
        for annotation in annotations:
            try:
                # Convert Pydantic models to dicts (handles both v1 and v2)
                if has_attributes(annotation, _ModelDumpable, "model_dump"):
                    annotation_dict = annotation.model_dump()
                elif has_attributes(annotation, _LegacyDictable, "dict"):
                    annotation_dict = annotation.dict()
                elif isinstance(annotation, dict):
                    annotation_dict = annotation
                else:
                    # Skip unsupported annotation types
                    verbose_logger.debug("Skipping unsupported annotation type: %s", type(annotation))
                    continue

                result.append(annotation_dict)
            except Exception as e:
                # Skip malformed annotations
                verbose_logger.debug("Skipping malformed annotation: %s, error: %s", annotation, e)
                continue

        return result if result else None


class OpenAiResponsesToChatCompletionStreamIterator(BaseModelResponseIterator):
    def __init__(
        self,
        streaming_response: Union[Iterator[str], AsyncIterator[str], "ModelResponse", "BaseModel"],
        sync_stream: bool,
        json_mode: bool | None = False,
        structured_output: bool = False,
        reasoning_origin: str | None = None,
        replays_openai_history: bool = False,
        streams_reasoning_signatures: bool = False,
    ):
        super().__init__(streaming_response, sync_stream, json_mode)
        self._reasoning_origin: Final = reasoning_origin
        self._relayed_stream: Final = streaming_response
        self._usage_counts_filler: Final = (
            streaming_response if isinstance(streaming_response, FillsMissingUsageCounts) else None
        )
        self._replays_openai_history: Final = replays_openai_history
        self._streams_reasoning_signatures: Final = streams_reasoning_signatures
        self._chat_completion_id: str | None = None
        self._served_service_tier: str | None = None
        self._tool_call_index_map: dict[int, int] = {}  # mutable-ok: per-stream accumulator state
        self._structured_output: Final = structured_output
        self._first_message_item_done: bool = False
        self._message_phases: Mapping[int, Phase] = MappingProxyType({})
        self._reasoning_summary_streamed: bool = False
        self._summary_streamed_outputs: frozenset[int | None] = frozenset()
        self._commentary_texts: tuple[tuple[int | None, io.StringIO], ...] = ()
        self._note_part_starts: Mapping[tuple[int, int], int] = MappingProxyType({})
        self._note_citations: tuple[tuple[int, ChatCompletionAnnotation], ...] = ()
        self._released_note_count: int = 0
        self._notes_released_as_commentary: bool = False
        self._notes_released_as_content: bool = False
        self._answer_streamed: bool = False
        self._tool_arguments_streamed_outputs: frozenset[int] = frozenset()
        self._streamed_content_length: int = 0
        self._content_part_offsets: Mapping[tuple[int, int], int] = MappingProxyType({})
        self._stream_end: Exception | None = None

    def __next__(self) -> Union["GenericStreamingChunk", "ModelResponseStream"]:
        if self._stream_end is not None:
            raise self._stream_end
        try:
            return super().__next__()
        except Exception as stream_end:  # noqa: BLE001  # any upstream failure re-raises after held notes go out
            return self._held_notes_before(stream_end)

    async def __anext__(self) -> Union["GenericStreamingChunk", "ModelResponseStream"]:
        if self._stream_end is not None:
            raise self._stream_end
        try:
            return await super().__anext__()
        except Exception as stream_end:  # noqa: BLE001  # any upstream failure re-raises after held notes go out
            return self._held_notes_before(stream_end)

    def _held_notes_before(self, stream_end: Exception) -> "ModelResponseStream":
        if not self._held_notes():
            raise stream_end
        self._stream_end = stream_end
        released: Final = self._with_held_notes(self._empty_content_chunk(), terminal_event=None)
        return self._with_served_service_tier(self._with_stream_scoped_id(released))

    async def aclose(self) -> None:
        try:
            await aclose_if_supported(self._relayed_stream)
        finally:
            await super().aclose()

    def close(self) -> None:
        try:
            close_if_supported(self._relayed_stream)
        finally:
            super().close()

    def _handle_string_chunk(
        self, str_line: Union[str, "BaseModel"]
    ) -> Union["GenericStreamingChunk", "ModelResponseStream"]:
        from pydantic import BaseModel

        if isinstance(str_line, BaseModel):
            return self.chunk_parser(str_line.model_dump())

        index: Final = str_line.find("data:")
        if index != -1:
            str_line = str_line[index + 5 :]

        return self.chunk_parser(_DECODED_JSON.validate_python(json.loads(str_line)))

    @staticmethod
    def _sequential_tool_call_index(
        tool_call_index_map: dict[int, int] | None,  # mutable-ok: per-stream state, remapped in place
        output_index: int,
    ) -> int:
        """Chat-completions tool_call indices must be 0-based and sequential, but
        Responses API ``output_index`` counts every output item (reasoning,
        message, ...), so the first tool call of a reasoning model arrives at
        output_index >= 1 and strict SSE accumulators (e.g. Cursor agent mode)
        misplace it. When a per-stream map is provided, remap each distinct
        output_index to the next sequential slot; without a map (stateless
        callers), fall back to the raw output_index."""
        if tool_call_index_map is None:
            return output_index
        if output_index not in tool_call_index_map:
            tool_call_index_map[output_index] = len(tool_call_index_map)
        return tool_call_index_map[output_index]

    @staticmethod
    def translate_responses_chunk_to_openai_stream(
        parsed_chunk: object,
        tool_call_index_map: dict[int, int] | None = None,  # mutable-ok: per-stream state, remapped in place
        reasoning_origin: str | None = None,
        replays_openai_history: bool = False,
        structured_output: bool = False,
        item_phase: Phase | None = None,
        reasoning_summary_streamed: bool = False,
        keeps_raw_reasoning_text: bool = False,
        annotation_offset: int = 0,
        notes_in_content: bool = False,
    ) -> "ModelResponseStream":
        """
        Translate a Responses API streaming chunk to OpenAI chat completion streaming format.

        Args:
            parsed_chunk: Dict containing the Responses API event chunk
            tool_call_index_map: Per-stream output_index -> sequential tool_call index map
            reasoning_origin: Origin tag stamped on streamed encrypted reasoning, so replays reach only that origin
            keeps_raw_reasoning_text: Keep a reasoning item's raw `reasoning_text`, which only Messages clients read
            replays_openai_history: Record the completed output's item sequence for the next turn
            structured_output: Only the first answer item became content
            item_phase: Phase of the message item this chunk belongs to
            reasoning_summary_streamed: Whether earlier chunks already streamed reasoning summary text
            annotation_offset: Length of the content streamed before the annotated content part
            notes_in_content: Commentary notes already streamed as content, ahead of a tool call

        Returns:
            ModelResponseStream: OpenAI-formatted streaming chunk

        Raises:
            ValueError: If chunk is invalid or missing required fields
        """
        from litellm.types.llms.openai import ChatCompletionToolCallFunctionChunk
        from litellm.types.utils import (
            ChatCompletionToolCallChunk,
            Delta,
            ModelResponseStream,
            StreamingChoices,
        )

        if not parsed_chunk:
            raise ValueError("Chat provider: Empty parsed_chunk")

        if isinstance(parsed_chunk, BaseModel):
            parsed_chunk = _DECODED_JSON.validate_python(parsed_chunk.model_dump())
        stream_event: Final = parsed_chunk
        if not isinstance(parsed_chunk, dict):
            raise ValueError(f"Chat provider: Invalid chunk type {type(parsed_chunk)}")

        # Handle different event types from responses API
        event_type = parsed_chunk.get("type")
        if isinstance(event_type, ResponsesAPIStreamEvents):
            event_type = event_type.value

        if parsed_chunk.get("object") == "chat.completion.chunk" or (
            event_type is None and isinstance(parsed_chunk.get("choices"), list) and parsed_chunk.get("choices")
        ):
            return ModelResponseStream(**parsed_chunk)

        verbose_logger.debug("Chat provider: Processing event type: %s", event_type)

        if event_type == "response.created":
            # Initial response creation event
            verbose_logger.debug("Chat provider: response.created -> %s", parsed_chunk)
            created_response: Final = parsed_chunk.get("response")
            return ModelResponseStream(
                id=_upstream_response_id(created_response.get("id")) if created_response else None,
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(content=""),
                        finish_reason=None,
                    )
                ],
            )
        elif event_type == "response.output_item.added":
            # New output item added
            output_item = parsed_chunk.get("item", {})
            if output_item.get("type") in ("function_call", "custom_tool_call"):
                converted: Final = tool_call_dict_from_output_item(
                    output_item, parsed_chunk.get("output_index", 0), include_namespace=True
                )
                provider_specific_fields: Final = converted.get("provider_specific_fields")

                function_chunk: Final = ChatCompletionToolCallFunctionChunk(
                    name=converted["function"]["name"] or None,
                    arguments=converted["function"]["arguments"] or parsed_chunk.get("arguments") or "",
                )
                if provider_specific_fields:
                    function_chunk["provider_specific_fields"] = provider_specific_fields

                tool_call_index = OpenAiResponsesToChatCompletionStreamIterator._sequential_tool_call_index(
                    tool_call_index_map, parsed_chunk.get("output_index", 0)
                )
                tool_call_chunk: Final = _ChatToolCallDict(
                    id=converted["id"],
                    index=tool_call_index,
                    type="function",
                    function=function_chunk,
                    **({"provider_specific_fields": provider_specific_fields} if provider_specific_fields else {}),
                )

                return ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(tool_calls=[tool_call_chunk]),
                            finish_reason=None,
                        )
                    ]
                )
        elif event_type in (
            ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
            ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA,
        ):
            content_part: str | None = parsed_chunk.get("delta", None)
            if content_part is not None:
                tool_call_index = OpenAiResponsesToChatCompletionStreamIterator._sequential_tool_call_index(
                    tool_call_index_map, parsed_chunk.get("output_index", 0)
                )
                return ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(
                                tool_calls=[
                                    ChatCompletionToolCallChunk(
                                        id=None,
                                        index=tool_call_index,
                                        type="function",
                                        function=ChatCompletionToolCallFunctionChunk(name=None, arguments=content_part),
                                    )
                                ]
                            ),
                            finish_reason=None,
                        )
                    ]
                )
            else:
                raise ValueError(f"Chat provider: Invalid function argument delta {parsed_chunk}")
        elif event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE:
            # New output item added
            output_item = parsed_chunk.get("item", {})
            if output_item.get("type") in ("function_call", "custom_tool_call"):
                if tool_call_index_map is None:
                    # Stateless callers (the responses guardrail handler extracting
                    # tool calls from a buffered output_item.done) get the complete
                    # tool call; per-stream callers already received it via
                    # output_item.added and the argument delta events
                    return ModelResponseStream(
                        choices=[
                            StreamingChoices(
                                index=0,
                                delta=Delta(
                                    tool_calls=(
                                        tool_call_dict_from_output_item(
                                            output_item, parsed_chunk.get("output_index", 0), include_namespace=True
                                        ),
                                    )
                                ),
                                finish_reason=None,
                            )
                        ]
                    )
                # Do NOT emit finish_reason here — response.completed handles the terminal
                # finish_reason. Emitting "tool_calls" here would prematurely terminate
                # the stream before subsequent tool calls arrive (same fix as #17246 for
                # the message-type branch). The item's fields were already streamed via
                # output_item.added and the argument delta events.
                return ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(),
                            finish_reason=None,
                        )
                    ]
                )
            elif output_item.get("type") == "message":
                # Message completion should NOT emit finish_reason
                # This is the fix for issue #17246 - don't end stream prematurely
                return ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(content=""),
                            finish_reason=None,
                        )
                    ]
                )
        elif event_type == "response.output_text.delta":
            # Content part added to output
            content_part = parsed_chunk.get("delta", None)
            if content_part is not None:
                return ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(content=content_part),
                            finish_reason=None,
                        )
                    ],
                    provider_specific_fields={PHASE_FIELD: item_phase} if item_phase is not None else None,
                )
            else:
                raise ValueError(f"Chat provider: Invalid text delta {parsed_chunk}")
        elif (
            event_type == ResponsesAPIStreamEvents.REFUSAL_DELTA.value
            and isinstance(refusal := require_attributes(stream_event, _StreamEvent, "get").get("delta"), str)
            and refusal
        ):
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(content=refusal),
                        finish_reason=None,
                    )
                ],
                provider_specific_fields={PHASE_FIELD: item_phase} if item_phase is not None else None,
            )
        elif event_type == ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED.value:
            annotation: Final = require_attributes(stream_event, _StreamEvent, "get").get("annotation")
            citation: Final = _STREAM_ITEM.validate_python(annotation) if isinstance(annotation, dict) else None
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(
                            annotations=[_shift_annotation(citation, annotation_offset)]
                            if citation is not None and citation.get("type") == "url_citation"
                            else None
                        ),
                        finish_reason=None,
                    )
                ]
            )
        elif event_type == "response.reasoning_summary_part.added" and reasoning_summary_streamed:
            return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(reasoning_content=" "))])
        elif event_type == "response.reasoning_summary_text.delta":
            content_part = parsed_chunk.get("delta", None)
            if content_part:
                return ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(reasoning_content=content_part),
                        )
                    ]
                )
        elif event_type in _USAGE_BEARING_EVENT_TYPES:
            response_data: Final = parsed_chunk.get("response", {})
            output_items: Final = response_data.get("output", []) if response_data else []

            has_function_calls: Final = any(
                item.get("type") in ("function_call", "custom_tool_call")
                for item in output_items
                if isinstance(item, dict)
            )

            finish_reason: Final = (
                _map_incomplete_reason_to_finish_reason(_incomplete_reason_from_response_payload(response_data))
                if event_type == "response.incomplete"
                else ("tool_calls" if has_function_calls else "stop")
            )

            terminal_reasoning_items_typed: Final = _as_chat_reasoning_items(
                _reasoning_items_from_output_items(
                    _with_reasoning_origin(output_items, reasoning_origin), keeps_raw_text=keeps_raw_reasoning_text
                )
            )
            output_payload: Final = cast(object, output_items)  # cast-ok: untyped
            tool_search_fields: Final = _tool_search_provider_fields(
                _tool_search_items_from_output_items(output_payload)
            )

            usage = None
            if response_data.get("usage"):
                from litellm.responses.utils import ResponseAPILoggingUtils

                usage = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response_data.get("usage"))
            provider_metadata: Final = responses_provider_metadata(response_data)
            served_service_tier: Final = response_data.get("service_tier")
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(
                            content=None if replays_openai_history else "",
                            reasoning_items=terminal_reasoning_items_typed,
                            provider_specific_fields=(
                                completed_stream_history(
                                    output_payload,
                                    tool_search_fields,
                                    completed=event_type == "response.completed",
                                    structured_output=structured_output,
                                    notes_in_content=notes_in_content,
                                )
                                if replays_openai_history
                                else tool_search_fields
                            ),
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=usage,
                provider_specific_fields=dict(provider_metadata) or None,
                **(
                    MappingProxyType({"service_tier": served_service_tier})
                    if isinstance(served_service_tier, str)
                    else MappingProxyType({})
                ),
            )
        else:
            pass
        # For any unhandled event types, create a minimal valid chunk or skip
        verbose_logger.debug("Chat provider: Unhandled event type '%s', creating empty chunk", event_type)

        # Return a minimal valid chunk for unknown events
        return ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=""),
                    finish_reason=None,
                )
            ]
        )

    def chunk_parser(self, chunk: object) -> "ModelResponseStream":
        """
        Parse a Responses API streaming chunk and convert to OpenAI format.

        Args:
            chunk: Dict containing the Responses API event chunk

        Returns:
            ModelResponseStream: OpenAI-formatted streaming chunk
        """
        verbose_logger.debug("Chat provider: transform_streaming_response called with chunk: %s", chunk)
        event: Final = self._with_missing_usage_counts_filled(require_attributes(chunk, _StreamEvent, "get"))
        self._remember_served_service_tier(event)
        self._remember_message_phase(event)
        reasoning_chunk: Final = (
            _reasoning_done_stream_chunk(event, self._summary_streamed_outputs, self._reasoning_origin)
            if self._streams_reasoning_signatures
            else None
        )
        output_index: Final = _stream_output_index(event) or 0
        unstreamed_tool_arguments: Final = (
            _complete_tool_arguments(event)
            if output_index in self._tool_call_index_map and output_index not in self._tool_arguments_streamed_outputs
            else None
        )
        commentary_delta: Final = self._buffer_commentary(event)
        translated: Final = (
            self._empty_content_chunk()
            if commentary_delta or self._is_message_content_after_structured_answer(event)
            else reasoning_chunk
            if reasoning_chunk is not None
            else _tool_arguments_stream_chunk(unstreamed_tool_arguments, self._tool_call_index_map[output_index])
            if unstreamed_tool_arguments
            else OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
                event,
                tool_call_index_map=self._tool_call_index_map,
                reasoning_origin=self._reasoning_origin,
                replays_openai_history=self._replays_openai_history,
                structured_output=self._structured_output,
                item_phase=self._item_phase(event),
                reasoning_summary_streamed=self._reasoning_summary_streamed,
                keeps_raw_reasoning_text=self._streams_reasoning_signatures,
                annotation_offset=self._content_part_offset(event),
                notes_in_content=self._notes_released_as_content,
            )
        )
        if translated.choices[0].delta.content:
            self._answer_streamed = True
        if unstreamed_tool_arguments or _starts_streaming_tool_arguments(event):
            self._tool_arguments_streamed_outputs = self._tool_arguments_streamed_outputs | {output_index}
        if self._structured_output and self._answer_streamed and _is_message_item_done(event):
            self._first_message_item_done = True
        if _responses_event_type(event) == "response.reasoning_summary_text.delta" and event.get("delta"):
            self._reasoning_summary_streamed = True
            self._summary_streamed_outputs = self._summary_streamed_outputs | {_stream_output_index(event)}
        released: Final = self._release_commentary(event, translated)
        self._streamed_content_length += sum(len(choice.delta.content or "") for choice in released.choices)
        return self._with_served_service_tier(self._with_stream_scoped_id(released))

    def _buffer_commentary(self, chunk: _StreamEvent) -> bool:
        event: Final = _responses_event_type(chunk)
        index: Final = _stream_output_index(chunk)
        item: Final = as_str_mapping(chunk.get("item"))
        if event == "response.output_item.added" and item and item.get("phase") == "commentary":
            self._commentary_texts = (*self._commentary_texts, (index, io.StringIO()))
        if event not in _CONTENT_PART_TEXT_EVENTS:
            return False
        position: Final = next(
            (
                position
                for position, (note_index, _) in reversed(tuple(enumerate(self._commentary_texts)))
                if note_index == index
            ),
            None,
        )
        if position is None:
            return False
        note: Final = self._commentary_texts[position][1]
        part: Final = (position, _stream_content_index(chunk))
        if part not in self._note_part_starts:
            self._note_part_starts = MappingProxyType({**self._note_part_starts, part: len(note.getvalue())})
        text: Final = chunk.get("delta")
        annotation: Final = chunk.get("annotation")
        if isinstance(text, str):
            note.write(text)
        elif isinstance(annotation, dict) and annotation.get("type") == "url_citation":
            citation: Final = _shift_annotation(_STREAM_ITEM.validate_python(annotation), self._note_part_starts[part])
            self._note_citations = (*self._note_citations, (position, citation))
        return True

    def _release_commentary(self, chunk: _StreamEvent, translated: "ModelResponseStream") -> "ModelResponseStream":
        """Notes are held until the answer starts, a tool call starts, or the response ends, since only
        then is it known whether they are ``commentary`` or content, and go out in front of what follows.
        A note after the answer started can only be ``commentary``, so it goes out when its item ends,
        never on the terminal chunk, whose usage makes the stream log a copy a guardrail's rewrite misses."""
        choice: Final = translated.choices[0]
        terminal: Final = _responses_event_type(chunk) in ("response.completed", "response.incomplete")
        failed: Final = _responses_event_type(chunk) in ("response.failed", "error")
        starts_tool_call: Final = bool(choice.delta.tool_calls) and not self._answer_streamed
        ends_note_after_answer: Final = self._answer_streamed and _is_message_item_done(chunk)
        if not (terminal or failed or choice.delta.content or starts_tool_call or ends_note_after_answer):
            return translated
        return self._with_held_notes(translated, terminal_event=chunk if terminal else None)

    def _held_notes(self) -> str:
        texts: Final = (note.getvalue() for _, note in self._commentary_texts[self._released_note_count :])
        return "\n\n".join(text for text in texts if text)

    def _held_note_starts(self) -> Mapping[int, int]:
        held: Final = tuple(
            (position, len(note.getvalue()))
            for position, (_, note) in enumerate(self._commentary_texts)
            if position >= self._released_note_count and note.getvalue()
        )
        starts: Final = accumulate((length + 2 for _, length in held), initial=0)
        return dict(zip((position for position, _ in held), starts))

    def _with_held_notes(
        self, translated: "ModelResponseStream", terminal_event: _StreamEvent | None
    ) -> "ModelResponseStream":
        choice: Final = translated.choices[0]
        terminal: Final = terminal_event is not None
        text: Final = self._held_notes()
        note_starts: Final = self._held_note_starts()
        self._released_note_count = len(self._commentary_texts)
        notes_in_content: Final = self._notes_released_as_content
        if text and not self._answer_streamed:
            self._notes_released_as_content = True
            content_start: Final = self._streamed_content_length + (2 if notes_in_content else 0)
            citations: Final = [
                _shift_annotation(citation, content_start + note_starts[position])
                for position, citation in self._note_citations
                if position in note_starts
            ]
            content_delta: Final = choice.delta.model_copy(
                update={
                    "content": ("\n\n" if notes_in_content else "") + text,
                    **({"annotations": citations} if citations else {}),
                }
            )
            return translated.model_copy(
                update={
                    "choices": [choice.model_copy(update={"delta": content_delta})],
                    "provider_specific_fields": {
                        **(translated.provider_specific_fields or {}),
                        PHASE_FIELD: "commentary",
                    },
                }
            )
        released_before: Final = self._notes_released_as_commentary
        self._notes_released_as_commentary = released_before or bool(text)
        if not text and not (terminal and (released_before or notes_in_content)):
            return translated
        dropped: Final[frozenset[str]] = (
            COMMENTARY_FIELDS if notes_in_content else frozenset({"commentary"}) if released_before else frozenset()
        )
        annotations: Final = (
            _completed_commentary_annotations(terminal_event)
            if terminal_event is not None and not notes_in_content
            else ()
        )
        carried: Final[Mapping[str, object]] = choice.delta.provider_specific_fields or {}
        fields: Final = {
            **{key: value for key, value in carried.items() if key not in dropped},
            **({"commentary": text} if text else {}),
            **({"commentary_annotations": list(annotations)} if annotations else {}),
        }
        delta: Final = choice.delta.model_copy(update={"provider_specific_fields": fields or None})
        return translated.model_copy(update={"choices": [choice.model_copy(update={"delta": delta})]})

    def _with_missing_usage_counts_filled(self, event: _StreamEvent) -> _StreamEvent:
        if _responses_event_type(event) not in _USAGE_BEARING_EVENT_TYPES:
            return event
        fields: Final = as_str_mapping(event)
        response: Final = as_str_mapping(event.get("response"))
        if fields is None or response is None or self._usage_counts_filler is None:
            return event
        filled: Final = self._usage_counts_filler.usage_with_missing_counts_filled(response.get("usage"))
        if filled is None:
            return event
        return {**fields, "response": {**response, "usage": filled}}

    def _is_message_content_after_structured_answer(self, chunk: _StreamEvent) -> bool:
        """Under a structured response_format the first answer item is the whole document, so
        text and annotations from any later message item are dropped, matching the non-stream fold."""
        return (
            self._structured_output
            and self._first_message_item_done
            and _responses_event_type(chunk)
            in (ResponsesAPIStreamEvents.REFUSAL_DELTA.value, *_CONTENT_PART_TEXT_EVENTS)
        )

    def _content_part_offset(self, chunk: _StreamEvent) -> int:
        """Annotation indices count from the start of their own content part, while the stream
        joins every part into one content string, as the non-stream fold does."""
        if _responses_event_type(chunk) not in _CONTENT_PART_TEXT_EVENTS:
            return 0
        part: Final = (_stream_output_index(chunk) or 0, _stream_content_index(chunk))
        if part not in self._content_part_offsets:
            self._content_part_offsets = MappingProxyType(
                {**self._content_part_offsets, part: self._streamed_content_length}
            )
        return self._content_part_offsets[part]

    @staticmethod
    def _empty_content_chunk() -> "ModelResponseStream":
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content=""), finish_reason=None)])

    def _remember_message_phase(self, chunk: _StreamEvent) -> None:
        if (
            not self._replays_openai_history
            or _responses_event_type(chunk) != ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED.value
        ):
            return
        output_index: Final = chunk.get("output_index")
        phase: Final = message_item_phase(chunk.get("item"))
        if isinstance(output_index, int) and phase is not None:
            self._message_phases = MappingProxyType({**self._message_phases, output_index: phase})

    def _item_phase(self, chunk: _StreamEvent) -> Phase | None:
        output_index: Final = chunk.get("output_index")
        return self._message_phases.get(output_index) if isinstance(output_index, int) else None

    def _remember_served_service_tier(self, chunk: _StreamEvent) -> None:
        response_payload: Final = chunk.get("response")
        if not isinstance(response_payload, dict):
            return
        served_tier: Final = response_payload.get("service_tier")
        if isinstance(served_tier, str) and served_tier:
            self._served_service_tier = served_tier

    def _with_served_service_tier(self, chunk: "ModelResponseStream") -> "ModelResponseStream":
        if self._served_service_tier is not None and chunk.model_dump().get("service_tier") is None:
            setattr(chunk, "service_tier", self._served_service_tier)  # noqa: B010  # pydantic extra, not a declared field
        return chunk

    def _with_stream_scoped_id(self, chunk: "ModelResponseStream") -> "ModelResponseStream":
        if self._chat_completion_id is None:
            self._chat_completion_id = chunk.id
        else:
            chunk.id = self._chat_completion_id
        return chunk
