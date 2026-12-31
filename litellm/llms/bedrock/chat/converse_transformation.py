"""
Translating between OpenAI's `/chat/completion` format and Amazon's `/converse` format
"""

import copy
import json
import re
import time
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import accumulate, chain, takewhile
from typing import TYPE_CHECKING, Final, Literal, cast, overload

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.anthropic_beta_gated_fields import active_beta_values, log_beta_gated_strips, strip_beta_gated_thinking
from litellm.anthropic_beta_headers_manager import filter_and_transform_beta_headers
from litellm.constants import (
    BEDROCK_MIN_THINKING_BUDGET_TOKENS,
    DEFAULT_MAX_RECURSE_DEPTH,
    DROP_UNSUPPORTED_PARAMS_HINT,
    JSON_MODE_PREAMBLE_TEXT_KEY,
    RESPONSE_FORMAT_TOOL_NAME,
    RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION,
)
from litellm.exceptions import BadRequestError
from litellm.integrations.anthropic_cache_control_hook import (
    MAX_CACHE_CONTROL_BLOCKS,
    AnthropicCacheControlHook,
    configured_injection_points,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    drops_unsupported_params,
    filter_exceptions_from_params,
    filter_internal_params,
    map_finish_reason,
    safe_deep_copy,
    single_log_line,
)
from litellm.litellm_core_utils.get_litellm_params import stored_control_options
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    invalid_type_message,
    thinking_block_without_text_offset,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    BedrockConverseMessagesProcessor,
    _bedrock_converse_messages_pt,
    _bedrock_tools_pt,
    assistant_turns_as_converse_sends_them,
    make_valid_bedrock_tool_name,
    user_turns_as_converse_sends_them,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    drop_lookaround_regex_patterns,
    is_object_schema,
    tool_with_sanitized_parameters,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    CONVERTED_SYSTEM_NOTE,
    is_system_message,
    message_field,
    parts_of,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    native_redacted_thinking_data,
    parse_content_for_reasoning,
)
from litellm.litellm_core_utils.reasoning_effort_utils import (
    OPAQUE_VALUE,
    reasoning_effort_from_thinking_silently,
    warn_dropped_reasoning,
)
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.tool_fields import (
    claude_toolset_type,
    tool_params_without_hosted_mcp,
    tools_without_claude_toolsets,
)
from litellm.llms.anthropic.chat.transformation import (
    DROP_UNSUPPORTED_ADAPTIVE_THINKING_WARNING,
    DROP_UNSUPPORTED_EFFORT_WARNING,
    DROP_UNSUPPORTED_OUTPUT_CONFIG_WARNING,
    REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT,
    AnthropicConfig,
    tools_without_unsupported_tool_search,
    without_malformed_thinking_blocks,
)
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.llms.base_llm.base_utils import (
    ResponseFormatSchema,
    answer_object_or_encoded_object,
    decoded_answer_object,
    response_format_answer_json,
    response_format_schema,
)
from litellm.llms.base_llm.base_utils import (
    as_json_object as as_json_value_object,
)
from litellm.llms.base_llm.chat.transformation import REQUEST_PARAMS, BaseConfig, BaseLLMException
from litellm.llms.bedrock.chat.converse_to_openai import as_json_object
from litellm.llms.bedrock.chat.document_cache_points import place_document_cache_points
from litellm.llms.bedrock.chat.tool_result_images import place_tool_result_images
from litellm.llms.bedrock.chat.tool_use_ids import with_mistral_tool_use_ids
from litellm.llms.bedrock.common_utils import (
    CONVERSE_PLACEHOLDER_TOOL_NAME,
    bedrock_chat_uses_native_structured_output,
    bedrock_cleaned_output_schema,
    bedrock_converse_min_max_tokens,
    bedrock_converse_rejects_assistant_prefill,
    bedrock_deployment_may_serve_claude,
    bedrock_model_is_in_catalog,
    bedrock_model_is_unknown,
    bedrock_model_supports_regex_lookaround,
    bedrock_native_output_format,
    bedrock_native_output_retry_requested,
    bedrock_supports_tool_search,
    deployment_model_info,
    resolve_bedrock_service_tier,
)
from litellm.llms.bedrock.request_metadata import (
    bedrock_request_metadata_headers,
    bedrock_request_metadata_is_rewritten,
    bedrock_request_metadata_violation,
    caller_request_metadata_violations_are_dropped,
    merge_bedrock_invoke_headers,
    resolve_bedrock_request_metadata,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.anthropic import (
    ANTHROPIC_CLIENT_TOOLSET_PREFIXES,
    ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER,
)
from litellm.types.llms.bedrock import *
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAnnotation,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionCachedContent,
    ChatCompletionGuardedTextObject,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionResponseMessage,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
    ChatCompletionUserMessage,
    OpenAIChatCompletionToolParam,
    OpenAIMessageContentListBlock,
)
from litellm.types.utils import (
    CacheCreationTokenDetails,
    ChatCompletionMessageToolCall,
    CompletionTokensDetailsWrapper,
    Function,
    Message,
    ModelResponse,
    PromptTokensDetailsWrapper,
    ServerToolUse,
    Usage,
)
from litellm.utils import (
    EXTRA_BODY_ROUTING_KEYS,
    add_dummy_tool,
    any_assistant_message_has_thinking_blocks,
    has_tool_call_blocks,
    last_assistant_with_tool_calls_has_no_thinking_blocks,
    supports_reasoning,
    thinking_param_needs_replayed_thinking_blocks,
    token_counter,
)

from ..application_inference_profile import found_claude_profile_model, rejects_budget_thinking
from ..common_utils import (
    DROP_DISABLED_REASONING_EFFORT_WARNING,
    TASK_BUDGET_BETAS,
    BedrockError,
    BedrockModelInfo,
    bedrock_cache_point_ttl_supported,
    bedrock_capability_model,
    bedrock_converse_supports_parallel_tool_use_config,
    bedrock_converse_takes_reasoning_effort_block,
    bedrock_model_accepts_cache_points,
    bedrock_model_accepts_tool_cache_points,
    bedrock_model_known_to_accept_cache_points,
    bedrock_reasoning_effort_disabled,
    bedrock_rejects_stop_sequences,
    bedrock_row_rejects_stop_sequences,
    bedrock_unknown_reasoning_effort_message,
    get_anthropic_beta_from_headers,
    get_bedrock_tool_name,
    is_bedrock_application_inference_profile_arn,
    normalize_bedrock_opus_output_config_effort,
    task_budget_betas,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_LITELLM_ONLY_REQUEST_PARAMS: Final = frozenset(
    (*AWS_AUTH_PARAM_KEYS, "aws_region_name", "aws_bedrock_runtime_endpoint", "stream")
)

UNRESOLVED_ARN_BASE_MODEL_EXAMPLE: Final = "us.anthropic.claude-fable-5-2"
UNRESOLVED_ARN_BASE_MODEL_TARGET: Final = (
    "the model the profile points at, either as its Bedrock model ID "
    f"(for example `{UNRESOLVED_ARN_BASE_MODEL_EXAMPLE}`) or as the ARN of the system inference profile or "
    "foundation model the profile was created from"
)
UNRESOLVED_ARN_SDK_BASE_MODEL_ADVICE: Final = (
    "On a direct SDK call, pass that value as the `base_model` argument instead."
)
ADAPTIVE_THINKING_ON_UNRESOLVED_ARN_WARNING: Final = (
    "Sending adaptive `thinking` as a fixed thinking budget for model=%s: an application inference profile ARN "
    "does not name its model, so LiteLLM cannot tell whether it supports adaptive thinking. Set "
    f"`model_info.base_model` on the deployment to {UNRESOLVED_ARN_BASE_MODEL_TARGET}. "
    f"{UNRESOLVED_ARN_SDK_BASE_MODEL_ADVICE} LiteLLM then sends adaptive thinking as requested."
)

# Computer use tool prefixes supported by Bedrock
BEDROCK_COMPUTER_USE_TOOLS: Final = [
    "computer_use_preview",
    "computer_",
    "bash_",
    "text_editor_",
    *ANTHROPIC_CLIENT_TOOLSET_PREFIXES,
]
BEDROCK_OPENAI_COMPAT_MIN_MAX_TOKENS: Final = 16
NOVA_GROUNDING_TOOL_NAME: Final = "nova_grounding"


def is_nova_grounding_tool_use(tool_use: ToolUseBlock | ToolUseBlockStartEvent) -> bool:
    return tool_use["name"] == NOVA_GROUNDING_TOOL_NAME and "type" in tool_use


# Beta header patterns that are not supported by Bedrock Converse API
# These will be filtered out to prevent errors
UNSUPPORTED_BEDROCK_CONVERSE_BETA_PATTERNS: Final = [
    "advanced-tool-use",  # Bedrock Converse doesn't support advanced-tool-use beta headers
    "prompt-caching",  # Prompt caching not supported in Converse API
    "compact-2026-01-12",  # The compact beta feature is not currently supported on the Converse and ConverseStream APIs
]


_TOOLS_AS_SENT: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_JSON_VALUE: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_TOOLS_AS_RECEIVED: Final = TypeAdapter(list[object])
_TOOL_CONFIG_PLACEHOLDER: Final = ChatCompletionToolParam(
    type="function",
    function=ChatCompletionToolParamFunctionChunk(
        name=CONVERSE_PLACEHOLDER_TOOL_NAME,
        description="Bedrock requires a tool here. It does nothing, so never call it.",
        parameters={"type": "object", "properties": {}},
    ),
)
_SCHEMA_PARAMS: Final = frozenset({"tools", "output_config"})
_SCHEMA_LIST_KEYS: Final = frozenset({"enum", "examples"})
_SCHEMA_VALUE_KEYS: Final = frozenset({"const", "default"})
_SCHEMA_NAME_MAP_KEYS: Final = frozenset(
    {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}
)
_JSON_LIST: Final = TypeAdapter(list[object])


@with_config(ConfigDict(extra="allow", strict=True))
class _ToolCallInContent(TypedDict):
    name: ReadOnly[str]


_TOOL_CALL_IN_CONTENT: Final = TypeAdapter(_ToolCallInContent)


def _response_format_schema_as_sent(tools: Sequence[Mapping[str, object]] | None) -> ResponseFormatSchema | None:
    functions: Final = (as_str_mapping(tool.get("function")) for tool in tools or ())
    json_tool: Final = next(
        (
            function
            for function in functions
            if function is not None and function.get("name") == RESPONSE_FORMAT_TOOL_NAME
        ),
        None,
    )
    return None if json_tool is None else response_format_schema(json_tool.get("parameters"))


def _answer_written_as_json_tool_call(text: str) -> str | None:
    envelope: Final = decoded_answer_object(text) or {}
    answers: Final = (answer_object_or_encoded_object(envelope.get(key)) for key in ("arguments", "parameters"))
    payload: Final = next((answer for answer in answers if answer is not None), None)
    return None if payload is None else response_format_answer_json(payload)


def _wraps_only_properties(json_object: Mapping[str, object]) -> bool:
    return len(json_object) == 1 and "properties" in json_object


def _answers_with_its_properties_field(schema: ResponseFormatSchema | None, wrapped: object) -> bool:
    if schema is None or "properties" not in schema.declared_names or not schema.required_names <= {"properties"}:
        return False
    inner: Final = as_json_value_object(wrapped)
    return inner is None or not schema.fits_as_the_whole_answer(inner) or schema.properties_field_holds(inner)


CLAUDE_ON_BEDROCK_INVOKE_REMEDY: Final = " This model runs tool search on Bedrock through `bedrock/invoke/<model>`."
_DEPLOYMENT_PARAMS: Final = TypeAdapter(Mapping[str, object])


def _deployment_user_continue_message(litellm_params: Mapping[str, object]) -> ChatCompletionUserMessage | None:
    return cast(  # cast-ok: inference spreads this same deployment value into the continue message
        ChatCompletionUserMessage | None, as_str_mapping(litellm_params.get("user_continue_message"))
    )


def _is_nonempty_text_part(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    return fields is not None and fields.get("type") == "text" and bool(fields.get("text"))


def _system_text_converse_sends(message: AllMessageValues) -> AllMessageValues | None:
    content: Final = message_field(message, "content")
    if isinstance(content, str):
        return message if content else None
    text_parts: Final = [part for part in parts_of(content) if _is_nonempty_text_part(part)]
    return (
        cast(AllMessageValues, {**message, "content": text_parts})  # cast-ok: the same system message, text parts only
        if text_parts
        else None
    )


def _anthropic_tool_choice(tool_choice: object) -> Mapping[str, str] | None:
    match tool_choice:
        case {"tool": {"name": str() as name}}:
            return {"type": "tool", "name": name}
        case {"any": object()}:
            return {"type": "any"}
        case {"auto": object()}:
            return {"type": "auto"}
        case _:
            return None


TOOLSET_MEMBER_TOOL_CHOICE_DROP_WARNING: Final = (
    "Dropping tool_choice naming %s for model=%s on bedrock (drop_params=True) because Bedrock cannot force a "
    "member of a Claude toolset."
)


def _tool_name(tool: object) -> str | None:
    match tool:
        case {"name": str() as name}:
            return name
        case _:
            return None


def _tool_choice_bedrock_can_address(
    tool_choice: ToolChoiceValuesBlock | None,
    declared_tool_names: frozenset[str],
    riding_tools: Sequence[object],
    model: str,
    drop_params: bool,
) -> ToolChoiceValuesBlock | None:
    match tool_choice:
        case {"tool": {"name": str() as name}} if (
            name not in declared_tool_names
            and drops_unsupported_params(drop_params)
            and any(claude_toolset_type(tool) is not None for tool in riding_tools)
        ):
            verbose_logger.warning(
                TOOLSET_MEMBER_TOOL_CHOICE_DROP_WARNING, single_log_line(name), single_log_line(model)
            )
            return None
        case _:
            return tool_choice


def _tools_without_claude_toolsets_off_claude(
    tools: Sequence[object], model: str, deployment_base_model: object, drop_params: bool
) -> Sequence[object]:
    if bedrock_deployment_may_serve_claude(model, deployment_base_model):
        return tools
    return tools_without_claude_toolsets(tools, model=model, route="bedrock", drop_params=drop_params)


def _tools_the_model_accepts(
    tools: Sequence[Mapping[str, object]], model: str, litellm_params: Mapping[str, object] | None
) -> list[Mapping[str, object]]:
    if bedrock_model_supports_regex_lookaround(model, litellm_params):
        return list(tools)
    return [tool_with_sanitized_parameters(tool, drop_lookaround_regex_patterns) for tool in tools]


_OUTPUT_CONFIG_BLOCK: Final = TypeAdapter(OutputConfigBlock)
_DEEPSEEK_THINKING_REASON: Final = "DeepSeek on Bedrock reasons natively and takes no thinking field."
_DEEPSEEK_R1_EFFORT_REASON: Final = "DeepSeek R1 on Bedrock always reasons and rejects reasoning_effort."
_OUTPUT_CONFIG_NORMALIZED: Final = "_output_config_normalized"
_OUTPUT_CONFIG_EFFORT_OUTRANKED: Final = "_output_config_effort_outranked"


def _effort_block_thinking_effort(thinking: object, *, drop_params: bool) -> str | None:
    fields: Final = as_str_mapping(thinking)
    if fields is not None and fields.get("type") == "disabled":
        return "none"
    return reasoning_effort_from_thinking_silently(thinking, drop_params=drop_params)


def _effort_outranks_output_config(request_params: object, *, drop_params: bool) -> bool:
    params: Final = as_str_mapping(request_params) or {}
    if isinstance(params.get("reasoning_effort"), str):
        return True
    thinking: Final = params.get("thinking")
    return thinking is not None and _effort_block_thinking_effort(thinking, drop_params=drop_params) is not None


def _with_extra_body_fields(params: Mapping[str, object], drop_params: bool) -> Mapping[str, object]:
    extra_body: Final = params.get("extra_body")
    without_extra_body: Final = {key: value for key, value in params.items() if key != "extra_body"}
    if extra_body is None:
        return without_extra_body
    if isinstance(extra_body, Mapping):
        sent_fields: Final = {
            key: value
            for key, value in _JSON_OBJECT.validate_python(extra_body).items()
            if key not in EXTRA_BODY_ROUTING_KEYS
        }
        fields: Final = {
            **sent_fields,
            **_with_the_response_format_tool(without_extra_body, sent_fields),
        }
        if "output_config" not in fields:
            return {**without_extra_body, **fields}
        not_normalized: Final = {
            key: value for key, value in without_extra_body.items() if key != _OUTPUT_CONFIG_NORMALIZED
        }
        return {**not_normalized, **fields}
    if drop_params:
        return without_extra_body
    raise _bad_request(
        f"extra_body must be a JSON object, got {type(extra_body).__name__}. Set drop_params=True to drop it."
    )


def _with_the_response_format_tool(
    params: Mapping[str, object], extra_body_fields: Mapping[str, object]
) -> Mapping[str, object]:
    if params.get("json_mode") is not True or "tools" not in extra_body_fields:
        return {}
    extra_body_tools: Final = extra_body_fields["tools"]
    try:
        sent_tools: Final = _TOOLS_AS_SENT.validate_python(() if extra_body_tools is None else extra_body_tools)
        current_tools: Final = _TOOLS_AS_SENT.validate_python(params.get("tools"))
    except ValidationError:
        return {}
    response_format_tools: Final = tuple(
        tool
        for tool in current_tools
        if _JSON_OBJECT.validate_python(tool.get("function", {})).get("name") == RESPONSE_FORMAT_TOOL_NAME
    )
    return {"tools": [*response_format_tools, *sent_tools]} if response_format_tools else {}


def _bad_request(message: str) -> litellm.exceptions.BadRequestError:
    return litellm.exceptions.BadRequestError(message=message, model="bedrock", llm_provider="bedrock")


def _params_without_exceptions(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = _JSON_OBJECT.validate_python(
        filter_exceptions_from_params({k: v for k, v in optional_params.items() if k not in _SCHEMA_PARAMS})
    )
    schema_params: Final = _JSON_OBJECT.validate_python(
        _without_null_schema_keywords(
            filter_exceptions_from_params(
                {k: v for k, v in optional_params.items() if k in _SCHEMA_PARAMS}, keep_none=True
            ),
            DEFAULT_MAX_RECURSE_DEPTH,
        )
    )
    return {**params, **schema_params}


def _without_null_schema_keywords(value: object, depth: int) -> object:
    if depth <= 0:
        return value
    if isinstance(value, Mapping):
        return dict(_schema_entries(_JSON_OBJECT.validate_python(value), depth - 1))
    if isinstance(value, list):
        return [
            _without_null_schema_keywords(item, depth - 1)
            for item in _JSON_LIST.validate_python(value)
            if item is not None
        ]
    return value


def _schema_entries(schema: Mapping[str, object], depth: int) -> Iterator[tuple[str, object]]:
    admits_null: Final = _admits_null(schema)
    for key, value in schema.items():
        if value is not None:
            yield key, _schema_entry(key, value, admits_null, depth)
        elif key in _SCHEMA_VALUE_KEYS and admits_null:
            yield key, None


def _schema_entry(key: str, value: object, admits_null: bool, depth: int) -> object:
    if key in _SCHEMA_VALUE_KEYS:
        return value
    if key in _SCHEMA_LIST_KEYS and isinstance(value, list):
        return [item for item in _JSON_LIST.validate_python(value) if item is not None or admits_null]
    if key in _SCHEMA_NAME_MAP_KEYS and isinstance(value, Mapping):
        return {
            name: _without_null_schema_keywords(sub, depth)
            for name, sub in _JSON_OBJECT.validate_python(value).items()
            if sub is not None
        }
    return _without_null_schema_keywords(value, depth)


def _admits_null(schema: Mapping[str, object]) -> bool:
    declared: Final = schema.get("type")
    return declared is None or declared == "null" or (isinstance(declared, list) and "null" in declared)


def _tools_field(value: object) -> list[Mapping[str, object]]:
    if value is None:
        return []
    try:
        return list(_TOOLS_AS_SENT.validate_python(value))
    except ValidationError:
        raise _bad_request(f"tools must be a list of JSON objects, got {type(value).__name__}") from None


def _has_native_text_format(output_config: object) -> bool:
    if not isinstance(output_config, Mapping):
        return False
    try:
        return _OUTPUT_CONFIG_BLOCK.validate_python(output_config).get("textFormat") is not None
    except ValidationError:
        return False


def _text_with_strict_format(caller_text: object) -> Mapping[str, object]:
    text: Final = as_json_object(caller_text) or {}
    return {**text, "format": {**(as_json_object(text.get("format")) or {}), "strict": True}}


def _guard_content_as_system_text(block: SystemContentBlock) -> SystemContentBlock | None:
    match block:
        case {"guardContent": {"text": {"text": str() as text}}}:
            return SystemContentBlock(text=text) if text.strip() else None
        case _:
            return block


def _guard_content_as_text(block: ContentBlock) -> ContentBlock | None:
    match block:
        case {"guardContent": {"text": {"text": str() as text}}}:
            return ContentBlock(text=text) if text.strip() else None
        case _:
            return block


def system_with_guard_content_as_text(blocks: Iterable[SystemContentBlock]) -> Iterator[SystemContentBlock]:
    return (block for block in map(_guard_content_as_system_text, blocks) if block is not None)


def _content_with_guard_content_as_text(content: Iterable[ContentBlock]) -> Iterator[ContentBlock]:
    return (block for block in map(_guard_content_as_text, content) if block is not None)


def messages_with_guard_content_as_text(messages: Iterable[MessageBlock]) -> Iterator[MessageBlock]:
    return (
        MessageBlock(role=message["role"], content=list(_content_with_guard_content_as_text(message["content"])))
        for message in messages
    )


def _request_with_guard_content_as_text(
    messages: Iterable[MessageBlock], request: CommonRequestObject
) -> RequestObject:
    unguarded: Final[RequestObject] = {"messages": list(messages_with_guard_content_as_text(messages)), **request}
    if "system" not in request:
        return unguarded
    return {**unguarded, "system": list(system_with_guard_content_as_text(request["system"]))}


def _is_guarded_text(part: object) -> bool:
    return message_field(part, "type") == "guarded_text"


def _has_guarded_text(message: object) -> bool:
    return any(map(_is_guarded_text, parts_of(message_field(message, "content"))))


def _is_user_turn(message: object) -> bool:
    return message_field(message, "role") == "user"


def _is_guarded_user_turn(message: object) -> bool:
    return _is_user_turn(message) and _has_guarded_text(message)


def _becomes_a_user_turn(message: object) -> bool:
    return _is_user_turn(message) or is_system_message(message)


def _becomes_a_user_turn_with_tool_results_as_text(message: object) -> bool:
    return _becomes_a_user_turn(message) or message_field(message, "role") in ("tool", "function")


def _gets_guarded_when_trailing(message: object) -> bool:
    content: Final = message_field(message, "content")
    if is_system_message(message):
        return content != "" if isinstance(content, str) else any(map(_is_non_empty_text_part, parts_of(content)))
    return isinstance(content, str) or any(message_field(part, "type") == "text" for part in parts_of(content))


def _is_non_empty_text_part(part: object) -> bool:
    return message_field(part, "type") == "text" and bool(message_field(part, "text"))


def _is_guarded_turn_outside_user_turns(message: object) -> bool:
    return message_field(message, "role") in ("system", "assistant") and _has_guarded_text(message)


def _guarded_text_as_text(part: object) -> object:
    match part:
        case {"type": "guarded_text", "text": str() as text}:
            cache_control: Final = message_field(part, "cache_control")
            if cache_control is None:
                return {"type": "text", "text": text}
            return {"type": "text", "text": text, "cache_control": cache_control}
        case _:
            return part


def _with_guarded_text_as_text(message: AllMessageValues) -> AllMessageValues:
    if not _is_guarded_turn_outside_user_turns(message):
        return message
    parts: Final = parts_of(message_field(message, "content"))
    return cast(  # cast-ok: only the content parts change, so the message keeps its role's shape
        AllMessageValues, {**message, "content": [_guarded_text_as_text(part) for part in parts]}
    )


def _leading_system_count(messages: Sequence[AllMessageValues]) -> int:
    return next((index for index, message in enumerate(messages) if not is_system_message(message)), len(messages))


def _has_numeric_thinking_blocks(message: object) -> bool:
    thinking_blocks: Final = message_field(message, "thinking_blocks")
    return (
        message_field(message, "role") == "assistant"
        and isinstance(thinking_blocks, (int, float))
        and bool(thinking_blocks)
    )


def _numeric_thinking_blocks_error(messages: Sequence[object]) -> BedrockError | None:
    index: Final = next(
        (position for position, message in enumerate(messages) if _has_numeric_thinking_blocks(message)), None
    )
    if index is None:
        return None
    return BedrockError(
        status_code=400,
        message=invalid_type_message(
            f"messages[{index}].thinking_blocks", message_field(messages[index], "thinking_blocks"), "a list"
        ),
    )


def _without_numeric_thinking_blocks(messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
    return [
        without_malformed_thinking_blocks(message) if _has_numeric_thinking_blocks(message) else message
        for message in messages
    ]


def _guarded_text_as_text_past_the_system_prompt(messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
    leading_count: Final = _leading_system_count(messages)
    return (*messages[:leading_count], *map(_with_guarded_text_as_text, messages[leading_count:]))


def _invalid_system_part(part: object, model: str | None) -> BadRequestError:
    return BadRequestError(
        message=f"Bedrock Converse needs a string `text` in every system content part, got {part!r}",
        model=model or "",
        llm_provider="bedrock",
    )


def _cache_mark_kept(block: Mapping[str, object], keeps_cache_marks: bool) -> Mapping[str, object]:
    cache_control: Final = block.get("cache_control")
    return {"cache_control": cache_control} if keeps_cache_marks and cache_control is not None else {}


def _normalize_search_result_content(raw_content: object) -> object:
    items: Final = as_object_list(raw_content)
    if items is None:
        return raw_content
    return [
        {"type": "text", **parsed}
        if (parsed := as_str_mapping(block)) is not None and "text" in parsed and "type" not in parsed
        else block
        for block in items
    ]


def _has_search_result_text(raw_content: object) -> bool:
    items: Final = as_object_list(raw_content)
    if items is None:
        return False
    return any((parsed := as_str_mapping(block)) is not None and bool(parsed.get("text")) for block in items)


def _search_result_parts(message: AllMessageValues) -> tuple[Mapping[str, object], ...]:
    search_results: Final = as_object_list(message_field(message, "search_results"))
    if search_results is None:
        return ()
    raw_parts: Final[tuple[Mapping[str, object], ...]] = tuple(
        {
            **parsed,
            "type": "search_result",
            **({"content": _normalize_search_result_content(parsed["content"])} if "content" in parsed else {}),
        }
        for result in search_results
        if (parsed := as_str_mapping(result)) is not None and _has_search_result_text(parsed.get("content"))
    )
    cache_control: Final[object] = message_field(message, "cache_control")
    if raw_parts and cache_control is not None and "cache_control" not in raw_parts[-1]:
        last_with_cache: Final[Mapping[str, object]] = {**raw_parts[-1], "cache_control": cache_control}
        return (*raw_parts[:-1], last_with_cache)
    return raw_parts


def _search_result_part_texts(part: Mapping[str, object]) -> tuple[str, ...]:
    source_part: Final = (str(part["source"]),) if part.get("source") else ()
    title_part: Final = (str(part["title"]),) if part.get("title") else ()
    blocks: Final = as_object_list(part.get("content")) or ()
    content_parts: Final = tuple(
        str(parsed["text"]) for block in blocks if (parsed := as_str_mapping(block)) is not None and parsed.get("text")
    )
    return (*source_part, *title_part, *content_parts)


def _supports_user_search_result_blocks(model: str) -> bool:
    return "claude" in model.lower()


def _search_result_guard_text(parts: Sequence[Mapping[str, object]]) -> str:
    return "\n".join(chain.from_iterable(map(_search_result_part_texts, parts)))


def _has_guardrail_config(chat_params: Mapping[str, object]) -> bool:
    if chat_params.get("guardrailConfig") is not None:
        return True
    extra_body: Final = as_str_mapping(chat_params.get("extra_body"))
    return extra_body is not None and extra_body.get("guardrailConfig") is not None


class AmazonConverseConfig(BaseConfig):
    """
    Reference - https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
    #2 - https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html#conversation-inference-supported-models-features
    """

    maxTokens: int | None
    stopSequences: list[str] | None
    temperature: int | None
    topP: int | None
    topK: int | None

    def __init__(
        self,
        maxTokens: int | None = None,
        stopSequences: list[str] | None = None,
        temperature: int | None = None,
        topP: int | None = None,
        topK: int | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock_converse"

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        return False

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: BaseConfig.get_complete_url takes dict
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig.get_complete_url takes dict
        stream: bool | None = None,
    ) -> str:
        if api_base is None:
            raise ValueError("api_base is required")
        base, _, action = api_base.rstrip("/").rpartition("/")
        if stream and action == "converse":
            return f"{base}/converse-stream"
        return api_base

    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: Logging,
        api_base: str,
        headers: dict[str, object],  # mutable-ok: mirrors override contract
        data: dict[str, object],  # mutable-ok: mirrors override contract
        messages: list[AllMessageValues],  # mutable-ok: mirrors override contract
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        from litellm.llms.bedrock.chat.invoke_handler import make_call

        completion_stream, response_headers = await make_call(
            client=client,
            api_base=api_base,
            headers=headers,
            data=json.dumps(data),
            signed_json_body=signed_json_body,
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            json_mode=json_mode,
            stream_chunk_size=stored_control_options(litellm_params).stream_chunk_size,
            timeout=timeout,
        )
        return CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )

    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: Logging,
        api_base: str,
        headers: dict[str, object],  # mutable-ok: mirrors override contract
        data: dict[str, object],  # mutable-ok: mirrors override contract
        messages: list[AllMessageValues],  # mutable-ok: mirrors override contract
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        from litellm.llms.bedrock.chat.invoke_handler import make_sync_call

        completion_stream, response_headers = make_sync_call(
            client=client if isinstance(client, HTTPHandler) else None,
            api_base=api_base,
            headers=headers,
            data=json.dumps(data),
            signed_json_body=signed_json_body,
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            json_mode=json_mode,
            stream_chunk_size=stored_control_options(litellm_params).stream_chunk_size,
            timeout=timeout,
        )
        return CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )

    @classmethod
    def get_config_blocks(
        cls,
    ) -> dict[str, type[GuardrailConfigBlock] | type[PerformanceConfigBlock] | type[ServiceTierBlock]]:
        return {
            "guardrailConfig": GuardrailConfigBlock,
            "performanceConfig": PerformanceConfigBlock,
            "serviceTier": ServiceTierBlock,
        }

    @staticmethod
    def _convert_consecutive_user_messages_to_guarded_text(
        messages: list[AllMessageValues], optional_params: dict[str, object], keeps_cache_marks: bool = False
    ) -> list[AllMessageValues]:
        """
        Convert consecutive user messages at the end to guarded_text type if guardrailConfig is present
        and no guarded_text is already present in those messages.
        """
        # Check if guardrailConfig is present
        if "guardrailConfig" not in optional_params:
            return messages

        # Find all consecutive user messages at the end
        consecutive_user_message_indices: Final = []
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                consecutive_user_message_indices.append(i)
            else:
                break

        if not consecutive_user_message_indices:
            return messages

        # Process each consecutive user message
        messages_copy: Final = copy.deepcopy(messages)
        for user_message_index in consecutive_user_message_indices:
            user_message = messages_copy[user_message_index]
            content = user_message.get("content", [])

            if isinstance(content, list):
                has_guarded_text = any(
                    isinstance(item, dict) and item.get("type") == "guarded_text" for item in content
                )
                if has_guarded_text:
                    continue  # Skip this message if it already has guarded_text

                # Convert text elements to guarded_text
                new_content = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        new_item = {
                            "type": "guarded_text",
                            "text": item["text"],
                            **_cache_mark_kept(_JSON_OBJECT.validate_python(item), keeps_cache_marks),
                        }
                        new_content.append(new_item)
                    else:
                        new_content.append(item)

                messages_copy[user_message_index]["content"] = new_content
            elif isinstance(content, str):
                # If content is a string, convert it to guarded_text
                messages_copy[user_message_index]["content"] = [
                    {
                        "type": "guarded_text",
                        "text": content,
                        **_cache_mark_kept(_JSON_OBJECT.validate_python(user_message), keeps_cache_marks),
                    }
                ]

        return messages_copy

    @staticmethod
    def _has_orphaned_tool_blocks(messages: Sequence[AllMessageValues]) -> bool:
        return any(
            (m.get("role") == "assistant" and m.get("tool_calls")) or m.get("role") in ("tool", "function")
            for m in messages
        )

    @staticmethod
    def _has_tool_blocks_without_tools(
        messages: Sequence[AllMessageValues], optional_params: Mapping[str, object]
    ) -> bool:
        return not optional_params.get("tools") and AmazonConverseConfig._has_orphaned_tool_blocks(messages)

    @staticmethod
    def _neutralize_orphaned_tool_blocks(
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        *,
        guards_tool_results: bool,
        preserves_search_results: bool = False,
    ) -> list[AllMessageValues]:
        if optional_params.get("tools") or not AmazonConverseConfig._has_orphaned_tool_blocks(messages):
            return messages
        verbose_logger.warning(
            "litellm.bedrock: request has tool blocks in message history but no "
            "`tools=` param; neutralizing orphaned tool blocks to text so Bedrock "
            "accepts the request without a toolConfig. Non-text tool-result "
            "payloads are dropped. Pass `tools=` to preserve structured tool calling."
        )
        return list(
            AmazonConverseConfig._orphaned_tool_blocks_as_text(
                messages,
                guards_tool_results,
                has_guardrail="guardrailConfig" in optional_params,
                preserves_search_results=preserves_search_results,
            )
        )

    @staticmethod
    def _orphaned_tool_blocks_as_text(
        messages: Sequence[AllMessageValues],
        guards_tool_results: bool,
        *,
        has_guardrail: bool = False,
        preserves_search_results: bool = False,
    ) -> tuple[AllMessageValues, ...]:
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            convert_content_list_to_str,
        )

        def _tool_call_text(tool_call: ChatCompletionAssistantToolCall) -> str:
            function = tool_call.get("function") or {}
            name = function.get("name") or "unknown_tool"
            arguments = function.get("arguments") or ""
            call_id = tool_call.get("id")
            label = f"tool call {call_id}" if call_id else "tool call"
            return f"[{label}: {name}({arguments})]"

        def _result_text(message: AllMessageValues) -> str:
            rendered = convert_content_list_to_str(message).strip()
            return rendered or "<non-text tool result omitted>"

        def _rewrite(message: AllMessageValues) -> AllMessageValues:
            role = message.get("role")
            tool_calls = message.get("tool_calls")
            if role == "assistant" and tool_calls:
                call_texts: Final = tuple(_tool_call_text(call) for call in tool_calls)
                if guards_tool_results and _has_guarded_text(message):
                    call_text: Final = {"type": "text", "text": "\n".join(call_texts)}
                    return cast(  # cast-ok: guarded parts stay as they are, which the assistant message type omits
                        AllMessageValues,
                        {"role": "assistant", "content": [*parts_of(message_field(message, "content")), call_text]},
                    )
                base_text: Final = convert_content_list_to_str(message)
                text: Final = "\n".join(part for part in (base_text, *call_texts) if part)
                return ChatCompletionAssistantMessage(role="assistant", content=text)
            if role in ("tool", "function"):
                search_result_parts: Final = _search_result_parts(message) if preserves_search_results else ()
                if search_result_parts:
                    guard_part_type: Final[str | None] = (
                        "guarded_text" if guards_tool_results else ("text" if has_guardrail else None)
                    )
                    guarded_parts: Final[tuple[Mapping[str, object], ...]] = (
                        (*search_result_parts, {"type": guard_part_type, "text": guarded_text})
                        if guard_part_type is not None
                        and (guarded_text := _search_result_guard_text(search_result_parts))
                        else search_result_parts
                    )
                    return cast(  # cast-ok: Bedrock user turns carry search_result parts, which OpenAI content omits
                        AllMessageValues,
                        {"role": "user", "content": list(guarded_parts)},
                    )
                tool_call_id = message.get("tool_call_id")
                name = message.get("name")
                label = f"tool result for {tool_call_id or name or 'unknown'}"
                result_text: Final = f"[{label}: {_result_text(message)}]"
                content: Final = [{"type": "guarded_text", "text": result_text}] if guards_tool_results else result_text
                return ChatCompletionUserMessage(role="user", content=content)
            return message

        return tuple(map(_rewrite, messages))

    def _response_format_adds_tools(
        self, chat_params: Mapping[str, object], model: str, model_info: Mapping[str, object] | None
    ) -> bool:
        response_format: Final = chat_params.get("response_format")
        if not isinstance(response_format, dict):
            return False
        try:
            mapped: Final = cast(  # cast-ok: returns the optional params it maps
                Mapping[str, object],
                self._translate_response_format_param(
                    value=response_format,
                    model=model,
                    optional_params={},
                    non_default_params=dict(chat_params),
                    model_info=model_info,
                ),
            )
        except (KeyError, TypeError):
            return False
        return bool(mapped.get("tools"))

    def chat_messages_as_sent(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        chat_params: Mapping[str, object],
        model: str,
        model_info: Mapping[str, object] | None,
        litellm_params: Mapping[str, object],
    ) -> tuple[Mapping[str, object], ...]:
        with_system_roles: Final = self.translate_developer_role_to_system_role(
            cast(Sequence[AllMessageValues], messages),  # cast-ok: the same chat messages inference transforms
            model=model,
            custom_llm_provider="bedrock",
            api_base=None,
            model_info=model_info,
        )
        leading_count: Final = _leading_system_count(with_system_roles)
        system_placed: Final = (
            *filter(None, map(_system_text_converse_sends, with_system_roles[:leading_count])),
            *self._mid_conversation_system_as_user(with_system_roles[leading_count:]),
        )
        tool_blocks_placed: Final = (
            system_placed
            if not litellm.bedrock_neutralize_orphaned_tool_blocks
            or tools
            or self._response_format_adds_tools(chat_params, model, model_info)
            else self._orphaned_tool_blocks_as_text(
                system_placed,
                guards_tool_results=False,
                has_guardrail=_has_guardrail_config(chat_params),
                preserves_search_results=_supports_user_search_result_blocks(
                    self._deployment_base_model(litellm_params) or model
                ),
            )
        )
        user_continue_message: Final = _deployment_user_continue_message(litellm_params)
        return user_turns_as_converse_sends_them(
            assistant_turns_as_converse_sends_them(tool_blocks_placed, user_continue_message),
            user_continue_message,
            bedrock_converse_rejects_assistant_prefill(model, self._deployment_base_model(litellm_params)),
        )

    @staticmethod
    def _handle_orphaned_tool_blocks(
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        *,
        guards_tool_results: bool,
        preserves_search_results: bool = False,
    ) -> list[AllMessageValues]:
        if litellm.bedrock_neutralize_orphaned_tool_blocks:
            return AmazonConverseConfig._neutralize_orphaned_tool_blocks(
                messages,
                optional_params,
                guards_tool_results=guards_tool_results,
                preserves_search_results=preserves_search_results,
            )

        if optional_params.get("tools") is not None or not has_tool_call_blocks(messages):
            return messages

        if litellm.modify_params:
            optional_params["tools"] = add_dummy_tool(custom_llm_provider="bedrock_converse")
            return messages

        raise litellm.utils.UnsupportedParamsError(
            message="Bedrock doesn't support tool calling without `tools=` param specified. Pass `tools=` param OR set `litellm.modify_params = True` // `litellm_settings::modify_params: True` to add dummy tool to the request.",
            model="",
            llm_provider="bedrock",
        )

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("_")
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                ),
            )
            and v is not None
        }

    def _validate_request_metadata(self, metadata: object) -> None:
        violation: Final = bedrock_request_metadata_violation(metadata)
        if violation is not None:
            raise litellm.exceptions.BadRequestError(
                message=violation.message,
                model="bedrock",
                llm_provider="bedrock",
            )

    @staticmethod
    def _is_openai_gpt_reasoning_model(model: str) -> bool:
        return re.search(r"openai\.gpt-\d", model) is not None

    @classmethod
    def _takes_reasoning_effort_block(cls, model: str) -> bool:
        """Whether ``reasoning_effort`` goes to ``additionalModelRequestFields.reasoning.effort``: the price-map flag
        first, then the OpenAI GPT name check for models the map does not flag."""
        return bedrock_converse_takes_reasoning_effort_block(model) or cls._is_openai_gpt_reasoning_model(model)

    @classmethod
    def _deployment_is_openai_gpt(cls, model: str, base_model: str | None) -> bool:
        if cls._is_openai_gpt_reasoning_model(model):
            return True
        return (
            base_model is not None
            and not bedrock_model_is_in_catalog(model)
            and cls._is_openai_gpt_reasoning_model(base_model)
        )

    @staticmethod
    def _min_max_tokens(model: str) -> int | None:
        floor: Final = bedrock_converse_min_max_tokens(model)
        if floor is not None:
            return floor
        floor_family: Final = re.search(r"openai\.gpt-(?!oss)|xai\.grok-|moonshotai\.kimi-k3", model)
        return BEDROCK_OPENAI_COMPAT_MIN_MAX_TOKENS if floor_family is not None else None

    def _is_nova_2_model(self, model: str) -> bool:
        """
        Check if the model is a Nova 2 model that supports reasoningConfig.

        Nova 2 models use a different reasoning configuration structure compared to
        Anthropic's thinking parameter and GPT-OSS's reasoning_effort parameter.

        Supported models:
        - amazon.nova-2-lite-v1:0
        - amazon.nova-2-pro-preview-20251202-v1:0
        - us.amazon.nova-2-lite-v1:0
        - eu.amazon.nova-2-lite-v1:0
        - apac.amazon.nova-2-lite-v1:0
        - (and other regional variants)

        Args:
            model: The model identifier

        Returns:
            True if the model is a Nova 2 model, False otherwise

        Examples:
            >>> config = AmazonConverseConfig()
            >>> config._is_nova_2_model("amazon.nova-2-lite-v1:0")
            True
            >>> config._is_nova_2_model("us.amazon.nova-2-lite-v1:0")
            True
            >>> config._is_nova_2_model("us.amazon.nova-2-pro-preview-20251202-v1:0")
            True
            >>> config._is_nova_2_model("amazon.nova-pro-1-5-v1:0")
            False
            >>> config._is_nova_2_model("amazon.nova-pro-v1:0")
            False
        """
        # Remove provider routing prefix if present (bedrock/converse/, bedrock/, converse/)
        model_without_region = model
        for routing_prefix in ["bedrock/converse/", "bedrock/", "converse/"]:
            if model_without_region.startswith(routing_prefix):
                model_without_region = model_without_region[len(routing_prefix) :]
                break

        # Remove regional prefix if present (us., eu., apac.)
        for prefix in ["us.", "eu.", "apac."]:
            if model_without_region.startswith(prefix):
                model_without_region = model_without_region[len(prefix) :]
                break

        # Check if the model is a Nova 2 model (matches nova-2-lite, nova-2-pro, etc.)
        # Also check for nova-2/ spec prefix for imported models
        return model_without_region.startswith("amazon.nova-2-") or model_without_region.startswith("nova-2/")

    def _map_web_search_options(self, web_search_options: Mapping[str, object], model: str) -> BedrockToolBlock | None:
        """
        Map web_search_options to Nova grounding systemTool.

        Nova grounding (web search) is only supported on Amazon Nova models.
        Returns None for non-Nova models.

        Args:
            web_search_options: The web_search_options dict from the request
            model: The model identifier string

        Returns:
            BedrockToolBlock with systemTool for Nova models, None otherwise

        Reference: https://docs.aws.amazon.com/nova/latest/userguide/grounding.html
        """
        # Only Nova models support nova_grounding
        # Model strings can be like: "amazon.nova-pro-v1:0", "us.amazon.nova-pro-v1:0", etc.
        if "nova" not in model.lower():
            verbose_logger.debug(
                "web_search_options passed but model %s is not a Nova model. Nova grounding is only supported on Amazon Nova models.",
                model,
            )
            return None

        # Nova doesn't support search_context_size or user_location params
        # (unlike Anthropic), so we just enable grounding with no options
        return BedrockToolBlock(systemTool={"name": NOVA_GROUNDING_TOOL_NAME})

    def _transform_reasoning_effort_to_reasoning_config(self, reasoning_effort: str) -> dict[str, object]:
        """
        Transform reasoning_effort parameter to Nova 2 reasoningConfig structure.

        Nova 2 models use a reasoningConfig structure in additionalModelRequestFields
        that differs from both Anthropic's thinking parameter and GPT-OSS's reasoning_effort.

        Args:
            reasoning_effort: The reasoning effort level, must be "low" or "high"

        Returns:
            dict: A dictionary containing the reasoningConfig structure:
                {
                    "reasoningConfig": {
                        "type": "enabled",
                        "maxReasoningEffort": "low" | "medium" |"high"
                    }
                }

        Raises:
            BadRequestError: If reasoning_effort is not "low", "medium" or "high"

        Examples:
            >>> config = AmazonConverseConfig()
            >>> config._transform_reasoning_effort_to_reasoning_config("high")
            {'reasoningConfig': {'type': 'enabled', 'maxReasoningEffort': 'high'}}
            >>> config._transform_reasoning_effort_to_reasoning_config("low")
            {'reasoningConfig': {'type': 'enabled', 'maxReasoningEffort': 'low'}}
        """
        valid_values: Final = ["low", "medium", "high"]
        if reasoning_effort not in valid_values:
            raise litellm.exceptions.BadRequestError(
                message=f"Invalid reasoning_effort value '{reasoning_effort}' for Nova 2 models. "
                f"Supported values: {valid_values}",
                model="amazon.nova-2-lite-v1:0",
                llm_provider="bedrock_converse",
            )

        return {
            "reasoningConfig": {
                "type": "enabled",
                "maxReasoningEffort": reasoning_effort,
            }
        }

    def _handle_reasoning_effort_parameter(
        self, model: str, reasoning_effort: str, optional_params: dict[str, object], drop_params: bool = False
    ) -> None:
        """
        Handle the reasoning_effort parameter based on the model type.

        - GPT-OSS, DeepSeek V3 and unknown models (``bedrock_model_is_unknown``): passed through unchanged
          via additionalModelRequestFields.
        - OpenAI GPT-5.x and GPT-6 models, and models whose price-map row sets
          ``supports_bedrock_converse_reasoning_effort_block`` (Amazon Ergo): mapped to ``reasoning.effort`` via
          additionalModelRequestFields.
        - Nova 2 models: transformed to reasoningConfig.
        - Anthropic models: mapped to ``thinking`` (and ``output_config.effort`` on
          adaptive Claude 4.6 / 4.7).
        """
        if "gpt-oss" in model or "deepseek" in model or bedrock_model_is_unknown(model):
            optional_params["reasoning_effort"] = reasoning_effort
        elif self._takes_reasoning_effort_block(model):
            reasoning: Final[BedrockConverseGptReasoningEffortBlock] = {"effort": reasoning_effort}
            optional_params["reasoning"] = reasoning
        elif self._is_nova_2_model(model):
            reasoning_config: Final = self._transform_reasoning_effort_to_reasoning_config(reasoning_effort)
            optional_params.update(reasoning_config)
        else:
            mapped_thinking: Final = AnthropicConfig.map_reasoning_effort(
                reasoning_effort=reasoning_effort,
                model=model,
                custom_llm_provider="bedrock",
                llm_provider="bedrock_converse",
                drop_params=drop_params,
            )
            if mapped_thinking is None or mapped_thinking.get("type") in ("disabled", "between_tools"):
                optional_params.pop("thinking", None)
                optional_params.pop("output_config", None)
            if mapped_thinking is not None:
                optional_params["thinking"] = mapped_thinking
                if mapped_thinking.get("type") not in (
                    "disabled",
                    "between_tools",
                ) and AnthropicConfig.is_adaptive_thinking_model(model, "bedrock"):
                    mapped_effort = REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT.get(reasoning_effort)
                    if mapped_effort is None:
                        AnthropicConfig.raise_invalid_reasoning_effort(
                            model=model,
                            value=reasoning_effort,
                            llm_provider="bedrock_converse",
                        )
                    existing_output_config = optional_params.get("output_config")
                    if not isinstance(existing_output_config, dict):
                        existing_output_config = {}
                    existing_output_config.setdefault("effort", mapped_effort)
                    normalize_bedrock_opus_output_config_effort(
                        model=model,
                        output_config=existing_output_config,
                    )
                    mapped_effort = existing_output_config["effort"]
                    if not (drop_params or litellm.drop_params is True):
                        self._validate_anthropic_adaptive_effort(model=model, effort=mapped_effort)
                    optional_params["output_config"] = existing_output_config
                    optional_params[_OUTPUT_CONFIG_NORMALIZED] = True

    @staticmethod
    def _anthropic_adaptive_effort_error(model: str, effort: object, checks_tier: bool) -> str | None:
        """Why ``output_config.effort`` is not valid on ``model``, or None when it is."""
        valid_efforts: Final = {"high", "medium", "low", "xhigh", "max"}
        if not isinstance(effort, str) or effort not in valid_efforts:
            return (
                f"Invalid reasoning_effort/output_config.effort value: "
                f"{effort!r}. Must be one of: 'low', 'medium', 'high', "
                f"'xhigh', or 'max'."
            )
        if not checks_tier:
            return None
        return AnthropicConfig.validate_effort_for_model(model=model, effort=effort, custom_llm_provider="bedrock")

    @staticmethod
    def _validate_anthropic_adaptive_effort(model: str, effort: str) -> None:
        """Validate ``output_config.effort`` for adaptive-thinking Claude 4.6/4.7."""
        error: Final = AmazonConverseConfig._anthropic_adaptive_effort_error(model, effort, checks_tier=True)
        if error is not None:
            raise litellm.exceptions.BadRequestError(
                message=error,
                model=model,
                llm_provider="bedrock_converse",
            )

    @staticmethod
    def _anthropic_output_config_to_send(
        model: str,
        base_model: str,
        output_config: Mapping[str, object],
        already_normalized: bool,
        drops_unsupported_effort: bool,
    ) -> Mapping[str, object] | None:
        if is_bedrock_application_inference_profile_arn(model):
            return output_config
        if not base_model.startswith("anthropic"):
            return None
        model_lists_effort: Final = AnthropicConfig.model_supports_effort_param(model, "bedrock")
        model_takes_effort: Final = model_lists_effort or AnthropicConfig.is_adaptive_thinking_model(model, "bedrock")
        if drops_unsupported_effort and not model_takes_effort:
            litellm.verbose_logger.warning(DROP_UNSUPPORTED_OUTPUT_CONFIG_WARNING, model)
            return None
        normalized_output_config: Final = dict(output_config)
        if not already_normalized:
            normalize_bedrock_opus_output_config_effort(model=model, output_config=normalized_output_config)
        effort: Final = normalized_output_config.get("effort")
        effort_error: Final = (
            None
            if effort is None
            else AmazonConverseConfig._anthropic_adaptive_effort_error(model, effort, checks_tier=model_lists_effort)
        )
        if effort_error is None:
            return normalized_output_config
        if not drops_unsupported_effort:
            raise litellm.exceptions.BadRequestError(
                message=effort_error,
                model=model,
                llm_provider="bedrock_converse",
            )
        litellm.verbose_logger.warning(DROP_UNSUPPORTED_EFFORT_WARNING, model, effort_error)
        output_config_without_effort: Final = {k: v for k, v in normalized_output_config.items() if k != "effort"}
        return output_config_without_effort or None

    @staticmethod
    def _clamp_thinking_budget_tokens(optional_params: dict[str, object]) -> None:
        """
        Clamp thinking.budget_tokens to the Bedrock minimum (1024).

        Bedrock returns a 400 error if budget_tokens < 1024.
        """
        thinking: Final = optional_params.get("thinking")
        if isinstance(thinking, dict):
            budget: Final = thinking.get("budget_tokens")
            if isinstance(budget, int) and budget < BEDROCK_MIN_THINKING_BUDGET_TOKENS:
                verbose_logger.debug(
                    "Bedrock requires thinking.budget_tokens >= %d, got %d. Clamping to minimum.",
                    BEDROCK_MIN_THINKING_BUDGET_TOKENS,
                    budget,
                )
                thinking["budget_tokens"] = BEDROCK_MIN_THINKING_BUDGET_TOKENS

    def _is_deepseek_model(self, model: str, base_model: str) -> bool:
        return "deepseek" in model or "deepseek" in base_model

    def _is_deepseek_r1_model(self, model: str, base_model: str) -> bool:
        return "deepseek.r1" in model or "deepseek.r1" in base_model

    def _model_accepts_anthropic_thinking_param(self, model: str, base_model: str) -> bool:
        """Whether the model accepts the Anthropic-shaped ``thinking`` request field.

        Only Claude reasoning models accept it. DeepSeek advertises ``supports_reasoning`` but reasons
        natively: R1 returns a 400 when the field is sent and V3 silently ignores it.
        """
        if self._is_deepseek_model(model=model, base_model=base_model):
            return False
        return (
            "claude-3-7" in model
            or "claude-sonnet-4" in model
            or "claude-opus-4" in model
            or supports_reasoning(model=model, custom_llm_provider=self.custom_llm_provider)
            or supports_reasoning(model=base_model, custom_llm_provider=self.custom_llm_provider)
        )

    def _warn_native_reasoning_drop(self, param: str, value: object, model: str, reason: str) -> None:
        if param in self.get_supported_openai_params(model):
            warn_dropped_reasoning(param, value, model, reason, drop_params_gated=False)

    def _model_rejects_reasoning_effort_param(self, model: str, base_model: str) -> bool:
        """Whether the model returns a 400 for every ``reasoning_effort`` shape on Converse.

        DeepSeek R1 always reasons and rejects any reasoning request field. DeepSeek V3 accepts a raw
        ``reasoning_effort`` like gpt-oss does, and every other model maps it to a shape it accepts.
        """
        return self._is_deepseek_r1_model(model=model, base_model=base_model)

    @classmethod
    def _supports_sampling_params(cls, model: str) -> bool:
        from litellm.llms.anthropic.common_utils import AnthropicModelInfo

        base_model: Final = BedrockModelInfo.get_base_model(model)
        if base_model.startswith("anthropic"):
            return True
        candidates: Final = (model, *(f"{prefix}{base_model}" for prefix in ("global.", "us.", "eu.")))
        for candidate in candidates:
            if (
                flag := AnthropicModelInfo._get_model_capability(  # pyright: ignore[reportPrivateUsage]  # Shared API
                    candidate, "supports_sampling_params"
                )
            ) is not None:
                return flag
        routed_model: Final = model.removeprefix("converse_like/")
        return routed_model == model or cls._supports_sampling_params(routed_model)

    def get_supported_openai_params(self, model: str) -> list[str]:
        from litellm.utils import supports_function_calling

        supports_sampling: Final = self._supports_sampling_params(model)
        supported_params: Final = [
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "stream_options",
            *(() if bedrock_row_rejects_stop_sequences(model) else ("stop",)),
            *(("temperature", "top_p") if supports_sampling else ()),
            "extra_headers",
            "response_format",
            "requestMetadata",
            "service_tier",
            "parallel_tool_calls",
        ]

        if "arn" in model or bedrock_model_is_unknown(model):
            supported_params.append("tools")
            supported_params.append("tool_choice")
            supported_params.append("thinking")
            supported_params.append("reasoning_effort")
            supported_params.append("output_config")
            # For nova imported models, also add web_search_options
            if "nova" in model.lower():
                supported_params.append("web_search_options")
            return supported_params

        ## Filter out 'cross-region' from model name
        base_model: Final = BedrockModelInfo.get_base_model(model)

        if (
            base_model.startswith("anthropic")
            or base_model.startswith("mistral")
            or base_model.startswith("cohere")
            or base_model.startswith("meta.llama3-1")
            or base_model.startswith("meta.llama3-2")
            or base_model.startswith("meta.llama3-3")
            or base_model.startswith("meta.llama4")
            or base_model.startswith("amazon.nova")
            or supports_function_calling(model=model, custom_llm_provider=self.custom_llm_provider)
        ):
            supported_params.append("tools")

        # Nova models support web_search_options (mapped to nova_grounding systemTool)
        if base_model.startswith("amazon.nova"):
            supported_params.append("web_search_options")

        if litellm.utils.supports_tool_choice(
            model=model, custom_llm_provider=self.custom_llm_provider
        ) or litellm.utils.supports_tool_choice(model=base_model, custom_llm_provider=self.custom_llm_provider):
            # only anthropic and mistral support tool choice config. otherwise (E.g. cohere) will fail the call - https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html
            supported_params.append("tool_choice")

        if (
            "gpt-oss" in model
            or self._takes_reasoning_effort_block(model)
            or self._is_openai_gpt_reasoning_model(base_model)
        ):
            supported_params.append("reasoning_effort")
        elif self._is_deepseek_model(model=model, base_model=base_model):
            if not self._is_deepseek_r1_model(model=model, base_model=base_model):
                supported_params.append("reasoning_effort")
        elif self._is_nova_2_model(model):
            # Nova 2 models support reasoning_effort (transformed to reasoningConfig)
            # These models use a different reasoning structure than Anthropic's thinking parameter
            supported_params.append("reasoning_effort")
        elif self._model_accepts_anthropic_thinking_param(model=model, base_model=base_model):
            supported_params.append("thinking")
            supported_params.append("reasoning_effort")
            supported_params.append("output_config")

        if bedrock_converse_takes_reasoning_effort_block(model):
            supported_params.extend(("thinking", "output_config"))
        if base_model.startswith("anthropic"):
            supported_params.append("context_management")
        return supported_params

    @staticmethod
    def _auto_tool_choice() -> ToolChoiceValuesBlock:
        return ToolChoiceValuesBlock(auto={})

    def map_tool_choice_values(
        self, model: str, tool_choice: object, drop_params: bool
    ) -> ToolChoiceValuesBlock | None:
        if tool_choice == "none":
            if litellm.drop_params is True or drop_params is True:
                return None
            else:
                raise litellm.utils.UnsupportedParamsError(
                    message=f"Bedrock doesn't support tool_choice={tool_choice}. To drop it from the call, set `litellm.drop_params = True.",
                    status_code=400,
                )
        elif tool_choice == "required":
            if AnthropicModelInfo.forced_tool_use_downgraded(model.removeprefix("converse_like/"), drop_params):
                return self._auto_tool_choice()
            return ToolChoiceValuesBlock(any={})
        elif tool_choice == "auto":
            return self._auto_tool_choice()
        elif isinstance(tool_choice, dict):
            if AnthropicModelInfo.forced_tool_use_downgraded(model.removeprefix("converse_like/"), drop_params):
                return self._auto_tool_choice()
            # only supported for anthropic + mistral models - https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html
            specific_tool: Final = SpecificToolChoiceBlock(
                name=make_valid_bedrock_tool_name(tool_choice.get("function", {}).get("name", ""))
            )
            return ToolChoiceValuesBlock(tool=specific_tool)
        else:
            raise litellm.utils.UnsupportedParamsError(
                message=f"Bedrock doesn't support tool_choice={tool_choice}. Supported tool_choice values=['auto', 'required', json object]. To drop it from the call, set `litellm.drop_params = True.",
                status_code=400,
            )

    def get_supported_image_types(self) -> list[str]:
        return ["png", "jpeg", "gif", "webp"]

    def get_supported_document_types(self) -> list[str]:
        return ["pdf", "csv", "doc", "docx", "xls", "xlsx", "html", "txt", "md"]

    def get_supported_video_types(self) -> list[str]:
        return ["mp4", "mov", "mkv", "webm", "flv", "mpeg", "mpg", "wmv", "3gp"]

    def is_computer_use_tool_used(self, tools: list[OpenAIChatCompletionToolParam] | None, model: str) -> bool:
        """Check if computer use tools are being used in the request."""
        if tools is None:
            return False

        for tool in tools:
            if "type" in tool:
                tool_type = tool["type"]
                for computer_use_prefix in BEDROCK_COMPUTER_USE_TOOLS:
                    if tool_type.startswith(computer_use_prefix):
                        return True
        return False

    def _transform_computer_use_tools(
        self, computer_use_tools: list[OpenAIChatCompletionToolParam]
    ) -> list[dict[str, object]]:
        """Transform computer use tools to Bedrock format."""
        transformed_tools: Final[list[dict[str, object]]] = []

        for tool in computer_use_tools:
            tool_type = tool.get("type", "")

            # Check if this is a computer use tool with the startswith method
            is_computer_use_tool = False
            for computer_use_prefix in BEDROCK_COMPUTER_USE_TOOLS:
                if tool_type.startswith(computer_use_prefix):
                    is_computer_use_tool = True
                    break

            transformed_tool: dict[str, object] = {}
            if is_computer_use_tool:
                if tool_type.startswith("computer_") and "function" in tool:
                    # Computer use tool with function format
                    func = tool["function"]
                    transformed_tool = {
                        "type": tool_type,
                        "name": func.get("name", "computer"),
                        **func.get("parameters", {}),
                    }
                else:
                    # Direct tools - just need to ensure name is present
                    transformed_tool = dict(tool)
                    if "name" not in transformed_tool:
                        if tool_type.startswith("bash_"):
                            transformed_tool["name"] = "bash"
                        elif tool_type.startswith("text_editor_"):
                            transformed_tool["name"] = "str_replace_editor"
            else:
                # Pass through other tools as-is
                transformed_tool = dict(tool)

            transformed_tools.append(transformed_tool)

        return transformed_tools

    def _separate_computer_use_tools(
        self, tools: list[OpenAIChatCompletionToolParam], model: str
    ) -> tuple[list[OpenAIChatCompletionToolParam], list[OpenAIChatCompletionToolParam]]:
        """
        Separate computer use tools from regular function tools.

        Args:
            tools: List of tools to separate
            model: The model name to check if it supports computer use

        Returns:
            Tuple of (computer_use_tools, regular_tools)
        """
        computer_use_tools: Final[list[OpenAIChatCompletionToolParam]] = []
        regular_tools: Final[list[OpenAIChatCompletionToolParam]] = []

        for tool in tools:
            if "type" in tool:
                tool_type = tool["type"]
                is_computer_use_tool = False
                for computer_use_prefix in BEDROCK_COMPUTER_USE_TOOLS:
                    if tool_type.startswith(computer_use_prefix):
                        is_computer_use_tool = True
                        break
                if is_computer_use_tool:
                    computer_use_tools.append(tool)
                else:
                    regular_tools.append(tool)
            else:
                regular_tools.append(tool)

        return computer_use_tools, regular_tools

    def _create_json_tool_call_for_response_format(
        self,
        json_schema: dict[str, object] | None = None,
        description: str | None = None,
    ) -> ChatCompletionToolParam:
        """
        Handles creating a tool call for getting responses in JSON format.

        Args:
            json_schema (Optional[dict]): The JSON schema the response should be in

        Returns:
            AnthropicMessagesTool: The tool call to send to Anthropic API to get responses in JSON format
        """

        if json_schema is None:
            # Anthropic raises a 400 BadRequest error if properties is passed as None
            # see usage with additionalProperties (Example 5) https://github.com/anthropics/anthropic-cookbook/blob/main/tool_use/extracting_structured_json.ipynb
            _input_schema = {
                "type": "object",
                "additionalProperties": True,
                "properties": {},
            }
        else:
            # Use the schema as-is for Bedrock
            # Bedrock requires the tool schema to be of type "object" and doesn't need unwrapping
            _input_schema = json_schema

        tool_param_function_chunk: Final = ChatCompletionToolParamFunctionChunk(
            name=RESPONSE_FORMAT_TOOL_NAME, parameters=_input_schema
        )
        if description:
            tool_param_function_chunk["description"] = description

        _tool: Final = ChatCompletionToolParam(
            type="function",
            function=tool_param_function_chunk,
        )
        return _tool

    @staticmethod
    def _supports_native_structured_outputs(
        model: str,
        custom_llm_provider: str | None,
        model_info: Mapping[str, object] | None,
    ) -> bool:
        """Check if the Bedrock model takes native structured outputs."""
        return bedrock_chat_uses_native_structured_output(
            model,
            custom_llm_provider=custom_llm_provider or "bedrock_converse",
            model_info=model_info,
        )

    @staticmethod
    def _add_additional_properties_to_schema(schema: dict[str, object]) -> dict[str, object]:
        """
        Recursively ensure all object types in a JSON schema have
        ``"additionalProperties": false``.

        Bedrock's native structured-outputs API requires this field to be
        explicitly set on every object node, otherwise it returns a
        validation error.
        """
        if not isinstance(schema, dict):
            return schema

        result: Final[dict[str, object]] = dict(schema)

        if is_object_schema(result) and "additionalProperties" not in result:
            result["additionalProperties"] = False

        # Recurse into nested schemas
        if "properties" in result and isinstance(result["properties"], dict):
            result["properties"] = {
                k: AmazonConverseConfig._add_additional_properties_to_schema(v) for k, v in result["properties"].items()
            }
        if "items" in result and isinstance(result["items"], dict):
            result["items"] = AmazonConverseConfig._add_additional_properties_to_schema(result["items"])
        for defs_key in ("$defs", "definitions"):
            if isinstance(definitions := result.get(defs_key), dict):
                result[defs_key] = {
                    k: AmazonConverseConfig._add_additional_properties_to_schema(v) for k, v in definitions.items()
                }
        for key in ("anyOf", "allOf", "oneOf"):
            if isinstance(variants := result.get(key), list):
                result[key] = [AmazonConverseConfig._add_additional_properties_to_schema(item) for item in variants]

        return result

    def _native_output_schema(
        self,
        model: str,
        json_schema: Mapping[str, object],
        model_info: Mapping[str, object] | None,
    ) -> Mapping[str, object] | None:
        if not self._supports_native_structured_outputs(model, self.custom_llm_provider, model_info):
            return None
        if BedrockModelInfo.get_base_model(model).startswith("anthropic"):
            return bedrock_cleaned_output_schema(model, json_schema, self.custom_llm_provider or "bedrock_converse")
        return json_schema

    def _output_config_for_anthropic_format(
        self, model: str, output_config_format: Mapping[str, object], model_info: Mapping[str, object] | None
    ) -> OutputConfigBlock | None:
        native_format: Final = bedrock_native_output_format(
            model, output_config_format, self.custom_llm_provider or "bedrock_converse", model_info
        )
        if native_format is None:
            return None
        schema, name, description = (native_format.get(key) for key in ("schema", "name", "description"))
        return AmazonConverseConfig._create_output_config_for_response_format(
            json_schema={**schema} if isinstance(schema, Mapping) else None,
            name=name if isinstance(name, str) else None,
            description=description if isinstance(description, str) else None,
        )

    @staticmethod
    def _create_output_config_for_response_format(
        json_schema: dict[str, object] | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> "OutputConfigBlock":
        """
        Build an outputConfig block for Bedrock's native structured outputs API.

        The Converse API expects:
        {
            "outputConfig": {
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "schema": "<json-string>",
                            "name": "optional",
                            "description": "optional"
                        }
                    }
                }
            }
        }
        """
        if json_schema is not None:
            json_schema = AmazonConverseConfig._add_additional_properties_to_schema(json_schema)
        schema_str: Final = json.dumps(json_schema) if json_schema is not None else "{}"
        json_schema_def: Final[JsonSchemaDefinition] = {"schema": schema_str}
        if name is not None:
            json_schema_def["name"] = name
        if description is not None:
            json_schema_def["description"] = description

        return OutputConfigBlock(
            textFormat=OutputFormat(
                type="json_schema",
                structure=OutputFormatStructure(jsonSchema=json_schema_def),
            )
        )

    def _apply_tool_call_transformation(
        self,
        tools: list[OpenAIChatCompletionToolParam],
        model: str,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
    ):
        optional_params = self._add_tools_to_optional_params(optional_params=optional_params, tools=tools)

        if "meta.llama3-3-70b-instruct-v1:0" in model and non_default_params.get("stream", False) is True:
            optional_params["fake_stream"] = True

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops"

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
        model_info: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        request_params: Final = tool_params_without_hosted_mcp(
            non_default_params,
            model=model,
            route="bedrock",
            drop_params=drop_params,
            handling=self.hosted_mcp_tool_handling(model),
        )
        base_model: Final = BedrockModelInfo.get_base_model(model)
        drop_thinking_param: Final = self._is_deepseek_model(model=model, base_model=base_model)
        drop_reasoning_effort_param: Final = self._model_rejects_reasoning_effort_param(
            model=model, base_model=base_model
        )
        takes_effort_block_row: Final = bedrock_converse_takes_reasoning_effort_block(model)

        for param, value in request_params.items():
            if param == "response_format" and isinstance(value, dict):
                optional_params = self._translate_response_format_param(
                    value=value,
                    model=model,
                    optional_params=optional_params,
                    non_default_params=request_params,
                    model_info=model_info,
                )
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["maxTokens"] = (
                    max(value, floor)
                    if isinstance(value, int) and (floor := self._min_max_tokens(model)) is not None
                    else value
                )
            if param == "stream":
                optional_params["stream"] = value
            if (
                param == "stop"
                and bedrock_row_rejects_stop_sequences(model)
                and not (litellm.drop_params or drop_params)
            ):
                raise litellm.utils.UnsupportedParamsError(
                    message=f"{model} does not support stop={value}. {DROP_UNSUPPORTED_PARAMS_HINT}",
                    status_code=400,
                )
            if param == "stop" and not bedrock_rejects_stop_sequences(model):
                if isinstance(value, str):
                    if len(value) == 0:  # converse raises error for empty strings
                        continue
                    value = [value]
                optional_params["stopSequences"] = value
            if param == "temperature" or param == "top_p":
                if base_model.startswith("anthropic"):
                    AnthropicConfig.apply_sampling_param(
                        optional_params=optional_params,
                        model=model,
                        param=param,
                        value=value,
                        drop_params=drop_params,
                        output_key="topP" if param == "top_p" else param,
                    )
                elif not self._supports_sampling_params(model):
                    if not (litellm.drop_params or drop_params):
                        raise litellm.utils.UnsupportedParamsError(
                            message=f"{model} does not support {param}={value}. {DROP_UNSUPPORTED_PARAMS_HINT}",
                            status_code=400,
                        )
                else:
                    optional_params["topP" if param == "top_p" else param] = value
            if param == "tools" and isinstance(value, list):
                self._apply_tool_call_transformation(
                    tools=cast(
                        list[OpenAIChatCompletionToolParam],
                        list(
                            tools_without_unsupported_tool_search(
                                tools=_tools_without_claude_toolsets_off_claude(
                                    _TOOLS_AS_RECEIVED.validate_python(value),
                                    model,
                                    None if model_info is None else model_info.get("base_model"),
                                    drop_params,
                                ),
                                model=model,
                                route="bedrock",
                                drop_params=drop_params,
                                remedy=CLAUDE_ON_BEDROCK_INVOKE_REMEDY if bedrock_supports_tool_search(model) else "",
                            )
                        ),
                    ),
                    model=model,
                    non_default_params=request_params,
                    optional_params=optional_params,
                )
            if param == "tool_choice":
                _tool_choice_value = self.map_tool_choice_values(
                    model=model,
                    tool_choice=value,
                    drop_params=drop_params,
                )
                if _tool_choice_value is not None:
                    optional_params["tool_choice"] = _tool_choice_value
            if param == "parallel_tool_calls":
                optional_params["_parallel_tool_use_config"] = {
                    "tool_choice": {"type": "auto", "disable_parallel_tool_use": not value}
                }
            if param == "thinking" and drop_thinking_param:
                self._warn_native_reasoning_drop(
                    param, OPAQUE_VALUE.validate_python(value), model, _DEEPSEEK_THINKING_REASON
                )
            elif (
                param == "thinking"
                and takes_effort_block_row
                and "reasoning_effort" not in request_params
                and (
                    thinking_effort := _effort_block_thinking_effort(
                        OPAQUE_VALUE.validate_python(value), drop_params=drop_params
                    )
                )
                is not None
            ):
                self._map_reasoning_effort_block(model, thinking_effort, optional_params, drop_params)
            elif param == "thinking" and not self._takes_reasoning_effort_block(model):
                if (
                    isinstance(value, dict)
                    and value.get("type") == "adaptive"
                    and not AnthropicConfig.is_adaptive_thinking_model(model, "bedrock")
                ):
                    max_tokens = request_params.get("max_completion_tokens") or request_params.get("max_tokens")
                    legacy_thinking = AnthropicConfig.map_reasoning_effort(
                        reasoning_effort="medium",
                        model=model,
                        custom_llm_provider="bedrock",
                    )
                    capped = (
                        AnthropicConfig.cap_thinking_budget_to_max_tokens(legacy_thinking, max_tokens)
                        if legacy_thinking is not None
                        else None
                    )
                    if capped is not None:
                        optional_params["thinking"] = capped
                        if is_bedrock_application_inference_profile_arn(model):
                            litellm.verbose_logger.warning(ADAPTIVE_THINKING_ON_UNRESOLVED_ARN_WARNING, model)
                    else:
                        litellm.verbose_logger.warning(DROP_UNSUPPORTED_ADAPTIVE_THINKING_WARNING, model)
                else:
                    optional_params["thinking"] = value
                    AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model(
                        model=model,
                        optional_params=optional_params,
                        custom_llm_provider="bedrock",
                        drop_params=drop_params,
                    )
            elif param == "reasoning_effort" and isinstance(value, str) and drop_reasoning_effort_param:
                self._warn_native_reasoning_drop(param, value, model, _DEEPSEEK_R1_EFFORT_REASON)
            elif param == "reasoning_effort" and isinstance(value, str) and self._takes_reasoning_effort_block(model):
                self._map_reasoning_effort_block(model, value, optional_params, drop_params)
            elif param == "reasoning_effort" and isinstance(value, str):
                self._handle_reasoning_effort_parameter(
                    model=model, reasoning_effort=value, optional_params=optional_params, drop_params=drop_params
                )
            elif param == "output_config" and isinstance(value, dict):
                mapped_output_config = dict(value)
                normalize_bedrock_opus_output_config_effort(model=model, output_config=mapped_output_config)
                optional_params["output_config"] = mapped_output_config  # rebind-ok: out-param store like siblings
            elif param == "context_management" and isinstance(value, (dict, list)):
                self._map_context_management_param(value, optional_params)
            if param == "requestMetadata":
                self._map_request_metadata_param(value, optional_params, drop_params)
            if param == "service_tier":
                match resolve_bedrock_service_tier(
                    REQUEST_PARAMS.validate_python(request_params)["service_tier"],
                    model,
                    drop_params,
                ):
                    case str(tier):
                        optional_params["serviceTier"] = {"type": tier}  # rebind-ok: out-param store like siblings
                    case None:
                        pass

            if param == "web_search_options" and isinstance(value, dict):
                # Note: we use `isinstance(value, dict)` instead of `value and isinstance(value, dict)`
                # because empty dict {} is falsy but is a valid way to enable Nova grounding
                grounding_tool = self._map_web_search_options(value, model)
                if grounding_tool is not None:
                    optional_params = self._add_tools_to_optional_params(
                        optional_params=optional_params, tools=[grounding_tool]
                    )

        if takes_effort_block_row and _effort_outranks_output_config(
            _JSON_VALUE.validate_python(request_params), drop_params=drop_params
        ):
            optional_params[_OUTPUT_CONFIG_EFFORT_OUTRANKED] = True  # rebind-ok: out-param store like siblings

        # Only update thinking tokens for non-GPT-OSS models and non-Nova-Lite-2 models
        # Nova 2 handles token budgeting differently through reasoningConfig
        if "gpt-oss" not in model and not self._is_nova_2_model(model):
            self.update_optional_params_with_thinking_tokens(
                non_default_params=request_params, optional_params=optional_params
            )

        final_is_thinking_enabled: Final = self.is_thinking_enabled(optional_params)
        if final_is_thinking_enabled and "tool_choice" in optional_params:
            tool_choice_block: Final = optional_params["tool_choice"]
            if isinstance(tool_choice_block, dict):
                if "any" in tool_choice_block or "tool" in tool_choice_block:
                    verbose_logger.info(
                        "%s does not support forced tool use (tool_choice='required' or specific tool) when reasoning is enabled. Changing tool_choice to 'auto'.",
                        model,
                    )
                    optional_params["tool_choice"] = ToolChoiceValuesBlock(auto={})

        return optional_params

    def _map_reasoning_effort_block(
        self,
        model: str,
        effort: str,
        optional_params: dict[str, object],  # mutable-ok: out-param like _handle_reasoning_effort_parameter
        drop_params: bool,
    ) -> None:
        unknown_effort: Final = bedrock_unknown_reasoning_effort_message(model, effort)
        if unknown_effort:
            raise litellm.utils.UnsupportedParamsError(message=unknown_effort, status_code=400)
        if not bedrock_reasoning_effort_disabled(model=model, effort=effort):
            self._handle_reasoning_effort_parameter(
                model=model, reasoning_effort=effort, optional_params=optional_params, drop_params=drop_params
            )
            return
        if not (litellm.drop_params or drop_params):
            raise litellm.utils.UnsupportedParamsError(
                message=f"{model} does not support reasoning_effort={effort}. {DROP_UNSUPPORTED_PARAMS_HINT}",
                status_code=400,
            )
        verbose_logger.warning(DROP_DISABLED_REASONING_EFFORT_WARNING, "reasoning_effort", effort, model)

    def _map_output_config_effort(
        self,
        model: str,
        optional_params: Mapping[str, object],
        request_fields: dict[str, object],  # mutable-ok: out-param like _handle_reasoning_effort_parameter
        drop_params: bool,
        *,
        outranked: bool,
    ) -> None:
        if outranked:
            return
        output_config: Final = as_str_mapping(optional_params.get("output_config"))
        effort: Final = None if output_config is None else output_config.get("effort")
        if (
            isinstance(effort, str)
            and "reasoning" not in request_fields
            and bedrock_converse_takes_reasoning_effort_block(model)
        ):
            self._map_reasoning_effort_block(model, effort, request_fields, drop_params)

    def _map_request_metadata_param(self, value: object, optional_params: dict[str, object], drop_params: bool) -> None:
        if value is not None and isinstance(value, dict):
            if not caller_request_metadata_violations_are_dropped(drop_params):
                self._validate_request_metadata(value)
            optional_params["requestMetadata"] = value

    def _map_context_management_param(self, value: dict | list, optional_params: dict[str, object]) -> None:
        # Match the dispatcher's ``_normalize_spec`` behavior: only run the
        # OpenAI→Anthropic mapper for list inputs. Dict inputs are already in
        # Anthropic-native shape (``{"edits": [...]}``) and should pass
        # through unchanged so an Anthropic-format ``context_management``
        # value isn't silently dropped when the mapper can't classify it.
        if isinstance(value, list):
            mapped = AnthropicConfig.map_openai_context_management_to_anthropic(cast(dict | list, value))
        else:
            mapped = value
        # Skip when the mapper returned None for malformed input — leaving the
        # key out is safer than passing `context_management: null` downstream,
        # which Bedrock would reject and which can confuse intermediate checks
        # before the final _filter_context_management_for_bedrock_converse step.
        if mapped is not None:
            optional_params["context_management"] = mapped

    def _translate_response_format_param(
        self,
        value: dict,
        model: str,
        optional_params: dict[str, object],
        non_default_params: dict[str, object],
        model_info: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """
        Handles translation of response_format parameter to Bedrock format.

        Returns `optional_params` with the translated response_format parameter.
        """
        ignore_response_format_types: Final = ["text"]
        if value["type"] in ignore_response_format_types:  # value is a no-op
            return optional_params

        json_schema: dict | None = None
        name: str | None = None
        description: str | None = None
        if "response_schema" in value:
            json_schema = value["response_schema"]
        elif "json_schema" in value:
            json_schema = value["json_schema"]["schema"]
            name = value["json_schema"].get("name")
            description = value["json_schema"].get("description")

        if "type" in value and value["type"] == "text":
            return optional_params

        request_params: Final = REQUEST_PARAMS.validate_python(non_default_params)
        native_schema: Final = (
            self._native_output_schema(
                model,
                json_schema,
                model_info=model_info,
            )
            if json_schema is not None
            else None
        )
        if native_schema is not None:
            # Use Bedrock's native structured outputs API (outputConfig.textFormat)
            # No synthetic tool injection.
            # Requires an explicit schema — json_object with no schema falls through
            # to the tool-call path below.
            output_config: Final = self._create_output_config_for_response_format(
                json_schema=dict(native_schema),
                name=name if isinstance(name, str) else None,
                description=description if isinstance(description, str) else None,
            )
            optional_params["outputConfig"] = output_config
        elif json_schema is not None:
            # Fallback: translate to a synthetic tool call
            # https://docs.anthropic.com/en/docs/build-with-claude/tool-use#json-mode
            tool_is_forced: Final = litellm.utils.supports_tool_choice(
                model=model, custom_llm_provider=self.custom_llm_provider
            ) and AnthropicModelInfo.response_format_tool_can_be_forced(model, "bedrock", request_params)
            schema_description: Final = description if isinstance(description, str) else None
            instructs_unforced_tool: Final = not tool_is_forced and (
                BedrockModelInfo.get_base_model(model).startswith("anthropic") or rejects_budget_thinking(model)
            )
            _tool: Final = self._create_json_tool_call_for_response_format(
                json_schema=json_schema,
                description=(
                    " ".join(filter(None, (RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION, schema_description)))
                    if instructs_unforced_tool
                    else schema_description
                ),
            )
            optional_params = self._add_tools_to_optional_params(optional_params=optional_params, tools=[_tool])

            if tool_is_forced:
                optional_params["tool_choice"] = ToolChoiceValuesBlock(
                    tool=SpecificToolChoiceBlock(name=RESPONSE_FORMAT_TOOL_NAME)
                )
        # else: response_format=json_object with no schema.
        # Don't inject the synthetic json_tool_call tool here. When no
        # schema is given, _create_json_tool_call_for_response_format
        # produces an empty schema (properties: {}), and the model
        # returns {} instead of the requested JSON. The model already
        # returns JSON when the prompt asks for it.

        streams_natively: Final = native_schema is not None and bedrock_chat_uses_native_structured_output(
            model, self.custom_llm_provider or "bedrock_converse", model_info
        )
        if json_schema is not None and not streams_natively and non_default_params.get("stream", False) is True:
            optional_params["fake_stream"] = True
        if json_schema is not None:
            optional_params["json_mode"] = True
        return optional_params

    @staticmethod
    def sends_native_text_format(optional_params: Mapping[str, object]) -> bool:
        return _has_native_text_format(optional_params.get("outputConfig"))

    def uses_native_output(
        self, model: str, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
    ) -> bool:
        return bedrock_native_output_retry_requested(
            bedrock_capability_model(model, litellm_params.get("base_model") or found_claude_profile_model(model)),
            optional_params,
            self.custom_llm_provider or "bedrock_converse",
            deployment_model_info(litellm_params),
        )

    def update_optional_params_with_thinking_tokens(
        self, non_default_params: dict[str, object], optional_params: dict[str, object]
    ):
        """
        Handles scenario where max tokens is not specified. For anthropic models (anthropic api/bedrock/vertex ai), this requires having the max tokens being set and being greater than the thinking token budget.

        Checks 'non_default_params' for 'thinking' and 'max_tokens'

        if 'thinking' is enabled and 'max_tokens' is not specified, set 'max_tokens' to the thinking token budget + DEFAULT_MAX_TOKENS

        Also clamps thinking.budget_tokens to the Bedrock minimum (1024) to
        prevent 400 errors from the Bedrock API.
        """
        from litellm.constants import DEFAULT_MAX_TOKENS

        self._clamp_thinking_budget_tokens(optional_params)

        is_thinking_enabled: Final = self.is_thinking_enabled(optional_params)
        is_max_tokens_in_request: Final = self.is_max_tokens_in_request(non_default_params)
        if is_thinking_enabled and not is_max_tokens_in_request:
            thinking_value: Final = optional_params.get("thinking")
            thinking_token_budget: Final = (
                thinking_value.get("budget_tokens") if isinstance(thinking_value, dict) else None
            )
            if thinking_token_budget is not None:
                optional_params["maxTokens"] = thinking_token_budget + DEFAULT_MAX_TOKENS

    @overload
    def get_cache_point_block(
        self,
        message_block: OpenAIMessageContentListBlock
        | ChatCompletionUserMessage
        | ChatCompletionSystemMessage
        | ChatCompletionAssistantMessage,
        block_type: Literal["system"],
        model: str | None = None,
        deployment_model: str | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> SystemContentBlock | None:
        pass

    @overload
    def get_cache_point_block(
        self,
        message_block: OpenAIMessageContentListBlock
        | ChatCompletionUserMessage
        | ChatCompletionSystemMessage
        | ChatCompletionAssistantMessage,
        block_type: Literal["content_block"],
        model: str | None = None,
        deployment_model: str | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> ContentBlock | None:
        pass

    def get_cache_point_block(
        self,
        message_block: OpenAIMessageContentListBlock
        | ChatCompletionUserMessage
        | ChatCompletionSystemMessage
        | ChatCompletionAssistantMessage,
        block_type: Literal["system", "content_block"],
        model: str | None = None,
        deployment_model: str | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> SystemContentBlock | ContentBlock | None:
        cache_control: Final = message_block.get("cache_control", None)
        if cache_control is None or not bedrock_model_accepts_cache_points(model, deployment_model, model_info):
            return None

        cache_point: Final = self._build_cache_point_block(cache_control, model, deployment_model)

        if block_type == "system":
            return SystemContentBlock(cachePoint=cache_point)
        else:
            return ContentBlock(cachePoint=cache_point)

    @staticmethod
    def _build_cache_point_block(
        control: Mapping[str, object] | None, model: str | None = None, deployment_model: str | None = None
    ) -> CachePointBlock:
        """Build a Bedrock ``cachePoint`` block from an OpenAI-style ``cache_control``/``control`` dict.

        ``type`` is always ``"default"`` (the only value Bedrock's Converse API
        accepts). ``ttl`` is only honored for models that support extended TTL
        caching (Claude 4.5 family on Bedrock).
        """
        cache_point: Final = CachePointBlock(type="default")
        if isinstance(control, dict) and "ttl" in control:
            ttl: Final = control["ttl"]
            if ttl in ("5m", "1h") and bedrock_cache_point_ttl_supported(model, deployment_model):
                cache_point["ttl"] = ttl
        return cache_point

    @staticmethod
    def _assistant_has_tool_calls(message: object) -> bool:
        return message_field(message, "role") == "assistant" and bool(message_field(message, "tool_calls"))

    @staticmethod
    def _opens_with_tool_result(message: object) -> bool:
        """Whether the message starts a tool-result turn on Converse.

        ``_bedrock_converse_messages_pt`` builds ``toolResult`` blocks from ``tool``
        messages only, so a ``function`` message never opens one."""
        role: Final = message_field(message, "role")
        if role == "tool":
            return True
        if role != "user":
            return False
        first_part: Final = next(iter(parts_of(message_field(message, "content"))), None)
        return message_field(first_part, "type") == "tool_result"

    def _system_run_before(self, messages: Sequence[AllMessageValues], index: int) -> Sequence[AllMessageValues]:
        start: Final = next(
            (j + 1 for j in range(index - 1, -1, -1) if not is_system_message(messages[j])),
            0,
        )
        return messages[start:index]

    def _system_run_end(self, messages: Sequence[AllMessageValues], index: int) -> int:
        return next(
            (j for j in range(index, len(messages)) if not is_system_message(messages[j])),
            len(messages),
        )

    @staticmethod
    def _keeps_the_full_input_check(
        messages: Sequence[AllMessageValues], optional_params: Mapping[str, object], *, guards_user_input: bool
    ) -> bool:
        """Bedrock's guardrail checks every message until one carries guardContent, then only those blocks.

        A guarded system or assistant part past the system prompt would shrink the check to that part, so it goes as
        text, with the trailing turns left unguarded, when no user input is guarded.
        """
        remaining: Final = messages[_leading_system_count(messages) :]
        return (
            "guardrailConfig" in optional_params
            and any(map(_is_guarded_turn_outside_user_turns, remaining))
            and not guards_user_input
        )

    def _guards_user_input(self, messages: Sequence[AllMessageValues], optional_params: Mapping[str, object]) -> bool:
        """Whether the request guards a user turn, the caller's or the trailing wrap's.

        Only then do tool results rewritten into user turns and a converted system turn that ends the request get
        guarded too, since guarding them alone would shrink the input check to them and let a blocked word in a user
        turn through.
        """
        remaining: Final = messages[_leading_system_count(messages) :]
        return "guardrailConfig" in optional_params and (
            any(map(_is_guarded_user_turn, remaining))
            or any(map(_gets_guarded_when_trailing, self._turns_the_trailing_wrap_guards(messages, optional_params)))
        )

    def _turns_the_trailing_wrap_guards(
        self, messages: Sequence[AllMessageValues], optional_params: Mapping[str, object]
    ) -> tuple[AllMessageValues, ...]:
        """The turns that end the request as user turns, or none when no user turn is among them.

        A converted system turn is not user input, so guarding it alone would shrink the input check to the system
        text and let a blocked word in an earlier user turn through. Tool results rewritten as text become user turns
        too, so a user turn right before them stays in the wrap.
        """
        remaining: Final = messages[_leading_system_count(messages) :]
        reordered: Final = chain.from_iterable(
            self._reordered_around_tool_results(remaining, index) for index in range(len(remaining))
        )
        ends_as_a_user_turn: Final = (
            _becomes_a_user_turn_with_tool_results_as_text
            if litellm.bedrock_neutralize_orphaned_tool_blocks
            and self._has_tool_blocks_without_tools(messages, optional_params)
            else _becomes_a_user_turn
        )
        trailing: Final = tuple(takewhile(ends_as_a_user_turn, reversed(tuple(reordered))))
        return trailing if any(map(_is_user_turn, trailing)) else ()

    def _reordered_around_tool_results(
        self, messages: Sequence[AllMessageValues], index: int
    ) -> tuple[AllMessageValues, ...]:
        """Move a system run wedged between an assistant tool-call turn and its
        tool-result turn(s) to after the tool results.

        A converted system entry becomes a user turn, and a user turn between
        a tool call and its result would split them. Everything else stays in
        place so the cached prefix stays byte-identical."""
        message: Final = messages[index]
        if self._opens_with_tool_result(message):
            if index + 1 < len(messages) and self._opens_with_tool_result(messages[index + 1]):
                return (message,)
            tool_run_start: Final = next(
                (j + 1 for j in range(index, -1, -1) if not self._opens_with_tool_result(messages[j])),
                0,
            )
            run: Final = self._system_run_before(messages, tool_run_start)
            prev_idx: Final = tool_run_start - len(run) - 1
            if run and prev_idx >= 0 and self._assistant_has_tool_calls(messages[prev_idx]):
                return (message, *run)
            return (message,)
        if not is_system_message(message):
            return (message,)
        run_start: Final = next(
            (j + 1 for j in range(index - 1, -1, -1) if not is_system_message(messages[j])),
            0,
        )
        run_end: Final = self._system_run_end(messages, index)
        follower: Final = messages[run_end] if run_end < len(messages) else None
        if (
            follower is not None
            and self._opens_with_tool_result(follower)
            and run_start > 0
            and self._assistant_has_tool_calls(messages[run_start - 1])
        ):
            return ()
        return (message,)

    def _system_role_message_as_user(self, message: ChatCompletionSystemMessage) -> ChatCompletionUserMessage | None:
        """Convert a mid-conversation system entry to a user turn, in place.

        The Converse API only accepts user/assistant roles in ``messages``,
        so keeping the role is not an option. Hoisting it to the top-level
        ``system`` block would mutate the system prefix and collapse implicit
        prompt caching; converting in place keeps everything before the entry
        byte-identical. An entry that carries no text becomes ``None``."""
        text_blocks: Final = self._converted_text_blocks(message)
        if not text_blocks:
            return None
        note: Final = ChatCompletionTextObject(type="text", text=f"\n\n{CONVERTED_SYSTEM_NOTE}\n\n")
        last_sent: Final = max(
            (index for index, block in enumerate(text_blocks) if self._has_text_to_send(block)),
            default=None,
        )
        body: Final = (
            [note, *text_blocks]
            if last_sent is None
            else [
                note,
                *text_blocks[:last_sent],
                {**text_blocks[last_sent], "text": f"{text_blocks[last_sent]['text']}\n\n"},
                *text_blocks[last_sent + 1 :],
            ]
        )
        return ChatCompletionUserMessage(
            role="user",
            content=cast(  # cast-ok: the Bedrock user-turn path reads guarded_text parts, which OpenAI content lacks
                list[OpenAIMessageContentListBlock], body
            ),
        )

    def _converted_or_kept(self, message: AllMessageValues) -> AllMessageValues | None:
        if not is_system_message(message):
            return message
        return self._system_role_message_as_user(
            cast(ChatCompletionSystemMessage, message)  # cast-ok: the role is checked on the line above
        )

    @staticmethod
    def _has_text_to_send(block: Mapping[str, object]) -> bool:
        match block:
            case {"text": str() as text}:
                return bool(text.strip())
            case _:
                return False

    def _converted_text_blocks(
        self, message: ChatCompletionSystemMessage
    ) -> tuple[ChatCompletionTextObject | ChatCompletionGuardedTextObject, ...]:
        content: Final = message.get("content")
        if isinstance(content, str):
            return (self._converted_text_block(content, message.get("cache_control")),) if content else ()
        parts: Final[Sequence[object]] = content or ()
        return tuple(self._converted_part(part) for part in map(self._text_part, parts) if part is not None)

    @staticmethod
    def _text_part(part: object) -> ChatCompletionTextObject | ChatCompletionGuardedTextObject | None:
        if not isinstance(part, dict) or part.get("type") not in ("text", "guarded_text") or not part.get("text"):
            return None
        return cast(  # cast-ok: the shape is checked on the line above
            ChatCompletionTextObject | ChatCompletionGuardedTextObject, part
        )

    @staticmethod
    def _converted_part(
        part: ChatCompletionTextObject | ChatCompletionGuardedTextObject,
    ) -> ChatCompletionTextObject | ChatCompletionGuardedTextObject:
        match part["type"]:
            case "text":
                return AmazonConverseConfig._converted_text_block(part["text"], part.get("cache_control"))
            case "guarded_text":
                return part

    @staticmethod
    def _converted_text_block(text: str, cache_control: ChatCompletionCachedContent | None) -> ChatCompletionTextObject:
        if cache_control is None:
            return ChatCompletionTextObject(type="text", text=text)
        return ChatCompletionTextObject(type="text", text=text, cache_control=cache_control)

    @staticmethod
    def _system_content_block(part: object, model: str | None) -> SystemContentBlock | None:
        match part:
            case {"type": "text", "text": str() as text}:
                return SystemContentBlock(text=text) if text else None
            case {"type": "guarded_text", "text": str() as text}:
                return SystemContentBlock(guardContent={"text": {"text": text}}) if text else None
            case {"type": "text" | "guarded_text"} if message_field(part, "text"):
                raise _invalid_system_part(part, model)
            case Mapping():
                return None
            case _:
                raise _invalid_system_part(part, model)

    def _messages_with_cache_marks(
        self,
        messages: Sequence[AllMessageValues],
        model: str,
        deployment_model: str,
        drop_params: bool,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object] | None,
    ) -> Sequence[AllMessageValues]:
        if not bedrock_model_known_to_accept_cache_points(model, deployment_model, model_info):
            return messages
        markable: Final = (
            AnthropicCacheControlHook.prompt_cache_breakpoints_dropped_from_tool_results(messages, drop_params, model)
            if "nova" in model.lower()
            else messages
        )
        return AnthropicCacheControlHook.prompt_cache_breakpoints_as_capped_cache_control(
            markable,
            drop_params,
            AnthropicCacheControlHook.count_converse_cache_points,
            lambda: self._tool_cache_points_on_the_wire(
                model, deployment_model, optional_params, litellm_params, model_info
            ),
        )

    def _tool_cache_points_on_the_wire(
        self,
        model: str,
        deployment_model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object] | None,
    ) -> int:
        tools: Final = optional_params.get("tools")
        bedrock_tools, _ = self._process_tools_and_beta(
            tools if isinstance(tools, list) else [], model, None, {}, litellm_params, deployment_model, model_info
        )
        injects_tool_config_point: Final = bool(bedrock_tools) and any(
            point.get("location") == "tool_config"
            for point in configured_injection_points(optional_params.get("cache_control_injection_points"))
        )
        return sum(1 for tool in bedrock_tools if "cachePoint" in tool) + int(injects_tool_config_point)

    def _guarded_text_keeps_cache_marks(
        self,
        messages: Sequence[AllMessageValues],
        system_content_blocks: Sequence[SystemContentBlock],
        model: str,
        deployment_model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object] | None,
    ) -> bool:
        if "guardrailConfig" not in optional_params or not bedrock_model_known_to_accept_cache_points(
            model, deployment_model, model_info
        ):
            return False
        message_cache_points: Final = sum(map(AnthropicCacheControlHook.count_converse_cache_points, messages))
        if message_cache_points == 0:
            return False
        cache_points: Final = (
            sum(1 for block in system_content_blocks if "cachePoint" in block)
            + message_cache_points
            + self._tool_cache_points_on_the_wire(model, deployment_model, optional_params, litellm_params, model_info)
        )
        return cache_points <= MAX_CACHE_CONTROL_BLOCKS

    def _transform_system_message(
        self,
        messages: list[AllMessageValues],
        model: str | None = None,
        deployment_model: str | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> tuple[list[AllMessageValues], list[SystemContentBlock]]:
        leading_count: Final = _leading_system_count(messages)
        hoisted: Final = messages[:leading_count]
        remaining: Final = messages[leading_count:]
        system_content_blocks: Final[list[SystemContentBlock]] = []
        for message in hoisted:
            if message["role"] != "system":
                continue
            content = message.get("content")
            if isinstance(content, str) and content:
                system_content_blocks.append(SystemContentBlock(text=content))
                cache_block = self.get_cache_point_block(
                    message, block_type="system", model=model, deployment_model=deployment_model, model_info=model_info
                )
                if cache_block:
                    system_content_blocks.append(cache_block)
            elif isinstance(content, list):
                for m in content:
                    if (content_block := self._system_content_block(m, model)) is None:
                        continue
                    system_content_blocks.append(content_block)
                    cache_block = self.get_cache_point_block(
                        m,
                        block_type="system",
                        model=model,
                        deployment_model=deployment_model,
                        model_info=model_info,
                    )
                    if cache_block:
                        system_content_blocks.append(cache_block)
        return list(self._mid_conversation_system_as_user(remaining)), system_content_blocks

    def _mid_conversation_system_as_user(self, messages: Sequence[AllMessageValues]) -> tuple[AllMessageValues, ...]:
        reordered: Final = tuple(
            chain.from_iterable(self._reordered_around_tool_results(messages, index) for index in range(len(messages)))
        )
        converted: Final = tuple(self._converted_or_kept(message) for message in reordered)
        return tuple(message for message in converted if message is not None)

    def _transform_inference_params(self, inference_params: dict) -> InferenceConfig:
        if "top_k" in inference_params:
            inference_params["topK"] = inference_params.pop("top_k")
        return InferenceConfig(**inference_params)

    def _handle_top_k_value(
        self, model: str, inference_params: dict[str, object], drop_params: bool = False
    ) -> dict[str, object]:
        base_model: Final = BedrockModelInfo.get_base_model(model)

        val_top_k = None
        if "topK" in inference_params:
            val_top_k = inference_params.pop("topK")
        elif "top_k" in inference_params:
            val_top_k = inference_params.pop("top_k")

        if val_top_k is not None:
            if base_model.startswith("anthropic"):
                top_k_params: Final[dict[str, object]] = {}
                AnthropicConfig.apply_sampling_param(
                    optional_params=top_k_params,
                    model=model,
                    param="top_k",
                    value=val_top_k,
                    drop_params=drop_params,
                    output_key="top_k",
                )
                return top_k_params
            if base_model.startswith("amazon.nova"):
                return {"inferenceConfig": {"topK": val_top_k}}

        return {}

    @staticmethod
    def _merge_parallel_tool_use_config(
        additional_request_params: dict, parallel_tool_use_config: dict[str, object]
    ) -> dict[str, object]:
        merged_entries: Final = {
            key: (
                {
                    **value,
                    **additional_request_params[key],
                    **{k: v for k, v in value.items() if k != "type"},
                }
                if isinstance(additional_request_params.get(key), dict) and isinstance(value, dict)
                else value
            )
            for key, value in parallel_tool_use_config.items()
        }
        return {**additional_request_params, **merged_entries}

    @staticmethod
    def _drop_tool_choice_type_conflicting_with_tool_config(additional_request_params: dict[str, object]) -> None:
        """Drop ``tool_choice.type`` from the Anthropic passthrough fields.

        Converse rejects a request carrying both ``toolConfig.toolChoice`` and an
        ``additionalModelRequestFields.tool_choice.type``, so once the caller asked for a
        tool choice the type has to come from ``toolChoice`` alone. Sibling keys such as
        ``disable_parallel_tool_use`` have no ``toolConfig`` equivalent and are accepted
        alongside ``toolChoice``, so they stay.
        """
        tool_choice = additional_request_params.get("tool_choice")
        if isinstance(tool_choice, dict):
            tool_choice.pop("type", None)

    def _prepare_request_params(
        self,
        optional_params: dict[str, object],
        model: str,
        drop_params: bool = False,
        model_info: Mapping[str, object] | None = None,
        deployment_base_model: str | None = None,
    ) -> tuple[dict, dict, dict, OutputConfigBlock | None]:
        """Prepare and separate request parameters."""
        # Consume the internal ``_output_config_normalized`` marker set by
        # ``_handle_reasoning_effort_parameter``.
        anthropic_output_config_already_normalized = optional_params.pop(_OUTPUT_CONFIG_NORMALIZED, False) is True
        output_config_effort_outranked: Final = optional_params.pop(_OUTPUT_CONFIG_EFFORT_OUTRANKED, False) is True
        # Filter out exception objects before deepcopy to prevent deepcopy failures
        # Exceptions should not be stored in optional_params (this is a defensive fix)
        cleaned_params: Final = _JSON_VALUE.validate_python(_params_without_exceptions(optional_params))
        inference_params = safe_deep_copy(cleaned_params)
        supported_converse_params: Final = list(AmazonConverseConfig.__annotations__.keys()) + ["top_k"]
        supported_tool_call_params: Final = ["tools", "tool_choice"]
        supported_config_params: Final = list(self.get_config_blocks().keys())
        total_supported_params: Final = supported_converse_params + supported_tool_call_params + supported_config_params
        inference_params.pop("json_mode", None)  # used for handling json_schema

        # Anthropic-only ``output_config`` (snake_case) — re-attached to
        # ``additionalModelRequestFields`` for Anthropic models below. The
        # structured-output ``format`` subfield is consumed into Bedrock's
        # native ``outputConfig`` (camelCase), which is handled separately.
        anthropic_output_config = inference_params.pop("output_config", None)
        output_config_format = None
        if isinstance(anthropic_output_config, dict):
            anthropic_output_config = dict(anthropic_output_config)
            candidate_output_config_format: Final = anthropic_output_config.pop("format", None)
            if isinstance(candidate_output_config_format, dict):
                output_config_format = candidate_output_config_format
            if not anthropic_output_config:
                anthropic_output_config = None

        # Extract requestMetadata before processing other parameters
        request_metadata: Final = inference_params.pop("requestMetadata", None)
        if request_metadata is not None and not caller_request_metadata_violations_are_dropped(drop_params):
            self._validate_request_metadata(request_metadata)

        output_config: OutputConfigBlock | None = inference_params.pop("outputConfig", None)
        base_model: Final = BedrockModelInfo.get_base_model(model)
        if (
            output_config is None
            and output_config_format is not None
            and output_config_format.get("type") == "json_schema"
            and base_model.startswith("anthropic")
        ):
            output_config = self._output_config_for_anthropic_format(model, output_config_format, model_info)
        if output_config is None and output_config_format is not None:
            litellm.verbose_logger.warning(
                "Bedrock Converse: dropping `output_config.format` for model=%s — "
                "model does not take native structured output for this schema per "
                "model_prices_and_context_window.json. The schema will not be "
                "enforced; pass `response_format` to use the synthetic tool-call "
                "fallback.",
                model,
            )

        # keep supported params in 'inference_params', and set all model-specific params in 'additional_request_params'
        additional_request_params = {
            k: v
            for k, v in inference_params.items()
            if k not in total_supported_params and k not in _LITELLM_ONLY_REQUEST_PARAMS
        }
        inference_params = {k: v for k, v in inference_params.items() if k in total_supported_params}

        # Handle parallel_tool_calls configuration
        parallel_tool_use_config: Final = additional_request_params.pop("_parallel_tool_use_config", None)
        if parallel_tool_use_config is not None and bedrock_converse_supports_parallel_tool_use_config(model):
            additional_request_params = self._merge_parallel_tool_use_config(
                additional_request_params, parallel_tool_use_config
            )

        additional_request_params.pop("parallel_tool_calls", None)
        additional_request_params.pop("client_metadata", None)

        # Only set the topK value in for models that support it
        additional_request_params.update(self._handle_top_k_value(model, inference_params, drop_params))

        # Filter out internal/MCP-related parameters that shouldn't be sent to the API
        # These are LiteLLM internal parameters, not API parameters
        additional_request_params = filter_internal_params(additional_request_params)

        # Filter out non-serializable objects (exceptions, callables, logging objects, etc.)
        # from additional_request_params to prevent JSON serialization errors
        # This filters: Exception objects, callable objects (functions), Logging objects, etc.
        serializable_request_params: Final = dict(
            as_str_mapping(_JSON_VALUE.validate_python(filter_exceptions_from_params(additional_request_params))) or {}
        )

        self._map_output_config_effort(
            model, optional_params, serializable_request_params, drop_params, outranked=output_config_effort_outranked
        )
        anthropic_output_config_to_send: Final = (
            self._anthropic_output_config_to_send(
                model=model,
                base_model=base_model,
                output_config=anthropic_output_config,
                already_normalized=anthropic_output_config_already_normalized,
                drops_unsupported_effort=litellm.drop_params is True or drop_params,
            )
            if isinstance(anthropic_output_config, dict)
            else None
        )
        if anthropic_output_config_to_send is not None:
            serializable_request_params["output_config"] = anthropic_output_config_to_send

        if _has_native_text_format(output_config) and self._deployment_is_openai_gpt(model, deployment_base_model):
            serializable_request_params["text"] = _text_with_strict_format(serializable_request_params.get("text"))

        return (
            inference_params,
            serializable_request_params,
            request_metadata,
            output_config,
        )

    def _process_tools_and_beta(
        self,
        original_tools: Sequence[Mapping[str, object]],
        model: str,
        headers: dict[str, object] | None,
        additional_request_params: dict[str, object],
        litellm_params: Mapping[str, object] | None = None,
        deployment_model: str | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> tuple[list[ToolBlock], list[str]]:
        """Process tools and collect anthropic_beta values."""
        bedrock_tools: list[ToolBlock] = []

        # Separate pre-formatted Bedrock tools (e.g. systemTool from web_search_options)
        # from OpenAI-format tools that need transformation via _bedrock_tools_pt
        filtered_tools: Final = []
        pre_formatted_tools: Final[list[ToolBlock]] = []
        if original_tools:
            for tool in original_tools:
                # Already-formatted Bedrock tools (e.g. systemTool for Nova grounding)
                if "systemTool" in tool:
                    pre_formatted_tools.append(tool)  # pyright: ignore[reportArgumentType]  # already in Bedrock shape
                    continue
                tool_type = tool.get("type", "")
                if tool_type in (
                    "tool_search_tool_regex_20251119",
                    "tool_search_tool_bm25_20251119",
                ):
                    # Tool search not supported in Converse API - skip it
                    continue
                filtered_tools.append(tool)

        base_model: Final = BedrockModelInfo.get_base_model(model)
        header_beta_list: Final = get_anthropic_beta_from_headers(headers or {})
        body_beta_values: Final = active_beta_values(
            {},
            additional_request_params.get("anthropic_beta"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # additional_request_params is a bare dict
        )
        outgoing_task_budget_betas: Final = task_budget_betas(additional_request_params.get("output_config"))  # pyright: ignore[reportUnknownMemberType]  # same bare dict
        other_client_betas: Final = [
            beta for beta in header_beta_list if beta not in TASK_BUDGET_BETAS
        ] or filter_and_transform_beta_headers(sorted(body_beta_values), provider="bedrock_converse")
        client_beta_list: Final = [
            *other_client_betas,
            *sorted(outgoing_task_budget_betas & (body_beta_values | frozenset(header_beta_list))),
        ]
        eager_beta: Final = (
            (ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER,)
            if base_model.startswith("anthropic")
            and AnthropicModelInfo().is_eager_input_streaming_used(filtered_tools)
            and ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER not in client_beta_list
            else ()
        )
        thinking_betas: Final = AnthropicModelInfo().thinking_betas(
            additional_request_params.get("thinking"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # additional_request_params is a bare dict
        )
        fronts_claude: Final = base_model.startswith("anthropic") or rejects_budget_thinking(model)
        missing_thinking_betas: Final = (
            tuple(beta for beta in thinking_betas if beta not in client_beta_list) if fronts_claude else ()
        )
        anthropic_beta_list: Final = [*client_beta_list, *eager_beta, *missing_thinking_betas]

        # Only separate tools if computer use tools are actually present
        if filtered_tools and self.is_computer_use_tool_used(filtered_tools, model):
            # Separate computer use tools from regular function tools
            computer_use_tools, regular_tools = self._separate_computer_use_tools(filtered_tools, model)

            # Process regular function tools using existing logic
            bedrock_tools = _bedrock_tools_pt(
                _tools_the_model_accepts(regular_tools, model, litellm_params),
                model=model,
                deployment_model=deployment_model,
                model_info=model_info,
            )

            # Add computer use tools and anthropic_beta if needed (only when computer use tools are present)
            if computer_use_tools:
                # Determine the correct computer-use beta header based on model
                # "computer-use-2025-11-24" for Claude Opus 4.7, Opus 4.6, and Opus 4.5
                # "computer-use-2025-01-24" for Claude Sonnet 4.5, Haiku 4.5, Opus 4.1, Sonnet 4, Opus 4, and Sonnet 3.7
                # "computer-use-2024-10-22" for older models
                model_lower: Final = model.lower()
                tool_version_header: Final = next(
                    (
                        header
                        for tool in computer_use_tools
                        if (header := AnthropicModelInfo().get_computer_tool_beta_header(tool.get("type", "")))
                    ),
                    None,
                )
                if (
                    "opus-4.7" in model_lower
                    or "opus_4.7" in model_lower
                    or "opus-4-7" in model_lower
                    or "opus_4_7" in model_lower
                    or "opus-4.6" in model_lower
                    or "opus_4.6" in model_lower
                    or "opus-4-6" in model_lower
                    or "opus_4_6" in model_lower
                    or "sonnet-4.6" in model_lower
                    or "sonnet_4.6" in model_lower
                    or "sonnet-4-6" in model_lower
                    or "sonnet_4_6" in model_lower
                ) or (
                    "opus-4.5" in model_lower
                    or "opus_4.5" in model_lower
                    or "opus-4-5" in model_lower
                    or "opus_4_5" in model_lower
                ):
                    model_name_header = "computer-use-2025-11-24"
                elif any(
                    pattern in model_lower
                    for pattern in [
                        "sonnet-4.5",
                        "sonnet_4.5",
                        "sonnet-4-5",
                        "sonnet_4_5",
                        "haiku-4.5",
                        "haiku_4.5",
                        "haiku-4-5",
                        "haiku_4_5",
                        "opus-4.1",
                        "opus_4.1",
                        "opus-4-1",
                        "opus_4_1",
                        "sonnet-4",
                        "sonnet_4",
                        "opus-4",
                        "opus_4",
                        "sonnet-3.7",
                        "sonnet_3.7",
                        "sonnet-3-7",
                        "sonnet_3_7",
                    ]
                ):
                    model_name_header = "computer-use-2025-01-24"
                else:
                    model_name_header = "computer-use-2024-10-22"
                computer_use_header: Final = tool_version_header or model_name_header

                if computer_use_header not in anthropic_beta_list and not all(
                    claude_toolset_type(tool) is not None for tool in computer_use_tools
                ):
                    anthropic_beta_list.append(computer_use_header)
                # Transform computer use tools to proper Bedrock format
                transformed_computer_tools: Final = self._transform_computer_use_tools(computer_use_tools)
                additional_request_params["tools"] = transformed_computer_tools
        else:
            # No computer use tools, process all tools as regular tools
            bedrock_tools = _bedrock_tools_pt(
                _tools_the_model_accepts(_TOOLS_AS_SENT.validate_python(filtered_tools), model, litellm_params),
                model=model,
                deployment_model=deployment_model,
                model_info=model_info,
            )

        # Append pre-formatted tools (systemTool etc.) after transformation
        bedrock_tools.extend(pre_formatted_tools)

        # Opus 4.5 gates ``output_config.effort`` behind a beta header;
        # Claude 4.6/4.7 accept it without one.
        if base_model.startswith("anthropic"):
            output_config: Final = additional_request_params.get("output_config")
            if (
                isinstance(output_config, dict)
                and output_config.get("effort") is not None
                and not AnthropicConfig.is_adaptive_thinking_model(model, "bedrock")
            ):
                from litellm.types.llms.anthropic import (
                    ANTHROPIC_EFFORT_BETA_HEADER,
                )

                if ANTHROPIC_EFFORT_BETA_HEADER not in anthropic_beta_list:
                    anthropic_beta_list.append(ANTHROPIC_EFFORT_BETA_HEADER)

            # Bedrock Converse: compact_20260112 edits only (+ beta header).
            AmazonConverseConfig._filter_context_management_for_bedrock_converse(
                additional_request_params, anthropic_beta_list
            )

        # Set anthropic_beta in additional_request_params if we have any beta features
        # ONLY apply to Anthropic/Claude models - other models (e.g., Qwen, Llama) don't support this field
        sends_betas: Final = base_model.startswith("anthropic") or (fronts_claude and bool(thinking_betas))
        if anthropic_beta_list and sends_betas:
            additional_request_params["anthropic_beta"] = anthropic_beta_list

        return bedrock_tools, anthropic_beta_list

    @staticmethod
    def _filter_context_management_for_bedrock_converse(
        additional_request_params: dict[str, object],
        anthropic_beta_list: list[str],
    ) -> None:
        """Keep only compact_20260112 edits for Bedrock; add beta header or drop field."""
        from litellm.llms.anthropic.messages.context_management.constants import (
            COMPACT_EDIT_TYPE,
        )
        from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES

        cm: Final = additional_request_params.get("context_management")
        if not isinstance(cm, dict):
            additional_request_params.pop("context_management", None)
            return
        edits: Final = cm.get("edits")
        if not isinstance(edits, list):
            additional_request_params.pop("context_management", None)
            return

        compact_edits: Final = [e for e in edits if isinstance(e, dict) and e.get("type") == COMPACT_EDIT_TYPE]
        if compact_edits:
            compact_beta: Final = ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value
            if compact_beta not in anthropic_beta_list:
                anthropic_beta_list.append(compact_beta)
            additional_request_params["context_management"] = {
                **cm,
                "edits": compact_edits,
            }
        else:
            additional_request_params.pop("context_management", None)

    def _transform_request_helper(
        self,
        model: str,
        system_content_blocks: list[SystemContentBlock],
        optional_params: dict[str, object],
        messages: list[AllMessageValues] | None = None,
        headers: dict[str, object] | None = None,
        drop_params: bool = False,
        litellm_params: Mapping[str, object] | None = None,
        deployment_model: str | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> CommonRequestObject:
        # Drop thinking param if thinking is enabled but thinking_blocks are missing
        # This prevents the error: "Expected thinking or redacted_thinking, but found tool_use"
        #
        # IMPORTANT: Only drop thinking if NO assistant messages have thinking_blocks.
        # If any message has thinking_blocks, we must keep thinking enabled, otherwise
        # Related issues: https://github.com/BerriAI/litellm/issues/14194
        if (
            thinking_param_needs_replayed_thinking_blocks(
                optional_params.get("thinking")  # pyright: ignore[reportUnknownArgumentType]  # optional_params is a bare dict
            )
            and messages is not None
            and last_assistant_with_tool_calls_has_no_thinking_blocks(messages)
            and not any_assistant_message_has_thinking_blocks(messages)
        ):
            if litellm.modify_params:
                optional_params.pop("thinking", None)
                litellm.verbose_logger.warning(
                    "Dropping 'thinking' param because the last assistant message with tool_calls "
                    "has no thinking_blocks. The model won't use extended thinking for this turn."
                )

        AnthropicModelInfo.map_disabled_thinking(
            model=model,
            optional_params=optional_params,
            custom_llm_provider="bedrock",
        )

        # Prepare and separate parameters
        (
            inference_params,
            additional_request_params,
            request_metadata,
            output_config,
        ) = self._prepare_request_params(
            optional_params,
            model,
            drop_params,
            deployment_model_info(litellm_params),
            self._deployment_base_model(litellm_params or {}),
        )

        original_tools: Final = _tools_field(inference_params.pop("tools", None))

        # Process tools and collect beta values
        bedrock_tools, anthropic_beta_list = self._process_tools_and_beta(
            original_tools, model, headers, additional_request_params, litellm_params, deployment_model, model_info
        )
        requested_thinking: Final = additional_request_params.get("thinking")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # _prepare_request_params hands back a bare dict
        body_betas: Final = additional_request_params.get("anthropic_beta")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # same bare dict
        gated_thinking: Final = strip_beta_gated_thinking(
            requested_thinking,  # pyright: ignore[reportUnknownArgumentType]  # same bare dict
            active_beta_values({}, body_betas) | frozenset(anthropic_beta_list),  # pyright: ignore[reportUnknownArgumentType]  # _process_tools_and_beta hands back a bare list
            drop_params=drop_params,
        )
        if gated_thinking.stripped:
            log_beta_gated_strips(gated_thinking.stripped, model=model, provider="bedrock_converse")
            additional_request_params["thinking"] = gated_thinking.thinking

        # Append cachePoint to tools if cache_control_injection_points has tool_config
        cache_injection_points: Final = additional_request_params.pop("cache_control_injection_points", None)
        if (
            cache_injection_points
            and len(bedrock_tools) > 0
            and bedrock_model_accepts_tool_cache_points(model, deployment_model, model_info)
        ):
            for point in cache_injection_points:
                if point.get("location") == "tool_config":
                    cache_point = self._build_cache_point_block(point.get("control"), model, deployment_model)
                    bedrock_tools.append(ToolBlock(cachePoint=cache_point))
                    # Spend attribution credits the gateway only for breakpoints it placed, and
                    # this is the one place a tool_config point becomes one. The hook that reads
                    # the configuration cannot record it: whether a cachePoint lands depends on
                    # this provider and on the request carrying tools, neither of which it sees.
                    if litellm_params is not None:
                        from litellm.integrations.anthropic_cache_control_hook import (
                            AnthropicCacheControlHook,
                        )

                        AnthropicCacheControlHook.record_gateway_injection(litellm_params, 1)
                    break

        tools_ride_beside_tool_config: Final = not bedrock_tools and "tools" in additional_request_params
        tool_spec_names: Final = frozenset(
            tool_spec["name"] for tool in bedrock_tools if (tool_spec := tool.get("toolSpec")) is not None
        )
        riding_tools: Final = as_object_list(additional_request_params.get("tools")) or ()  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # additional_request_params is a bare dict
        tool_choice_values: Final = _tool_choice_bedrock_can_address(
            inference_params.pop("tool_choice", None),  # pyright: ignore[reportUnknownArgumentType]  # inference_params is a bare dict
            tool_spec_names | frozenset(name for name in map(_tool_name, riding_tools) if name is not None),
            riding_tools,
            model,
            drop_params,
        )
        anthropic_tool_choice: Final = _anthropic_tool_choice(tool_choice_values)
        sends_tool_choice_beside_the_tools: Final = (
            "tools" in additional_request_params
            and anthropic_tool_choice is not None
            and anthropic_tool_choice.get("name", "") not in tool_spec_names
            and (tools_ride_beside_tool_config or "name" in anthropic_tool_choice)
        )
        if sends_tool_choice_beside_the_tools and anthropic_tool_choice is not None:
            sent_tool_choice: Final[Mapping[str, object]] = (
                as_str_mapping(additional_request_params.get("tool_choice"))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # additional_request_params is a bare dict
                or {}
            )
            additional_request_params["tool_choice"] = {**sent_tool_choice, **anthropic_tool_choice}
        forces_a_tool: Final = anthropic_tool_choice is not None and anthropic_tool_choice["type"] != "auto"
        history_has_tool_calls: Final = messages is not None and has_tool_call_blocks(messages)
        needs_tool_config_placeholder: Final = tools_ride_beside_tool_config and (
            history_has_tool_calls or not forces_a_tool
        )
        if needs_tool_config_placeholder and bedrock_deployment_may_serve_claude(
            deployment_model or model, self._deployment_base_model(litellm_params or {})
        ):
            bedrock_tools.extend(_bedrock_tools_pt([_TOOL_CONFIG_PLACEHOLDER]))

        bedrock_tool_config: ToolConfigBlock | None = None
        if len(bedrock_tools) > 0:
            bedrock_tool_config = ToolConfigBlock(
                tools=bedrock_tools,
            )
            if tool_choice_values is not None and not sends_tool_choice_beside_the_tools:
                bedrock_tool_config["toolChoice"] = tool_choice_values
                self._drop_tool_choice_type_conflicting_with_tool_config(additional_request_params)

        config_block_entries: Final = tuple(
            (config_name, config_class, _JSON_VALUE.validate_python(inference_params.pop(config_name, None)))
            for config_name, config_class in self.get_config_blocks().items()
        )

        data: Final[CommonRequestObject] = {
            "inferenceConfig": self._transform_inference_params(inference_params=inference_params),
        }
        if additional_request_params:
            data["additionalModelRequestFields"] = additional_request_params
        if "thinking" in additional_request_params or AnthropicModelInfo.thinks_by_default(model, "bedrock"):
            data["additionalModelResponseFieldPaths"] = ("/usage/output_tokens_details",)
        if system_content_blocks:
            data["system"] = system_content_blocks

        for config_name, config_class, config_value in config_block_entries:
            if config_value is None:
                continue
            if not isinstance(config_value, Mapping):
                raise _bad_request(f"{config_name} must be a JSON object, got {type(config_value).__name__}")
            data[config_name] = config_class(**config_value)

        # Tool Config
        if bedrock_tool_config is not None:
            data["toolConfig"] = bedrock_tool_config

        # Request Metadata (top-level field)
        if request_metadata is not None:
            data["requestMetadata"] = request_metadata

        if output_config is not None:
            data["outputConfig"] = output_config

        return data

    def _claude_messages_within_cache_control_cap(
        self,
        messages: Sequence[AllMessageValues],
        capability_model: str,
        deployment_model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object] | None,
    ) -> Sequence[AllMessageValues]:
        if not drops_unsupported_params(litellm_params.get("drop_params")) or "claude" not in capability_model.lower():
            return messages
        from litellm.integrations.anthropic_cache_control_hook import (
            messages_within_reserved_cache_control_cap,
            tool_message_with_single_cache_mark,
        )

        return messages_within_reserved_cache_control_cap(
            tuple(map(tool_message_with_single_cache_mark, messages)),
            self._tool_cache_points_on_the_wire(
                capability_model, deployment_model, optional_params, litellm_params, model_info
            ),
        )

    async def _async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object] | None = None,
    ) -> RequestObject:
        from litellm.integrations.anthropic_cache_control_hook import routed_model_info

        base_model: Final = litellm_params.get("base_model")
        capability_model: Final = bedrock_capability_model(model, base_model)
        model_info: Final = routed_model_info(litellm_params.get("model_info"))
        request_params: Final = self._request_params(optional_params, litellm_params)
        json_optional_params: Final = _JSON_OBJECT.validate_python(request_params)
        requested_messages: Final = (
            _without_numeric_thinking_blocks(messages)
            if drops_unsupported_params(litellm_params.get("drop_params"))
            else messages
        )
        guards_user_input: Final = self._guards_user_input(messages, json_optional_params)
        keeps_full_input_check: Final = self._keeps_the_full_input_check(
            messages, json_optional_params, guards_user_input=guards_user_input
        )
        marked_messages: Final = self._messages_with_cache_marks(
            _guarded_text_as_text_past_the_system_prompt(requested_messages)
            if keeps_full_input_check
            else requested_messages,
            capability_model,
            model,
            drops_unsupported_params(litellm_params.get("drop_params")),
            json_optional_params,
            litellm_params,
            model_info,
        )
        messages, system_content_blocks = self._transform_system_message(
            list(
                self._claude_messages_within_cache_control_cap(
                    marked_messages, capability_model, model, json_optional_params, litellm_params, model_info
                )
            ),
            model=capability_model,
            deployment_model=model,
            model_info=model_info,
        )

        guard_input: Final = self._handle_orphaned_tool_blocks(
            messages,
            request_params,
            guards_tool_results=guards_user_input,
            preserves_search_results=_supports_user_search_result_blocks(capability_model),
        )
        messages = (
            guard_input
            if not guards_user_input
            else self._convert_consecutive_user_messages_to_guarded_text(
                guard_input,
                request_params,
                keeps_cache_marks=self._guarded_text_keeps_cache_marks(
                    guard_input,
                    system_content_blocks,
                    capability_model,
                    model,
                    json_optional_params,
                    litellm_params,
                    model_info,
                ),
            )
        )
        ## TRANSFORMATION ##

        _data: Final[CommonRequestObject] = self._transform_request_helper(
            model=capability_model,
            deployment_model=model,
            model_info=model_info,
            system_content_blocks=system_content_blocks,
            optional_params=request_params,
            messages=messages,
            headers=headers,
            drop_params=litellm_params.get("drop_params") is True,
            litellm_params=litellm_params,
        )

        try:
            bedrock_messages: Final = list(
                place_document_cache_points(
                    with_mistral_tool_use_ids(
                        place_tool_result_images(
                            await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
                                messages=messages,
                                model=capability_model,
                                deployment_model=model,
                                model_info=model_info,
                                llm_provider="bedrock_converse",
                                user_continue_message=litellm_params.pop("user_continue_message", None),
                                base_model=self._deployment_base_model(
                                    _DEPLOYMENT_PARAMS.validate_python(litellm_params)
                                ),
                                drop_params=litellm.drop_params is True or litellm_params.get("drop_params") is True,
                            ),
                            capability_model,
                        ),
                        capability_model,
                    ),
                    capability_model,
                    model_info,
                )
            )
        except TypeError as error:
            thinking_blocks_error: Final = _numeric_thinking_blocks_error(requested_messages)
            if thinking_blocks_error is None:
                raise
            raise thinking_blocks_error from error

        request_metadata: Final = resolve_bedrock_request_metadata(
            litellm_params=litellm_params, caller_metadata=_data.get("requestMetadata")
        )
        if bedrock_request_metadata_is_rewritten(litellm_params.get("drop_params") is True):
            _data.pop("requestMetadata", None)
            if request_metadata is not None:
                _data["requestMetadata"] = request_metadata
        data: Final[RequestObject] = {"messages": bedrock_messages, **_data}
        if "guardrailConfig" in data or not drops_unsupported_params(litellm_params.get("drop_params")):
            return data
        return _request_with_guard_content_as_text(bedrock_messages, _data)

    @staticmethod
    def _request_params(
        optional_params: dict[str, object],  # mutable-ok: the internal marker is popped off the caller's params
        litellm_params: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: the tool block and thinking checks edit the params they are given
        request_params: Final = dict(
            _with_extra_body_fields(optional_params, drops_unsupported_params(litellm_params.get("drop_params")))
        )
        optional_params.pop(_OUTPUT_CONFIG_NORMALIZED, None)
        optional_params.pop(_OUTPUT_CONFIG_EFFORT_OUTRANKED, None)
        return request_params

    @staticmethod
    def without_extra_body_fields(
        optional_params: Mapping[str, object], dropped_keys: frozenset[str]
    ) -> dict[str, object]:  # mutable-ok: the Converse handler pops its own keys off the params it is given
        extra_body: Final = optional_params.get("extra_body")
        if not dropped_keys or not isinstance(extra_body, Mapping):
            return dict(optional_params)
        kept_fields: Final = {
            key: value for key, value in _JSON_OBJECT.validate_python(extra_body).items() if key not in dropped_keys
        }
        return {**optional_params, "extra_body": kept_fields}

    @staticmethod
    def _deployment_base_model(litellm_params: Mapping[str, object]) -> str | None:
        base_model: Final = litellm_params.get("base_model")
        return base_model if isinstance(base_model, str) else None

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        return cast(
            dict,
            self._transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=headers,
            ),
        )

    def _transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object] | None = None,
    ) -> RequestObject:
        from litellm.integrations.anthropic_cache_control_hook import routed_model_info

        base_model: Final = litellm_params.get("base_model")
        capability_model: Final = bedrock_capability_model(model, base_model)
        model_info: Final = routed_model_info(litellm_params.get("model_info"))
        request_params: Final = self._request_params(optional_params, litellm_params)
        json_optional_params: Final = _JSON_OBJECT.validate_python(request_params)
        requested_messages: Final = (
            _without_numeric_thinking_blocks(messages)
            if drops_unsupported_params(litellm_params.get("drop_params"))
            else messages
        )
        guards_user_input: Final = self._guards_user_input(messages, json_optional_params)
        keeps_full_input_check: Final = self._keeps_the_full_input_check(
            messages, json_optional_params, guards_user_input=guards_user_input
        )
        marked_messages: Final = self._messages_with_cache_marks(
            _guarded_text_as_text_past_the_system_prompt(requested_messages)
            if keeps_full_input_check
            else requested_messages,
            capability_model,
            model,
            drops_unsupported_params(litellm_params.get("drop_params")),
            json_optional_params,
            litellm_params,
            model_info,
        )
        messages, system_content_blocks = self._transform_system_message(
            list(
                self._claude_messages_within_cache_control_cap(
                    marked_messages, capability_model, model, json_optional_params, litellm_params, model_info
                )
            ),
            model=capability_model,
            deployment_model=model,
            model_info=model_info,
        )

        guard_input: Final = self._handle_orphaned_tool_blocks(
            messages,
            request_params,
            guards_tool_results=guards_user_input,
            preserves_search_results=_supports_user_search_result_blocks(capability_model),
        )
        messages = (
            guard_input
            if not guards_user_input
            else self._convert_consecutive_user_messages_to_guarded_text(
                guard_input,
                request_params,
                keeps_cache_marks=self._guarded_text_keeps_cache_marks(
                    guard_input,
                    system_content_blocks,
                    capability_model,
                    model,
                    json_optional_params,
                    litellm_params,
                    model_info,
                ),
            )
        )

        _data: Final[CommonRequestObject] = self._transform_request_helper(
            model=capability_model,
            deployment_model=model,
            model_info=model_info,
            system_content_blocks=system_content_blocks,
            optional_params=request_params,
            messages=messages,
            headers=headers,
            drop_params=litellm_params.get("drop_params") is True,
            litellm_params=litellm_params,
        )

        ## TRANSFORMATION ##
        try:
            bedrock_messages: Final[list[MessageBlock]] = list(
                place_document_cache_points(
                    with_mistral_tool_use_ids(
                        place_tool_result_images(
                            _bedrock_converse_messages_pt(
                                messages=messages,
                                model=capability_model,
                                deployment_model=model,
                                model_info=model_info,
                                llm_provider="bedrock_converse",
                                user_continue_message=litellm_params.pop("user_continue_message", None),
                                base_model=self._deployment_base_model(
                                    _DEPLOYMENT_PARAMS.validate_python(litellm_params)
                                ),
                                drop_params=litellm.drop_params is True or litellm_params.get("drop_params") is True,
                            ),
                            capability_model,
                        ),
                        capability_model,
                    ),
                    capability_model,
                    model_info,
                )
            )
        except TypeError as error:
            thinking_blocks_error: Final = _numeric_thinking_blocks_error(requested_messages)
            if thinking_blocks_error is None:
                raise
            raise thinking_blocks_error from error

        request_metadata: Final = resolve_bedrock_request_metadata(
            litellm_params=litellm_params, caller_metadata=_data.get("requestMetadata")
        )
        if bedrock_request_metadata_is_rewritten(litellm_params.get("drop_params") is True):
            _data.pop("requestMetadata", None)
            if request_metadata is not None:
                _data["requestMetadata"] = request_metadata
        data: Final[RequestObject] = {"messages": bedrock_messages, **_data}
        if "guardrailConfig" in data or not drops_unsupported_params(litellm_params.get("drop_params")):
            return data
        return _request_with_guard_content_as_text(bedrock_messages, _data)

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: Logging,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        return self._transform_response(
            model=model,
            response=raw_response,
            model_response=model_response,
            stream=optional_params.get("stream") is True,
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_key=api_key,
            data=request_data,
            messages=messages,
            encoding=encoding,
            json_mode=json_mode,
        )

    def _transform_reasoning_content(self, reasoning_content_blocks: list[BedrockConverseReasoningContentBlock]) -> str:
        """
        Extract the reasoning text from the reasoning content blocks

        Ensures deepseek reasoning content compatible output.
        """
        reasoning_content_str = ""
        for block in reasoning_content_blocks:
            if "reasoningText" in block:
                reasoning_content_str += block["reasoningText"]["text"]
        return reasoning_content_str

    def _transform_thinking_blocks(
        self, thinking_blocks: list[BedrockConverseReasoningContentBlock]
    ) -> list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]:
        """Return a consistent format for thinking blocks between Anthropic and Bedrock."""
        thinking_blocks_list: Final[list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]] = []
        for block in thinking_blocks:
            if "reasoningText" in block:
                _thinking_block = ChatCompletionThinkingBlock(type="thinking")
                _text = block["reasoningText"].get("text")
                _signature = block["reasoningText"].get("signature")
                if _text is not None:
                    _thinking_block["thinking"] = _text
                if _signature is not None:
                    _thinking_block["signature"] = _signature
                thinking_blocks_list.append(_thinking_block)
            elif "redactedContent" in block:
                _redacted_block = ChatCompletionRedactedThinkingBlock(
                    type="redacted_thinking", data=native_redacted_thinking_data(block["redactedContent"])
                )
                thinking_blocks_list.append(_redacted_block)
        return thinking_blocks_list

    @staticmethod
    def _text_length(content: ContentBlock) -> int:
        if "text" not in content:
            return 0
        return len(parse_content_for_reasoning(content["text"])[1] or "")

    @staticmethod
    def _citation_text_length(content: ContentBlock) -> int:
        if "citationsContent" not in content:
            return 0
        return sum(
            len(text)
            for part in content["citationsContent"].get("content") or ()
            if isinstance(text := part.get("text"), str)
        )

    @staticmethod
    def _text_written_before_reasoning(content_blocks: Sequence[ContentBlock]) -> tuple[int, ...]:
        """
        For each ``reasoningContent`` block, the length of the response text written before it.
        """
        written_before: Final = tuple(
            accumulate(
                (
                    AmazonConverseConfig._text_length(content) + AmazonConverseConfig._citation_text_length(content)
                    for content in content_blocks
                ),
                initial=0,
            )
        )
        return tuple(
            before + AmazonConverseConfig._text_length(content)
            for content, before in zip(content_blocks, written_before)
            if "reasoningContent" in content
        )

    @staticmethod
    def _at_text_offset(
        block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, text_offset: int
    ) -> ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock:
        if not text_offset:
            return block
        if block["type"] == "thinking":
            return {**block, "text_offset": text_offset}
        return {**block, "text_offset": text_offset}

    @staticmethod
    def _without_text_offsets(
        thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
    ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
        return cast(  # cast-ok: the same blocks minus text_offset
            "tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]",
            tuple(thinking_block_without_text_offset(block) for block in thinking_blocks or ()),
        )

    @staticmethod
    def _written_after_text(
        thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
        content_blocks: Sequence[ContentBlock],
    ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
        """
        A thinking block is signed over the text written before it, so a block
        that follows text carries the length of that text as ``text_offset``.
        """
        signed_positions: Final = tuple(
            index
            for index, block in enumerate(
                content["reasoningContent"] for content in content_blocks if "reasoningContent" in content
            )
            if "reasoningText" in block or "redactedContent" in block
        )
        offsets: Final = AmazonConverseConfig._text_written_before_reasoning(content_blocks)
        if len(signed_positions) != len(thinking_blocks):
            return tuple(thinking_blocks)
        return tuple(
            AmazonConverseConfig._at_text_offset(block, offsets[position])
            for block, position in zip(thinking_blocks, signed_positions)
        )

    @staticmethod
    def _parse_cache_details(usage: ConverseTokenUsageBlock) -> "CacheCreationTokenDetails | None":
        """Split ``cacheDetails`` into 5m/1h buckets, or ``None`` unless the split fully
        accounts for ``cacheWriteInputTokens``, since a partial or unrecognized-ttl
        breakdown would understate the cache-write cost.

        https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_CacheDetail.html
        """
        cache_details: Final = usage.get("cacheDetails")
        if not cache_details:
            return None
        tokens_5m: Final = sum(d["inputTokens"] for d in cache_details if d.get("ttl") == "5m")
        tokens_1h: Final = sum(d["inputTokens"] for d in cache_details if d.get("ttl") == "1h")
        if tokens_5m + tokens_1h != AmazonConverseConfig._cache_write_count(usage):
            return None
        return CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=tokens_5m,
            ephemeral_1h_input_tokens=tokens_1h,
        )

    @staticmethod
    def thinking_tokens_from_additional_fields(additional_fields: object) -> int | None:
        """Converse omits thinking tokens from its usage block; they only arrive under
        ``additionalModelResponseFields`` when ``/usage/output_tokens_details`` is requested."""
        if not isinstance(additional_fields, Mapping):
            return None
        usage: Final = additional_fields.get("usage")
        if not isinstance(usage, Mapping):
            return None
        return AnthropicConfig.thinking_tokens_from_usage(usage)

    @staticmethod
    def is_converse_usage_shape(usage_object: Mapping[str, object]) -> bool:
        """Converse-family models report camelCase token counts, not Anthropic's snake_case."""
        return "inputTokens" in usage_object or "outputTokens" in usage_object

    @staticmethod
    def _usage_count(usage_object: Mapping[str, object], *keys: str) -> int:
        for key in keys:
            value = usage_object.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
        return 0

    @staticmethod
    def _cache_read_count(usage_object: Mapping[str, object]) -> int:
        """Converse reports ``cacheReadInputTokens``; InvokeModel reports ``cacheReadInputTokenCount``."""
        return AmazonConverseConfig._usage_count(usage_object, "cacheReadInputTokens", "cacheReadInputTokenCount")

    @staticmethod
    def _cache_write_count(usage_object: Mapping[str, object]) -> int:
        return AmazonConverseConfig._usage_count(usage_object, "cacheWriteInputTokens", "cacheWriteInputTokenCount")

    def usage_from_batch_output(self, usage_object: Mapping[str, object]) -> Usage:
        """Read a Converse-shaped usage block out of a batch output line.

        Batch output omits fields the live API always sends, so the block is
        completed before going through the same transform, keeping a batch and an
        equivalent non-batch call in agreement on tokens.
        """
        input_tokens: Final = self._usage_count(usage_object, "inputTokens")
        output_tokens: Final = self._usage_count(usage_object, "outputTokens")
        cache_read: Final = self._cache_read_count(usage_object)
        cache_write: Final = self._cache_write_count(usage_object)
        return self.transform_usage(
            ConverseTokenUsageBlock(
                inputTokens=input_tokens,
                outputTokens=output_tokens,
                totalTokens=self._usage_count(usage_object, "totalTokens") or input_tokens + output_tokens,
                cacheReadInputTokenCount=cache_read,
                cacheReadInputTokens=cache_read,
                cacheWriteInputTokenCount=cache_write,
                cacheWriteInputTokens=cache_write,
            )
        )

    def transform_usage(
        self,
        usage: ConverseTokenUsageBlock,
        reasoning_content: str | None = None,
        thinking_ran: bool = False,
        provider_reasoning_tokens: int | None = None,
    ) -> Usage:
        raw_input_tokens: Final = usage["inputTokens"]
        output_tokens: Final = usage["outputTokens"]
        cache_read_input_tokens: Final = self._cache_read_count(usage)
        cache_creation_input_tokens: Final = self._cache_write_count(usage)
        input_tokens: Final = raw_input_tokens + cache_read_input_tokens + cache_creation_input_tokens
        total_tokens: Final = usage.get("totalTokens", input_tokens + output_tokens)

        prompt_tokens_details: Final = PromptTokensDetailsWrapper(
            cached_tokens=cache_read_input_tokens,
            cache_creation_tokens=cache_creation_input_tokens,
            cache_creation_token_details=self._parse_cache_details(usage),
            text_tokens=raw_input_tokens,
        )
        estimated_reasoning_tokens: Final = (
            token_counter(text=reasoning_content, count_response_tokens=True) if reasoning_content else 0
        )
        reasoning_tokens: Final = (
            min(max(0, provider_reasoning_tokens), output_tokens)
            if provider_reasoning_tokens is not None
            else estimated_reasoning_tokens
        )
        completion_tokens_details: Final = (
            CompletionTokensDetailsWrapper(
                reasoning_tokens=reasoning_tokens,
                text_tokens=output_tokens - reasoning_tokens,
            )
            if reasoning_tokens > 0
            else CompletionTokensDetailsWrapper(
                reasoning_tokens=None if thinking_ran else 0,
                text_tokens=None if thinking_ran else output_tokens,
            )
        )
        openai_usage: Final = Usage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=prompt_tokens_details,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            completion_tokens_details=completion_tokens_details,
        )
        return openai_usage

    def get_tool_call_names(
        self,
        tools: Sequence[Mapping[str, object]] | None = None,
    ) -> list[str]:
        if tools is None:
            return []
        tool_set: Final[set[str]] = set()
        for tool in tools:
            tool_spec = tool.get("toolSpec")
            function = tool.get("function")
            if tool_spec is not None:
                _name = cast(dict, tool_spec).get("name")
                if _name is not None and isinstance(_name, str):
                    tool_set.add(_name)
            if function is not None:
                _name = cast(dict, function).get("name")
                if _name is not None and isinstance(_name, str):
                    tool_set.add(_name)
        return list(tool_set)

    def apply_tool_call_transformation_if_needed(
        self,
        message: Message,
        tools: Sequence[Mapping[str, object]] | None = None,
        initial_finish_reason: str | None = None,
        json_mode: bool = False,
    ) -> tuple[Message, str | None]:
        """
        Apply tool call transformation to a message.

        LLM providers (e.g. Bedrock, Vertex AI) sometimes return tool call in the response content.

        If the response content is a JSON object, we can parse it and return the tool call in the tool_calls field.
        """
        returned_finish_reason = initial_finish_reason
        if tools is None:
            return message, returned_finish_reason

        if message.content is not None:
            try:
                tool_call_names: Final = self.get_tool_call_names(tools)
                json_content: Final = as_str_mapping(_JSON_VALUE.validate_python(json.loads(message.content)))
                if (
                    json_content is not None
                    and json_content.get("type") == "function"
                    and json_content.get("name") in tool_call_names
                ):
                    if json_mode and json_content.get("name") == RESPONSE_FORMAT_TOOL_NAME:
                        answer: Final = _answer_written_as_json_tool_call(message.content)
                        if answer is None:
                            return message, returned_finish_reason
                        unwrapped: Final = self._unwrap_bedrock_properties(
                            answer, _response_format_schema_as_sent(tools)
                        )
                        return message.model_copy(update={"content": unwrapped}), returned_finish_reason
                    function: Final = Function(**_TOOL_CALL_IN_CONTENT.validate_python(json_content))
                    tool_calls: Final = [ChatCompletionMessageToolCall(function=function)]

                    message.tool_calls = tool_calls
                    message.content = None
                    returned_finish_reason = "tool_calls"
            except Exception:
                pass

        return message, returned_finish_reason

    def _translate_message_content(
        self, content_blocks: list[ContentBlock]
    ) -> tuple[
        str,
        list[ChatCompletionToolCallChunk],
        list[BedrockConverseReasoningContentBlock] | None,
        list[CitationsContentBlock] | None,
        tuple[ChatCompletionAnnotation, ...],
    ]:
        """
        Translate the message content to a string and a list of tool calls, reasoning content blocks, and citations.

        Returns:
            content_str: str, including the cited text of citationsContent blocks in response order
            tools: List[ChatCompletionToolCallChunk]
            reasoningContentBlocks: Optional[List[BedrockConverseReasoningContentBlock]]
            citationsContentBlocks: Optional[List[CitationsContentBlock]]
            annotations: url_citation annotations spanning each cited block's text within content_str
        """
        content_str = ""
        tools: Final[list[ChatCompletionToolCallChunk]] = []
        reasoningContentBlocks: list[BedrockConverseReasoningContentBlock] | None = None
        citationsContentBlocks: list[CitationsContentBlock] | None = None
        annotations: tuple[ChatCompletionAnnotation, ...] = ()
        last_text_span = (0, 0)
        for idx, content in enumerate(content_blocks):
            """
            - Content is either a tool response or text
            """
            block_start = len(content_str)
            extracted_reasoning_content_str: str | None = None
            if "text" in content:
                (
                    extracted_reasoning_content_str,
                    _content_str,
                ) = parse_content_for_reasoning(content["text"])
                if _content_str is not None:
                    content_str += _content_str
            if "toolUse" in content:
                ## check tool name was formatted by litellm
                _response_tool_name = content["toolUse"]["name"]
                response_tool_name = get_bedrock_tool_name(response_tool_name=_response_tool_name)
                _function_chunk = ChatCompletionToolCallFunctionChunk(
                    name=response_tool_name,
                    arguments=json.dumps(content["toolUse"]["input"]),
                )

                _tool_response_chunk = ChatCompletionToolCallChunk(
                    id=content["toolUse"]["toolUseId"],
                    type="function",
                    function=_function_chunk,
                    index=idx,
                )
                tools.append(_tool_response_chunk)
            if extracted_reasoning_content_str is not None:
                if reasoningContentBlocks is None:
                    reasoningContentBlocks = []
                reasoningContentBlocks.append(
                    BedrockConverseReasoningContentBlock(
                        reasoningText=BedrockConverseReasoningTextBlock(
                            text=extracted_reasoning_content_str,
                        )
                    )
                )
            if "reasoningContent" in content:
                if reasoningContentBlocks is None:
                    reasoningContentBlocks = []
                reasoningContentBlocks.append(content["reasoningContent"])
            if "citationsContent" in content:
                citations_block = content["citationsContent"]
                if citationsContentBlocks is None:
                    citationsContentBlocks = []
                citationsContentBlocks.append(citations_block)
                content_str += "".join(
                    text for part in citations_block.get("content") or () if isinstance(text := part.get("text"), str)
                )
                if len(content_str) > block_start:
                    last_text_span = (block_start, len(content_str))
                annotations += tuple(
                    self.citation_to_annotation(citation, start_index=last_text_span[0], end_index=last_text_span[1])
                    for citation in citations_block.get("citations") or ()
                )
            elif len(content_str) > block_start:
                last_text_span = (block_start, len(content_str))

        return content_str, tools, reasoningContentBlocks, citationsContentBlocks, annotations

    @staticmethod
    def citation_to_annotation(
        citation: CitationReferenceBlock, start_index: int, end_index: int
    ) -> ChatCompletionAnnotation:
        """
        Map one Bedrock citation onto the span of generated text it supports.

        The citation's own searchResultLocation start/end index the cited source's content
        array, so the span comes from where the cited block's text sits in the answer, or from the
        text just before it when the block has none (Nova web grounding).
        """
        location: Final = citation.get("location") or CitationLocationBlock()
        web_location: Final = location.get("web") or CitationWebLocationBlock()
        url: Final = citation.get("source") or web_location.get("url")
        return ChatCompletionAnnotation(
            type="url_citation",
            url_citation={
                "start_index": start_index,
                "end_index": end_index,
                "title": str(citation.get("title") or ""),
                "url": str(url or ""),
            },
        )

    @staticmethod
    def _unwrap_bedrock_properties(json_str: str, response_format_schema: ResponseFormatSchema | None) -> str:
        """
        Unwrap Bedrock's response_format JSON structure.

        If the JSON has a single "properties" key, extract its value unless that lone key already answers the
        response schema (it declares a "properties" field and requires nothing else, and the value is not an
        object that fits the schema as the whole answer but cannot fit the "properties" field). Otherwise, return
        the original string.

        Args:
            json_str: JSON string to unwrap
            response_format_schema: the caller's response schema, when the request sent one

        Returns:
            Unwrapped JSON string or original if unwrapping not needed
        """
        try:
            json_object: Final = as_json_object(_JSON_VALUE.validate_python(json.loads(json_str)))
        except json.JSONDecodeError:
            return json_str
        if (
            json_object is None
            or not _wraps_only_properties(json_object)
            or _answers_with_its_properties_field(response_format_schema, json_object["properties"])
        ):
            return json_str
        return json.dumps(json_object["properties"])

    @staticmethod
    def _filter_json_mode_tools(
        json_mode: bool | None,
        tools: list[ChatCompletionToolCallChunk],
        chat_completion_message: ChatCompletionResponseMessage,
        response_format_schema: ResponseFormatSchema | None = None,
    ) -> list[ChatCompletionToolCallChunk] | None:
        """
        When json_mode is True, Bedrock may return the internal `json_tool_call`
        tool alongside real user-defined tools. This method handles 3 scenarios:

        1. Only json_tool_call present  -> convert to text content, return None
        2. Mixed json_tool_call + real  -> filter out json_tool_call, return real tools
        3. No json_tool_call / no json_mode -> return tools as-is
        """
        if not json_mode or not tools:
            return tools if tools else None

        json_tool_indices = [i for i, t in enumerate(tools) if t["function"].get("name") == RESPONSE_FORMAT_TOOL_NAME]

        if not json_tool_indices:
            # No json_tool_call found, return tools unchanged
            return tools

        if len(json_tool_indices) == len(tools):
            # All tools are json_tool_call — convert first one to content
            verbose_logger.debug("Processing JSON tool call response for response_format")
            json_mode_content_str: str | None = tools[0]["function"].get("arguments")
            if json_mode_content_str is not None:
                json_mode_content_str = AmazonConverseConfig._unwrap_bedrock_properties(
                    json_mode_content_str, response_format_schema
                )
                message_fields: Final = as_str_mapping(chat_completion_message)
                existing_content: Final = (message_fields or {}).get("content")
                if isinstance(existing_content, str) and existing_content.strip():
                    existing_provider_fields: Final = _JSON_OBJECT.validate_python(
                        (message_fields.get("provider_specific_fields") or {}) if message_fields is not None else {}
                    )
                    chat_completion_message["provider_specific_fields"] = {  # rebind-ok: response is built in place
                        **existing_provider_fields,
                        JSON_MODE_PREAMBLE_TEXT_KEY: existing_content,
                    }
                if "annotations" in chat_completion_message:
                    del chat_completion_message["annotations"]  # rebind-ok: response is built in place
                chat_completion_message["content"] = json_mode_content_str
                if "thinking_blocks" in chat_completion_message:
                    chat_completion_message["thinking_blocks"] = list(  # rebind-ok: response is built in place
                        AmazonConverseConfig._without_text_offsets(chat_completion_message["thinking_blocks"])
                    )
            return None

        # Mixed: filter out json_tool_call, keep real tools.
        # Preserve the json_tool_call content as message text so the structured
        # output from response_format is not silently lost.
        first_idx: Final = json_tool_indices[0]
        json_mode_args = tools[first_idx]["function"].get("arguments")
        if json_mode_args is not None:
            json_mode_args = AmazonConverseConfig._unwrap_bedrock_properties(json_mode_args, response_format_schema)
            existing: Final = chat_completion_message.get("content") or ""
            chat_completion_message["content"] = existing + json_mode_args if existing else json_mode_args

        real_tools: Final = [t for i, t in enumerate(tools) if i not in json_tool_indices]
        return real_tools if real_tools else None

    def _transform_response(
        self,
        model: str,
        response: httpx.Response,
        model_response: ModelResponse,
        stream: bool,
        logging_obj: Logging | None,
        optional_params: dict,
        api_key: str | None,
        data: Mapping[str, object] | str,
        messages: Sequence[object],
        encoding: object,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        ## LOGGING
        if logging_obj is not None:
            logging_obj.post_call(
                input=messages,
                api_key=api_key,
                original_response=response.text,
                additional_args={"complete_input_dict": data},
            )

        resolved_json_mode: Final[bool | None] = (
            json_mode if json_mode is not None else optional_params.get("json_mode", None)
        )
        ## RESPONSE OBJECT
        try:
            decoded_response: Final[ConverseResponseBlock] = response.json()
            completion_response: Final = ConverseResponseBlock(**decoded_response)
        except Exception as e:
            raise BedrockError(
                message=f"Error converting to valid response block={e}. File an issue if litellm error - https://github.com/BerriAI/litellm/issues",
                status_code=422,
                headers=response.headers,
            )

        """
        Bedrock Response Object has optional message block

        completion_response["output"].get("message", None)

        A message block looks like this (Example 1):
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "text": "Is there anything else you'd like to talk about? Perhaps I can help with some economic questions or provide some information about economic concepts?"
                    }
                ]
            }
        },
        (Example 2):
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_hbTgdi0CSLq_hM4P8csZJA",
                            "name": "top_song",
                            "input": {
                                "sign": "WZPZ"
                            }
                        }
                    }
                ]
            }
        }

        """
        message: Final[MessageBlock | None] = completion_response["output"]["message"]
        chat_completion_message: Final[ChatCompletionResponseMessage] = {"role": "assistant"}
        content_str = ""
        tools: list[ChatCompletionToolCallChunk] = []
        reasoningContentBlocks: list[BedrockConverseReasoningContentBlock] | None = None
        citationsContentBlocks: list[CitationsContentBlock] | None = None
        annotations: tuple[ChatCompletionAnnotation, ...] = ()

        if message is not None:
            (
                content_str,
                tools,
                reasoningContentBlocks,
                citationsContentBlocks,
                annotations,
            ) = self._translate_message_content(message["content"])

        # Initialize provider_specific_fields if we have any special content blocks
        provider_specific_fields: Final[dict[str, object]] = {}
        if reasoningContentBlocks is not None:
            provider_specific_fields["reasoningContentBlocks"] = reasoningContentBlocks
        if citationsContentBlocks is not None:
            provider_specific_fields["citationsContent"] = citationsContentBlocks

        if provider_specific_fields:
            chat_completion_message["provider_specific_fields"] = provider_specific_fields

        if annotations:
            chat_completion_message["annotations"] = list(annotations)

        if reasoningContentBlocks is not None:
            chat_completion_message["reasoning_content"] = self._transform_reasoning_content(reasoningContentBlocks)
            chat_completion_message["thinking_blocks"] = list(
                self._written_after_text(
                    self._transform_thinking_blocks(reasoningContentBlocks), message["content"] if message else ()
                )
            )
        chat_completion_message["content"] = content_str
        sent_tools: Final = _with_extra_body_fields(optional_params, True).get("tools")
        tools_as_sent: Final = None if sent_tools is None else _TOOLS_AS_SENT.validate_python(sent_tools)
        filtered_tools: Final = self._filter_json_mode_tools(
            json_mode=resolved_json_mode,
            tools=tools,
            chat_completion_message=chat_completion_message,
            response_format_schema=_response_format_schema_as_sent(tools_as_sent),
        )
        if filtered_tools:
            chat_completion_message["tool_calls"] = filtered_tools

        ## CALCULATING USAGE - bedrock returns usage in the headers
        usage: Final = self.transform_usage(
            completion_response["usage"],
            reasoning_content=chat_completion_message.get("reasoning_content"),
            thinking_ran=reasoningContentBlocks is not None,
            provider_reasoning_tokens=self.thinking_tokens_from_additional_fields(
                completion_response.get("additionalModelResponseFields")
            ),
        )

        if message is not None and any(
            "toolUse" in block and is_nova_grounding_tool_use(block["toolUse"]) for block in message["content"]
        ):
            usage.server_tool_use = ServerToolUse(web_search_requests=1)

        ## HANDLE TOOL CALLS
        _message: Final = Message(**chat_completion_message)
        mapped_finish_reason: Final = map_finish_reason(completion_response["stopReason"])

        initial_finish_reason: Final = (
            "stop"
            if resolved_json_mode and not filtered_tools and tools and mapped_finish_reason == "tool_calls"
            else mapped_finish_reason
        )

        (
            returned_message,
            returned_finish_reason,
        ) = self.apply_tool_call_transformation_if_needed(
            message=_message,
            tools=tools_as_sent,
            initial_finish_reason=initial_finish_reason,
            json_mode=resolved_json_mode is True,
        )
        model_response.choices = [
            litellm.Choices(
                finish_reason=returned_finish_reason,
                index=0,
                message=returned_message,
            )
        ]
        model_response.created = int(time.time())
        model_response.model = model

        setattr(model_response, "usage", usage)

        # Add "trace" from Bedrock guardrails - if user has opted in to returning it
        if "trace" in completion_response:
            setattr(model_response, "trace", completion_response["trace"])
            if logging_obj is not None:
                logging_obj.record_native_bedrock_guardrail(model_response)

        # Add service_tier if present in Bedrock response
        # Map Bedrock serviceTier (object) to OpenAI service_tier (string)
        if "serviceTier" in completion_response:
            service_tier_block: Final = completion_response["serviceTier"]
            if isinstance(service_tier_block, dict) and "type" in service_tier_block:
                setattr(model_response, "service_tier", service_tier_block["type"])

        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return BedrockError(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        owned_names, metadata_headers = bedrock_request_metadata_headers(litellm_params)
        return merge_bedrock_invoke_headers(headers, (), metadata_headers, owned_names)

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
        fake_stream: bool | None = None,
    ) -> bool:
        """
        Returns True if the model/provider should fake stream
        """
        ###################################################################
        # If an upstream method already set fake_stream to True, return True
        ###################################################################
        if fake_stream is True:
            return True

        ###################################################################
        # Bedrock Converse Specific Logic
        ###################################################################
        if stream is True:
            if model is not None:
                ###################################################################
                # AI21 models do not support streaming
                ###################################################################
                if "ai21" in model:
                    return True
        return False
