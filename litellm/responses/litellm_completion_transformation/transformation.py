"""
Handles transforming from Responses API -> LiteLLM completion  (Chat Completion API)
"""

import json
import re
import sys
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, chain, groupby, pairwise, starmap, takewhile
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    runtime_checkable,
)

from openai.types.responses import (
    ResponseComputerToolCall,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseOutputRefusal,
)
from openai.types.responses.response_compaction_item import ResponseCompactionItem
from openai.types.responses.response_create_params import ResponseInputParam
from openai.types.responses.tool_choice_custom_param import ToolChoiceCustomParam
from openai.types.responses.tool_choice_function_param import ToolChoiceFunctionParam
from openai.types.responses.tool_param import FunctionToolParam
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.caching import InMemoryCache
from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    REDACTED_BY_LITELLM,
    REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER,
)
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.exceptions import BadRequestError, UnknownPreviousResponseError, UnresolvablePreviousResponseError
from litellm.integrations.anthropic_cache_control_hook import (
    AnthropicCacheControlHook,
    block_with_cache_control,
    cache_control_count,
    dropped_cache_control,
    newest_marks_within_cache_control_limit,
    routed_model_info,
    whole_messages_within_cache_control_limit,
    with_cache_control,
)
from litellm.litellm_core_utils.cloud_storage_security import is_s3_uri
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    drops_unsupported_params,
    normalize_drop_params,
    require_attributes,
)
from litellm.litellm_core_utils.get_supported_openai_params import (
    get_supported_openai_params,
)
from litellm.litellm_core_utils.hidden_params import (
    get_hidden_params,
    get_hidden_params_storage,
    set_hidden_params,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.model_param_helper import embeds_thought_signature_in_tool_call_id
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    GEMINI_ONLY_MEDIA_KEYS,
    invalid_type_message,
    is_present_non_string,
    is_unhashable_value_behind,
    message_without_gemini_slices,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    EMPTY_TEXT_PLACEHOLDER,
    continues_empty_user_turns,
    is_empty_user_message,
    text_split_at_thinking_blocks,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    is_anthropic_tool_search_use,
    message_field,
    parts_of,
)
from litellm.litellm_core_utils.tool_fields import (
    BridgedTool,
    DeferredTopLevelTool,
    NamespaceMember,
    SentToolNames,
    chat_member_name,
    qualified_member_name,
)
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_call_params,
    anthropic_server_tool_calls,
    carries_anthropic_server_state,
    supports_anthropic_cache_control,
    validated_object_mapping,
)
from litellm.llms.anthropic.messages.native.utils import anthropic_stop_reason, openai_chat_refusal_text
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.common_utils import bedrock_declared_cache_point_support
from litellm.llms.openrouter.chat.transformation import openrouter_model_supports_cache_control
from litellm.llms.snowflake.chat.transformation import is_snowflake_claude_model
from litellm.llms.vertex_ai.gemini.web_search_calls import is_gemini_web_search_call
from litellm.responses.bridge_check import (
    chat_target_accepts_reasoning_summary,
    empty_user_turn_for_model_turn_end,
    target_reads_gemini_slices,
)
from litellm.responses.litellm_completion_transformation.session_handler import (
    ResponsesSessionHandler,
    StoredTurns,
)
from litellm.responses.utils import ResponsesAPIRequestUtils, held_by_a_provider
from litellm.types.llms.anthropic import (
    ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX,
    AnthropicToolSearchToolRegex,
    claude_hosted_web_tool_call,
)
from litellm.types.llms.base import CachedTokensDetails
from litellm.types.llms.bedrock import S3MediaFileObjectFile, S3MediaImageUrlObject
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionAudioObject,
    ChatCompletionCachedContent,
    ChatCompletionFileObject,
    ChatCompletionImageObject,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionResponseMessage,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolMessage,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
    ChatCompletionToolReferenceObject,
    ChatCompletionUserMessage,
    GenericChatCompletionMessage,
    IncompleteDetails,
    InputTokensDetails,
    OpenAIChatCompletionTextObject,
    OpenAIMcpServerTool,
    OpenAIMessageContent,
    OpenAIWebSearchOptions,
    OpenAIWebSearchUserLocation,
    OutputTokensDetails,
    Reasoning,
    ResponseAPIUsage,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIResponseToolChoice,
    ResponsesAPIStatus,
    ToolMessageContentPart,
    ValidChatCompletionMessageContentTypesLiteral,
)
from litellm.types.responses.main import (
    WEB_SEARCH_CALL_ID_PREFIX,
    CustomToolCallOutputItem,
    GenericResponseOutputItem,
    GenericResponseOutputItemContentAnnotation,
    OutputCodeInterpreterCall,
    OutputFunctionToolCall,
    OutputImageGenerationCall,
    OutputText,
    OutputToolSearchCall,
    OutputToolSearchOutput,
    build_web_search_call,
    with_requested_web_search_action,
)
from litellm.types.utils import (
    ChatCompletionAnnotation,
    ChatCompletionMessageToolCall,
    Choices,
    Message,
    ModelResponse,
    Usage,
)

from .claude_hosted_tools import (
    ClaudeHostedToolCall,
    claude_code_execution_step_code,
    claude_code_step_message,
    claude_computer_member_call_message,
    claude_computer_use_tool_type,
    claude_container_named,
    claude_tool_calls_to_replay,
    claude_tools_for_openai_hosted_tools,
    first_unrunnable_computer_call,
    hosted_tool_call_texts,
    is_claude_code_execution_use,
    latest_claude_container,
    openai_computer_call_for,
    requests_openai_computer_use,
    routed_base_model,
)
from .client_tool_search import client_tool_search_chat_tool
from .compaction_items import (
    carries_only_compaction,
    compaction_output_item,
    decode_compaction_item,
    holds_compaction_summary,
    provider_compaction_summary,
    provider_takes_compaction_blocks,
    requests_compaction,
    with_answered_turns_after_newest_compaction,
    without_items_before_compaction,
)
from .custom_tools import (
    convert_custom_tool_to_function_tool,
    extract_custom_tool_names,
    function_chat_tool,
    is_custom_tool_call,
    openai_shaped_tool_call_item_id,
    serialize_tool_call_arguments,
    unwrap_custom_tool_arguments,
    validated_allowed_callers,
    validated_defer_loading,
    validated_tool_search_execution,
    without_malformed_tool_flags,
)
from .reasoning_items import (
    decode_late_hosted_tool_results,
    decode_thinking_blocks,
    encode_thinking_blocks,
    mint_reasoning_item_id,
)
from .tool_search import (
    CompletionRoute,
    ToolSearchRouting,
    answers_tool_search,
    anthropic_tool_search_chat_tool,
    build_tool_search_call,
    chat_config_builds_anthropic_request,
    has_client_tool_search,
    has_server_tool_search,
    holds_tool_search_use,
    is_anthropic_tool_search_chat_tool,
    is_server_tool_search_tool,
    provider_builds_anthropic_request,
    provider_chat_config,
    request_runs_tool_search,
    route_runs_tool_search,
    tool_search_call_ids,
    tool_search_routing,
    without_tool_search_calls,
    without_tool_search_uses,
)
from .tool_search_results import (
    converted_with_tool_searches_replayed,
    holds_tool_search_items,
    tool_search_results_by_call_id,
    with_tool_search_outputs,
)

NamespaceNameMap: TypeAlias = Mapping[str, BridgedTool]
NamespaceTool: TypeAlias = Mapping[str, object]
ResponseTools: TypeAlias = Sequence[Mapping[str, object]] | None
_OPENAI_HOSTED_TOOL_TYPES_CLAUDE_RUNS: Final = frozenset({"computer_use_preview", "code_interpreter"})
ChatToolParam: TypeAlias = ChatCompletionToolParam | OpenAIMcpServerTool | AnthropicToolSearchToolRegex
NAMESPACE_DESCRIPTION_SEPARATOR: Final = "\n\n"
NAMESPACE_MEMBER_TYPES_WITH_CHAT_TOOLS: Final = frozenset({"function", "custom"})
RESPONSES_WEB_SEARCH_TOOL_TYPES: Final = frozenset({"web_search", "web_search_preview"})
RESPONSES_TOOL_TYPES_WITHOUT_CHAT_FORM: Final = frozenset({"computer_use", "image_generation", "local_shell", "shell"})
_INCOMPLETE_REASON_BY_FINISH_REASON: Final[Mapping[str, Literal["max_output_tokens", "content_filter"]]] = (
    MappingProxyType({"length": "max_output_tokens", "content_filter": "content_filter", "refusal": "content_filter"})
)


def annotations_within_text(
    annotations: Sequence[GenericResponseOutputItemContentAnnotation], start: int, end: int | None
) -> Sequence[GenericResponseOutputItemContentAnnotation]:
    """
    The annotations of a turn's whole text that start inside ``[start, end)``,
    counted from ``start`` and cut off at ``end``. ``end`` is ``None`` for the
    last text, which also keeps the annotations that have no position.
    """
    return [
        annotation.model_copy(
            update={
                "start_index": annotation.start_index - start,
                "end_index": None
                if annotation.end_index is None
                else (annotation.end_index if end is None else min(annotation.end_index, end)) - start,
            }
        )
        if annotation.start_index is not None
        else annotation
        for annotation in annotations
        if (end is None if annotation.start_index is None else start <= annotation.start_index)
        and (end is None or annotation.start_index is None or annotation.start_index < end)
    ]


class _EchoedResponsesRequestParams(TypedDict, total=False):
    """Responses API request fields that the response object echoes back."""

    instructions: ReadOnly[str]
    metadata: ReadOnly[dict[str, object]]
    parallel_tool_calls: ReadOnly[bool]
    temperature: ReadOnly[float]
    tools: ReadOnly[list[dict[str, object]]]
    top_p: ReadOnly[float]
    max_output_tokens: ReadOnly[int]
    previous_response_id: ReadOnly[str]
    reasoning: ReadOnly[dict[str, object]]
    text: ReadOnly[dict[str, object]]
    truncation: ReadOnly[Literal["auto", "disabled"]]
    user: ReadOnly[str]
    store: ReadOnly[bool]


_ECHOED_PARAMS_ADAPTER: Final = TypeAdapter(_EchoedResponsesRequestParams)


def _is_echoable(name: str, value: object) -> bool:
    try:
        _ = _ECHOED_PARAMS_ADAPTER.validate_python({name: value})
    except ValidationError:
        return False
    return True


_FIELDS_THE_BRIDGE_CHECKS: Final = MappingProxyType(
    {"instructions": "a string or a list of content parts", "truncation": "'auto' or 'disabled'", "text": "an object"}
)


class _InstructionPart(TypedDict):
    text: ReadOnly[str]


class _InstructionPartObject(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    text: str


_INSTRUCTION_PARTS_ADAPTER: Final = TypeAdapter(list[_InstructionPart | _InstructionPartObject])


def _is_dict_part(part: object) -> bool:
    return isinstance(part, Mapping)


def _as_chat_text_part(part: object) -> object:
    if _is_dict_part(part):
        return part
    return {"type": "text", "text": _InstructionPartObject.model_validate(part).text}


def _sdk_instruction_parts(instructions: object) -> tuple[object, ...]:
    if not isinstance(instructions, (tuple, list)):
        return ()
    parts: Final = _OBJECT_LIST_ADAPTER.validate_python(instructions)
    if not _is_instruction_part_list(parts):
        return ()
    if isinstance(instructions, list) and all(_is_dict_part(part) for part in parts):
        return ()
    return tuple(_as_chat_text_part(part) for part in parts)


def _is_instruction_part_list(value: object) -> bool:
    try:
        _ = _INSTRUCTION_PARTS_ADAPTER.validate_python(value)
    except ValidationError:
        return False
    return True


def _bridge_can_send(name: str, value: object) -> bool:
    return (name == "instructions" and _is_instruction_part_list(value)) or _is_echoable(name, value)


def malformed_bridge_fields(request: Mapping[str, object]) -> tuple[tuple[str, str, object], ...]:
    return tuple(
        (name, expected, request[name])
        for name, expected in _FIELDS_THE_BRIDGE_CHECKS.items()
        if name in request and not _bridge_can_send(name, request[name])
    )


def echoable_request_params(request: Mapping[str, object]) -> _EchoedResponsesRequestParams:
    echoable: Final = {
        name: request[name]
        for name in _EchoedResponsesRequestParams.__optional_keys__
        if name in request and _is_echoable(name, request[name])
    }
    return _ECHOED_PARAMS_ADAPTER.validate_python(echoable)


def echoed_reasoning(
    request: Mapping[str, object],
) -> dict[str, object] | None:  # mutable-ok: assigned to ResponsesAPIResponse.reasoning, a dict field
    reasoning: Final = echoable_request_params(request).get("reasoning")
    return None if reasoning is None else {"effort": None, "summary": None, **reasoning}


class _ToolCallStatusField(Protocol):
    def get(self, key: Literal["status"], /) -> Literal["in_progress", "completed", "incomplete"] | None: ...


def _tool_call_status(function_definition: object) -> Literal["in_progress", "completed", "incomplete"]:
    return require_attributes(function_definition, _ToolCallStatusField, "get").get("status") or "completed"


@dataclass(frozen=True, slots=True)
class ResponsesToolChatForm:
    chat_tools: tuple[ChatToolParam, ...]
    web_search_options: OpenAIWebSearchOptions | None


@dataclass(frozen=True, slots=True)
class ResponsesReasoningChatForm:
    """The Responses ``reasoning`` object as the two params Chat Completions takes."""

    effort: str | None
    summary: str | None


class _ResponsesFilePart(ChatCompletionFileObject, total=False):
    cache_control: ReadOnly[object]


class _ResponsesFile(S3MediaFileObjectFile, total=False):
    document_metadata: ReadOnly[Mapping[str, object]]
    spreadsheet_metadata: ReadOnly[Mapping[str, object]]
    audio_metadata: ReadOnly[Mapping[str, object]]


class _ResponsesImagePart(ChatCompletionImageObject, total=False):
    cache_control: ReadOnly[object]


_ResponsesMediaPart: TypeAlias = _ResponsesImagePart | ChatCompletionAudioObject | _ResponsesFilePart


if TYPE_CHECKING:
    from openai.types.responses.response_apply_patch_tool_call import (
        ResponseApplyPatchToolCall,
    )

    from litellm.llms.base_llm.chat.transformation import BaseConfig

########### Initialize Classes used for Responses API  ###########
TOOL_CALLS_CACHE: Final = InMemoryCache()

_ANY_KEY_DICT_ADAPTER: Final = TypeAdapter(dict[object, object])
_STR_KEY_DICT_ADAPTER: Final = TypeAdapter(dict[str, object])
_OBJECT_LIST_ADAPTER: Final = TypeAdapter(list[object])


_CONTENT_TYPE_ADAPTER: Final[TypeAdapter[ValidChatCompletionMessageContentTypesLiteral]] = TypeAdapter(
    ValidChatCompletionMessageContentTypesLiteral
)


def _valid_content_type(content_type: str) -> ValidChatCompletionMessageContentTypesLiteral | None:
    try:
        return _CONTENT_TYPE_ADAPTER.validate_python(content_type)
    except ValidationError:
        return None


_AUDIO_PART_ADAPTER: Final = TypeAdapter(ChatCompletionAudioObject)
_IMAGE_URL_ADAPTER: Final = TypeAdapter(S3MediaImageUrlObject)
_FILE_ADAPTER: Final = TypeAdapter(_ResponsesFile)
_RESPONSES_FILE_KEYS: Final = ("file_data", "filename", "detail")
_MessageT = TypeVar("_MessageT")
_MediaT = TypeVar("_MediaT")
_SlicedMediaT = TypeVar("_SlicedMediaT", bound=Mapping[str, object])
_InputItemT = TypeVar("_InputItemT")
_CACHED_CONTENT_ADAPTER: Final = TypeAdapter(ChatCompletionCachedContent)
_DICT_ITEMS_LIST_ADAPTER: Final = TypeAdapter(list[dict[object, object]])
_TEXT_ADAPTER: Final = TypeAdapter(str)
_RESPONSES_API_TOOL_CHOICE_ADAPTER: Final[TypeAdapter[ResponsesAPIResponseToolChoice]] = TypeAdapter(
    ResponsesAPIResponseToolChoice
)


def _tool_mapping(entry: object) -> Mapping[str, object] | None:
    try:
        return _STR_KEY_DICT_ADAPTER.validate_python(entry)
    except ValidationError:
        return None


def _tool_mappings(raw_tools: object) -> tuple[Mapping[str, object], ...]:
    try:
        entries: Final = _OBJECT_LIST_ADAPTER.validate_python(raw_tools)
    except ValidationError:
        return ()
    return tuple(tool for entry in entries if (tool := _tool_mapping(entry)) is not None)


def _validate_responses_media(adapter: TypeAdapter[_MediaT], value: object) -> _MediaT:
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise litellm.BadRequestError(
            message="Invalid Responses media content: check the fields of the image, audio, or file part.",
            model="",
            llm_provider="",
        ) from exc


def _slice_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in fields.items() if key in GEMINI_ONLY_MEDIA_KEYS}


def _non_slice_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in fields.items() if key not in GEMINI_ONLY_MEDIA_KEYS}


def _nested_or_beside(fields: Mapping[str, object], item: Mapping[str, object], key: str) -> object:
    nested: Final = fields.get(key)
    return item.get(key) if nested is None or nested == {} else nested


def _validate_responses_media_keeping_slices(
    adapter: TypeAdapter[_SlicedMediaT], fields: Mapping[str, object]
) -> _SlicedMediaT:
    media: Final = _validate_responses_media(adapter, _non_slice_fields(fields))
    return cast(  # cast-ok: the chat route that reads a slice checks its shape and drops it under drop_params
        _SlicedMediaT, {**media, **_slice_fields(fields)}
    )


def _responses_audio_part(item: Mapping[str, object]) -> ChatCompletionAudioObject:
    audio: Final = as_str_mapping(item.get("input_audio"))
    if audio is None:
        return _validate_responses_media(_AUDIO_PART_ADAPTER, item)
    part: Final = _validate_responses_media_keeping_slices(
        _AUDIO_PART_ADAPTER, {**item, "input_audio": _non_slice_fields(audio)}
    )
    return cast(  # cast-ok: the chat route that reads a slice checks its shape and drops it under drop_params
        ChatCompletionAudioObject, {**part, "input_audio": {**part["input_audio"], **_slice_fields(audio)}}
    )


def _s3_bucket_owner_field(url: object, bucket_owner: object) -> Mapping[str, object]:
    is_s3_url: Final = isinstance(url, str) and is_s3_uri(url)
    return {"bucket_owner": bucket_owner} if is_s3_url and bucket_owner is not None else {}


def _responses_image_part(item: Mapping[str, object]) -> _ResponsesImagePart:
    source: Final = item.get("image_url") or item.get("url")
    fields: Final = _validate_responses_media(_STR_KEY_DICT_ADAPTER, source) if isinstance(source, Mapping) else {}
    media_format: Final = (
        fields.get("format")
        or fields.get("mime_type")
        or fields.get("content_type")
        or item.get("format")
        or item.get("mime_type")
        or item.get("content_type")
    )
    detail: Final = fields.get("detail") or item.get("detail")
    video_metadata: Final = _nested_or_beside(fields, item, "video_metadata")
    audio_metadata: Final = _nested_or_beside(fields, item, "audio_metadata")
    url: Final = (fields.get("url") if isinstance(source, Mapping) else source) or ""
    image_url: Final = _validate_responses_media_keeping_slices(
        _IMAGE_URL_ADAPTER,
        {
            "url": url,
            "detail": detail if isinstance(detail, str) else "auto",
            **({"format": media_format} if media_format is not None else {}),
            **({"video_metadata": video_metadata} if video_metadata is not None else {}),
            **({"audio_metadata": audio_metadata} if audio_metadata is not None else {}),
            **_s3_bucket_owner_field(url, fields.get("bucket_owner", item.get("bucket_owner"))),
        },
    )
    return (
        _ResponsesImagePart(type="image_url", image_url=image_url, cache_control=item["cache_control"])
        if "cache_control" in item
        else _ResponsesImagePart(type="image_url", image_url=image_url)
    )


def _responses_file_part(item: Mapping[str, object]) -> _ResponsesFilePart:
    nested: Final = _validate_responses_media(_STR_KEY_DICT_ADAPTER, item["file"]) if "file" in item else {}
    fields: Final = {**nested, **{key: value for key, value in item.items() if key != "file" and value is not None}}
    file_id: Final = fields.get("file_id") or fields.get("file_url")
    media_format: Final = fields.get("format") or fields.get("mime_type") or fields.get("content_type")
    file: Final = _validate_responses_media_keeping_slices(
        _FILE_ADAPTER,
        {
            **{key: fields[key] for key in _RESPONSES_FILE_KEYS if fields.get(key)},
            **{key: value for key, value in _slice_fields(fields).items() if value is not None},
            **({"file_id": file_id} if file_id else {}),
            **({"format": media_format} if media_format is not None else {}),
            **_s3_bucket_owner_field(file_id or fields.get("file_data"), fields.get("bucket_owner")),
        },
    )
    return (
        _ResponsesFilePart(type="file", file=file, cache_control=item["cache_control"])
        if "cache_control" in item
        else _ResponsesFilePart(type="file", file=file)
    )


def _responses_audio_file_part(item: Mapping[str, object]) -> _ResponsesFilePart:
    audio_format: Final = as_str_mapping(item.get("format"))
    return _responses_file_part(item if audio_format is None else {**item, "format": audio_format.get("type")})


def decode_responses_media(item: Mapping[str, object]) -> _ResponsesMediaPart | None:
    kind: Final = item.get("type")
    if kind in ("input_image", "image_url", "computer_screenshot") and any(key in item for key in ("image_url", "url")):
        image: Final = _responses_image_part(item)
        image_url: Final = image["image_url"]
        return image if (image_url if isinstance(image_url, str) else image_url["url"]) else None
    if kind == "input_audio" and "input_audio" in item:
        return _responses_audio_part(item)
    if kind == "input_audio" and item.get("file_id"):
        return _responses_audio_file_part(item)
    if kind in ("input_file", "file"):
        nested: Final = item.get("file")
        declared: Final = any(
            key in item or (isinstance(nested, Mapping) and key in nested)
            for key in ("file_data", "file_id", "file_url")
        )
        if declared or ("file" in item and not isinstance(nested, Mapping)):
            return _responses_file_part(item)
    return None


@runtime_checkable
class _SupportsIter(Protocol):
    def __iter__(self) -> Iterator[object]: ...


@runtime_checkable
class _HasToolCalls(Protocol):
    tool_calls: object


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _ResponsesToolCallItem(Protocol):
    name: object
    arguments: object

    def get(self, key: str, /) -> object: ...


class _ReplayedAssistantToolCall(ChatCompletionAssistantToolCall, total=False):
    cache_control: ReadOnly[ChatCompletionCachedContent]
    provider_specific_fields: ReadOnly[Mapping[str, object]]


class _MarkedToolMessage(ChatCompletionToolMessage):
    cache_control: ReadOnly[ChatCompletionCachedContent]


class _ToolFunctionDefinition(TypedDict, total=False):
    name: ReadOnly[str]
    description: ReadOnly[str]
    parameters: ReadOnly[dict[str, object]]
    strict: ReadOnly[bool | None]


def _attribute_fields(value: object) -> dict[str, object]:
    if not hasattr(value, "__dict__"):
        return {}
    return dict(cast("Iterable[tuple[str, object]]", value))  # cast-ok: dict() raises on non-pair values, as before


def _passed_provider_fields(value: object) -> Mapping[str, object]:
    mapping: Final = as_str_mapping(value)
    return mapping if isinstance(mapping, dict) else _attribute_fields(value)


def _tool_call_provider_fields(tool: object, function_definition: object) -> Mapping[str, object] | None:
    tool_fields: Final = attribute_or_none(tool, "provider_specific_fields")
    if tool_fields:
        return _passed_provider_fields(tool_fields)
    function_fields: Final = attribute_or_none(function_definition, "provider_specific_fields")
    if function_fields:
        return _passed_provider_fields(function_fields)
    return None


def _decode_tool_output_part(part: Mapping[str, object], keep_tool_references: bool) -> ToolMessageContentPart | None:
    match part:
        case {"type": "tool_reference", "tool_name": str(tool_name)} if keep_tool_references and tool_name:
            return ChatCompletionToolReferenceObject(type="tool_reference", tool_name=tool_name)
        case _:
            return decode_responses_media(part)


def tool_output_to_chat_content(
    output: object, *, keep_tool_references: bool = False
) -> str | list[ToolMessageContentPart]:
    if output is None:
        return ""
    if isinstance(output, str):
        return output

    single_media: Final = decode_responses_media(output) if isinstance(output, Mapping) else None
    if single_media is not None:
        return [single_media]
    if isinstance(output, list):
        parts: Final = cast(Sequence[object], output)  # cast-ok: checked list shape, elements remain unvalidated
        normalized_blocks: Final[list[ToolMessageContentPart]] = []
        text_acc: Final[list[str]] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in ("input_text", "output_text", "text"):
                txt = part.get("text")
                if isinstance(txt, str):
                    text_acc.append(txt)
                    if txt:
                        normalized_blocks.append({"type": "text", "text": txt})
            elif (media := _decode_tool_output_part(part, keep_tool_references)) is not None:
                normalized_blocks.append(media)

        if any(b.get("type") != "text" for b in normalized_blocks):
            return normalized_blocks
        if any(text_acc) or len(text_acc) == len(parts):
            return "".join(text_acc)
        try:
            return json.dumps(output)
        except Exception:
            return str(output)

    try:
        return json.dumps(output)
    except Exception:
        return str(output)


TOOL_CALL_OUTPUT_ITEM_TYPES: Final = frozenset(
    {"function_call_output", "custom_tool_call_output", "computer_call_output", "tool_result"}
)
_TOOL_CALL_ITEM_TYPES: Final = frozenset({"function_call", "custom_tool_call", "computer_call"})
_CLAUDE_HOSTED_TOOL_CALL_ITEM_TYPES: Final[frozenset[ClaudeHostedToolCall]] = frozenset(
    {"computer_call", "code_interpreter_call"}
)


def _read_positions(
    input_items: Sequence[_InputItemT], read_input: str | ResponseInputParam
) -> Iterator[tuple[int, _InputItemT]]:
    read_ids: Final = frozenset(map(id, parts_of(read_input)))
    return ((index, item) for index, item in enumerate(input_items) if id(item) in read_ids)


def _first_invalid_input_type(fields: Iterator[tuple[str, object]]) -> BadRequestError | None:
    first: Final = next(fields, None)
    return None if first is None else _invalid_input_type(*first)


def _is_tool_output_item(item: object) -> bool:
    item_type: Final = message_field(item, "type")
    return isinstance(item_type, str) and item_type in TOOL_CALL_OUTPUT_ITEM_TYPES


def _converts_before(
    convert_input: Callable[[str | ResponseInputParam], object], sent_input: str | ResponseInputParam, position: int
) -> bool:
    try:
        convert_input(sent_input[:position])
    except TypeError:
        return False
    return True


def _unhashable_tool_output_call_id_error(
    input: str | ResponseInputParam,
    read_input: str | ResponseInputParam,
    error: TypeError,
    converts_before: Callable[[int], bool],
) -> BadRequestError | None:
    call_ids: Final = (
        (f"input[{index}].call_id", message_field(item, "call_id"), item)
        for index, item in _read_positions(parts_of(input), read_input)
        if _is_tool_output_item(item)
    )
    first: Final = next((candidate for candidate in call_ids if is_unhashable_value_behind(error, candidate[1])), None)
    if first is None:
        return None
    path, call_id, item = first
    read_position: Final = next(
        position for position, read_item in enumerate(parts_of(read_input)) if read_item is item
    )
    return _invalid_input_type(path, call_id) if converts_before(read_position) else None


def _carries_non_string_field(message: object) -> bool:
    tool_call_ids: Final = (
        message_field(tool_call, "id") for tool_call in parts_of(message_field(message, "tool_calls"))
    )
    return is_present_non_string(message_field(message, "role")) or any(map(is_present_non_string, tool_call_ids))


def _non_string_item_fields(
    item: Mapping[str, object], convert_item: Callable[[Mapping[str, object]], Sequence[object]]
) -> Iterator[tuple[str, object]]:
    messages: Final = convert_item(item)
    tool_call_id_field: Final = "call_id" if item.get("call_id") else "id"
    roles: Final = (("role", message_field(message, "role")) for message in messages)
    tool_calls: Final = chain.from_iterable(parts_of(message_field(message, "tool_calls")) for message in messages)
    tool_call_ids: Final = ((tool_call_id_field, message_field(tool_call, "id")) for tool_call in tool_calls)
    return ((field, value) for field, value in chain(roles, tool_call_ids) if is_present_non_string(value))


def _indexed_non_string_item_fields(
    input: ResponseInputParam,
    read_input: str | ResponseInputParam,
    convert_item: Callable[[Mapping[str, object]], Sequence[object]],
) -> Iterator[tuple[str, object]]:
    for index, item in _read_positions(input, read_input):
        for field, value in _non_string_item_fields(item, convert_item):
            yield f"input[{index}].{field}", value


class _InvalidWebSearchCall(BadRequestError):
    pass


def _invalid_web_search_call(exc: ValidationError, item_path: str = "") -> _InvalidWebSearchCall | None:
    errors: Final = exc.errors(include_url=False, include_input=False)
    if len(errors) == 1 and errors[0]["type"] == "missing" and errors[0]["loc"] == ("action",):
        return None
    paths: Final = [".".join(filter(None, (item_path, *map(str, error["loc"])))) for error in errors]
    fields: Final = (f"{path}: {error['msg']}" for path, error in zip(paths, errors, strict=True))
    return _InvalidWebSearchCall(
        message=f"Invalid web_search_call input item. {'; '.join(fields)}",
        model="",
        llm_provider="",
        body={"param": paths[0]},
    )


def _invalid_web_search_call_at(index: int, item: object) -> _InvalidWebSearchCall | None:
    if message_field(item, "type") != "web_search_call" or is_gemini_web_search_call(item):
        return None
    try:
        ResponseFunctionWebSearch.model_validate(item)
    except ValidationError as exc:
        return _invalid_web_search_call(exc, f"input[{index}]")
    return None


def _first_invalid_web_search_call(
    input: str | ResponseInputParam, read_input: str | ResponseInputParam
) -> _InvalidWebSearchCall | None:
    invalid_searches: Final = starmap(_invalid_web_search_call_at, _read_positions(parts_of(input), read_input))
    return next(filter(None, invalid_searches), None)


def _invalid_input_type(field_path: str, value: object) -> BadRequestError:
    return BadRequestError(message=invalid_type_message(field_path, value), model="", llm_provider="")


_PROXY_REPLAY_REQUIREMENTS: Final = (
    "LiteLLM rebuilds this model's conversation from the LiteLLM proxy's spend logs, so the id must be a response "
    "this proxy served and already logged, with a database, `disable_spend_logs` left off, and "
    "`store_prompts_in_spend_logs: true` in general_settings and not turned off in the key's or team's metadata."
)
_SDK_REPLAY_REQUIREMENTS: Final = (
    "LiteLLM can rebuild this model's conversation only inside the LiteLLM proxy, so send the earlier turns in "
    "`input` instead of `previous_response_id`."
)


def previous_response_refusal(client_response_ids: tuple[str, ...]) -> type[UnresolvablePreviousResponseError]:
    return (
        UnresolvablePreviousResponseError
        if held_by_a_provider(client_response_ids[0])
        else UnknownPreviousResponseError
    )


def previous_response_not_found(
    client_response_ids: tuple[str, ...], model: str, provider: str | None
) -> UnresolvablePreviousResponseError:
    message: Final = f"Previous response with id '{client_response_ids[-1]}' not found. " + (
        _PROXY_REPLAY_REQUIREMENTS if "litellm.proxy.proxy_server" in sys.modules else _SDK_REPLAY_REQUIREMENTS
    )
    return _previous_response_refused(client_response_ids, message, model, provider)


def _previous_response_refused(
    client_response_ids: tuple[str, ...], message: str, model: str, provider: str | None
) -> UnresolvablePreviousResponseError:
    return previous_response_refusal(client_response_ids)(
        message=message,
        model=model,
        llm_provider=provider,
        body={
            "message": message,
            "type": "invalid_request_error",
            "param": "previous_response_id",
            "code": "previous_response_not_found",
        },
    )


def _input_item_role(input_item: Mapping[str, object]) -> str:
    return cast(str, input_item.get("role") or "user")  # cast-ok: client-supplied role forwarded verbatim, unvalidated


def _is_earlier_reply(input_item: Mapping[str, object]) -> bool:
    return _input_item_role(input_item) == "assistant" or input_item.get("type") in _TOOL_CALL_ITEM_TYPES


def _is_user_message(input_item: Mapping[str, object]) -> bool:
    return input_item.get("type") in (None, "message") and _input_item_role(input_item) == "user"


def holds_an_earlier_reply(request_input: str | ResponseInputParam | None) -> bool:
    return isinstance(request_input, list) and any(map(_is_earlier_reply, request_input))


def _is_client_tool_search_output(input_item: Mapping[str, object]) -> bool:
    return input_item.get("type") == "tool_search_output" and input_item.get("execution") == "client"


def _earlier_reply_count(input_items: Sequence[Mapping[str, object]]) -> int:
    turn_items: Final = tuple(
        item
        for item in input_items
        if _is_earlier_reply(item) or _starts_a_turn(item) or _is_client_tool_search_output(item)
    )
    return sum(1 for is_reply, _ in groupby(turn_items, key=_is_earlier_reply) if is_reply)


def resent_reply_count(request_input: object) -> int | None:
    input_items: Final = tuple(filter(None, map(as_str_mapping, as_object_list(request_input) or ())))
    first_reply: Final = next((index for index, item in enumerate(input_items) if _is_earlier_reply(item)), None)
    if first_reply is None or not any(map(_is_user_message, input_items[:first_reply])):
        return None
    return _earlier_reply_count(input_items)


def _resends_the_conversation(request_input: object, earlier_replies: int) -> bool:
    resent_replies: Final = resent_reply_count(request_input)
    return resent_replies is not None and resent_replies >= earlier_replies


def _starts_a_turn(input_item: Mapping[str, object]) -> bool:
    item_type: Final = input_item.get("type")
    if item_type in TOOL_CALL_OUTPUT_ITEM_TYPES:
        return True
    return item_type in (None, "message") and input_item.get("role") != "assistant"


_HOSTED_WEB_SEARCH_TEXT_PREFIX: Final = "Hosted web search: "


def _hosted_search_sent(call: ChatCompletionAssistantToolCall) -> Mapping[str, object] | None:
    function: Final = call.get("function") or {}
    tool_name: Final = function.get("name")
    call_id: Final = call.get("id")
    if tool_name not in ("web_search", "web_fetch") or not isinstance(call_id, str):
        return None
    try:
        tool_input: Final = _STR_KEY_DICT_ADAPTER.validate_json(function.get("arguments") or "{}")
    except ValidationError:
        return None
    return build_web_search_call(call_id, tool_input, None, "in_progress", tool_name).model_dump()


def hosted_searches_sent(messages: object) -> tuple[Mapping[str, object], ...]:
    server_tool_calls: Final = chain.from_iterable(
        map(anthropic_server_tool_call_params, as_object_list(messages) or ())
    )
    return tuple(filter(None, map(_hosted_search_sent, server_tool_calls)))


def hosted_tool_results_of(
    provider_specific_fields: object, tool_use_ids: Container[object]
) -> tuple[Mapping[str, object], ...]:
    results: Final = (as_str_mapping(provider_specific_fields) or {}).get("web_search_results")
    return tuple(
        result
        for result in filter(None, map(as_str_mapping, as_object_list(results) or ()))
        if result.get("tool_use_id") in tool_use_ids
    )


def _is_unrun_hosted_search(input_item: Mapping[str, object]) -> bool:
    return input_item.get("type") == "web_search_call" and input_item.get("status") == "in_progress"


def _late_hosted_tool_results_by_search_id(
    input_items: Sequence[Mapping[str, object]],
) -> Mapping[str, Mapping[str, object]]:
    encrypted_contents: Final = (
        item.get("encrypted_content") for item in input_items if item.get("type") == "reasoning"
    )
    results: Final = chain.from_iterable(
        decode_late_hosted_tool_results(ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(content)[1])
        for content in encrypted_contents
        if isinstance(content, str)
    )
    return {f"{WEB_SEARCH_CALL_ID_PREFIX}{result.get('tool_use_id')}": result for result in results}


def _without_superseded_hosted_searches(
    input_items: Sequence[Mapping[str, object]],
    resent_result_search_ids: Container[object],
) -> tuple[Mapping[str, object], ...]:
    """
    Anthropic can return a hosted search's result one response after the search
    itself, so the client holds the ``in_progress`` call and its finished copy under
    one id. Replaying the first as a pending ``server_tool_use`` leaves it without a
    result, which Anthropic rejects, unless the client also resent that result.
    """
    finished_ids: Final = frozenset(
        item.get("id")
        for item in input_items
        if item.get("type") == "web_search_call" and item.get("status") != "in_progress"
    )
    superseded_ids: Final = frozenset(
        search_id for search_id in finished_ids if search_id not in resent_result_search_ids
    )
    return tuple(
        item for item in input_items if not (_is_unrun_hosted_search(item) and item.get("id") in superseded_ids)
    )


def _without_encrypted_content(input_item: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in input_item.items() if key != "encrypted_content"}


def _without_paused_turn_thinking(input_items: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    turns: Final = tuple(accumulate(int(_starts_a_turn(item)) for item in input_items))
    paused_turns: Final = frozenset(
        turn for turn, item in zip(turns, input_items, strict=True) if _is_unrun_hosted_search(item)
    )
    return tuple(
        _without_encrypted_content(item) if turn in paused_turns and item.get("type") == "reasoning" else item
        for turn, item in zip(turns, input_items, strict=True)
    )


_REPLAYED_TOOL_CALL_ITEM_TYPES: Final = _TOOL_CALL_ITEM_TYPES | {"web_search_call", "tool_search_call"}


def _is_unreplayed_tool_step(
    input_item: Mapping[str, object], replayed_claude_tool_calls: frozenset[ClaudeHostedToolCall]
) -> bool:
    item_type: Final = input_item.get("type")
    return (
        isinstance(item_type, str)
        and item_type.endswith("_call")
        and item_type not in _REPLAYED_TOOL_CALL_ITEM_TYPES
        and item_type not in replayed_claude_tool_calls
        and input_item.get("content") is None
    )


def _turns_with_an_unreplayed_tool_step(
    turns: Sequence[int],
    input_items: Sequence[Mapping[str, object]],
    replayed_claude_tool_calls: frozenset[ClaudeHostedToolCall],
) -> frozenset[int]:
    return frozenset(
        turn
        for turn, item in zip(turns, input_items, strict=True)
        if _is_unreplayed_tool_step(item, replayed_claude_tool_calls)
    )


def _thinking_blocks_of(reasoning_messages: Sequence[object]) -> tuple[object, ...]:
    return tuple(
        chain.from_iterable(
            as_object_list((as_str_mapping(message) or {}).get("thinking_blocks")) or ()
            for message in reasoning_messages
        )
    )


def _are_side_by_side_thinking_blocks_of_unknown_place(reasoning_messages: Sequence[object]) -> bool:
    from litellm.llms.anthropic.common_utils import is_narration_block

    blocks: Final = _thinking_blocks_of(reasoning_messages)
    return len(blocks) > 1 and all(
        message_field(block, "type") == "thinking"
        and message_field(block, "text_offset") is None
        and not is_narration_block(block)
        for block in blocks
    )


def _are_written_by_a_model_that_does_not_bind_them(reasoning_messages: Sequence[object]) -> bool:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo, thinking_block_writer

    writers: Final = frozenset(map(thinking_block_writer, _thinking_blocks_of(reasoning_messages)))
    return bool(writers) and not any(
        writer is None
        or AnthropicModelInfo.supports_model_capability(writer, "supports_thinking_block_binding", "anthropic")
        for writer in writers
    )


def _is_assistant_text_item(input_item: Mapping[str, object]) -> bool:
    return input_item.get("type") in (None, "message") and input_item.get("role") == "assistant"


def _reasoning_items_before_text_and_a_client_tool_call(input_items: Sequence[Mapping[str, object]]) -> frozenset[int]:
    def _text_run_ends_in_a_client_tool_call(run_from_next_item_does: bool, item: Mapping[str, object]) -> bool:
        return run_from_next_item_does if _is_assistant_text_item(item) else item.get("type") in _TOOL_CALL_ITEM_TYPES

    text_runs_end_in_a_client_tool_call: Final[tuple[bool, ...]] = tuple(
        accumulate(reversed(input_items), _text_run_ends_in_a_client_tool_call, initial=False)
    )[:0:-1]
    return frozenset(
        index
        for index, (item, following) in enumerate(pairwise(input_items))
        if item.get("type") == "reasoning"
        and _is_assistant_text_item(following)
        and text_runs_end_in_a_client_tool_call[index + 1]
    )


def _reasoning_items_of_a_text_only_answer(
    input_items: Sequence[Mapping[str, object]], no_tool_step_in_its_turn: bool
) -> frozenset[int]:
    def _is_reasoning_or_text(item: Mapping[str, object]) -> bool:
        return item.get("type") == "reasoning" or _is_assistant_text_item(item)

    def _answer_ends_in_a_client_tool_call(rest_of_answer_does: bool, item: Mapping[str, object]) -> bool:
        return rest_of_answer_does if _is_reasoning_or_text(item) else item.get("type") in _TOOL_CALL_ITEM_TYPES

    def _text_follows_in_answer(text_follows_next_item: bool, item: Mapping[str, object]) -> bool:
        return _is_assistant_text_item(item) or (item.get("type") == "reasoning" and text_follows_next_item)

    turns: Final = tuple(accumulate(int(_starts_a_turn(item)) for item in input_items))
    turns_with_a_tool_step: Final = (
        frozenset(
            turn
            for turn, item in zip(turns, input_items, strict=True)
            if not _starts_a_turn(item) and not _is_reasoning_or_text(item)
        )
        if no_tool_step_in_its_turn
        else frozenset[int]()
    )
    answers_end_in_a_client_tool_call: Final[tuple[bool, ...]] = tuple(
        accumulate(reversed(input_items), _answer_ends_in_a_client_tool_call, initial=False)
    )[:0:-1]
    text_follows_in_answer: Final[tuple[bool, ...]] = tuple(
        accumulate(reversed(input_items), _text_follows_in_answer, initial=False)
    )[:0:-1]
    return frozenset(
        index
        for index, (turn, item) in enumerate(zip(turns, input_items, strict=True))
        if item.get("type") == "reasoning"
        and text_follows_in_answer[index]
        and (
            turn not in turns_with_a_tool_step
            if no_tool_step_in_its_turn
            else not answers_end_in_a_client_tool_call[index]
        )
    )


def _is_reasoning_only_message(message: object) -> bool:
    fields: Final = as_str_mapping(message) or {}
    return (
        fields.get("role") == "assistant"
        and fields.get("content") is None
        and not fields.get("tool_calls")
        and bool(fields.get("reasoning_content") or fields.get("thinking_blocks"))
    )


def _reasoning_run_as_one_message_with_its_newest_block(run: Sequence[object]) -> ChatCompletionResponseMessage:
    reasoning: Final = tuple(filter(None, map(as_str_mapping, run)))
    texts: Final = tuple(str(text) for text in (message.get("reasoning_content") for message in reasoning) if text)
    blocks: Final = tuple(
        chain.from_iterable(as_object_list(message.get("thinking_blocks")) or () for message in reasoning)
    )
    return cast(  # cast-ok: a reasoning-only assistant message built from the ones it replaces
        ChatCompletionResponseMessage,
        {
            "role": "assistant",
            "content": None,
            **({"reasoning_content": "\n".join(texts)} if texts else {}),
            **({"thinking_blocks": list(blocks[-1:])} if blocks else {}),
        },
    )


def _with_only_the_newest_thinking_block_per_step(turn: Sequence[_MessageT]) -> Sequence[_MessageT]:
    """
    A turn can hold a tool step that is not replayed, such as code execution or
    remote MCP. Claude wrote its thinking blocks on both sides of that step and
    rejects them side by side, so each run of reasoning messages in that turn
    becomes one message with only its newest block.
    """
    return tuple(
        chain.from_iterable(
            (
                cast(  # cast-ok: a run of reasoning messages as one reasoning message
                    _MessageT, _reasoning_run_as_one_message_with_its_newest_block(tuple(run))
                ),
            )
            if is_reasoning
            else run
            for is_reasoning, run in groupby(turn, _is_reasoning_only_message)
        )
    )


def _trailing_reasoning_run_start(messages: Sequence[object]) -> int:
    return len(messages) - sum(1 for _ in takewhile(_is_reasoning_only_message, reversed(messages)))


@dataclass(frozen=True, slots=True)
class _WrittenMark:
    text_position: int
    thinking_position: int
    after_steps: int
    item: Mapping[str, object] | OutputCodeInterpreterCall


@dataclass(frozen=True, slots=True)
class _WrittenGroup:
    kind: Literal["text", "thinking", "step"]
    pieces: tuple[str | _WrittenMark, ...]
    ordinal: int
    is_last_of_kind: bool
    follows_text: bool
    ends_the_reply: bool


_SERVER_STEP_POSITIONS: Final = TypeAdapter(dict[str, tuple[int, int]])


def _server_step_positions(provider_specific_fields: object) -> Mapping[str, tuple[int, int]]:
    fields: Final = as_str_mapping(provider_specific_fields)
    try:
        return _SERVER_STEP_POSITIONS.validate_python((fields or {}).get("server_tool_use_positions") or {})
    except ValidationError:
        return MappingProxyType({})


def _written_message_text(
    message_items: Sequence[GenericResponseOutputItem | OutputImageGenerationCall],
) -> str | None:
    match message_items:
        case []:
            return ""
        case [GenericResponseOutputItem(content=[OutputText(text=text), *_])]:
            return text
        case _:
            return None


def _thinking_text_offset(block: Mapping[str, object]) -> int:
    offset: Final = block.get("text_offset")
    return offset if isinstance(offset, int) and offset > 0 else 0


def _written_piece_kind(piece: str | _WrittenMark) -> Literal["text", "thinking", "step"]:
    if isinstance(piece, str):
        return "text"
    return "thinking" if piece.after_steps else "step"


def _written_items(
    group: _WrittenGroup,
    reasoning: GenericResponseOutputItem | None,
    message: GenericResponseOutputItem | OutputImageGenerationCall | None,
    late_results: Sequence[Mapping[str, object]],
) -> tuple[GenericResponseOutputItem | OutputCodeInterpreterCall, ...]:
    marks: Final = tuple(piece for piece in group.pieces if isinstance(piece, _WrittenMark))
    match group.kind:
        case "step":
            return tuple(mark.item for mark in marks if isinstance(mark.item, OutputCodeInterpreterCall))
        case "thinking" if reasoning is not None:
            run: Final = tuple(
                {
                    **{key: value for key, value in mark.item.items() if key != "text_offset"},
                    **({"text_offset": 0} if group.follows_text else {}),
                }
                for mark in marks
                if isinstance(mark.item, Mapping)
            )
            thinking: Final = "".join(str(block.get("thinking") or "") for block in run)
            return (
                reasoning.model_copy(
                    update={
                        "id": reasoning.id if group.ordinal == 0 else mint_reasoning_item_id(),
                        "content": [OutputText(type="output_text", text=thinking, annotations=[])] if thinking else [],
                        "encrypted_content": encode_thinking_blocks(run, late_results if group.ordinal == 0 else ()),
                    }
                ),
            )
        case "thinking":
            return ()
        case "text":
            if not isinstance(message, GenericResponseOutputItem) or not message.content:
                return ()
            first_part, *other_parts = message.content
            annotations: Final = getattr(first_part, "annotations", None) or []
            return (
                message.model_copy(
                    update={
                        "id": message.id if group.ordinal == 0 else f"msg_{uuid.uuid4()}",
                        "status": message.status if group.ends_the_reply else "completed",
                        "content": [
                            OutputText(
                                type="output_text",
                                text="".join(piece for piece in group.pieces if isinstance(piece, str)),
                                annotations=annotations if group.is_last_of_kind else [],
                            ),
                            *(other_parts if group.is_last_of_kind else ()),
                        ],
                    }
                ),
            )


SessionMessage: TypeAlias = (
    AllMessageValues
    | GenericChatCompletionMessage
    | ChatCompletionMessageToolCall
    | ChatCompletionResponseMessage
    | Message
)


def _replayed_assistant_without_tool_search_uses(message: Mapping[str, object]) -> SessionMessage | None:
    kept_calls: Final = without_tool_search_calls(message)
    if not kept_calls and not message.get("content"):
        return None
    without_calls: Final = {key: value for key, value in message.items() if key != "tool_calls"}
    return cast(  # cast-ok: the replayed assistant message minus its search calls keeps every other field as stored
        SessionMessage, {**without_calls, "tool_calls": list(kept_calls)} if kept_calls else without_calls
    )


def _server_tool_search_ids(message: object) -> frozenset[str]:
    return frozenset(
        tool_id
        for call in anthropic_server_tool_call_params(message)
        if is_anthropic_tool_search_use(tool_id := call["id"] or "", call["function"].get("name") or "")
    )


def _holds_stored_tool_search(message: object) -> bool:
    return holds_tool_search_use(message) or bool(_server_tool_search_ids(message))


def _provider_fields_without_tool_searches(message: object, search_ids: frozenset[str]) -> Mapping[object, object]:
    fields: Final = validated_object_mapping(message_field(message, "provider_specific_fields")) or {}
    return {
        **fields,
        "server_tool_calls": [
            call for call in anthropic_server_tool_call_params(message) if (call["id"] or "") not in search_ids
        ],
        "tool_results": [
            result
            for result in parts_of(fields.get("tool_results"))
            if message_field(result, "tool_use_id") not in search_ids
        ],
    }


def _without_server_tool_searches(message: SessionMessage) -> SessionMessage:
    search_ids: Final = _server_tool_search_ids(message)
    if not search_ids:
        return message
    fields: Final = _provider_fields_without_tool_searches(message, search_ids)
    if isinstance(message, Message):
        return message.model_copy(update={"provider_specific_fields": fields})
    if isinstance(message, Mapping):
        return cast(  # cast-ok: the stored assistant message minus its search keeps every other field as stored
            SessionMessage, {**message, "provider_specific_fields": fields}
        )
    return message


def _without_stored_tool_search_uses(message: SessionMessage, search_call_ids: frozenset[str]) -> SessionMessage | None:
    kept: Final = _without_server_tool_searches(message)
    if isinstance(kept, Message):
        return without_tool_search_uses(kept)
    if answers_tool_search(kept, search_call_ids):
        return None
    if isinstance(kept, Mapping) and holds_tool_search_use(kept):
        return _replayed_assistant_without_tool_search_uses(kept)
    return kept


def _instruction_messages(messages: Sequence[SessionMessage]) -> tuple[SessionMessage, ...]:
    return tuple(
        message
        for message in messages
        if isinstance(message, Mapping) and message.get("role") in ("system", "developer")
    )


def _message_field(message: object, key: str) -> object:
    if isinstance(message, Mapping):
        return _STR_KEY_DICT_ADAPTER.validate_python(message).get(key)
    return getattr(message, key, None)


def _str_field(message: object, key: str) -> str | None:
    value: Final = _message_field(message, key)
    return value if isinstance(value, str) else None


def _tool_output_call_id(message: object) -> str | None:
    return _str_field(message, "tool_call_id") if _message_field(message, "role") == "tool" else None


def _assistant_tool_calls(message: object) -> tuple[object, ...]:
    if _message_field(message, "role") != "assistant":
        return ()
    return tuple(_OBJECT_LIST_ADAPTER.validate_python(_message_field(message, "tool_calls") or []))


def _answered_tool_call_ids(messages: Sequence[object]) -> frozenset[str]:
    called: Final = frozenset(
        _str_field(call, "id") for call in chain.from_iterable(map(_assistant_tool_calls, messages))
    )
    return frozenset(
        call_id for call_id in map(_tool_output_call_id, messages) if call_id is not None and call_id not in called
    )


def _stored_turn_with_calls(message: SessionMessage, call_ids: frozenset[str]) -> SessionMessage | None:
    calls: Final = [call for call in _assistant_tool_calls(message) if _str_field(call, "id") in call_ids]
    if not calls:
        return None
    if isinstance(message, Message):
        return message.model_copy(
            update={"tool_calls": calls, "provider_specific_fields": _provider_fields_without_compaction(message)}
        )
    return cast(  # cast-ok: the stored assistant turn keeps every field but the calls the new input leaves unanswered
        SessionMessage, {**_STR_KEY_DICT_ADAPTER.validate_python(message), "tool_calls": calls}
    )


def _call_ids_at_turn(indexed_message: tuple[int, object]) -> tuple[tuple[str | None, int], ...]:
    index, message = indexed_message
    return tuple((_str_field(call, "id"), index) for call in _assistant_tool_calls(message))


def _newest_stored_calls_the_input_answers(
    session_history: Sequence[SessionMessage], answered: frozenset[str]
) -> Iterator[SessionMessage | None]:
    newest_turn_by_call_id: Final = MappingProxyType(
        dict(chain.from_iterable(map(_call_ids_at_turn, enumerate(session_history))))
    )
    answered_turns: Final = tuple(
        sorted((newest_turn_by_call_id[call_id], call_id) for call_id in answered if call_id in newest_turn_by_call_id)
    )
    answered_by_turn: Final = MappingProxyType(
        {
            turn: frozenset(call_id for _, call_id in calls)
            for turn, calls in groupby(answered_turns, key=lambda turn_and_call: turn_and_call[0])
        }
    )
    return (
        _stored_turn_with_calls(message, answered_by_turn.get(index, frozenset()))
        for index, message in enumerate(session_history)
    )


def with_stored_calls_the_input_answers(
    new_messages: Sequence[_MessageT], session_history: Sequence[SessionMessage]
) -> tuple[_MessageT | SessionMessage, ...]:
    answered: Final = _answered_tool_call_ids(new_messages)
    stored_calls: Final = tuple(
        turn for turn in _newest_stored_calls_the_input_answers(session_history, answered) if turn is not None
    )
    if not stored_calls:
        return tuple(new_messages)
    first_output: Final = next(
        index for index, message in enumerate(new_messages) if _tool_output_call_id(message) in answered
    )
    return (*new_messages[:first_output], *stored_calls, *new_messages[first_output:])


def _stored_compaction_summary(message: SessionMessage) -> str | None:
    return provider_compaction_summary(message.provider_specific_fields) if isinstance(message, Message) else None


def _provider_fields_without_compaction(message: Message) -> Mapping[str, object] | None:
    if not message.provider_specific_fields:
        return None
    other_fields: Final = {
        key: value
        for key, value in _STR_KEY_DICT_ADAPTER.validate_python(message.provider_specific_fields).items()
        if key != "compaction_blocks"
    }
    return other_fields or None


def _with_stored_compaction_as_summary(message: SessionMessage) -> tuple[SessionMessage, ...]:
    if not isinstance(message, Message):
        return (message,)
    summary: Final = provider_compaction_summary(message.provider_specific_fields)
    if summary is None:
        return (message,)
    answer: Final = message.model_copy(
        update={"provider_specific_fields": _provider_fields_without_compaction(message)}
    )
    summary_message: Final = ChatCompletionUserMessage(role="user", content=summary)
    return (summary_message, answer) if answer.content or answer.tool_calls else (summary_message,)


def _call_ids_a_tool_output_can_answer(
    latest: frozenset[str], previous_and_message: tuple[object, object]
) -> frozenset[str]:
    previous, message = previous_and_message
    if _message_field(message, "role") != "assistant":
        return latest
    call_ids: Final = frozenset(filter(None, (_str_field(call, "id") for call in _assistant_tool_calls(message))))
    return latest | call_ids if _message_field(previous, "role") == "assistant" else call_ids


def _answers_no_call(message: object, answerable_call_ids: frozenset[str]) -> bool:
    return _message_field(message, "role") == "tool" and _tool_output_call_id(message) not in answerable_call_ids


def with_unpaired_tool_outputs_as_user_turns(
    messages: Sequence[_MessageT],
) -> tuple[_MessageT | ChatCompletionUserMessage, ...]:
    """A tool output that answers no call of the assistant turn before it reaches the model as a user turn
    carrying its content, since dropping it can end the conversation on an assistant turn. Back-to-back
    assistant messages count as one turn, because a replayed reasoning item lands between a call and its output."""
    answerable: Final = tuple(
        accumulate(zip((None, *messages), messages), _call_ids_a_tool_output_can_answer, initial=frozenset[str]())
    )
    return tuple(
        _tool_output_as_user_turn(message) if _answers_no_call(message, answerable[index]) else message
        for index, message in enumerate(messages)
    )


def _call_ids_with_a_tool_output(messages: Sequence[object]) -> frozenset[str]:
    return frozenset(filter(None, map(_tool_output_call_id, messages)))


def _as_user_content_part(part: object) -> object:
    match part:
        case {"type": "tool_reference", "tool_name": str(tool_name)}:
            return ChatCompletionTextObject(type="text", text=f"[tool reference: {tool_name}]")
        case _:
            return part


def _tool_output_as_user_turn(tool_message: object) -> ChatCompletionUserMessage:
    tool_content: Final = message_field(tool_message, "content") or ""
    content: Final = cast(  # cast-ok: tool references are now text, and a tool message's other parts are user content
        OpenAIMessageContent,
        tool_content if isinstance(tool_content, str) else list(map(_as_user_content_part, parts_of(tool_content))),
    )
    cache_control: Final = _validated_cache_control(message_field(tool_message, "cache_control"))
    if cache_control is None:
        return ChatCompletionUserMessage(role="user", content=content)
    return ChatCompletionUserMessage(role="user", content=content, cache_control=cache_control)


def _input_item_cache_control(input_item: Mapping[str, object]) -> ChatCompletionCachedContent | None:
    cache_control: Final = input_item.get("cache_control")
    if not cache_control:
        return None
    return cast(  # cast-ok: forwarded as the client sent it, like a message mark on chat completions
        ChatCompletionCachedContent, cache_control
    )


def _validated_cache_control(value: object) -> ChatCompletionCachedContent | None:
    try:
        return _CACHED_CONTENT_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _without_keys(item: object, keys: frozenset[str]) -> object:
    if not isinstance(item, dict):
        return item
    return {key: value for key, value in _STR_KEY_DICT_ADAPTER.validate_python(item).items() if key not in keys}


def _without_item_keys(input: str | ResponseInputParam, keys: frozenset[str]) -> str | ResponseInputParam:
    if not keys or not isinstance(input, list):
        return input
    return cast(  # cast-ok: the same input items, each minus the given keys
        ResponseInputParam, [_without_keys(item, keys) for item in input]
    )


def _dropped_item_keys(item_cache_control: bool, tool_call_provider_fields: bool) -> frozenset[str]:
    return frozenset(
        key
        for key, kept in (
            ("cache_control", item_cache_control),
            ("provider_specific_fields", tool_call_provider_fields),
        )
        if not kept
    )


def _unreplayed_hosted_tool_call_messages(
    input_item: Mapping[str, object], hosted_tool_calls_as_text: bool
) -> tuple[GenericChatCompletionMessage, ...]:
    texts: Final = hosted_tool_call_texts(input_item) if hosted_tool_calls_as_text else ()
    if not texts:
        return ()
    return (
        GenericChatCompletionMessage(
            role="assistant", content=[ChatCompletionTextObject(type="text", text=text) for text in texts]
        ),
    )


def _computer_call_output_ids(input: str | ResponseInputParam) -> frozenset[str]:
    return frozenset(
        str(message_field(item, "call_id"))
        for item in parts_of(input)
        if message_field(item, "type") == "computer_call_output"
    )


def _with_outputs_as_user_turns(
    messages: Sequence[_MessageT], call_ids: frozenset[str]
) -> tuple[_MessageT | ChatCompletionUserMessage, ...]:
    return tuple(
        _tool_output_as_user_turn(message) if _tool_output_call_id(message) in call_ids else message
        for message in messages
    )


def _as_input_param(item: object) -> object:
    return item.model_dump(exclude_none=True) if isinstance(item, ResponseCompactionItem) else item


def with_compaction_items_as_params(input: str | ResponseInputParam) -> str | ResponseInputParam:
    if not isinstance(input, list):
        return input
    return cast(  # cast-ok: the same input items, a compaction item replayed from SDK output dumped to its param dict
        ResponseInputParam, [_as_input_param(item) for item in input]
    )


def _input_to_read(
    input: str | ResponseInputParam, only_since_compaction: bool, native_compaction: bool
) -> str | ResponseInputParam:
    if only_since_compaction:
        return without_items_before_compaction(input)
    if native_compaction:
        return with_answered_turns_after_newest_compaction(input)
    return input


def _empty_user_turn(last_input_item: object, text: str) -> GenericChatCompletionMessage:
    cache_control: Final = _input_item_cache_control(as_str_mapping(last_input_item) or {})
    if cache_control is None:
        return GenericChatCompletionMessage(role="user", content=text)
    return GenericChatCompletionMessage(role="user", content=text, cache_control=cache_control)


def _last_input_item(input_items: str | ResponseInputParam) -> object:
    if isinstance(input_items, str):
        return {"role": "user", "content": input_items}
    if isinstance(input_items, dict):
        return input_items
    return input_items[-1] if input_items else None


def restored_empty_user_turn(
    input_items: str | ResponseInputParam,
    messages: Sequence[object],
    keeps_cache_mark: bool,
    route_fills_empty_user_turns: Callable[[], bool],
    text: str = "",
) -> tuple[GenericChatCompletionMessage, ...]:
    last_input_item: Final = _last_input_item(input_items)
    if message_field(last_input_item, "role") != "user":
        return ()
    if not messages or message_field(messages[-1], "role") != "assistant" or not route_fills_empty_user_turns():
        return ()
    return (_empty_user_turn(last_input_item if keeps_cache_mark else None, text),)


def empty_user_turn_replay_text(user_continue_message: object) -> str:
    return "" if continues_empty_user_turns(user_continue_message) else EMPTY_TEXT_PLACEHOLDER


def without_blank_user_tail(messages: Sequence[SessionMessage]) -> Sequence[SessionMessage]:
    blank_tail: Final = sum(1 for _ in takewhile(is_empty_user_message, reversed(messages)))
    return messages[: len(messages) - blank_tail]


def _resolved_chat_config(model: str, custom_llm_provider: str | None) -> "BaseConfig | None":
    try:
        return provider_chat_config(model, custom_llm_provider)
    except litellm.BadRequestError:
        return None


def target_fills_empty_user_turns(model: str, custom_llm_provider: str | None, base_model: object) -> bool:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.llms.bedrock.common_utils import bedrock_converse_rejects_assistant_prefill
    from litellm.utils import is_explicitly_disabled_factory

    chat_config: Final = _resolved_chat_config(model, custom_llm_provider)
    if isinstance(chat_config, AmazonConverseConfig):
        return bedrock_converse_rejects_assistant_prefill(model, base_model if isinstance(base_model, str) else None)
    return chat_config_builds_anthropic_request(chat_config) and is_explicitly_disabled_factory(
        model, custom_llm_provider, "supports_assistant_prefill"
    )


def target_binds_thinking_blocks(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    chat_config: Final = _resolved_chat_config(model, custom_llm_provider)
    if not (isinstance(chat_config, AmazonConverseConfig) or chat_config_builds_anthropic_request(chat_config)):
        return False
    try:
        _, resolved_provider = resolve_model_and_provider_for_metadata(
            model=model, custom_llm_provider=custom_llm_provider
        )
    except BadRequestError:
        return False
    return AnthropicModelInfo.supports_model_capability(model, "supports_thinking_block_binding", resolved_provider)


_PROVIDERS_READING_A_WHOLE_TOOL_TURN_AS_ONE_WITH_A_REMOTE_MCP_STEP: Final = frozenset({"anthropic", "vertex_ai"})


def target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step(model: str, custom_llm_provider: str | None) -> bool:
    """Only the routes this was run on live. Bedrock and the rest keep reading up to the next tool step."""
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        return (
            resolve_model_and_provider_for_metadata(model=model, custom_llm_provider=custom_llm_provider)[1]
            in _PROVIDERS_READING_A_WHOLE_TOOL_TURN_AS_ONE_WITH_A_REMOTE_MCP_STEP
        )
    except BadRequestError:
        return False


def routes_to_snowflake(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        return (
            resolve_model_and_provider_for_metadata(model=model, custom_llm_provider=custom_llm_provider)[1]
            == "snowflake"
        )
    except BadRequestError:
        return False


def target_writes_thinking_blocks_apart(model: str, custom_llm_provider: str | None) -> bool:
    return target_refuses_blank_text(model, custom_llm_provider) and not target_binds_thinking_blocks(
        model, custom_llm_provider
    )


def target_refuses_blank_text(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    chat_config: Final = _resolved_chat_config(model, custom_llm_provider)
    return isinstance(chat_config, AmazonConverseConfig) or chat_config_builds_anthropic_request(chat_config)


def _replays_compaction_block(input: str | ResponseInputParam, context_management: object) -> bool:
    return requests_compaction(context_management) and holds_compaction_summary(input)


_PROVIDERS_KEEPING_MESSAGE_CACHE_CONTROL: Final = frozenset(("anthropic", "dashscope", "minimax", "sap", "zai"))


def _bedrock_target_keeps_item_marks(model: str, drop_params: bool, model_info: Mapping[str, object] | None) -> bool:
    declared: Final = bedrock_declared_cache_point_support(model, model_info)
    return declared is True or (declared is None and not drop_params)


def _target_keeps_item_marks(
    model: str, custom_llm_provider: str | None, drop_params: bool, model_info: Mapping[str, object] | None
) -> bool:
    if supports_anthropic_cache_control(model, custom_llm_provider, model_info):
        return True
    if custom_llm_provider in _PROVIDERS_KEEPING_MESSAGE_CACHE_CONTROL:
        return True
    if custom_llm_provider == "openrouter":
        return openrouter_model_supports_cache_control(model)
    if custom_llm_provider == "snowflake":
        return is_snowflake_claude_model(model)
    if custom_llm_provider == "databricks":
        return "claude" in model.lower()
    return custom_llm_provider == "bedrock" and _bedrock_target_keeps_item_marks(model, drop_params, model_info)


def _refuses_marks_on_tool_blocks(model: str, custom_llm_provider: str | None) -> bool:
    return custom_llm_provider == "bedrock" and BaseAWSLLM.get_bedrock_invoke_provider(model) == "nova"


def _with_cache_control_on_last_block(
    blocks: Sequence[object], cache_control: ChatCompletionCachedContent | None
) -> Sequence[object]:
    if cache_control is None or not blocks or not isinstance(blocks[-1], dict):
        return blocks
    last_block: Final = _STR_KEY_DICT_ADAPTER.validate_python(blocks[-1])
    if last_block.get("cache_control") is not None:
        return blocks
    return [*blocks[:-1], {**last_block, "cache_control": cache_control}]


def _content_blocks_carrying(content: object, cache_control: ChatCompletionCachedContent | None) -> Sequence[object]:
    if isinstance(content, str):
        return (
            ChatCompletionTextObject(type="text", text=content)
            if cache_control is None
            else ChatCompletionTextObject(type="text", text=content, cache_control=cache_control),
        )
    return _with_cache_control_on_last_block(_OBJECT_LIST_ADAPTER.validate_python(content), cache_control)


_SYSTEM_MESSAGE_FIELDS: Final = frozenset(("content", "cache_control"))


def _marked_developer_message_fields(message: object) -> Mapping[str, object] | None:
    if not isinstance(message, dict):
        return None
    fields: Final = _STR_KEY_DICT_ADAPTER.validate_python(message)
    return fields if fields.get("role") == "developer" and "cache_control" in fields else None


def _developer_message_as_system_message(message: _MessageT) -> _MessageT:
    fields: Final = _marked_developer_message_fields(message)
    if fields is None:
        return message
    return cast(  # cast-ok: the system message the chat route maps a developer message to, mark included
        _MessageT, {"role": "system", **{key: value for key, value in fields.items() if key in _SYSTEM_MESSAGE_FIELDS}}
    )


def _message_fields(message: object) -> Mapping[str, object] | None:
    return _STR_KEY_DICT_ADAPTER.validate_python(message) if isinstance(message, dict) else None


def _history_for_slices(history: Sequence[SessionMessage], reads_gemini_slices: bool) -> Sequence[SessionMessage]:
    return history if reads_gemini_slices else tuple(map(message_without_gemini_slices, history))


def _without_tool_block_marks(message: _MessageT) -> _MessageT:
    fields: Final = _message_fields(message)
    if fields is None:
        return message
    if fields.get("role") == "tool":
        return with_cache_control(message, dropped_cache_control)
    tool_calls: Final = fields.get("tool_calls")
    if not isinstance(tool_calls, list):
        return message
    return cast(  # cast-ok: the same assistant message with its tool calls unmarked
        _MessageT,
        {
            **fields,
            "tool_calls": [
                block_with_cache_control(tool_call, dropped_cache_control)
                for tool_call in _OBJECT_LIST_ADAPTER.validate_python(tool_calls)
            ],
        },
    )


@dataclass(frozen=True, slots=True)
class _ItemMarkRules:
    drop_params: bool
    refuses_tool_block_marks: bool
    external_marks: int

    def sanitized(self, message: _MessageT) -> _MessageT:
        valid: Final = with_cache_control(message, _validated_cache_control)
        return _without_tool_block_marks(valid) if self.refuses_tool_block_marks else valid

    def checked(self, message: _MessageT) -> _MessageT:
        return self.sanitized(message) if self.drop_params else message


def _item_mark_rules(
    model: str, custom_llm_provider: str | None, tools: Iterable[object], request_kwargs: Mapping[str, object]
) -> _ItemMarkRules:
    return _ItemMarkRules(
        drop_params=drops_unsupported_params(request_kwargs.get("drop_params")),
        refuses_tool_block_marks=_refuses_marks_on_tool_blocks(model, custom_llm_provider),
        external_marks=AnthropicCacheControlHook.count_external_cache_breakpoints(
            tools, request_kwargs.get("cache_control"), request_kwargs
        ),
    )


def _request_messages_for_cache_points(messages: Sequence[_MessageT], rules: _ItemMarkRules) -> Sequence[_MessageT]:
    as_system: Final = tuple(_developer_message_as_system_message(message) for message in messages)
    if not rules.drop_params:
        return as_system
    return newest_marks_within_cache_control_limit(tuple(map(rules.checked, as_system)), rules.external_marks)


def _replayed_messages_for_cache_points(
    replayed_messages: Sequence[_MessageT], current_messages: Sequence[object], rules: _ItemMarkRules
) -> Sequence[_MessageT]:
    as_system: Final = tuple(_developer_message_as_system_message(message) for message in replayed_messages)
    current_marks: Final = sum(cache_control_count(message) for message in current_messages)
    return whole_messages_within_cache_control_limit(
        tuple(map(rules.sanitized, as_system)), current_marks + rules.external_marks
    )


class ChatCompletionSession(TypedDict, total=False):
    messages: list[SessionMessage]
    litellm_session_id: object
    instructions: ReadOnly[str | None]
    replays_redacted_turns: ReadOnly[bool]
    replayed_replies: ReadOnly[int]
    previous_response_ids: ReadOnly[tuple[str, ...]]
    """Spend log request ids of the replayed turns, root first, stored on the new turn so a follow-up or a fork
    rebuilds exactly this path instead of the whole session. A lookup that found no turns names the turn it
    continues, whose own path a follow-up reads once that turn is logged."""


########### End of Initialize Classes used for Responses API  ###########


def _redacted_history_error(
    client_response_ids: tuple[str, ...], model: str, provider: str | None
) -> UnresolvablePreviousResponseError:
    message: Final = (
        f"Previous response with id '{client_response_ids[-1]}' cannot be replayed. LiteLLM stored the earlier turns "
        "of this conversation redacted, so it no longer has their content. "
        "Send the whole conversation in input, starting from its first user message."
    )
    return _previous_response_refused(client_response_ids, message, model, provider)


def _chain_session_metadata(chain_session: object, request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    key: Final = "litellm_metadata" if request_kwargs.get("litellm_metadata") else "metadata"
    return _with_metadata(key, {CALLER_SESSION_ID_METADATA_KEY: chain_session}, request_kwargs)


def previous_response_ids_metadata(
    previous_response_ids: Sequence[str], request_kwargs: Mapping[str, object]
) -> Mapping[str, object]:
    """The proxy's ``litellm_metadata`` carrying the path to the root, so the spend log row of this turn stores it."""
    return _with_metadata(
        "litellm_metadata", {PREVIOUS_RESPONSE_IDS_METADATA_KEY: list(previous_response_ids)}, request_kwargs
    )


def _with_metadata(key: str, extra: Mapping[str, object], request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = request_kwargs.get(key)
    if not isinstance(metadata, dict):
        return MappingProxyType({})
    _STR_KEY_DICT_ADAPTER.validate_python(metadata)
    channel: Final = cast(  # cast-ok: validated on the line above, and the router dedupes io token refunds by popping sentinels from this exact dict, so a copy would refund twice
        "dict[str, object]", metadata
    )
    channel.update(extra)
    return {key: channel}


def _code_interpreter_call_replacing(
    item: object, code_interpreter_calls: Mapping[str, OutputCodeInterpreterCall]
) -> OutputCodeInterpreterCall | None:
    match item:
        case ResponseFunctionToolCall(call_id=call_id):
            return code_interpreter_calls.get(call_id)
        case _:
            return None


def code_interpreter_calls_in(results: object) -> tuple[OutputCodeInterpreterCall, ...]:
    return tuple(OutputCodeInterpreterCall.model_validate(result) for result in parts_of(results))


def _code_execution_call_awaiting_result(tool_call: object) -> OutputCodeInterpreterCall | None:
    if not isinstance(tool_call, ChatCompletionMessageToolCall) or not is_claude_code_execution_use(
        tool_call.id, tool_call.function.name or ""
    ):
        return None
    return OutputCodeInterpreterCall(
        type="code_interpreter_call",
        id=tool_call.id,
        code=claude_code_execution_step_code(tool_call.function.arguments) or "",
        container_id=None,
        status="incomplete",
        outputs=None,
    )


def _claude_container_to_reuse(
    tools: object, input_items: object, model: str, custom_llm_provider: str | None, drop_params: bool
) -> str | None:
    containers_named: Final = tuple(
        message_field(tool, "container")
        for tool in parts_of(tools)
        if message_field(tool, "type") == "code_interpreter"
    )
    if not containers_named or not provider_builds_anthropic_request(model, custom_llm_provider):
        return None
    claude_containers_named: Final = tuple(
        claude_container_named(container, drop_params) for container in containers_named
    )
    replayed_container_ids: Final = tuple(
        message_field(item, "container_id")
        for item in parts_of(input_items)
        if message_field(item, "type") == "code_interpreter_call"
        and str(message_field(item, "id") or "").startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX)
    )
    container_id: Final = next(
        (
            container
            for container in (*claude_containers_named, *reversed(replayed_container_ids))
            if isinstance(container, str) and container
        ),
        None,
    )
    return None if container_id is None else ResponsesAPIRequestUtils.decode_container_id_to_original(container_id)


def _code_execution_calls_awaiting_result(
    chat_completion_response: ModelResponse,
) -> Iterator[OutputCodeInterpreterCall]:
    server_tool_calls: Final = chain.from_iterable(
        anthropic_server_tool_calls(choice.message) for choice in chat_completion_response.choices
    )
    return filter(None, map(_code_execution_call_awaiting_result, server_tool_calls))


def claude_web_search_call_tool_call(search: ResponseFunctionWebSearch) -> ChatCompletionAssistantToolCall | None:
    claude_call: Final = claude_hosted_web_tool_call(search)
    if claude_call is None:
        return None
    tool_id, name, arguments = claude_call
    return ChatCompletionAssistantToolCall(
        id=tool_id,
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name=name, arguments=arguments),
    )


def _pending_claude_server_tool_call(search: ResponseFunctionWebSearch) -> ChatCompletionAssistantToolCall | None:
    return claude_web_search_call_tool_call(search) if search.status == "in_progress" else None


def _web_search_call_messages(
    input_item: Mapping[str, object], late_hosted_tool_results: Mapping[str, Mapping[str, object]]
) -> tuple[AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage, ...]:
    if is_gemini_web_search_call(input_item):
        return ()
    try:
        search: Final = ResponseFunctionWebSearch.model_validate(input_item)
    except ValidationError as exc:
        invalid_search: Final = _invalid_web_search_call(exc)
        if invalid_search is not None:
            raise invalid_search from exc
        replay: Final = ResponseFunctionWebSearch.model_construct(None, **input_item)
        return (
            GenericChatCompletionMessage(
                role="assistant",
                content=_HOSTED_WEB_SEARCH_TEXT_PREFIX + replay.model_dump_json(exclude_none=True),
            ),
        )
    hosted_search_text: Final = _HOSTED_WEB_SEARCH_TEXT_PREFIX + search.model_dump_json(exclude_none=True)
    pending_server_tool_call: Final = _pending_claude_server_tool_call(search)
    late_result: Final = late_hosted_tool_results.get(search.id)
    if pending_server_tool_call is None and late_result is not None:
        return (
            ChatCompletionResponseMessage(
                role="assistant",
                content=hosted_search_text,
                provider_specific_fields={"web_search_results": [late_result]},
            ),
        )
    if pending_server_tool_call is None:
        return (GenericChatCompletionMessage(role="assistant", content=hosted_search_text),)
    return (
        ChatCompletionResponseMessage(
            role="assistant",
            content=hosted_search_text,
            provider_specific_fields={"server_tool_calls": [pending_server_tool_call]},
        ),
    )


class LiteLLMCompletionResponsesConfig:
    @staticmethod
    def get_supported_openai_params(model: str) -> list[str]:
        """
        LiteLLM Adapter from OpenAI Responses API to Chat Completion API supports a subset of OpenAI Responses API params
        """
        return [
            "input",
            "model",
            "instructions",
            "max_output_tokens",
            "metadata",
            "parallel_tool_calls",
            "previous_response_id",
            "reasoning",
            "stream",
            "temperature",
            "text",
            "tool_choice",
            "tools",
            "top_p",
            "user",
        ]

    @staticmethod
    def _transform_tool_choice(
        tool_choice: object,
    ) -> object:
        """
        Transform tool_choice from various formats to OpenAI Chat Completion format.

        Handles:
        - String values: "auto", "none", "required" -> pass through as-is
        - Dict with type only (Cursor IDE format):
            - {"type": "auto"} -> "auto"
            - {"type": "none"} -> "none"
            - {"type": "required"} -> "required"
            - {"type": "tool"} -> "required" (force tool use without specific tool)
        - Dict with function (OpenAI format):
            - {"type": "function", "function": {"name": "..."}} -> pass through as-is

        This normalization is needed because some clients (like Cursor IDE) send
        tool_choice in a dict format like {"type": "tool"} which is not valid for
        providers like Anthropic that require a tool name when forcing tool use.
        """
        if tool_choice is None:
            return None

        if isinstance(tool_choice, str):
            return tool_choice

        if is_str_keyed_dict(tool_choice):
            tool_choice_type: Final = tool_choice.get("type")

            # If it has a function with name, it's standard OpenAI format - pass through
            if tool_choice.get("function") and require_attributes(
                tool_choice.get("function", {}), _SupportsGet, "get"
            ).get("name"):
                return tool_choice

            # Handle Cursor IDE dict formats without function name
            if tool_choice_type == "auto":
                return "auto"
            elif tool_choice_type == "none":
                return "none"
            elif tool_choice_type in ["required", "tool", "any"]:
                # "tool" without a specific function name means "use any tool"
                # which is equivalent to "required" in OpenAI format
                return "required"
            elif tool_choice_type == "function":
                function_name: Final = tool_choice.get("name")
                if function_name:
                    return {"type": "function", "function": {"name": function_name}}
                return "required"
            elif tool_choice_type == "custom":
                custom: Final = tool_choice.get("custom")
                custom_name = tool_choice.get("name") or (custom.get("name") if is_str_keyed_dict(custom) else None)
                if custom_name:
                    return {"type": "function", "function": {"name": custom_name}}
                return "required"

        # Return as-is for unknown formats
        return tool_choice

    @staticmethod
    def transform_tool_choice_for_responses_api_response(tool_choice: object) -> ResponsesAPIResponseToolChoice:
        if tool_choice is None:
            return "auto"
        try:
            return _RESPONSES_API_TOOL_CHOICE_ADAPTER.validate_python(tool_choice)
        except ValidationError:
            return LiteLLMCompletionResponsesConfig._chat_tool_choice_as_responses_api_tool_choice(tool_choice)

    _transform_tool_choice_for_responses_api_response = transform_tool_choice_for_responses_api_response

    @staticmethod
    def _chat_tool_choice_as_responses_api_tool_choice(tool_choice: object) -> ResponsesAPIResponseToolChoice:
        match tool_choice, LiteLLMCompletionResponsesConfig._transform_tool_choice(tool_choice):
            case {"type": "custom"}, {"function": {"name": str(custom_name)}}:
                return ToolChoiceCustomParam(type="custom", name=custom_name)
            case _, {"type": "function", "function": {"name": str(function_name)}}:
                return ToolChoiceFunctionParam(type="function", name=function_name)
            case _, normalized if normalized in ("none", "auto", "required"):
                return normalized
            case _, _:
                return "auto"

    @staticmethod
    def _should_drop_derived_web_search_options(model: str, custom_llm_provider: str | None) -> bool:
        """
        A Responses ``web_search`` built-in tool is derived into a ``web_search_options`` param.
        When the resolved provider/model does not support it (e.g. Bedrock Anthropic, where only
        Nova maps it to a nova_grounding systemTool), the derived param is dropped here instead of
        raising UnsupportedParamsError downstream. Providers that support it keep it untouched.

        Support is read from each provider's own ``get_supported_openai_params`` so this bridge
        stays provider-agnostic; an unmapped provider (``None``) is treated as "keep".
        """
        supported_params: Final[list[str] | None] = get_supported_openai_params(
            model=model, custom_llm_provider=custom_llm_provider
        )
        return supported_params is not None and "web_search_options" not in supported_params

    @staticmethod
    def _without_malformed_tool_flags_when_dropping_params(tools: ResponseTools, drop_params: object) -> ResponseTools:
        if litellm.drop_params is not True and normalize_drop_params(drop_params) is not True:
            return tools
        return [without_malformed_tool_flags(tool) for tool in tools or ()]

    @staticmethod
    def _without_unsupported_tool_search(
        tools: ResponseTools, model: str, custom_llm_provider: str | None
    ) -> ResponseTools:
        if not has_server_tool_search(tools):
            return tools
        if any(is_anthropic_tool_search_chat_tool(tool) for tool in tools or ()):
            return [tool for tool in tools or () if not is_server_tool_search_tool(tool)]
        if route_runs_tool_search(model, custom_llm_provider):
            return tools
        verbose_logger.warning(
            "Dropping Responses API tool of type 'tool_search': model '%s' (provider '%s') cannot run tool search "
            "on this route, so the target provider would reject or ignore it.",
            model,
            custom_llm_provider,
        )
        return [tool for tool in tools or () if not is_server_tool_search_tool(tool)]

    @staticmethod
    def _with_claude_equivalents_of_hosted_tools(
        tools: ResponseTools, model: str, custom_llm_provider: str | None, drop_params: object, base_model: object
    ) -> ResponseTools:
        if not any(tool.get("type") in _OPENAI_HOSTED_TOOL_TYPES_CLAUDE_RUNS for tool in tools or ()):
            return tools
        if not provider_builds_anthropic_request(model, custom_llm_provider):
            return tools
        return claude_tools_for_openai_hosted_tools(
            tools or (),
            drops_unsupported_params(drop_params),
            claude_computer_use_tool_type(model, base_model) if requests_openai_computer_use(tools) else None,
        )

    @staticmethod
    def _deferral_the_route_honors(
        tools: Sequence[ChatToolParam], callers_tools: ResponseTools, model: str, custom_llm_provider: str | None
    ) -> Sequence[ChatToolParam]:
        if not any("defer_loading" in tool for tool in tools):
            return tools
        if has_client_tool_search(callers_tools):
            return [LiteLLMCompletionResponsesConfig._without_deferral(tool) for tool in tools]
        if any(is_anthropic_tool_search_chat_tool(tool) for tool in tools):
            return tools
        if not has_server_tool_search(callers_tools) and provider_builds_anthropic_request(model, custom_llm_provider):
            return tools
        return [LiteLLMCompletionResponsesConfig._without_deferral(tool) for tool in tools]

    @staticmethod
    def _without_deferral(tool: ChatToolParam) -> ChatToolParam:
        if "defer_loading" not in tool:
            return tool
        return cast(  # cast-ok: a TypedDict minus one key has no typed construction, and only its deferral changes
            ChatToolParam, {key: value for key, value in tool.items() if key != "defer_loading"}
        )

    @staticmethod
    def _completion_bridges_back_to_responses_api(
        model: str,
        custom_llm_provider: str | None,
        tools: Sequence[ChatToolParam] | None,
        web_search_options: OpenAIWebSearchOptions | None,
        reasoning_effort: str | None,
        reasoning_summary: str | None,
        api_base: str | None,
    ) -> bool:
        """
        Whether ``litellm.completion`` will route this model back onto the Responses API.

        Delegates to the same check ``litellm.completion`` itself runs, asked with the params this
        transform is about to emit. A deployment's own ``model_info.mode`` pin is not passed here.
        """
        from litellm.main import responses_api_bridge_check

        try:
            model_info, _ = responses_api_bridge_check(
                model=model,
                custom_llm_provider=custom_llm_provider or "",
                web_search_options=web_search_options,
                tools=tools,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                api_base=api_base,
            )
        except Exception as e:  # noqa: BLE001  # a capability probe must never fail the request it probes for
            verbose_logger.debug("responses bridge: reasoning effort mode check failed: %s", e)
            return False
        return model_info.get("mode") == "responses"

    @staticmethod
    def _transform_reasoning_for_chat_completion(
        reasoning_param: Reasoning | str | None,
        model: str,
        custom_llm_provider: str | None,
        tools: Sequence[ChatToolParam] | None = None,
        web_search_options: OpenAIWebSearchOptions | None = None,
        api_base: str | None = None,
    ) -> ResponsesReasoningChatForm:
        """
        Split the Responses ``reasoning`` object into the params Chat Completions understands.

        ``reasoning_effort`` is a string enum there, so the object is never forwarded whole: a chat
        provider either rejects it or silently drops it, and dropping it turns reasoning off while
        still billing for the turn. ``summary`` has no chat equivalent, so it rides the
        ``reasoning_summary`` alias, which ``litellm.completion`` reassembles into ``{effort,
        summary}`` when it bridges the model back onto the Responses API or targets a chat provider
        whose config maps a summary ask (Gemini's thought summaries), and is sent to nothing else.
        """
        if not reasoning_param:
            return ResponsesReasoningChatForm(effort=None, summary=None)
        if isinstance(reasoning_param, str):
            return ResponsesReasoningChatForm(effort=reasoning_param, summary=None)

        effort: Final = reasoning_param.get("effort")
        summary: Final = reasoning_param.get("summary")
        if summary is None:
            return ResponsesReasoningChatForm(effort=effort, summary=None)

        bridges_back: Final = LiteLLMCompletionResponsesConfig._completion_bridges_back_to_responses_api(
            model=model,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            web_search_options=web_search_options,
            reasoning_effort=effort,
            reasoning_summary=summary,
            api_base=api_base,
        )
        forwards_summary: Final = bridges_back or (
            isinstance(effort, str) and chat_target_accepts_reasoning_summary(model, custom_llm_provider)
        )
        return ResponsesReasoningChatForm(effort=effort, summary=summary if forwards_summary else None)

    @staticmethod
    def transform_responses_api_request_to_chat_completion_request(
        model: str,
        input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        custom_llm_provider: str | None = None,
        stream: bool | None = None,
        extra_headers: Mapping[str, object] | None = None,
        drop_params: object = None,
        *,
        caller_input: str | ResponseInputParam | None = None,
        names_non_string_fields: bool = False,
        replays_claude_code_steps: bool = True,
        **kwargs,
    ) -> dict:
        """
        Transform a Responses API request into a Chat Completion request
        """
        request_kwargs: Final = _STR_KEY_DICT_ADAPTER.validate_python({**kwargs, "drop_params": drop_params})
        request_tools: Final = LiteLLMCompletionResponsesConfig._with_claude_equivalents_of_hosted_tools(
            LiteLLMCompletionResponsesConfig._without_unsupported_tool_search(
                LiteLLMCompletionResponsesConfig._without_malformed_tool_flags_when_dropping_params(
                    responses_api_request.get("tools") or [], drop_params
                ),
                model=model,
                custom_llm_provider=custom_llm_provider,
            ),
            model=model,
            custom_llm_provider=custom_llm_provider,
            drop_params=drop_params,
            base_model=routed_base_model(request_kwargs),
        )
        (
            converted_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(request_tools)
        tools: Final = LiteLLMCompletionResponsesConfig._deferral_the_route_honors(
            converted_tools, responses_api_request.get("tools"), model=model, custom_llm_provider=custom_llm_provider
        )

        if web_search_options is not None and LiteLLMCompletionResponsesConfig._should_drop_derived_web_search_options(
            model=model, custom_llm_provider=custom_llm_provider
        ):
            web_search_options = None

        response_format = None
        text_param: Final = responses_api_request.get("text")
        if text_param:
            response_format = LiteLLMCompletionResponsesConfig.transform_text_format_to_response_format(text_param)

        reasoning: Final = LiteLLMCompletionResponsesConfig._transform_reasoning_for_chat_completion(
            reasoning_param=responses_api_request.get("reasoning"),
            model=model,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            web_search_options=web_search_options,
            api_base=kwargs.get("api_base"),
        )

        context_management: Final = responses_api_request.get("context_management")
        keeps_item_marks: Final = _target_keeps_item_marks(
            model,
            custom_llm_provider,
            drops_unsupported_params(request_kwargs.get("drop_params")),
            routed_model_info(request_kwargs.get("model_info")),
        )
        request_input: Final = with_compaction_items_as_params(input)
        builds_anthropic_request: Final = chat_config_builds_anthropic_request(
            _resolved_chat_config(model, custom_llm_provider)
        )
        replayed_claude_tool_calls: Final = claude_tool_calls_to_replay(builds_anthropic_request, request_tools) - (
            frozenset() if replays_claude_code_steps else frozenset({"code_interpreter_call"})
        )
        native_compaction: Final = _replays_compaction_block(
            request_input, context_management
        ) and provider_takes_compaction_blocks(model, custom_llm_provider)
        numbered_input: Final = request_input if caller_input is None else caller_input
        input_messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=request_input,
            responses_api_request=responses_api_request,
            replay_reasoning=True,
            item_cache_control=keeps_item_marks,
            tool_call_provider_fields=not embeds_thought_signature_in_tool_call_id(request_kwargs),
            native_compaction=native_compaction,
            only_since_compaction=not native_compaction,
            replay_tool_search=holds_tool_search_items(request_input)
            and request_runs_tool_search(request_tools or (), model, custom_llm_provider),
            caller_input=numbered_input,
            route_fills_empty_user_turns=partial(
                target_fills_empty_user_turns, model, custom_llm_provider, routed_base_model(request_kwargs)
            ),
            keep_tool_references=builds_anthropic_request,
            replayed_claude_tool_calls=replayed_claude_tool_calls,
            target_binds_thinking_blocks=target_binds_thinking_blocks(model, custom_llm_provider),
            target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step=target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step(
                model, custom_llm_provider
            ),
            target_writes_thinking_blocks_apart=target_writes_thinking_blocks_apart(model, custom_llm_provider),
        )
        converted_messages: Final = (
            input_messages
            if responses_api_request.get("previous_response_id")
            else with_unpaired_tool_outputs_as_user_turns(input_messages)
        )
        malformed_field_error: Final = (
            _first_invalid_input_type(
                _indexed_non_string_item_fields(
                    numbered_input,
                    _input_to_read(request_input, not native_compaction, native_compaction),
                    partial(
                        LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message,
                        replay_reasoning=True,
                        native_compaction=native_compaction,
                    ),
                )
            )
            if names_non_string_fields
            and isinstance(numbered_input, list)
            and any(map(_carries_non_string_field, converted_messages))
            and provider_builds_anthropic_request(model, custom_llm_provider)
            else None
        )
        if malformed_field_error is not None:
            raise malformed_field_error
        unrunnable_computer_call: Final = first_unrunnable_computer_call(
            _input_to_read(request_input, not native_compaction, native_compaction)
        )
        if (
            unrunnable_computer_call is not None
            and "computer_call" in replayed_claude_tool_calls
            and not drops_unsupported_params(request_kwargs.get("drop_params"))
        ):
            raise unrunnable_computer_call
        reads_gemini_slices: Final = target_reads_gemini_slices(model, custom_llm_provider, request_kwargs)
        bridged_messages: Final = [
            *(converted_messages if reads_gemini_slices else map(message_without_gemini_slices, converted_messages)),
            *empty_user_turn_for_model_turn_end(
                input[-1] if isinstance(input, list) and input else None,
                converted_messages,
                model,
                custom_llm_provider,
                request_kwargs,
            ),
        ]

        litellm_completion_request: dict[str, object] = {
            "messages": (
                list(
                    _request_messages_for_cache_points(
                        bridged_messages,
                        _item_mark_rules(model, custom_llm_provider, tools, request_kwargs),
                    )
                )
                if keeps_item_marks
                else bridged_messages
            ),
            "model": model,
            "tool_choice": LiteLLMCompletionResponsesConfig._chat_tool_choice(
                responses_api_request.get("tool_choice"), request_tools
            ),
            "tools": tools,
            "top_p": responses_api_request.get("top_p"),
            "user": responses_api_request.get("user"),
            "temperature": responses_api_request.get("temperature"),
            "parallel_tool_calls": responses_api_request.get("parallel_tool_calls"),
            "max_tokens": responses_api_request.get("max_output_tokens"),
            "stream": stream,
            "metadata": kwargs.get("metadata"),
            "service_tier": responses_api_request.get("service_tier"),
            "safety_identifier": responses_api_request.get("safety_identifier"),
            "web_search_options": web_search_options,
            "response_format": response_format,
            "reasoning_effort": reasoning.effort,
            "reasoning_summary": reasoning.summary,
            "context_management": context_management,
            "container": _claude_container_to_reuse(
                responses_api_request.get("tools"),
                request_input,
                model,
                custom_llm_provider,
                drops_unsupported_params(request_kwargs.get("drop_params")),
            ),
            # litellm specific params
            "custom_llm_provider": custom_llm_provider,
            "extra_headers": extra_headers,
        }
        if not tools:
            litellm_completion_request.pop("tool_choice", None)
            litellm_completion_request.pop("tools", None)
            litellm_completion_request.pop("parallel_tool_calls", None)

        # Responses API `Completed` events require usage, we pass `stream_options` to litellm.completion to include usage
        if stream is True:
            stream_options: Final = {
                "include_usage": True,
            }
            litellm_completion_request["stream_options"] = stream_options
            litellm_logging_obj: Final[LiteLLMLoggingObj | None] = kwargs.get("litellm_logging_obj")
            if litellm_logging_obj:
                litellm_logging_obj.stream_options = stream_options

        # only pass non-None values
        litellm_completion_request = {k: v for k, v in litellm_completion_request.items() if v is not None}
        return litellm_completion_request

    @staticmethod
    def transform_responses_api_input_to_messages(
        input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams | dict,
        replay_reasoning: bool = False,
        item_cache_control: bool = False,
        tool_call_provider_fields: bool = False,
        native_compaction: bool = False,
        only_since_compaction: bool = False,
        replay_tool_search: bool = False,
        caller_input: str | ResponseInputParam | None = None,
        member_name: Callable[[str, str], str] = chat_member_name,
        tool_names: SentToolNames | None = None,
        route_fills_empty_user_turns: Callable[[], bool] | None = None,
        keep_tool_references: bool = False,
        replayed_claude_tool_calls: frozenset[ClaudeHostedToolCall] = frozenset(),
        use_tool_call_cache: bool = True,
        request_has_remote_mcp: bool | None = None,
        hosted_tool_calls_as_text: bool = False,
        target_binds_thinking_blocks: bool = False,
        target_writes_thinking_blocks_apart: bool = False,
        target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step: bool = False,
    ) -> list[
        AllMessageValues
        | GenericChatCompletionMessage
        | ChatCompletionMessageToolCall
        | ChatCompletionResponseMessage
        | Message
    ]:
        """
        Transform a Responses API input into a list of messages

        ``replay_reasoning`` belongs to callers whose messages are about to be
        sent to a model: prior-turn ``reasoning`` items are then rebuilt as
        assistant ``reasoning_content`` and signed ``thinking_blocks`` so the
        provider gets its own chain-of-thought back instead of reading it as
        visible text. ``item_cache_control`` belongs to the same callers, when
        the target keeps an input item's ``cache_control`` on the message, and
        ``tool_call_provider_fields`` when the target reads a function call's
        thought signature from ``provider_specific_fields`` instead of its id.

        Callers that only inspect the messages (token counting, rate limiting,
        guardrail scanning) leave both off, because they need every piece of text
        in the request to stay readable as message ``content``, with no item mark
        a strict message schema could refuse.

        ``native_compaction`` belongs to callers whose target builds an
        Anthropic request that also asks for compaction in
        ``context_management``: a ``compaction`` item then goes back as the
        provider's own compaction block, which Anthropic rejects without that
        compaction strategy. Everyone else reads its summary as a user message.

        ``only_since_compaction`` belongs to callers that send, count, or
        rebuild what the model reads: the items before the newest
        ``compaction`` item are dropped, keeping system and developer
        messages, the way Anthropic ignores content before a compaction block.
        Guardrail scans leave it off because they write rewrites back by input
        item position.

        ``replay_tool_search`` belongs to callers building history for a target
        that builds an Anthropic request: a Claude ``tool_search_call`` and its
        ``tool_search_output`` then go back as the search Claude ran. Everyone
        else drops both items.

        ``replayed_claude_tool_calls`` belongs to the same callers and names the
        hosted tool items Claude gets back, each only when the request declares
        the matching Claude tool: a ``computer_call`` as Claude's computer tool
        call, and a ``code_interpreter_call`` as text Claude reads. Other such
        items are dropped, and when ``replay_reasoning`` is on, the screenshot a
        dropped ``computer_call`` got back reaches the model as a user turn.

        ``hosted_tool_calls_as_text`` belongs to guardrail scans: a dropped
        ``computer_call`` or ``code_interpreter_call`` then comes back as an
        assistant message whose text parts are the text the item carries, in
        the order ``hosted_tool_call_text_paths`` lists it.

        ``use_tool_call_cache`` off keeps a tool output from gaining the
        assistant tool call this process cached for it. Guardrail write-back
        turns it off to convert one output alone when an earlier input item
        already carries that call, so the output reads as it does in the whole
        request.
        """
        messages: list[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
            | Message
        ] = []
        if responses_api_request.get("instructions"):
            messages.append(
                LiteLLMCompletionResponsesConfig.transform_instructions_to_system_message(
                    responses_api_request.get("instructions")
                )
            )

        input_items: Final = (
            cast(ResponseInputParam, [input])  # cast-ok: the bridge accepts single objects absent from SDK list types
            if isinstance(input, dict)
            else input
        )
        dumped_input: Final = with_compaction_items_as_params(input_items)
        since_compaction: Final = _input_to_read(dumped_input, only_since_compaction, native_compaction)
        read_input: Final = since_compaction
        sent_input: Final = _without_item_keys(
            read_input, _dropped_item_keys(item_cache_control, tool_call_provider_fields)
        )
        request_tools: Final = LiteLLMCompletionResponsesConfig.request_tools(responses_api_request)
        names: Final = (
            tool_names
            if tool_names is not None
            else LiteLLMCompletionResponsesConfig.sent_tool_names(request_tools, member_name)
        )
        convert_input: Final = partial(
            LiteLLMCompletionResponsesConfig._transform_response_input_param_to_chat_completion_message,
            replay_reasoning=replay_reasoning,
            native_compaction=native_compaction,
            self_named_namespace_members=names.self_named_namespace_members,
            member_chat_names=names.member_chat_names,
            member_name=member_name,
            keep_tool_references=keep_tool_references,
            use_tool_call_cache=use_tool_call_cache,
            request_has_remote_mcp=(
                any(tool.get("type") == "mcp" for tool in request_tools or ())
                if request_has_remote_mcp is None
                else request_has_remote_mcp
            ),
            replayed_claude_tool_calls=replayed_claude_tool_calls,
            hosted_tool_calls_as_text=hosted_tool_calls_as_text,
            target_binds_thinking_blocks=target_binds_thinking_blocks,
            target_writes_thinking_blocks_apart=target_writes_thinking_blocks_apart,
            target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step=target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step,
        )
        try:
            converted: Final = (
                converted_with_tool_searches_replayed(sent_input, convert_input)
                if replay_tool_search
                else convert_input(sent_input)
            )
        except TypeError as error:
            call_id_error: Final = _unhashable_tool_output_call_id_error(
                dumped_input if caller_input is None else caller_input,
                read_input,
                error,
                partial(_converts_before, convert_input, sent_input),
            )
            if call_id_error is None:
                raise
            raise call_id_error from error
        except _InvalidWebSearchCall as error:
            raise (
                _first_invalid_web_search_call(dumped_input if caller_input is None else caller_input, read_input)
                or error
            ) from error
        messages.extend(
            _with_outputs_as_user_turns(converted, _computer_call_output_ids(read_input))
            if replay_reasoning and "computer_call" not in replayed_claude_tool_calls
            else converted
        )
        if route_fills_empty_user_turns is not None:
            messages.extend(
                restored_empty_user_turn(sent_input, messages, item_cache_control, route_fills_empty_user_turns)
            )

        return messages

    @staticmethod
    def _without_tool_search_uses_off_anthropic(
        messages: Sequence[SessionMessage], route: CompletionRoute
    ) -> tuple[SessionMessage, ...]:
        if provider_builds_anthropic_request(route.model, route.custom_llm_provider):
            return tuple(messages)
        search_call_ids: Final = tool_search_call_ids(messages)
        return tuple(
            kept
            for message in messages
            if (kept := _without_stored_tool_search_uses(message, search_call_ids)) is not None
        )

    @staticmethod
    def _with_compaction_blocks_the_route_takes(
        messages: Sequence[SessionMessage], route: CompletionRoute, context_management: object
    ) -> tuple[SessionMessage, ...]:
        if not any(_stored_compaction_summary(message) is not None for message in messages):
            return tuple(messages)
        if requests_compaction(context_management) and provider_takes_compaction_blocks(
            route.model, route.custom_llm_provider
        ):
            return tuple(messages)
        return tuple(chain.from_iterable(map(_with_stored_compaction_as_summary, messages)))

    @staticmethod
    async def async_responses_api_session_handler(
        previous_response_id: str,
        litellm_completion_request: dict,
        instructions: str | None,
        session_lookup: Callable[[str], Awaitable[ChatCompletionSession]] | None = None,
        request_kwargs: Mapping[str, object] = MappingProxyType({}),
        previous_response_client_ids: tuple[str, ...] = (),
        input_replaces_history: bool = False,
        stored_turns: StoredTurns | None = None,
        request_input: str | ResponseInputParam | None = None,
        reuses_claude_container: bool = False,
        replays_claude_code_steps: bool = True,
    ) -> dict[str, object]:
        """
        Async hook to get the chain of previous input and output pairs and return a list of Chat Completion messages
        """
        request_fields: Final = _STR_KEY_DICT_ADAPTER.validate_python(litellm_completion_request)
        requested_provider: Final = request_fields.get("custom_llm_provider")
        model: Final = str(request_fields.get("model") or "")
        provider: Final = requested_provider if isinstance(requested_provider, str) else None
        keeps_item_marks: Final = _target_keeps_item_marks(
            model,
            provider,
            drops_unsupported_params(request_kwargs.get("drop_params")),
            routed_model_info(request_kwargs.get("model_info")),
        )
        route_fills_empty_user_turns: Final = partial(
            target_fills_empty_user_turns, model, provider, routed_base_model(request_kwargs)
        )
        builds_anthropic_request: Final = chat_config_builds_anthropic_request(_resolved_chat_config(model, provider))
        lookup: Final = session_lookup or partial(
            ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id,
            item_cache_control=keeps_item_marks,
            client_response_ids=previous_response_client_ids,
            tool_call_provider_fields=not embeds_thought_signature_in_tool_call_id(request_kwargs),
            stored_turns=stored_turns,
            empty_user_turn_text=(
                None
                if request_input is None or not target_refuses_blank_text(model, provider)
                else empty_user_turn_replay_text(request_kwargs.get("user_continue_message"))
            ),
            keep_tool_references=builds_anthropic_request,
            replayed_claude_tool_calls=claude_tool_calls_to_replay(
                builds_anthropic_request, request_fields.get("tools")
            )
            - (frozenset() if replays_claude_code_steps else frozenset({"code_interpreter_call"})),
        )
        chat_completion_session: Final = (
            await lookup(previous_response_id)
            if previous_response_id
            else ChatCompletionSession(messages=[], litellm_session_id=None)
        )
        input_stands_alone: Final = input_replaces_history or holds_an_earlier_reply(request_input)
        replays_redacted_turns: Final = bool(chat_completion_session.get("replays_redacted_turns"))
        resent_over_redacted_turns: Final = replays_redacted_turns and _resends_the_conversation(
            request_input, chat_completion_session.get("replayed_replies", 0)
        )
        if (
            previous_response_id
            and replays_redacted_turns
            and not (input_replaces_history or resent_over_redacted_turns)
        ):
            raise _redacted_history_error(previous_response_client_ids or (previous_response_id,), model, provider)
        _messages: Final = litellm_completion_request.get("messages") or []
        route: Final = CompletionRoute(model=model, custom_llm_provider=provider)
        session_history: Final = _history_for_slices(
            chat_completion_session.get("messages") or [],
            target_reads_gemini_slices(model, provider, request_kwargs),
        )
        if previous_response_id and not session_history and not input_stands_alone:
            raise previous_response_not_found(previous_response_client_ids or (previous_response_id,), model, provider)
        stored_messages: Final = LiteLLMCompletionResponsesConfig._with_compaction_blocks_the_route_takes(
            _instruction_messages(session_history)
            if input_replaces_history or resent_over_redacted_turns
            else session_history,
            route,
            request_fields.get("context_management"),
        )
        replayed_messages: Final = (
            LiteLLMCompletionResponsesConfig._without_tool_search_uses_off_anthropic(stored_messages, route)
            if any(_holds_stored_tool_search(message) for message in stored_messages)
            else stored_messages
        )
        instructions_end: Final = 1 if instructions else 0
        carried_instructions: Final = None if instructions else chat_completion_session.get("instructions")
        leading_system_messages: Final = (
            [LiteLLMCompletionResponsesConfig.transform_instructions_to_system_message(carried_instructions)]
            if carried_instructions
            else _messages[:instructions_end]
        )

        original_new_messages: Final = _OBJECT_LIST_ADAPTER.validate_python(_messages)

        new_messages: Final = (
            with_stored_calls_the_input_answers(_messages[instructions_end:], session_history)
            if input_replaces_history
            else _messages[instructions_end:]
        )
        request_tools: Final = _OBJECT_LIST_ADAPTER.validate_python(request_fields.get("tools") or [])
        mark_rules: Final = _item_mark_rules(model, provider, request_tools, request_kwargs)
        messages_before_restore: Final = _OBJECT_LIST_ADAPTER.validate_python(
            (*leading_system_messages, *replayed_messages, *new_messages)
        )
        restored_turn: Final = (
            ()
            if request_input is None
            else restored_empty_user_turn(
                request_input,
                messages_before_restore,
                keeps_item_marks,
                route_fills_empty_user_turns,
            )
        )
        request_messages: Final = (*new_messages, *restored_turn)
        marked_request_messages: Final = (
            _request_messages_for_cache_points(request_messages, mark_rules) if keeps_item_marks else request_messages
        )
        session_messages: Final = (
            _replayed_messages_for_cache_points(
                replayed_messages, (*_messages[:instructions_end], *marked_request_messages), mark_rules
            )
            if keeps_item_marks
            else replayed_messages
        )
        combined_messages = [*leading_system_messages, *session_messages, *marked_request_messages]

        combined_messages = list(
            with_unpaired_tool_outputs_as_user_turns(
                LiteLLMCompletionResponsesConfig._ensure_tool_results_have_corresponding_tool_calls(
                    messages=combined_messages, tools=request_tools
                )
            )
        )

        # Safety check: Ensure we don't end up with empty messages
        # This can happen when using previous_response_id without a database (e.g., in tests)
        # and session messages are empty but new input messages exist
        if not combined_messages:
            # If we end up with empty messages, try to restore from original inputs
            if original_new_messages:
                # If we had new input messages but they got filtered out,
                # restore them (better to have messages than empty list)
                # This can happen when tool_call_id is empty and can't be recovered
                combined_messages = original_new_messages
            elif session_messages:
                # If we had session messages but they got filtered out,
                # restore them
                combined_messages = list(session_messages)
            else:
                # Both are empty - this likely means function_call_output had empty/invalid call_id
                # Provide a helpful error message
                raise litellm.BadRequestError(
                    message=(
                        f"Unable to create messages for completion request. "
                        f"This can happen when: "
                        f"1) Using previous_response_id without a session database, AND "
                        f"2) Input contains only function_call_output with empty or invalid call_id. "
                        f"Please ensure function_call_output has a valid call_id from a previous response. "
                        f"Original request: previous_response_id={previous_response_id}"
                    ),
                    model=model,
                    llm_provider=provider or "",
                )

        litellm_completion_request["messages"] = combined_messages
        history_container: Final = (
            latest_claude_container(session_history)
            if builds_anthropic_request and request_fields.get("container") is None and reuses_claude_container
            else None
        )
        chain_session: Final = chat_completion_session.get("litellm_session_id")
        litellm_completion_request["litellm_trace_id"] = chain_session
        chain_session_metadata: Final[Mapping[str, object]] = (
            _chain_session_metadata(chain_session, request_kwargs)
            if chain_session and litellm.request_correlation_in_logs
            else MappingProxyType({})
        )
        replayed_path: Final = chat_completion_session.get("previous_response_ids")
        path_metadata: Final[Mapping[str, object]] = (
            previous_response_ids_metadata(replayed_path, {**request_kwargs, **chain_session_metadata})
            if replayed_path is not None
            else MappingProxyType({})
        )
        return {
            **litellm_completion_request,
            **({} if history_container is None else {"container": history_container}),
            **chain_session_metadata,
            **path_metadata,
        }

    @staticmethod
    def _transform_response_input_param_to_chat_completion_message(
        input: str | ResponseInputParam,
        replay_reasoning: bool = False,
        native_compaction: bool = False,
        self_named_namespace_members: Container[str] = frozenset(),
        member_chat_names: Mapping[str, str] = MappingProxyType({}),
        member_name: Callable[[str, str], str] = chat_member_name,
        keep_tool_references: bool = False,
        use_tool_call_cache: bool = True,
        request_has_remote_mcp: bool = False,
        replayed_claude_tool_calls: frozenset[ClaudeHostedToolCall] = frozenset(),
        hosted_tool_calls_as_text: bool = False,
        target_binds_thinking_blocks: bool = False,
        target_writes_thinking_blocks_apart: bool = False,
        target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step: bool = False,
    ) -> list[
        AllMessageValues | GenericChatCompletionMessage | ChatCompletionMessageToolCall | ChatCompletionResponseMessage
    ]:
        """
        Transform a ResponseInputParam into a Chat Completion message

        See ``transform_responses_api_input_to_messages`` for what
        ``replay_reasoning`` means.

        ``request_has_remote_mcp`` is on when the request offers a remote MCP
        tool. Claude returns no item for a remote MCP step, so the thinking
        blocks it wrote on both sides of that step arrive in one reasoning item
        and every turn is read as one that may hold such a step.

        ``target_binds_thinking_blocks`` is on for a model that binds thinking
        blocks to their history. It writes several blocks in a row with no step
        between them and rejects a turn resent without any of them, so its own
        turns keep every block. A turn an older Claude model wrote is still read
        as one that may hold a remote MCP step, except for a reasoning item of
        an answer that is only text. That item is replayed the same with or without a
        remote MCP tool, since this model also rejects a block it did not see on
        an earlier turn of the same chat.

        ``target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step`` is on
        for Anthropic direct and Vertex AI. There an answer is only text when
        its turn has no tool step of any kind. Elsewhere it is one that does
        not end in a client tool call.

        ``target_writes_thinking_blocks_apart`` is on for a Claude model that
        does not bind thinking blocks. It never writes two of them in a row, so
        a reasoning item holding several unmarked blocks ahead of text and a
        client tool call was saved before blocks recorded their place, with
        text between them. That item keeps only its newest block, since Claude
        rejects the blocks side by side. It is also on for a name that hides a
        model that does bind them, such as an inference profile ARN, so an item
        with a narration block, which only those models write, keeps every block.
        """
        messages: list[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
        ] = []

        if isinstance(input, str):
            messages.append(ChatCompletionUserMessage(role="user", content=input))
        elif isinstance(input, list):
            existing_tool_call_ids: Final[set[str]] = set()
            late_hosted_tool_results: Final = _late_hosted_tool_results_by_search_id(input)
            input_items: Final = _without_superseded_hosted_searches(
                _without_paused_turn_thinking(input), late_hosted_tool_results
            )
            turns: Final = tuple(accumulate(int(_starts_a_turn(item)) for item in input_items))
            turns_with_an_unreplayed_tool_step: Final = (
                frozenset[int]()
                if not replay_reasoning
                else frozenset(turns)
                if request_has_remote_mcp and not target_binds_thinking_blocks
                else _turns_with_an_unreplayed_tool_step(turns, input_items, replayed_claude_tool_calls)
            )
            dropped_hosted_tool_calls: Final = _CLAUDE_HOSTED_TOOL_CALL_ITEM_TYPES - replayed_claude_tool_calls
            reasoning_items_before_text_and_a_client_tool_call: Final = (
                _reasoning_items_before_text_and_a_client_tool_call(input_items)
                if replay_reasoning and target_writes_thinking_blocks_apart
                else frozenset[int]()
            )
            reasoning_items_of_a_text_only_answer: Final = (
                _reasoning_items_of_a_text_only_answer(
                    input_items,
                    no_tool_step_in_its_turn=target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step,
                )
                if replay_reasoning and request_has_remote_mcp and target_binds_thinking_blocks
                else frozenset[int]()
            )
            for index, (turn, _input) in enumerate(zip(turns, input_items, strict=True)):
                chat_completion_messages = (
                    _unreplayed_hosted_tool_call_messages(_input, hosted_tool_calls_as_text)
                    if _input.get("type") in dropped_hosted_tool_calls
                    else LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
                        input_item=_input,
                        late_hosted_tool_results=late_hosted_tool_results,
                        replay_reasoning=replay_reasoning,
                        native_compaction=native_compaction,
                        self_named_namespace_members=self_named_namespace_members,
                        member_chat_names=member_chat_names,
                        member_name=member_name,
                        keep_tool_references=keep_tool_references,
                        use_tool_call_cache=use_tool_call_cache,
                    )
                )

                sits_in_a_turn_with_an_unreplayed_tool_step = turn in turns_with_an_unreplayed_tool_step and (
                    _input.get("type") == "reasoning" or _is_unreplayed_tool_step(_input, replayed_claude_tool_calls)
                )
                holds_blocks_of_unknown_place = (
                    index in reasoning_items_before_text_and_a_client_tool_call
                    and _are_side_by_side_thinking_blocks_of_unknown_place(chat_completion_messages)
                )
                may_surround_an_unreplayed_remote_mcp_step = (
                    replay_reasoning
                    and request_has_remote_mcp
                    and target_binds_thinking_blocks
                    and _input.get("type") == "reasoning"
                    and index not in reasoning_items_of_a_text_only_answer
                    and _are_written_by_a_model_that_does_not_bind_them(chat_completion_messages)
                )
                if (
                    sits_in_a_turn_with_an_unreplayed_tool_step
                    or holds_blocks_of_unknown_place
                    or may_surround_an_unreplayed_remote_mcp_step
                ):
                    reasoning_run_start = _trailing_reasoning_run_start(messages)
                    messages[reasoning_run_start:] = _with_only_the_newest_thinking_block_per_step(
                        (*messages[reasoning_run_start:], *chat_completion_messages)
                    )
                    continue

                if _input.get("type") in dropped_hosted_tool_calls:
                    messages.extend(chat_completion_messages)
                    continue

                if LiteLLMCompletionResponsesConfig._is_input_item_function_call(input_item=_input):
                    call_id_raw = _input.get("call_id") or _input.get("id") or ""
                    if call_id_raw:
                        existing_tool_call_ids.add(str(call_id_raw))

                    #########################################################
                    # Merge consecutive function_call items into a single assistant
                    # message. Anthropic requires that all tool_use blocks appear in
                    # ONE assistant message immediately followed by the tool_result
                    # blocks. Without this merging, each function_call creates its own
                    # assistant message, producing back-to-back assistant messages that
                    # Anthropic rejects with "tool_use ids were found without
                    # tool_result blocks immediately after".
                    #########################################################
                    if messages:
                        last_msg = messages[-1]
                        last_role = (
                            last_msg.get("role") if isinstance(last_msg, dict) else getattr(last_msg, "role", None)
                        )
                        if last_role == "assistant":
                            for new_msg in chat_completion_messages:
                                new_role = (
                                    new_msg.get("role") if isinstance(new_msg, dict) else getattr(new_msg, "role", None)
                                )
                                if new_role == "assistant":
                                    _raw_tcs = (
                                        new_msg.get("tool_calls")
                                        if isinstance(new_msg, dict)
                                        else getattr(new_msg, "tool_calls", None)
                                    )
                                    new_tcs: list = _raw_tcs if isinstance(_raw_tcs, list) else []
                                    for tc in new_tcs:
                                        LiteLLMCompletionResponsesConfig._add_tool_call_to_assistant(last_msg, tc)
                            continue

                #########################################################
                # If Input Item is a Tool Call Output, add it to the tool_call_output_messages list
                # preserving the ordering of tool call outputs. Some models require the tool
                # result to immediately follow the assistant tool call.
                #########################################################
                if LiteLLMCompletionResponsesConfig._is_input_item_tool_call_output(input_item=_input):
                    if not chat_completion_messages:
                        continue

                    deduped_in_place: list[
                        AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage
                    ] = []
                    for m in chat_completion_messages:
                        role = ""
                        if isinstance(m, dict):
                            role = str(m.get("role") or "")
                        else:
                            role = str(getattr(m, "role", "") or "")

                        # Drop assistant tool_calls wrappers if we already have this call_id
                        if role == "assistant":
                            tool_calls: object = (
                                m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
                            )
                            call_id = ""
                            if (
                                isinstance(tool_calls, Sequence)
                                and not isinstance(tool_calls, (str, bytes))
                                and len(tool_calls) > 0
                            ):
                                first_call = tool_calls[0]
                                call_id_raw = (
                                    first_call.get("id")
                                    if isinstance(first_call, dict)
                                    else getattr(first_call, "id", None)
                                )
                                if call_id_raw:
                                    call_id = str(call_id_raw)
                            if call_id and call_id in existing_tool_call_ids:
                                continue
                            if call_id:
                                existing_tool_call_ids.add(call_id)

                        deduped_in_place.append(m)

                    messages.extend(deduped_in_place)
                    continue

                merged_assistant = LiteLLMCompletionResponsesConfig._merged_trailing_assistant_message(
                    messages=messages,
                    chat_completion_messages=chat_completion_messages,
                    hosted_search=_input.get("type") == "web_search_call",
                )
                if merged_assistant is not None:
                    messages[-1] = merged_assistant
                    continue

                messages.extend(chat_completion_messages)
        if not replay_reasoning:
            return messages
        return LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(messages)

    @staticmethod
    def _reasoning_only_assistant_message(
        reasoning_text: str | None,
        thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
    ) -> ChatCompletionResponseMessage:
        """
        Build the assistant message that carries a prior turn's reasoning and
        nothing else, so a reasoning item never reaches the provider as visible
        assistant ``content``.
        """
        message: Final = ChatCompletionResponseMessage(role="assistant", content=None)
        if reasoning_text:
            message["reasoning_content"] = reasoning_text
        if thinking_blocks:
            message["thinking_blocks"] = list(thinking_blocks)
        return message

    @staticmethod
    def _merge_reasoning_only_assistant_messages(
        messages: list[  # mutable-ok: input sequence
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
        ],
    ) -> list[  # mutable-ok: fresh merged list
        AllMessageValues | GenericChatCompletionMessage | ChatCompletionMessageToolCall | ChatCompletionResponseMessage
    ]:
        """
        Responses API emits prior-turn reasoning as its own ``reasoning`` input
        item, which becomes a standalone assistant message with
        ``content=None`` + ``reasoning_content``. Chat-completions providers
        (e.g. DeepSeek V4, Kimi K2.6) expect the chain-of-thought on the
        assistant message that carries the answer or tool calls. This pass
        merges standalone reasoning-only assistant messages into the
        immediately following assistant message.

        Signed ``thinking_blocks`` decoded from ``encrypted_content`` travel the
        same way. A message that only calls client tools, with or without plain
        text, keeps every block in order, since Claude binds each block to the
        one before it and rejects a replay with a block missing from the middle
        of the run. A plain text answer keeps only blocks whose place is known:
        all of them when their text offsets place them, else the first one that
        follows its own text item, else the first one written before any text, and
        none when several carry no marks, since its text parts arrive joined
        and nothing then records whether Claude wrote text before them. Any other
        assistant message keeps only the newest one, including
        a reasoning message that hosted search text was merged onto. A reasoning item does not
        record where each block sat between the turn's server tool steps and
        text, and Claude rejects a latest assistant message whose thinking
        blocks sit side by side when it wrote them apart. A message carrying
        Claude's own server tool calls (a tool search) keeps every block when it
        has at most one more block than tool steps, since the Anthropic prompt
        factory puts each one back ahead of its tool step and any extra ones
        side by side before the text.

        If the reasoning item is not followed by an assistant message (e.g. a
        stateless chain replays ``reasoning`` + ``user``), the standalone
        reasoning message is preserved so the reasoning is still passed back,
        with the first block written before any text. After a plain text answer
        it keeps its first block only when that one follows the text item, and
        after any other answer only the newest. Only one block goes back at
        each of these places, since the silent server tool steps Claude wrote
        between two blocks are not recorded either.
        """

        def _role(msg: object) -> str:
            if isinstance(msg, dict):
                return str(msg.get("role") or "")
            return str(getattr(msg, "role", "") or "")

        def _reasoning_text(msg: object) -> str | None:
            if isinstance(msg, dict):
                value = msg.get("reasoning_content")  # rebind-ok: branch lookup
            else:
                value = getattr(msg, "reasoning_content", None)  # rebind-ok: branch lookup
            return value if isinstance(value, str) and value else None

        def _thinking_blocks(
            msg: object,
        ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...] | None:
            if isinstance(msg, dict):
                value = msg.get("thinking_blocks")  # rebind-ok: branch lookup
            else:
                value = getattr(msg, "thinking_blocks", None)  # rebind-ok: branch lookup
            return tuple(value) if isinstance(value, list) and value else None

        def _content(msg: object) -> object | None:
            if isinstance(msg, dict):
                return msg.get("content")
            return getattr(msg, "content", None)

        def _tool_calls(msg: object) -> object | None:
            if isinstance(msg, dict):
                return msg.get("tool_calls")
            return getattr(msg, "tool_calls", None)

        def _server_tool_steps(msg: object) -> int:
            if not isinstance(_content(msg), (str, type(None))):
                return 0
            listed: Final = frozenset(
                call_id
                for call_id in map(
                    str, (message_field(tool_call, "id") or "" for tool_call in parts_of(_tool_calls(msg)))
                )
                if call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX)
            )
            replayed_steps: Final = (
                frozenset(call.id for call in anthropic_server_tool_calls(msg))
                if _content(msg) is None
                else frozenset()
            )
            return len(listed | replayed_steps)

        def _call_ids(msg: object) -> tuple[str, ...]:
            return tuple(str(message_field(tool_call, "id") or "") for tool_call in parts_of(_tool_calls(msg)))

        def _has_only_plain_text(msg: object) -> bool:
            content: Final = _content(msg)
            texts: Final = (
                (content,)
                if isinstance(content, (str, type(None)))
                else tuple(
                    message_field(part, "text") if message_field(part, "type") == "text" else None
                    for part in parts_of(content)
                )
            )
            return (content is None or all(isinstance(text, str) for text in texts)) and not any(
                isinstance(text, str) and text.startswith(_HOSTED_WEB_SEARCH_TEXT_PREFIX) for text in texts
            )

        def _calls_only_client_tools(msg: object) -> bool:
            call_ids: Final = _call_ids(msg)
            return (
                bool(call_ids)
                and not any(call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX) for call_id in call_ids)
                and _has_only_plain_text(msg)
            )

        def _answers_in_plain_text(msg: object) -> bool:
            return (
                _role(msg) == "assistant"
                and not _call_ids(msg)
                and _has_only_plain_text(msg)
                and not carries_anthropic_server_state(msg)
            )

        def _written_after_text(block: object) -> bool:
            return message_field(block, "text_offset") is not None

        def _opening_blocks(
            blocks: tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...],
        ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
            return tuple(takewhile(lambda block: not _written_after_text(block), blocks))

        def _kept_on_text_answer(
            msg: object,
            blocks: tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...],
            follows_its_text: bool,
        ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
            if text_split_at_thinking_blocks(_content(msg), blocks) is not None:
                return blocks
            if follows_its_text and _written_after_text(blocks[0]):
                return blocks[:1]
            if any(map(_written_after_text, blocks)):
                return _opening_blocks(blocks)[:1]
            return blocks if len(blocks) <= 1 else ()

        def _kept_blocks(
            msg: object,
            blocks: tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...],
            continues_into_client_tool_calls: bool,
            follows_its_text: bool,
        ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
            if continues_into_client_tool_calls or _calls_only_client_tools(msg):
                return blocks
            if blocks and _answers_in_plain_text(msg):
                return _kept_on_text_answer(msg, blocks, follows_its_text)
            if len(blocks) <= _server_tool_steps(msg) + 1:
                return blocks
            return blocks[-1:]

        def _opens_after_text(
            blocks: tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...],
        ) -> bool:
            return bool(blocks) and _written_after_text(blocks[0])

        def _kept_without_answer(
            blocks: tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...],
            previous: object | None,
        ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
            if previous is not None and _answers_in_plain_text(previous):
                return blocks[:1] if _opens_after_text(blocks) else ()
            if previous is not None and carries_anthropic_server_state(previous) and _opens_after_text(blocks):
                return blocks
            if previous is not None and _role(previous) == "assistant":
                return blocks[-1:]
            return _opening_blocks(blocks)[:1] if any(map(_written_after_text, blocks)) else blocks[:1]

        def _apply_pending(
            msg: object,
            pending_items: Sequence[
                tuple[
                    str | None,
                    tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...] | None,
                ]
            ],
            continues_into_client_tool_calls: bool,
            follows_its_text: bool,
        ) -> None:
            pending_texts: Final = tuple(text for text, _ in pending_items if text)
            pending_blocks: Final = tuple(chain.from_iterable(blocks or () for _, blocks in pending_items))
            own_blocks: Final = _thinking_blocks(msg) or ()
            kept_blocks: Final = _kept_blocks(
                msg, pending_blocks + own_blocks, continues_into_client_tool_calls, follows_its_text
            )
            if pending_texts:
                existing_text: Final = _reasoning_text(msg)
                combined: Final = "\n".join(pending_texts + ((existing_text,) if existing_text else ()))
                if isinstance(msg, dict):
                    cast(dict[str, object], msg)["reasoning_content"] = combined  # cast-ok: mutable reasoning carrier
                else:
                    setattr(msg, "reasoning_content", combined)  # noqa: B010  # attribute name is fixed, not dynamic
            if pending_blocks or len(kept_blocks) < len(own_blocks):
                replayed: Final = list(kept_blocks)
                if isinstance(msg, dict):
                    cast(dict[str, object], msg)["thinking_blocks"] = replayed  # cast-ok: mutable reasoning carrier
                else:
                    setattr(msg, "thinking_blocks", replayed)  # noqa: B010  # attribute name is fixed, not dynamic
            if pending_blocks and not own_blocks and _content(msg) is None:
                _place_server_steps_after(msg, len(kept_blocks))

        def _place_server_steps_after(msg: object, thinking_before: int) -> None:
            provider_fields: Final = as_str_mapping(message_field(msg, "provider_specific_fields")) or {}
            steps: Final = anthropic_server_tool_calls(msg)
            if not steps or "server_tool_use_positions" in provider_fields:
                return
            placed: Final = {
                **provider_fields,
                "server_tool_use_positions": {step.id: [0, thinking_before] for step in steps},
            }
            if isinstance(msg, dict):
                cast(dict[str, object], msg)["provider_specific_fields"] = placed  # cast-ok: mutable reasoning carrier
            else:
                setattr(msg, "provider_specific_fields", placed)  # noqa: B010  # attribute name is fixed, not dynamic

        def _standalone(
            pending_items: Sequence[
                tuple[
                    str | None,
                    tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...] | None,
                ]
            ],
            previous: object | None,
        ) -> ChatCompletionResponseMessage:
            pending_texts: Final = tuple(text for text, _ in pending_items if text)
            pending_blocks: Final = tuple(chain.from_iterable(blocks or () for _, blocks in pending_items))
            return LiteLLMCompletionResponsesConfig._reasoning_only_assistant_message(
                "\n".join(pending_texts) or None, _kept_without_answer(pending_blocks, previous)
            )

        merged: list[  # mutable-ok: accumulator  # rebind-ok: accumulator
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
        ] = []
        pending: list[  # mutable-ok: accumulator  # rebind-ok: accumulator
            tuple[
                str | None,
                tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...] | None,
            ]
        ] = []

        def _run_ends_in_client_tool_calls(run_from_next_message_does: bool, index: int) -> bool:
            if index + 1 < len(messages) and _role(messages[index + 1]) == "assistant":
                return run_from_next_message_does
            return _calls_only_client_tools(messages[index])

        runs_end_in_client_tool_calls: Final[tuple[bool, ...]] = tuple(
            accumulate(reversed(range(len(messages))), _run_ends_in_client_tool_calls, initial=False)
        )[:0:-1]

        def _continues_into_client_tool_calls(index: int) -> bool:
            """
            Claude can write thinking after text in one turn, which reaches here as
            a text message, then reasoning, then the message with the tool calls.
            Every thinking block of such a turn is replayed, as the tool calls need.
            """
            return (
                _thinking_follows_in_turn(index)
                and not _tool_calls(messages[index])
                and runs_end_in_client_tool_calls[index]
            )

        def _thinking_follows_in_turn(index: int) -> bool:
            following: Final = messages[index + 1] if index + 1 < len(messages) else None
            return _role(following) == "assistant" and _thinking_blocks(following) is not None

        def _is_blank_text_between_thinking(index: int, msg: object) -> bool:
            content: Final = _content(msg)
            texts: Final = (
                (content,)
                if isinstance(content, str)
                else tuple(
                    message_field(part, "text") if message_field(part, "type") == "text" else None
                    for part in parts_of(content)
                )
            )
            return (
                _thinking_follows_in_turn(index)
                and _thinking_blocks(msg) is not None
                and not _tool_calls(msg)
                and not _carries_server_steps(msg)
                and all(isinstance(text, str) and not text.strip() for text in texts)
            )

        def _carries_server_steps(msg: object) -> bool:
            provider_fields: Final = as_str_mapping(message_field(msg, "provider_specific_fields")) or {}
            return bool(provider_fields.get("server_tool_calls") or provider_fields.get("tool_results"))

        for index, msg in enumerate(messages):
            if (
                _role(msg) == "assistant"
                and _content(msg) is None
                and not _tool_calls(msg)
                and (_reasoning_text(msg) is not None or _thinking_blocks(msg) is not None)
            ):
                pending.append((_reasoning_text(msg), _thinking_blocks(msg)))
                continue

            if _role(msg) == "assistant":
                _apply_pending(
                    msg,
                    pending,
                    _continues_into_client_tool_calls(index),
                    bool(merged) and (_answers_in_plain_text(merged[-1]) or carries_anthropic_server_state(merged[-1])),
                )
                pending = []
                if _is_blank_text_between_thinking(index, msg):
                    merged.append(
                        LiteLLMCompletionResponsesConfig._reasoning_only_assistant_message(
                            _reasoning_text(msg), _thinking_blocks(msg) or ()
                        )
                    )
                    continue
            elif pending:
                # Not followed by an assistant message — keep the reasoning
                # standalone instead of dropping it.
                merged.append(_standalone(pending, merged[-1] if merged else None))
                pending = []

            merged.append(msg)

        if pending:
            merged.append(_standalone(pending, merged[-1] if merged else None))

        return merged

    @staticmethod
    def _merged_trailing_assistant_message(
        messages: Sequence[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
        ],
        chat_completion_messages: Sequence[
            AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage
        ],
        hosted_search: bool = False,
    ) -> ChatCompletionAssistantMessage | None:
        """Keep replayed search context on the assistant turn so client tool results
        still immediately follow the assistant that requested them."""
        if not messages or len(chat_completion_messages) != 1:
            return None
        if not isinstance(messages[-1], dict):
            return None
        last_message: Final = _STR_KEY_DICT_ADAPTER.validate_python(messages[-1])
        new_message: Final = _STR_KEY_DICT_ADAPTER.validate_python(chat_completion_messages[0])
        if last_message.get("role") != "assistant" or new_message.get("role") != "assistant":
            return None
        if not (last_message.get("tool_calls") or hosted_search) or new_message.get("tool_calls"):
            return None
        new_content: Final = new_message.get("content")
        if new_content is None or "web_search_results" in (
            as_str_mapping(new_message.get("provider_specific_fields")) or {}
        ):
            return None
        previous_content: Final = last_message.get("content")
        previous_cache_control: Final = _input_item_cache_control(last_message)
        new_cache_control: Final = _input_item_cache_control(new_message)
        content: Final = (
            new_content
            if not previous_content and isinstance(new_content, str)
            else [
                *(_content_blocks_carrying(previous_content, previous_cache_control) if previous_content else ()),
                *_content_blocks_carrying(new_content, new_cache_control),
            ]
        )
        message_cache_control: Final = (
            None if isinstance(content, list) else new_cache_control or previous_cache_control
        )
        new_server_tool_calls: Final = anthropic_server_tool_call_params(new_message)
        server_tool_call_fields: Final = (
            {
                "provider_specific_fields": {
                    **(validated_object_mapping(last_message.get("provider_specific_fields")) or {}),
                    "server_tool_calls": [*anthropic_server_tool_call_params(last_message), *new_server_tool_calls],
                }
            }
            if new_server_tool_calls
            else {}
        )
        merged: Final = {
            **{key: value for key, value in last_message.items() if key != "cache_control"},
            "content": content,
            **({} if message_cache_control is None else {"cache_control": message_cache_control}),
            **server_tool_call_fields,
        }
        return cast(  # cast-ok: preserves the assistant fields and content blocks
            ChatCompletionAssistantMessage, merged
        )

    @staticmethod
    def _find_previous_assistant_idx(
        messages: Sequence[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionResponseMessage
            | ChatCompletionMessageToolCall
            | Message
        ],
        current_idx: int,
    ) -> int | None:
        """Find the index of the previous assistant message."""
        for j in range(current_idx - 1, -1, -1):
            if messages[j].get("role") == "assistant":
                return None if carries_only_compaction(messages[j]) else j
        return None

    @staticmethod
    def _recover_tool_call_id_from_assistant(
        assistant_message: AllMessageValues
        | GenericChatCompletionMessage
        | ChatCompletionResponseMessage
        | ChatCompletionMessageToolCall
        | Message,
        answered_ids: frozenset[str],
    ) -> str:
        """The first call of the assistant message that no tool output has answered yet, or ""."""
        call_ids: Final = (
            _str_field(call, "id") for call in LiteLLMCompletionResponsesConfig._get_tool_calls_list(assistant_message)
        )
        return next((call_id for call_id in call_ids if call_id and call_id not in answered_ids), "")

    @staticmethod
    def _get_tool_calls_list(
        assistant_message: AllMessageValues
        | GenericChatCompletionMessage
        | ChatCompletionResponseMessage
        | ChatCompletionMessageToolCall
        | Message,
    ) -> Sequence[object]:
        """Extract tool_calls as a list from assistant message."""
        tool_calls_raw: Final = (
            assistant_message.get("tool_calls")
            if isinstance(assistant_message, dict)
            else getattr(assistant_message, "tool_calls", None)
        )
        if tool_calls_raw is None:
            return []
        if isinstance(tool_calls_raw, list):
            return _OBJECT_LIST_ADAPTER.validate_python(tool_calls_raw)
        if isinstance(tool_calls_raw, _SupportsIter) and not isinstance(tool_calls_raw, (str, bytes)):
            return list(tool_calls_raw)
        return []

    @staticmethod
    def _check_tool_call_exists(tool_calls: Sequence[object], tool_call_id: str) -> bool:
        """Check if a tool_call with the given ID exists in the list."""
        for tool_call in tool_calls:
            tool_call_id_to_check: object = None
            if isinstance(tool_call, dict):
                tool_call_id_to_check = _ANY_KEY_DICT_ADAPTER.validate_python(tool_call).get("id")
            elif hasattr(tool_call, "id"):
                tool_call_id_to_check = getattr(tool_call, "id", None)
            if tool_call_id_to_check == tool_call_id:
                return True
        return False

    @staticmethod
    def _reconstruct_tool_call_from_tools(tool_call_id: str, tools: Sequence[object]) -> dict[str, object] | None:
        """Reconstruct a minimal tool_call definition from tools list."""
        for tool in tools:
            if isinstance(tool, dict):
                tool_map = _ANY_KEY_DICT_ADAPTER.validate_python(tool)
                tool_function = _ANY_KEY_DICT_ADAPTER.validate_python(tool_map.get("function") or {})
                tool_name = tool_function.get("name") or tool_map.get("name") or ""
                if tool_name:
                    return {
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": "{}",  # We don't know the arguments, use empty
                        },
                    }
        return None

    @staticmethod
    def _get_mapping_or_attr_value(obj: object, key: str, default: object = None) -> object:
        """
        Safely read a field from dict-like or attribute-based objects.
        """
        if obj is None:
            return default

        if isinstance(obj, dict):
            return _ANY_KEY_DICT_ADAPTER.validate_python(obj).get(key, default)

        getter: Final = getattr(obj, "get", None)
        if callable(getter):
            try:
                return getter(key, default)
            except (TypeError, AttributeError):
                pass

        return getattr(obj, key, default)

    @staticmethod
    def _create_tool_call_chunk(
        tool_use_definition: Mapping[object, object], tool_call_id: str
    ) -> ChatCompletionAssistantToolCall:
        """Create a ChatCompletionAssistantToolCall from tool_use_definition."""
        function_raw = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(tool_use_definition, "function")
        function_name_raw: Final = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(function_raw, "name")
        function_arguments_raw = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(function_raw, "arguments")
        function: Final[dict[str, object]] = {
            "name": function_name_raw or "",
            "arguments": function_arguments_raw or "{}",
        }
        tool_use_id_raw: Final = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(tool_use_definition, "id")
        tool_use_id: Final[str] = str(tool_use_id_raw) if tool_use_id_raw is not None else str(tool_call_id)
        tool_use_type_raw = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(tool_use_definition, "type")
        tool_use_type: Final[str] = str(tool_use_type_raw) if tool_use_type_raw is not None else "function"
        return ChatCompletionAssistantToolCall(
            id=tool_use_id,
            type=cast(Literal["function"], tool_use_type),
            function=ChatCompletionToolCallFunctionChunk(
                name=str(function.get("name", "")),
                arguments=serialize_tool_call_arguments(function.get("arguments"), "{}"),
            ),
        )

    @staticmethod
    def _normalize_tool_use_definition(tool_use_definition: object, tool_call_id: str) -> dict[object, object] | None:
        """
        Normalize cached tool_call definitions to a dict-like shape consumed by _create_tool_call_chunk.
        """
        if not tool_use_definition:
            return None

        if isinstance(tool_use_definition, dict):
            normalized_definition: dict[object, object] = _ANY_KEY_DICT_ADAPTER.validate_python(tool_use_definition)
        else:
            tool_use_id_raw = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(tool_use_definition, "id")
            tool_use_type_raw = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(tool_use_definition, "type")
            function_raw = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(tool_use_definition, "function")

            # Object does not expose the expected tool_call fields.
            if tool_use_id_raw is None and tool_use_type_raw is None and function_raw is None:
                return None

            normalized_definition = {
                "id": tool_use_id_raw,
                "type": tool_use_type_raw,
                "function": function_raw,
            }

        function_raw = normalized_definition.get("function")
        if function_raw is not None and not isinstance(function_raw, dict):
            function_name_raw: Final = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(function_raw, "name")
            function_arguments_raw: Final = LiteLLMCompletionResponsesConfig._get_mapping_or_attr_value(
                function_raw, "arguments"
            )
            if function_name_raw is not None or function_arguments_raw is not None:
                normalized_definition["function"] = {
                    "name": function_name_raw,
                    "arguments": function_arguments_raw,
                }

        normalized_definition["id"] = normalized_definition.get("id") or tool_call_id
        normalized_definition["type"] = normalized_definition.get("type") or "function"
        return normalized_definition

    @staticmethod
    def _add_tool_call_to_assistant(
        assistant_message: object, tool_call_chunk: ChatCompletionAssistantToolCall | ChatCompletionToolCallChunk
    ) -> None:
        """Add a tool_call to an assistant message."""
        if isinstance(assistant_message, dict):
            prev_assistant_dict: Final = cast(dict[str, object], assistant_message)
            if "tool_calls" not in prev_assistant_dict:
                prev_assistant_dict["tool_calls"] = []
            tool_calls_list: Final = prev_assistant_dict["tool_calls"]
            if isinstance(tool_calls_list, list):
                tool_calls_list.append(tool_call_chunk)
        elif isinstance(assistant_message, _HasToolCalls):
            if assistant_message.tool_calls is None:
                assistant_message.tool_calls = []
            if isinstance(assistant_message.tool_calls, list):
                assistant_message.tool_calls.append(tool_call_chunk)

    @staticmethod
    def _ensure_tool_results_have_corresponding_tool_calls(
        messages: Sequence[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionResponseMessage
            | ChatCompletionMessageToolCall
            | Message
        ],
        tools: Sequence[object] | None = None,
    ) -> list[
        AllMessageValues
        | GenericChatCompletionMessage
        | ChatCompletionResponseMessage
        | ChatCompletionMessageToolCall
        | Message
    ]:
        """
        Ensure that tool_result messages have corresponding tool_calls in the previous assistant message.

        This is critical for Anthropic API which requires that each tool_result block has a
        corresponding tool_use block in the previous assistant message.

        Args:
            messages: List of messages that may include tool_result messages
            tools: Optional list of tools that can be used to reconstruct tool_calls if not in cache

        Returns:
            List of messages with tool_calls added to assistant messages when needed
        """
        if not messages:
            return list(messages)

        # Create a deep copy to avoid modifying the original (use list() so we can mutate and return List)
        import copy

        fixed_messages: list[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionResponseMessage
            | ChatCompletionMessageToolCall
            | Message
        ] = list(copy.deepcopy(messages))

        for i, message in enumerate(fixed_messages):
            # Only process tool messages - check role first to narrow the type
            if message.get("role") != "tool":
                continue

            # At this point, we know it's a tool message, so it should have tool_call_id
            # Use get() with default to safely access tool_call_id
            tool_call_id_raw = (
                message.get("tool_call_id") if isinstance(message, dict) else getattr(message, "tool_call_id", None)
            )
            tool_call_id: str = str(tool_call_id_raw) if tool_call_id_raw is not None else ""

            prev_assistant_idx = LiteLLMCompletionResponsesConfig._find_previous_assistant_idx(fixed_messages, i)

            if not tool_call_id and prev_assistant_idx is not None:
                prev_assistant = fixed_messages[prev_assistant_idx]
                tool_call_id = LiteLLMCompletionResponsesConfig._recover_tool_call_id_from_assistant(
                    prev_assistant, _call_ids_with_a_tool_output(fixed_messages[prev_assistant_idx + 1 : i])
                )
                if tool_call_id:
                    # Type-safe way to set tool_call_id on tool message
                    if isinstance(message, dict):
                        # Cast to dict to allow setting tool_call_id
                        message_dict = cast(dict[str, object], message)
                        message_dict["tool_call_id"] = tool_call_id
                    elif hasattr(message, "tool_call_id"):
                        setattr(message, "tool_call_id", tool_call_id)

            if prev_assistant_idx is not None and tool_call_id:
                prev_assistant = fixed_messages[prev_assistant_idx]
                tool_calls = LiteLLMCompletionResponsesConfig._get_tool_calls_list(prev_assistant)

                if not LiteLLMCompletionResponsesConfig._check_tool_call_exists(tool_calls, tool_call_id):
                    _tool_use_definition: object = TOOL_CALLS_CACHE.get_cache(key=tool_call_id)

                    if not _tool_use_definition and tools:
                        _tool_use_definition = LiteLLMCompletionResponsesConfig._reconstruct_tool_call_from_tools(
                            tool_call_id, tools
                        )

                    normalized_tool_use_definition = LiteLLMCompletionResponsesConfig._normalize_tool_use_definition(
                        _tool_use_definition, tool_call_id
                    )

                    if normalized_tool_use_definition:
                        tool_call_chunk = LiteLLMCompletionResponsesConfig._create_tool_call_chunk(
                            normalized_tool_use_definition, tool_call_id
                        )
                        LiteLLMCompletionResponsesConfig._add_tool_call_to_assistant(prev_assistant, tool_call_chunk)

        return fixed_messages

    @staticmethod
    def _transform_responses_api_input_item_to_chat_completion_message(
        input_item: Mapping[str, object],
        replay_reasoning: bool = False,
        native_compaction: bool = False,
        self_named_namespace_members: Container[str] = frozenset(),
        member_chat_names: Mapping[str, str] = MappingProxyType({}),
        member_name: Callable[[str, str], str] = chat_member_name,
        keep_tool_references: bool = False,
        use_tool_call_cache: bool = True,
        late_hosted_tool_results: Mapping[str, Mapping[str, object]] = MappingProxyType({}),
    ) -> list[AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage]:
        """
        Transform a Responses API input item into a Chat Completion message

        - EasyInputMessageParam
        - Message
        - ResponseOutputMessageParam
        - ResponseFileSearchToolCallParam
        - ResponseComputerToolCallParam
        - ComputerCallOutput
        - ResponseFunctionWebSearchParam
        - ResponseFunctionToolCallParam
        - FunctionCallOutput
        - ResponseReasoningItemParam
        - ItemReference
        """
        if input_item.get("type") == "web_search_call":
            return list(_web_search_call_messages(input_item, late_hosted_tool_results))
        if input_item.get("type") == "code_interpreter_call":
            claude_step: Final = claude_code_step_message(input_item)
            if claude_step is not None:
                return [claude_step]
            replayed_step: Final = {key: value for key, value in input_item.items() if key != "container_id"}
            return [
                GenericChatCompletionMessage(
                    role="assistant", content="Hosted code interpreter: " + json.dumps(replayed_step, default=str)
                )
            ]
        if LiteLLMCompletionResponsesConfig._is_input_item_tool_call_output(input_item):
            # handle executed tool call results
            return (
                LiteLLMCompletionResponsesConfig._transform_responses_api_tool_call_output_to_chat_completion_message(
                    tool_call_output=input_item,
                    keep_tool_references=keep_tool_references,
                    use_tool_call_cache=use_tool_call_cache,
                )
            )
        elif input_item.get("type") == "computer_call":
            member_call_message: Final = claude_computer_member_call_message(input_item)
            return [] if member_call_message is None else [member_call_message]
        elif LiteLLMCompletionResponsesConfig._is_input_item_function_call(input_item):
            # handle function call input items
            return LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
                function_call=cast(  # cast-ok: callee coerces every field it reads with `or ""` / str()
                    Mapping[str, str], input_item
                ),
                self_named_namespace_members=self_named_namespace_members,
                member_chat_names=member_chat_names,
                member_name=member_name,
            )
        elif input_item.get("type") == "compaction":
            return list(
                LiteLLMCompletionResponsesConfig._transform_compaction_item_to_chat_completion_messages(
                    input_item, native_compaction
                )
            )
        elif input_item.get("type") == "reasoning":
            # A ResponseReasoningItemParam carries the prior-turn chain-of-thought.
            # Chat-completions providers (DeepSeek V4, Kimi K2.6, ...) expect this
            # to be replayed as `reasoning_content` on an assistant message, not as
            # visible `content` (prompt pollution) and not dropped (DeepSeek V4
            # rejects multi-turn requests with a missing `reasoning_content`).
            # Callers that only inspect the request keep reading the text as
            # message `content`, summary-only items included: whatever the
            # provider-bound branch below replays must stay scannable.
            if not replay_reasoning:
                # `content` wins only when it is what the provider-bound branch
                # would replay; an empty or block-only `content` falls back to
                # the summary text, which is what that branch replays instead.
                inspectable: Final[object] = (
                    input_item.get("content")
                    if LiteLLMCompletionResponsesConfig._reasoning_text_from_content(input_item) is not None
                    else LiteLLMCompletionResponsesConfig._reasoning_text_from_summary(input_item)
                    or input_item.get("content")
                )
                if inspectable is None:
                    return []
                return [
                    GenericChatCompletionMessage(
                        role=_input_item_role(input_item),
                        content=LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(
                            inspectable
                        ),
                    )
                ]
            reasoning_text = LiteLLMCompletionResponsesConfig._extract_reasoning_text_from_input_item(  # rebind-ok: extraction result
                input_item
            )
            thinking_blocks = LiteLLMCompletionResponsesConfig._decode_thinking_blocks_from_input_item(  # rebind-ok: extraction result
                input_item
            )
            if not reasoning_text and not thinking_blocks:
                return []
            return [
                LiteLLMCompletionResponsesConfig._reasoning_only_assistant_message(
                    reasoning_text=reasoning_text,
                    thinking_blocks=thinking_blocks,
                )
            ]
        else:
            content: Final[object] = input_item.get("content")
            # Handle None content: Responses API allows None content, but GenericChatCompletionMessage requires content
            # Since guardrails skip None content anyway, we return empty list to exclude it from structured messages
            if content is None:
                return []
            return [LiteLLMCompletionResponsesConfig._transform_responses_api_message_item(input_item, content)]

    @staticmethod
    def _transform_compaction_item_to_chat_completion_messages(
        input_item: Mapping[str, object], native_compaction: bool
    ) -> tuple[ChatCompletionUserMessage | ChatCompletionResponseMessage, ...]:
        compaction: Final = decode_compaction_item(input_item.get("encrypted_content"))
        if compaction is None:
            return ()
        if native_compaction:
            return (
                ChatCompletionResponseMessage(
                    role="assistant",
                    content=None,
                    provider_specific_fields={"compaction_blocks": [dict(compaction.wire_block)]},
                ),
            )
        return (ChatCompletionUserMessage(role="user", content=compaction.summary),)

    @staticmethod
    def _transform_responses_api_message_item(
        input_item: Mapping[str, object], content: object
    ) -> GenericChatCompletionMessage:
        role: Final = _input_item_role(input_item)
        content_value: Final = (
            LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)
        )
        cache_control: Final = _input_item_cache_control(input_item)
        if cache_control is None:
            return GenericChatCompletionMessage(role=role, content=content_value)
        if isinstance(content_value, str):
            return GenericChatCompletionMessage(role=role, content=content_value, cache_control=cache_control)
        return GenericChatCompletionMessage(
            role=role, content=list(_with_cache_control_on_last_block(content_value, cache_control))
        )

    @staticmethod
    def _reasoning_text_from_content(input_item: Mapping[str, object]) -> str | None:
        """
        Plaintext a ResponseReasoningItemParam carries in ``content``.

        Handles content as a string and content as a list of blocks
        (output_text / summary_text / text). Returns None when the item has
        no content, or only opaque blocks (e.g. encrypted_content).
        """
        content: Final[object] = input_item.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            text_parts: Final = tuple(
                text.strip()
                for block in content
                if isinstance(block, Mapping)
                and block.get("type") not in ("encrypted_content", "redacted_thinking")
                and isinstance(text := block.get("text"), str)
                and text.strip()
            )
            if text_parts:
                return "\n".join(text_parts)
        return None

    @staticmethod
    def _reasoning_text_from_summary(input_item: Mapping[str, object]) -> str | None:
        """
        Plaintext a ResponseReasoningItemParam carries in ``summary``.

        Guardrail traversal in litellm/proxy/guardrails/_content_utils.py
        inspects and rewrites these summary blocks before they are forwarded.
        """
        summary: Final[object] = input_item.get("summary")
        if not isinstance(summary, list):
            return None
        text_parts: Final = tuple(
            text.strip()
            for block in summary
            if isinstance(block, Mapping) and isinstance(text := block.get("text"), str) and text.strip()
        )
        return "\n".join(text_parts) if text_parts else None

    @staticmethod
    def _extract_reasoning_text_from_input_item(input_item: Mapping[str, object]) -> str | None:
        """
        Extract plaintext reasoning from a ResponseReasoningItemParam.

        ``content`` wins, ``summary`` is the fallback. Returns None when only
        opaque forms (e.g. encrypted_content) are present.
        """
        return LiteLLMCompletionResponsesConfig._reasoning_text_from_content(
            input_item
        ) or LiteLLMCompletionResponsesConfig._reasoning_text_from_summary(input_item)

    @staticmethod
    def _decode_thinking_blocks_from_input_item(
        input_item: Mapping[str, object],
    ) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...] | None:
        """
        Decode ``encrypted_content`` written by ``_encode_thinking_blocks`` back
        into the signed thinking blocks it serialized.

        LiteLLM writes this field itself for providers whose reasoning is signed
        (Anthropic, Bedrock converse): it is a JSON array of the provider's own
        ``thinking`` / ``redacted_thinking`` blocks, not an opaque OpenAI blob.
        Replaying the blocks on the assistant message is what lets the provider
        verify the signature and keep the prior chain-of-thought.

        Returns None for anything this deployment did not write, so a genuinely
        opaque blob is still skipped rather than forwarded as garbage.
        """
        encrypted_content: Final = input_item.get("encrypted_content")
        decoded: Final = decode_thinking_blocks(
            ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(encrypted_content)[1]
            if isinstance(encrypted_content, str)
            else encrypted_content
        )
        if decoded is None:
            return None
        return tuple(
            cast(  # cast-ok: decode_thinking_blocks keeps verifiable thinking blocks only
                ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
                block,
            )
            for block in decoded
        )

    @staticmethod
    def _is_input_item_tool_call_output(input_item: Mapping[str, object]) -> bool:
        """
        Check if the input item is a tool call output
        """
        return input_item.get("type") in TOOL_CALL_OUTPUT_ITEM_TYPES

    @staticmethod
    def _is_input_item_function_call(input_item: Mapping[str, object]) -> bool:
        """
        Check if the input item is a function call or custom tool call.
        Both need to be reconstructed as assistant tool_calls for Chat
        Completions providers.
        """
        return input_item.get("type") in _TOOL_CALL_ITEM_TYPES

    @staticmethod
    def _transform_responses_api_tool_call_output_to_chat_completion_message(
        tool_call_output: Mapping[str, object], *, keep_tool_references: bool = False, use_tool_call_cache: bool = True
    ) -> list[AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage]:
        """
        ChatCompletionToolMessage is used to indicate the output from a tool call
        """
        sent_call_id: Final = tool_call_output.get("call_id")
        call_id: Final = str(sent_call_id or "")
        tool_content: Final = tool_output_to_chat_content(
            tool_call_output.get("output"), keep_tool_references=keep_tool_references
        )
        output_cache_control: Final = _input_item_cache_control(tool_call_output)
        tool_output_message: Final = (
            ChatCompletionToolMessage(role="tool", content=tool_content, tool_call_id=call_id)
            if output_cache_control is None
            else _MarkedToolMessage(
                role="tool", content=tool_content, tool_call_id=call_id, cache_control=output_cache_control
            )
        )
        if not call_id or not use_tool_call_cache:
            return [tool_output_message]

        _tool_use_definition: Final = TOOL_CALLS_CACHE.get_cache(key=sent_call_id)
        if _tool_use_definition:
            """
            Append the tool use definition to the list of messages


            Providers like Anthropic require the tool use definition to be included with the tool output

            - Input:
                {'function':
                    arguments:'{"command": ["echo","<html>\\n<head>\\n  <title>Hello</title>\\n</head>\\n<body>\\n  <h1>Hi</h1>\\n</body>\\n</html>",">","index.html"]}',
                    name='shell',
                    'id': 'toolu_018KFWsEySHjdKZPdUzXpymJ',
                    'type': 'function'
                }
            - Output:
                {
                    "id": "toolu_018KFWsEySHjdKZPdUzXpymJ",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"latitude\":48.8566,\"longitude\":2.3522}"
                        }
                }

            """
            function: Final[dict] = _tool_use_definition.get("function") or {}
            tool_call_chunk: Final = ChatCompletionAssistantToolCall(
                id=_tool_use_definition.get("id") or "",
                type=cast(Literal["function"], _tool_use_definition.get("type") or "function"),
                function=ChatCompletionToolCallFunctionChunk(
                    name=function.get("name") or "",
                    arguments=serialize_tool_call_arguments(
                        function.get("arguments"),
                        json.dumps({"content": ""})
                        if tool_call_output.get("type") == "custom_tool_call_output"
                        else "{}",
                    ),
                ),
            )
            chat_completion_response_message: Final = ChatCompletionAssistantMessage(
                tool_calls=[tool_call_chunk],
                role="assistant",
            )
            return [chat_completion_response_message, tool_output_message]

        return [tool_output_message]

    @staticmethod
    def _transform_responses_api_function_call_to_chat_completion_message(
        function_call: Mapping[str, str],
        self_named_namespace_members: Container[str] = frozenset(),
        member_chat_names: Mapping[str, str] = MappingProxyType({}),
        member_name: Callable[[str, str], str] = chat_member_name,
    ) -> list[AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage]:
        """
        Transform a Responses API function_call into a Chat Completion message with tool calls

        Handles Input items of this type:
        function_call:
        ```json
        {
            "type": "function_call",
            "arguments":"{\"location\": \"São Paulo, Brazil\"}",
            "call_id": "call_v2wlBzrlTIFl9FxPeY774GHZ",
            "name": "get_weather",
            "id": "fc_685c42deefc0819a822b6936faaa30be0c76bc1491ab6619",
            "status": "completed"
        }
        ```
        """
        # Create a tool call for the function call. Custom tool calls
        # store their payload in "input" (raw string) rather than
        # "arguments" (JSON string), so normalize to arguments here.
        raw_arguments = function_call.get("arguments")
        if raw_arguments == REDACTED_BY_LITELLM:
            # redaction stores the bare sentinel (invalid JSON) in arguments
            raw_arguments = REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER
        if not raw_arguments and function_call.get("type") == "custom_tool_call":
            raw_arguments = json.dumps({"content": function_call.get("input") or ""})
        raw_name: Final = function_call.get("name") or ""
        namespace: Final = function_call.get("namespace") or ""
        deferred_top_level: Final = namespace == raw_name and raw_name not in self_named_namespace_members
        qualify: Final = bool(namespace) and not deferred_top_level and function_call.get("type") != "custom_tool_call"
        tool_call_id: Final = function_call.get("call_id") or function_call.get("id") or ""
        tool_call_function: Final = ChatCompletionToolCallFunctionChunk(
            name=member_name(namespace, raw_name) if qualify else member_chat_names.get(raw_name, raw_name),
            arguments=serialize_tool_call_arguments(raw_arguments, "{}"),
        )
        function_call_cache_control: Final = _input_item_cache_control(function_call)
        tool_call: Final = (
            ChatCompletionAssistantToolCall(id=tool_call_id, type="function", function=tool_call_function)
            if function_call_cache_control is None
            else _ReplayedAssistantToolCall(
                id=tool_call_id,
                type="function",
                function=tool_call_function,
                cache_control=function_call_cache_control,
            )
        )
        provider_specific_fields: Final = as_str_mapping(function_call.get("provider_specific_fields"))
        replayed_tool_call: Final = (
            tool_call
            if provider_specific_fields is None
            else cast(  # cast-ok: the same tool call plus the provider_specific_fields the client sent back
                _ReplayedAssistantToolCall, {**tool_call, "provider_specific_fields": provider_specific_fields}
            )
        )

        assistant_message: Final[AllMessageValues | GenericChatCompletionMessage | ChatCompletionResponseMessage] = (
            ChatCompletionAssistantMessage(tool_calls=[replayed_tool_call], role="assistant", content=None)
        )
        return [assistant_message]

    @staticmethod
    def _transform_input_file_item_to_file_item(item: Mapping[str, object]) -> _ResponsesFilePart:
        """
        Transform a Responses API input_file item to a Chat Completion file item

        Args:
            item: Dictionary containing input_file type with file_id, file_data, and/or file_url

        Returns:
            Dictionary with transformed file structure for Chat Completion
        """
        return _responses_file_part(item)

    @staticmethod
    def _transform_responses_api_content_to_chat_completion_content(
        content: object,
    ) -> str | list[str | dict[str, object]]:
        """
        Transform a Responses API content into a Chat Completion content

        Note: This function should not be called with None content.
        Callers should check for None before calling this function.
        """
        if content is None:
            # Defensive check: should not happen if callers check first
            # Return empty string as fallback to avoid type errors
            return ""
        elif isinstance(content, str):
            return content
        elif isinstance(content, list):
            content_list: Final[list[str | dict[str, object]]] = []
            for item in content:
                if isinstance(item, str):
                    content_list.append(item)
                elif (
                    isinstance(item, dict)
                    and (
                        part
                        := LiteLLMCompletionResponsesConfig._transform_responses_api_content_part_to_chat_completion_part(
                            _validate_responses_media(_STR_KEY_DICT_ADAPTER, item)
                        )
                    )
                    is not None
                ):
                    content_list.append(part)
            return content_list
        else:
            raise ValueError(f"Invalid content type: {type(content)}")

    @staticmethod
    def _transform_responses_api_content_part_to_chat_completion_part(
        fields: dict[str, object],
    ) -> dict[str, object] | None:
        if (media := decode_responses_media(fields)) is not None:
            return dict(media)
        part_type: Final = fields.get("type")
        if part_type == "input_image":
            return dict(_responses_image_part(fields))
        if part_type == "input_file":
            return dict(_responses_file_part(fields))
        if part_type == "input_audio":
            return dict(_responses_audio_part(fields))
        if part_type == "refusal":
            refusal: Final = fields.get("refusal")
            return dict(OpenAIChatCompletionTextObject(type="text", text=refusal)) if isinstance(refusal, str) else None
        if part_type == "encrypted_content":
            encrypted_content: Final = fields.get("encrypted_content")
            return (
                None
                if encrypted_content is None
                else dict(OpenAIChatCompletionTextObject(type="text", text=str(encrypted_content)))
            )
        text_value: Final = fields.get("text")
        if text_value is None:
            return None
        return {
            "type": LiteLLMCompletionResponsesConfig._get_chat_completion_request_content_type(
                part_type if isinstance(part_type, str) and part_type else "text"
            ),
            "text": text_value,
            **({"cache_control": fields["cache_control"]} if "cache_control" in fields else {}),
        }

    @staticmethod
    def _get_chat_completion_request_content_type(
        content_type: str,
    ) -> ValidChatCompletionMessageContentTypesLiteral:
        """
        Transform Responses API content type to valid Chat Completion content type.

        Returns one of ValidChatCompletionMessageContentTypes:
        - User: "text", "image_url", "input_audio", "audio_url", "document",
                "guarded_text", "video_url", "file"
        - Assistant: "text", "thinking", "redacted_thinking"
        """
        # Responses API content has `input_` prefix, if it exists, remove it
        if content_type.startswith("input_"):
            stripped: Final = content_type[len("input_") :]
            # Validate stripped type is valid, otherwise default to "text"
            if valid_stripped := _valid_content_type(stripped):
                return valid_stripped
            # Handle input_audio -> input_audio (it's already valid)
            if stripped == "audio":
                return "input_audio"
            return "text"

        # Map Responses API specific types to valid Chat Completion types
        if content_type in ["tool_result", "output_text"]:
            return "text"

        # Return as-is if it's a valid type, otherwise default to "text"
        return _valid_content_type(content_type) or "text"

    @staticmethod
    def transform_instructions_to_system_message(
        instructions: str | tuple[object, ...] | None,
    ) -> ChatCompletionSystemMessage:
        """
        Transform a Instructions into a system message
        """
        sdk_parts: Final = _sdk_instruction_parts(instructions)
        if sdk_parts:
            return ChatCompletionSystemMessage(role="system", content=list(sdk_parts))
        if isinstance(instructions, tuple):
            return ChatCompletionSystemMessage(role="system", content=list(instructions) or "")
        return ChatCompletionSystemMessage(role="system", content=instructions or "")

    @staticmethod
    def _build_ns_chat_tool(
        namespace: str,
        namespace_description: str,
        namespace_tool: NamespaceTool,
        nested: bool,
        member_name: Callable[[str, str], str],
    ) -> ChatCompletionToolParam | None:
        tool_type: Final = namespace_tool.get("type")
        if nested and tool_type not in NAMESPACE_MEMBER_TYPES_WITH_CHAT_TOOLS:
            return None

        raw_description: Final = str(namespace_tool.get("description") or "")
        description: Final = (
            f"{namespace_description}{NAMESPACE_DESCRIPTION_SEPARATOR}{raw_description}"
            if nested and namespace_description and raw_description
            else namespace_description
            if nested and namespace_description
            else raw_description
        )
        if nested and tool_type == "custom":
            return convert_custom_tool_to_function_tool({**namespace_tool, "description": description})

        raw_parameters: Final = namespace_tool.get("parameters")
        parameters: Final = (
            MappingProxyType(raw_parameters) if isinstance(raw_parameters, Mapping) else MappingProxyType({})
        )
        normalized_parameters: Final = (
            parameters if parameters and "type" in parameters else MappingProxyType({**parameters, "type": "object"})
        )
        tool_name: Final = str(namespace_tool.get("name") or "")
        chat_tool_name: Final = member_name(namespace, tool_name) if nested else tool_name
        function: Final = ChatCompletionToolParamFunctionChunk(
            name=chat_tool_name,
            description=description,
            parameters=dict(normalized_parameters),
            strict=bool(namespace_tool.get("strict", False)),
        )
        return function_chat_tool(
            function,
            validated_allowed_callers(namespace_tool.get("allowed_callers")),
            validated_defer_loading(namespace_tool.get("defer_loading")),
        )

    @staticmethod
    def _namespace_chat_tools(
        tool: NamespaceTool, member_name: Callable[[str, str], str]
    ) -> tuple[ChatCompletionToolParam, ...]:
        namespace: Final = str(tool.get("name") or "")
        namespace_description: Final = str(tool.get("description") or "")
        namespace_tools: Final = tool.get("tools")
        if isinstance(namespace_tools, Sequence) and not isinstance(namespace_tools, (str, bytes)):
            return tuple(
                chat_tool
                for raw_tool in namespace_tools
                if isinstance(raw_tool, Mapping)
                if (
                    chat_tool := LiteLLMCompletionResponsesConfig._build_ns_chat_tool(
                        namespace,
                        namespace_description,
                        raw_tool,
                        True,
                        member_name,
                    )
                )
                is not None
            )
        flat_tool: Final = LiteLLMCompletionResponsesConfig._build_ns_chat_tool(
            namespace, namespace_description, tool, False, member_name
        )
        return (flat_tool,) if flat_tool is not None else ()

    @staticmethod
    def validate_namespace_name_collisions(tools: ResponseTools) -> None:
        member_chat_names: Final = LiteLLMCompletionResponsesConfig.member_chat_names(tools)
        top_level_function_names: Final = frozenset(
            str(tool.get("name") or "") for tool in tools or () if tool.get("type") == "function"
        )
        flattened_namespace_names: Final = frozenset(chain.from_iterable(member_chat_names.items()))
        conflicting_tool_names: Final = top_level_function_names & flattened_namespace_names
        if conflicting_tool_names:
            raise litellm.BadRequestError(
                message=(
                    "Top-level function names conflict with flattened namespace tools: "
                    + ", ".join(sorted(conflicting_tool_names))
                ),
                model="",
                llm_provider="",
            )
        shared_chat_names: Final = sorted(
            chat_name for chat_name, count in Counter(member_chat_names.values()).items() if count > 1
        )
        if shared_chat_names:
            raise litellm.BadRequestError(
                message="Flattened namespace tools share a name: " + ", ".join(shared_chat_names),
                model="",
                llm_provider="",
            )

    @staticmethod
    def _responses_tool_to_chat_form(
        tool: Mapping[str, object], member_name: Callable[[str, str], str]
    ) -> ResponsesToolChatForm:
        tool_type: Final = tool.get("type")
        if tool_type == "mcp":
            return ResponsesToolChatForm(chat_tools=(cast(OpenAIMcpServerTool, tool),), web_search_options=None)
        if tool_type in RESPONSES_WEB_SEARCH_TOOL_TYPES:
            _search_context_size: Final[Literal["low", "medium", "high"]] = cast(
                Literal["low", "medium", "high"], tool.get("search_context_size")
            )
            _user_location: Final[OpenAIWebSearchUserLocation | None] = cast(
                OpenAIWebSearchUserLocation | None,
                tool.get("user_location") or None,
            )
            return ResponsesToolChatForm(
                chat_tools=(),
                web_search_options=OpenAIWebSearchOptions(
                    search_context_size=_search_context_size,
                    user_location=_user_location,
                ),
            )
        if tool_type == "function":
            typed_tool: Final = cast(FunctionToolParam, tool)
            raw_parameters: Final = typed_tool.get("parameters", {}) or {}
            parameters: Final = {**raw_parameters} if "type" in raw_parameters else {**raw_parameters, "type": "object"}
            chat_completion_tool: Final[dict[str, object]] = {
                "type": "function",
                "function": {
                    "name": typed_tool.get("name") or "",
                    "description": typed_tool.get("description") or "",
                    "parameters": parameters,
                    "strict": typed_tool.get("strict", False) or False,
                },
            }
            if tool.get("cache_control"):
                chat_completion_tool["cache_control"] = tool.get("cache_control")
            if validated_defer_loading(tool.get("defer_loading")):
                chat_completion_tool["defer_loading"] = True
            function_allowed_callers: Final = validated_allowed_callers(tool.get("allowed_callers"))
            if function_allowed_callers:
                chat_completion_tool["allowed_callers"] = function_allowed_callers
            if tool.get("input_examples"):
                chat_completion_tool["input_examples"] = tool.get("input_examples")
            if tool.get("eager_input_streaming") is not None:
                chat_completion_tool["eager_input_streaming"] = tool.get("eager_input_streaming")
            return ResponsesToolChatForm(
                chat_tools=(cast(ChatCompletionToolParam, chat_completion_tool),), web_search_options=None
            )
        if tool_type == "namespace":
            return ResponsesToolChatForm(
                chat_tools=LiteLLMCompletionResponsesConfig._namespace_chat_tools(tool, member_name),
                web_search_options=None,
            )
        if tool_type == "custom":
            converted: Final = convert_custom_tool_to_function_tool(tool)
            return ResponsesToolChatForm(chat_tools=() if converted is None else (converted,), web_search_options=None)
        if tool_type == "tool_search" and validated_tool_search_execution(tool.get("execution")) == "client":
            return ResponsesToolChatForm(chat_tools=(client_tool_search_chat_tool(tool),), web_search_options=None)
        if tool_type == "tool_search":
            return ResponsesToolChatForm(chat_tools=(anthropic_tool_search_chat_tool(),), web_search_options=None)
        if tool_type in RESPONSES_TOOL_TYPES_WITHOUT_CHAT_FORM:
            verbose_logger.warning(
                "Dropping Responses API tool of type '%s': it has no Chat Completions "
                "equivalent and the target provider would reject the request.",
                tool_type,
            )
            return ResponsesToolChatForm(chat_tools=(), web_search_options=None)
        return ResponsesToolChatForm(chat_tools=(cast(ChatToolParam, tool),), web_search_options=None)

    @staticmethod
    def responses_tools_to_chat_forms(
        tools: ResponseTools, member_name: Callable[[str, str], str] = chat_member_name
    ) -> tuple[ResponsesToolChatForm, ...]:
        return tuple(
            LiteLLMCompletionResponsesConfig._responses_tool_to_chat_form(tool, member_name) for tool in tools or ()
        )

    @staticmethod
    def transform_responses_api_tools_to_chat_completion_tools(
        tools: ResponseTools,
    ) -> tuple[
        list[ChatToolParam],
        OpenAIWebSearchOptions | None,
    ]:
        """
        Transform a Responses API tools into a Chat Completion tools
        """
        if tools is None:
            return [], None
        LiteLLMCompletionResponsesConfig.validate_namespace_name_collisions(tools)
        forms: Final = LiteLLMCompletionResponsesConfig.responses_tools_to_chat_forms(tools)
        web_search_options: Final = next(
            (form.web_search_options for form in reversed(forms) if form.web_search_options is not None),
            None,
        )
        return [chat_tool for form in forms for chat_tool in form.chat_tools], web_search_options

    @staticmethod
    def transform_chat_completion_tool_params_to_responses_api_tools(
        chat_completion_tools: Sequence[Mapping[str, object]] | None,
    ) -> list[dict[str, object]]:
        """
        Transform Chat Completion tool params (e.g. from guardrail output) back to
        Responses API request tool format. Inverse of
        transform_responses_api_tools_to_chat_completion_tools for the tools list.
        """
        if chat_completion_tools is None or not chat_completion_tools:
            return []
        result: Final[list[dict[str, object]]] = []
        for tool in chat_completion_tools:
            if tool.get("type") == "function":
                fn = cast(_ToolFunctionDefinition, tool.get("function") or {})
                parameters = dict(fn.get("parameters", {}) or {})
                if not parameters or "type" not in parameters:
                    parameters["type"] = "object"
                responses_tool: dict[str, object] = {
                    "type": "function",
                    "name": fn.get("name") or "",
                    "description": fn.get("description") or "",
                    "parameters": parameters,
                    "strict": fn.get("strict", False) or False,
                }
                if tool.get("cache_control") is not None:
                    responses_tool["cache_control"] = tool.get("cache_control")
                if tool.get("defer_loading") is not None:
                    responses_tool["defer_loading"] = tool.get("defer_loading")
                if tool.get("allowed_callers") is not None:
                    responses_tool["allowed_callers"] = tool.get("allowed_callers")
                if tool.get("input_examples") is not None:
                    responses_tool["input_examples"] = tool.get("input_examples")
                if tool.get("eager_input_streaming") is not None:
                    responses_tool["eager_input_streaming"] = tool.get("eager_input_streaming")
                result.append(responses_tool)
            else:
                # mcp or other: pass through unchanged
                result.append(dict(tool))
        return result

    @staticmethod
    def request_tools(responses_api_request: Mapping[str, object] | None) -> ResponseTools:
        """The request's tools, keeping the entries that are objects."""
        raw_tools: Final = responses_api_request.get("tools") if responses_api_request is not None else None
        return _tool_mappings(raw_tools) if raw_tools is not None else None

    @staticmethod
    def _namespace_member_names(tool: Mapping[str, object]) -> tuple[str, ...]:
        return tuple(
            str(member.get("name") or "")
            for member in _tool_mappings(tool.get("tools"))
            if member.get("type") == "function"
        )

    @staticmethod
    def self_named_namespace_members(tools: ResponseTools) -> frozenset[str]:
        """Names of ``namespace`` tools that hold a function tool of their own name.

        Such a call comes back as namespace == name too, so it keeps the joined ``name__name`` form,
        and a deferred top-level tool of that name does not get the namespace == name shape.
        """
        return frozenset(
            str(tool.get("name") or "")
            for tool in tools or ()
            if tool.get("type") == "namespace"
            and str(tool.get("name") or "") in LiteLLMCompletionResponsesConfig._namespace_member_names(tool)
        )

    @staticmethod
    def deferred_top_level_names(tools: ResponseTools) -> frozenset[str]:
        """Names of deferred top-level function tools that travel as namespace == name.

        Only ``defer_loading is True`` counts here: the request path rejects other values, and
        callers that only read the input (token counting under drop_params) must not raise.
        """
        self_named: Final = LiteLLMCompletionResponsesConfig.self_named_namespace_members(tools)
        return frozenset(
            str(tool.get("name") or "")
            for tool in tools or ()
            if tool.get("type") == "function"
            and tool.get("defer_loading") is True
            and tool.get("name")
            and str(tool.get("name") or "") not in self_named
        )

    @staticmethod
    def _namespace_entries(tools: ResponseTools) -> tuple[tuple[str, str], ...]:
        return tuple(
            (str(tool.get("name") or ""), member_name)
            for tool in tools or ()
            if tool.get("type") == "namespace"
            for member_name in LiteLLMCompletionResponsesConfig._namespace_member_names(tool)
        )

    @staticmethod
    def member_chat_names(
        tools: ResponseTools, member_name: Callable[[str, str], str] = chat_member_name
    ) -> Mapping[str, str]:
        return MappingProxyType(
            {
                qualified_member_name(namespace, member): member_name(namespace, member)
                for namespace, member in LiteLLMCompletionResponsesConfig._namespace_entries(tools)
            }
        )

    @staticmethod
    def sent_tool_names(
        tools: ResponseTools, member_name: Callable[[str, str], str] = chat_member_name
    ) -> SentToolNames:
        return SentToolNames(
            member_chat_names=LiteLLMCompletionResponsesConfig.member_chat_names(tools, member_name),
            self_named_namespace_members=LiteLLMCompletionResponsesConfig.self_named_namespace_members(tools),
        )

    @staticmethod
    def _chat_tool_choice(tool_choice: object, tools: ResponseTools) -> object:
        chat_tool_choice: Final = LiteLLMCompletionResponsesConfig._transform_tool_choice(tool_choice)
        match chat_tool_choice:
            case {"type": "function", "function": {"name": str(forced_name)}}:
                chat_names: Final = LiteLLMCompletionResponsesConfig.member_chat_names(tools)
                return {"type": "function", "function": {"name": chat_names.get(forced_name, forced_name)}}
            case _:
                return chat_tool_choice

    @staticmethod
    def namespace_tool_name_map(
        tools: ResponseTools, request_input: str | ResponseInputParam | None = None
    ) -> NamespaceNameMap:
        """The tool the caller gets back for each name the provider may call.

        This is the one answer the response conversion and the tool permission guardrail both read. Namespaced
        calls in the history count too, since a resumed turn can replay a call to a tool the client has not
        listed again yet, and a custom tool's name never maps to a namespace tool because it comes back as that
        custom tool.
        """
        namespace_entries: Final = LiteLLMCompletionResponsesConfig._namespace_entries(tools)
        top_level_function_names: Final = frozenset(
            str(tool.get("name") or "") for tool in tools or () if tool.get("type") == "function"
        )
        unqualified_counts: Final = MappingProxyType(
            {
                tool_name: sum(1 for _, candidate_name in namespace_entries if candidate_name == tool_name)
                for tool_name in frozenset(tool_name for _, tool_name in namespace_entries)
            }
        )
        unambiguous_entries: Final = tuple(
            (tool_name, NamespaceMember(namespace, tool_name))
            for namespace, tool_name in namespace_entries
            if tool_name not in top_level_function_names and unqualified_counts[tool_name] == 1
        )
        qualified_entries: Final = tuple(
            (chat_member_name(namespace, tool_name), NamespaceMember(namespace, tool_name))
            for namespace, tool_name in namespace_entries
        )
        # The OpenAI Agents SDK reserves namespace == name for a deferred top-level tool (agents/_tool_identity.py)
        deferred_top_level_entries: Final = tuple(
            (name, DeferredTopLevelTool(name))
            for name in LiteLLMCompletionResponsesConfig.deferred_top_level_names(tools)
        )
        history_entries: Final = tuple(
            (chat_name, NamespaceMember(namespace, tool_name))
            for namespace, tool_name in LiteLLMCompletionResponsesConfig._history_namespace_calls(request_input)
            if (chat_name := chat_member_name(namespace, tool_name)) not in top_level_function_names
        )
        entries: Final = dict(history_entries + unambiguous_entries + qualified_entries + deferred_top_level_entries)
        custom_tool_names: Final = extract_custom_tool_names(tools)
        return MappingProxyType(
            {sent_name: tool for sent_name, tool in entries.items() if sent_name not in custom_tool_names}
        )

    @staticmethod
    def _history_namespace_calls(request_input: str | ResponseInputParam | None) -> frozenset[tuple[str, str]]:
        return frozenset(
            (str(item.get("namespace")), str(item.get("name")))
            for item in _tool_mappings(request_input)
            if item.get("type") == "function_call"
            and item.get("namespace")
            and item.get("name")
            and item.get("namespace") != item.get("name")
        )

    @staticmethod
    def _restore_namespace_tool_name(tool_name: str, names: NamespaceNameMap) -> tuple[str, str | None]:
        mapped: Final = names.get(tool_name)
        if mapped is None:
            return tool_name, None
        return mapped.name, mapped.returned_namespace

    @staticmethod
    def transform_chat_completion_tools_to_responses_tools(
        chat_completion_response: ModelResponse,
        responses_api_request: ResponsesAPIOptionalRequestParams | None = None,
        request_input: str | ResponseInputParam | None = None,
    ) -> list[
        ResponseFunctionToolCall
        | ResponseFunctionWebSearch
        | CustomToolCallOutputItem
        | OutputToolSearchCall
        | OutputToolSearchOutput
        | ResponseComputerToolCall
    ]:
        """
        Transform a Chat Completion tools into a Responses API tools.

        For custom tools (e.g. apply_patch), returns CustomToolCallOutputItem
        with ``type="custom_tool_call"``. For regular function tools, returns
        ``ResponseFunctionToolCall`` with ``type="function_call"``. A provider-side
        tool search call made for a request's ``tool_search`` tool returns
        ``OutputToolSearchCall`` with ``type="tool_search_call"``, followed by
        an ``OutputToolSearchOutput`` listing the tools it loaded.
        """
        request_tools: Final = LiteLLMCompletionResponsesConfig.request_tools(responses_api_request)
        custom_tool_names: Final = extract_custom_tool_names(request_tools)
        namespace_tool_names: Final = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            request_tools, request_input
        )
        tool_search: Final = tool_search_routing(request_tools)
        computer_use_requested: Final = requests_openai_computer_use(request_tools)

        all_chat_completion_tools: Final[list[ChatCompletionMessageToolCall]] = []
        for choice in chat_completion_response.choices:
            if isinstance(choice, Choices):
                for tool_call in (*anthropic_server_tool_calls(choice.message), *(choice.message.tool_calls or ())):
                    all_chat_completion_tools.append(tool_call)
                    if openai_computer_call_for(tool_call, computer_use_requested) is None:
                        TOOL_CALLS_CACHE.set_cache(key=tool_call.id, value=tool_call)

        web_search_calls: Final = LiteLLMCompletionResponsesConfig._web_search_calls_by_call_id(
            chat_completion_response
        )
        responses_tools: Final[
            list[
                ResponseFunctionToolCall
                | ResponseFunctionWebSearch
                | CustomToolCallOutputItem
                | OutputToolSearchCall
                | ResponseComputerToolCall
            ]
        ] = []
        for tool in all_chat_completion_tools:
            if tool.type == "function":
                function_definition = tool.function
                tool_name = function_definition.name or ""
                tool_id = tool.id or ""
                tool_arguments = serialize_tool_call_arguments(function_definition.get("arguments"))

                if (
                    hosted_tool_call := LiteLLMCompletionResponsesConfig._server_tool_call_item(
                        tool_id, tool_name, tool_arguments, web_search_calls, tool_search
                    )
                    or openai_computer_call_for(tool, computer_use_requested)
                ) is not None:
                    responses_tools.append(hosted_tool_call)
                elif is_custom_tool_call(tool_name, custom_tool_names):
                    # Build custom_tool_call output item
                    input_str = unwrap_custom_tool_arguments(tool_arguments)
                    custom_item = CustomToolCallOutputItem(
                        type="custom_tool_call",
                        call_id=tool_id,
                        id=openai_shaped_tool_call_item_id("custom_tool_call", tool_id),
                        name=tool_name,
                        input=input_str,
                        status=_tool_call_status(function_definition),
                    )
                    responses_tools.append(custom_item)
                else:
                    # Build regular function_call output item
                    restore_name = LiteLLMCompletionResponsesConfig._restore_namespace_tool_name
                    tool_name, namespace = restore_name(tool_name, namespace_tool_names)

                    provider_specific_fields = _tool_call_provider_fields(tool, function_definition)

                    output_tool_call: ResponseFunctionToolCall = ResponseFunctionToolCall(
                        name=tool_name,
                        arguments=tool_arguments or "{}",
                        call_id=tool_id,
                        id=openai_shaped_tool_call_item_id("function_call", tool_id),
                        type="function_call",
                        status=_tool_call_status(function_definition),
                    )
                    if namespace:
                        output_tool_call.namespace = namespace

                    # Pass through provider_specific_fields as-is if present
                    if provider_specific_fields:
                        setattr(
                            output_tool_call,
                            "provider_specific_fields",
                            provider_specific_fields,
                        )

                    responses_tools.append(output_tool_call)
        return list(
            with_tool_search_outputs(
                responses_tools,
                tool_search_results_by_call_id(
                    choice.message.provider_specific_fields for choice in chat_completion_response.choices
                ),
                request_tools,
            )
        )

    @staticmethod
    def _server_tool_call_item(
        tool_id: str,
        tool_name: str,
        tool_arguments: str,
        web_search_calls: Mapping[str, ResponseFunctionWebSearch],
        tool_search: ToolSearchRouting,
    ) -> ResponseFunctionWebSearch | OutputToolSearchCall | None:
        web_search_call: Final = web_search_calls.get(tool_id)
        if web_search_call is not None:
            return web_search_call
        execution: Final = tool_search.execution_of(tool_id, tool_name)
        if execution is None:
            return None
        return build_tool_search_call(tool_id, tool_arguments, "completed", execution)

    @staticmethod
    def _web_search_calls_by_call_id(
        chat_completion_response: ModelResponse,
    ) -> Mapping[str, ResponseFunctionWebSearch]:
        calls: Final[dict[str, ResponseFunctionWebSearch]] = {}  # mutable-ok: indexes provider-built calls
        for choice in chat_completion_response.choices:
            provider_fields = choice.message.provider_specific_fields
            if not isinstance(provider_fields, Mapping):
                continue
            web_search_calls = provider_fields.get("web_search_calls")
            items = (
                web_search_calls.values()
                if isinstance(web_search_calls, Mapping)
                else web_search_calls
                if isinstance(web_search_calls, Sequence)
                else ()
            )
            for item in items:
                try:
                    call = (
                        item
                        if isinstance(item, ResponseFunctionWebSearch)
                        else ResponseFunctionWebSearch.model_validate(item)
                    )
                except (TypeError, ValueError):
                    continue
                calls[call.id.removeprefix("ws_")] = call
        return MappingProxyType(calls)

    @staticmethod
    def _map_chat_completion_finish_reason_to_responses_status(
        finish_reason: str | None,
    ) -> ResponsesAPIStatus:
        """
        Map chat completion finish_reason to responses API status.

        Chat completion finish_reason values include: "stop", "length", "tool_calls", "content_filter", "function_call", "refusal"
        Responses API status values are: "completed", "failed", "in_progress", "cancelled", "queued", "incomplete"

        Args:
            finish_reason: The finish_reason from a chat completion response

        Returns:
            The corresponding responses API status value (one of ResponsesAPIStatus)
        """
        if finish_reason is None:
            return "incomplete"

        # Map finish reasons to status
        if finish_reason in ["stop", "tool_calls", "function_call"]:
            return "completed"
        elif finish_reason in ["length", "content_filter", "refusal"]:
            return "incomplete"
        else:
            # Default to completed for unknown finish reasons
            return "completed"

    @staticmethod
    def _is_paused_turn(choice: Choices) -> bool:
        return anthropic_stop_reason(choice.message) == "pause_turn"

    @staticmethod
    def responses_status_for_choice(choice: Choices) -> ResponsesAPIStatus:
        if LiteLLMCompletionResponsesConfig._is_paused_turn(choice):
            return "completed"
        return LiteLLMCompletionResponsesConfig._map_chat_completion_finish_reason_to_responses_status(
            choice.finish_reason
        )

    @staticmethod
    def _incomplete_details_for_finish_reason(
        finish_reason: str | None,
        existing: IncompleteDetails | None,
        completion_tokens: int | None = None,
        max_output_tokens: int | None = None,
    ) -> IncompleteDetails | None:
        if existing is not None:
            return existing
        if finish_reason is None:
            hit_cap: Final = (
                completion_tokens is not None
                and max_output_tokens is not None
                and completion_tokens >= max_output_tokens
            )
            return IncompleteDetails(reason="max_output_tokens") if hit_cap else None
        reason: Final = _INCOMPLETE_REASON_BY_FINISH_REASON.get(finish_reason)
        return IncompleteDetails(reason=reason) if reason is not None else None

    @staticmethod
    def tool_call_id_from_responses_item(item_id: str | None, call_id: str | None) -> str:
        """Bedrock Mantle returns a non-unique, index-based ``call_id`` (``call_0``,
        ``call_1``, ... that resets every response) alongside a unique ``id``
        (``fc_...``). ``call_id`` is the canonical Responses API correlation key, so
        prefer it; fall back to the unique ``id`` only when ``call_id`` is absent or
        in that degenerate index form, otherwise multi-turn tool calls collide and an
        agent cannot correlate its tool results."""
        if call_id and re.fullmatch(r"call_\d+", call_id) is None:
            return call_id
        return item_id or call_id or ""

    _tool_call_id_from_responses_item = tool_call_id_from_responses_item

    @staticmethod
    def convert_response_function_tool_call_to_chat_completion_tool_call(
        tool_call_item: object,
        index: int = 0,
    ) -> dict[str, object]:
        """
        Convert ResponseFunctionToolCall to ChatCompletionToolCallChunk format.

        Args:
            tool_call_item: ResponseFunctionToolCall object or similar with name, arguments, call_id
            index: The index of this tool call

        Returns:
            Dictionary in ChatCompletionToolCallChunk format
        """
        item: Final = cast(  # cast-ok: duck-typed tool call item, .get access guarded by hasattr below
            _ResponsesToolCallItem, tool_call_item
        )
        # Extract provider_specific_fields if present
        provider_specific_fields: object = getattr(tool_call_item, "provider_specific_fields", None)
        if provider_specific_fields and not isinstance(provider_specific_fields, dict):
            provider_specific_fields = _attribute_fields(provider_specific_fields)
        elif hasattr(tool_call_item, "get") and callable(item.get):
            provider_fields: Final = item.get("provider_specific_fields")
            if provider_fields:
                provider_specific_fields = (
                    cast("dict[str, object]", provider_fields)  # cast-ok: passed through as-is, keys unvalidated
                    if isinstance(provider_fields, dict)
                    else _attribute_fields(provider_fields)
                )

        namespace: Final = getattr(tool_call_item, "namespace", None)
        merged_provider_fields: Final = {
            **(provider_specific_fields if isinstance(provider_specific_fields, dict) else {}),
            **({"namespace": namespace} if isinstance(namespace, str) else {}),
        }
        function_dict: Final[dict[str, object]] = {
            "name": item.name,
            "arguments": item.arguments,
        }

        if merged_provider_fields:
            function_dict["provider_specific_fields"] = merged_provider_fields

        tool_call_dict: Final[dict[str, object]] = {
            "id": LiteLLMCompletionResponsesConfig.tool_call_id_from_responses_item(
                getattr(tool_call_item, "id", None),
                getattr(tool_call_item, "call_id", None),
            ),
            "function": function_dict,
            "type": "function",
            "index": index,
        }

        if merged_provider_fields:
            tool_call_dict["provider_specific_fields"] = merged_provider_fields

        return tool_call_dict

    @staticmethod
    def convert_apply_patch_tool_call_to_chat_completion_tool_call(
        tool_call_item: "ResponseApplyPatchToolCall",
        index: int = 0,
    ) -> dict[str, object]:
        """
        Convert ResponseApplyPatchToolCall to ChatCompletionToolCallChunk format.

        The operation (create_file / update_file / delete_file) is serialised
        as JSON so it appears in function.arguments, just like any other
        tool call.

        Args:
            tool_call_item: ResponseApplyPatchToolCall object with call_id and operation
            index: The index of this tool call

        Returns:
            Dictionary in ChatCompletionToolCallChunk format
        """
        import json

        operation_dict: Final = tool_call_item.operation.model_dump()
        tool_call_dict: Final[dict[str, object]] = {
            "id": tool_call_item.call_id,
            "function": {
                "name": "apply_patch",
                "arguments": json.dumps(operation_dict),
            },
            "type": "function",
            "index": index,
        }
        return tool_call_dict

    @staticmethod
    def transform_chat_completion_response_to_responses_api_response(
        request_input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        chat_completion_response: ModelResponse | dict,
        earlier_searches: Sequence[Mapping[str, object]] = (),
    ) -> ResponsesAPIResponse:
        """
        Transform a Chat Completion response into a Responses API response
        """
        if isinstance(chat_completion_response, dict):
            chat_completion_response = ModelResponse(**chat_completion_response)
        choices: Final[list[Choices]] = getattr(chat_completion_response, "choices", [])
        finish_reason: Final = choices[0].finish_reason if choices else None
        paused_turn: Final = bool(choices) and LiteLLMCompletionResponsesConfig._is_paused_turn(choices[0])

        echoed: Final = echoable_request_params(responses_api_request)
        chat_usage: Final = getattr(chat_completion_response, "usage", None)
        incomplete_details: Final = (
            None
            if paused_turn
            else LiteLLMCompletionResponsesConfig._incomplete_details_for_finish_reason(
                finish_reason=finish_reason,
                existing=getattr(chat_completion_response, "incomplete_details", None),
                completion_tokens=getattr(chat_usage, "completion_tokens", None),
                max_output_tokens=echoed.get("max_output_tokens"),
            )
        )

        responses_api_response: Final[ResponsesAPIResponse] = ResponsesAPIResponse(
            id=chat_completion_response.id,
            created_at=chat_completion_response.created,
            model=chat_completion_response.model,
            object="response",
            error=getattr(chat_completion_response, "error", None),
            incomplete_details=incomplete_details,
            instructions=echoed.get("instructions"),
            metadata=echoed.get("metadata") or {},
            output=LiteLLMCompletionResponsesConfig._transform_chat_completion_choices_to_responses_output(
                chat_completion_response=chat_completion_response,
                choices=getattr(chat_completion_response, "choices", []),
                responses_api_request=responses_api_request,
                request_input=request_input,
                earlier_searches=earlier_searches,
            ),
            parallel_tool_calls=echoed.get("parallel_tool_calls", False),
            temperature=echoed.get("temperature"),
            tool_choice=LiteLLMCompletionResponsesConfig.transform_tool_choice_for_responses_api_response(
                responses_api_request.get("tool_choice")
            ),
            tools=echoed.get("tools") or [],
            top_p=echoed.get("top_p"),
            max_output_tokens=echoed.get("max_output_tokens"),
            previous_response_id=echoed.get("previous_response_id"),
            reasoning=echoed_reasoning(responses_api_request),
            status=(
                LiteLLMCompletionResponsesConfig.responses_status_for_choice(choices[0]) if choices else "incomplete"
            ),
            text=echoed.get("text") or {},
            truncation=echoed.get("truncation"),
            usage=LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
                chat_completion_response=chat_completion_response
            ),
            user=echoed.get("user"),
            store=echoed.get("store"),
        )
        chat_completion_hidden_params: Final = get_hidden_params_storage(chat_completion_response)
        set_hidden_params(
            responses_api_response,
            chat_completion_hidden_params if chat_completion_hidden_params is not None else {},
        )

        # Surface provider-specific fields (generic passthrough from any provider)
        response_hidden_params: Final = get_hidden_params(responses_api_response)
        provider_fields: Final = (
            response_hidden_params.get("provider_specific_fields") if response_hidden_params is not None else None
        )
        if provider_fields:
            setattr(responses_api_response, "provider_specific_fields", provider_fields)

        return responses_api_response

    @staticmethod
    def _transform_chat_completion_choices_to_responses_output(
        chat_completion_response: ModelResponse,
        choices: list[Choices],
        responses_api_request: ResponsesAPIOptionalRequestParams | None = None,
        request_input: str | ResponseInputParam | None = None,
        earlier_searches: Sequence[Mapping[str, object]] = (),
    ) -> list[
        GenericResponseOutputItem
        | OutputCodeInterpreterCall
        | OutputFunctionToolCall
        | OutputImageGenerationCall
        | ResponseFunctionToolCall
        | ResponseFunctionWebSearch
        | CustomToolCallOutputItem
        | OutputToolSearchCall
        | OutputToolSearchOutput
        | ResponseCompactionItem
        | ResponseComputerToolCall
    ]:
        responses_output: list[
            GenericResponseOutputItem
            | OutputCodeInterpreterCall
            | OutputFunctionToolCall
            | OutputImageGenerationCall
            | ResponseFunctionToolCall
            | ResponseFunctionWebSearch
            | CustomToolCallOutputItem
            | OutputToolSearchCall
            | OutputToolSearchOutput
            | ResponseCompactionItem
            | ResponseComputerToolCall
        ] = []

        tool_items: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
            chat_completion_response=chat_completion_response,
            responses_api_request=responses_api_request,
            request_input=request_input,
        )
        code_interpreter_calls: Final = LiteLLMCompletionResponsesConfig.code_interpreter_calls_by_id(
            chat_completion_response
        )
        server_executed_calls: Final = tuple(
            filter(None, (_code_interpreter_call_replacing(item, code_interpreter_calls) for item in tool_items))
        )
        client_tool_items: Final = tuple(
            item for item in tool_items if _code_interpreter_call_replacing(item, code_interpreter_calls) is None
        )

        responses_output.extend(LiteLLMCompletionResponsesConfig._extract_compaction_output_items(choices))
        reasoning_items: Final = LiteLLMCompletionResponsesConfig._extract_reasoning_output_items(
            chat_completion_response, choices
        )
        message_items: Final = LiteLLMCompletionResponsesConfig._extract_message_output_items(
            chat_completion_response, choices
        )
        steps_in_written_order: Final = LiteLLMCompletionResponsesConfig._server_steps_in_written_order(
            choices, reasoning_items, message_items, server_executed_calls
        )
        written_order: Final = (
            steps_in_written_order
            or LiteLLMCompletionResponsesConfig._reasoning_and_text_in_written_order(
                choices, reasoning_items, message_items
            )
            or ()
        )
        leading_reasoning: Final = sum(1 for item in written_order[:1] if item.type == "reasoning")
        responses_output.extend(written_order[:leading_reasoning] if written_order else reasoning_items)
        responses_output.extend(() if steps_in_written_order else server_executed_calls)
        responses_output.extend(
            with_requested_web_search_action(call, request_input, earlier_searches)
            for call in LiteLLMCompletionResponsesConfig._unclaimed_web_search_calls(chat_completion_response, choices)
        )
        responses_output.extend(written_order[leading_reasoning:] if written_order else message_items)
        responses_output.extend(client_tool_items)
        responses_output.extend(LiteLLMCompletionResponsesConfig.late_code_interpreter_calls(chat_completion_response))

        server_tool_call_ids: Final = LiteLLMCompletionResponsesConfig._server_tool_call_ids(choices)
        return [
            item
            for item in responses_output
            if not (
                getattr(item, "type", None) == "function_call"
                and getattr(item, "call_id", None) in server_tool_call_ids
            )
        ]

    @staticmethod
    def _unclaimed_web_search_calls(
        chat_completion_response: ModelResponse, choices: Sequence[Choices]
    ) -> tuple[ResponseFunctionWebSearch, ...]:
        claimed_call_ids: Final = frozenset(
            tool_call.id
            for tool_call in chain.from_iterable(
                (*anthropic_server_tool_calls(choice.message), *(choice.message.tool_calls or ())) for choice in choices
            )
        )
        web_search_calls: Final = LiteLLMCompletionResponsesConfig._web_search_calls_by_call_id(
            chat_completion_response
        )
        return tuple(call for call_id, call in web_search_calls.items() if call_id not in claimed_call_ids)

    @staticmethod
    def _server_tool_call_ids(choices: Sequence[Choices]) -> frozenset[str]:
        server_tool_calls: Final = chain.from_iterable(
            anthropic_server_tool_calls(choice.message) for choice in choices
        )
        return frozenset(tool_call.id for tool_call in server_tool_calls)

    @staticmethod
    def _extract_tool_result_output_items(
        chat_completion_response: ModelResponse,
    ) -> list[object]:
        """Extract pre-built code_interpreter_call output items from provider_specific_fields.

        Provider transformers (e.g. Anthropic) convert their native tool results
        into OutputCodeInterpreterCall objects and store them in
        provider_specific_fields["code_interpreter_results"]. This method
        simply retrieves them — no provider-specific parsing here.
        """
        output_items: Final[list[object]] = []
        for choice in chat_completion_response.choices or []:
            message: object = getattr(choice, "message", None)
            if not message:
                continue
            psf = getattr(message, "provider_specific_fields", None)
            if not psf or not isinstance(psf, dict):
                continue
            results = psf.get("code_interpreter_results")
            if results and isinstance(results, list):
                for item in results:
                    # In the streaming path, items are plain dicts after
                    # model_dump() in stream_chunk_builder.  Reconstruct
                    # Pydantic objects so responses_output has a uniform type.
                    if isinstance(item, dict):
                        output_items.append(OutputCodeInterpreterCall(**item))
                    else:
                        output_items.append(item)
        return output_items

    @staticmethod
    def code_interpreter_calls_by_id(
        chat_completion_response: ModelResponse,
    ) -> Mapping[str, OutputCodeInterpreterCall]:
        extracted: Final = parts_of(
            LiteLLMCompletionResponsesConfig._extract_tool_result_output_items(chat_completion_response)
        )
        return MappingProxyType(
            {
                **{call.id: call for call in _code_execution_calls_awaiting_result(chat_completion_response)},
                **{item.id: item for item in extracted if isinstance(item, OutputCodeInterpreterCall)},
            }
        )

    @staticmethod
    def late_code_interpreter_calls(chat_completion_response: ModelResponse) -> tuple[OutputCodeInterpreterCall, ...]:
        """
        Claude returns a code step's result one response after the step when the step
        shared its response with a client tool call.
        """
        steps_in_response: Final = frozenset(
            call.id
            for call in chain.from_iterable(
                anthropic_server_tool_calls(choice.message) for choice in chat_completion_response.choices
            )
        )
        return tuple(
            call
            for call in LiteLLMCompletionResponsesConfig.code_interpreter_calls_by_id(chat_completion_response).values()
            if call.id not in steps_in_response
        )

    @staticmethod
    def _extract_compaction_output_items(choices: Sequence[Choices]) -> tuple[ResponseCompactionItem, ...]:
        item: Final = compaction_output_item(choices[0].message.provider_specific_fields) if choices else None
        return () if item is None else (item,)

    @staticmethod
    def _encode_thinking_blocks(
        message: Message, late_hosted_tool_results: Sequence[Mapping[str, object]] = ()
    ) -> str | None:
        thinking_blocks: Final[Sequence[Mapping[str, object]]] = getattr(message, "thinking_blocks", None) or ()
        return encode_thinking_blocks(thinking_blocks, late_hosted_tool_results)

    @staticmethod
    def _extract_reasoning_output_items(
        chat_completion_response: ModelResponse,
        choices: list[Choices],
    ) -> list[GenericResponseOutputItem]:
        for choice in choices:
            if hasattr(choice, "message") and choice.message:
                message = choice.message
                reasoning_content: str = getattr(message, "reasoning_content", None) or ""
                late_search_ids = frozenset(
                    call.id.removeprefix(WEB_SEARCH_CALL_ID_PREFIX)
                    for call in LiteLLMCompletionResponsesConfig._unclaimed_web_search_calls(
                        chat_completion_response, choices
                    )
                )
                encrypted_content = LiteLLMCompletionResponsesConfig._encode_thinking_blocks(
                    message, hosted_tool_results_of(message.provider_specific_fields, late_search_ids)
                )
                if reasoning_content or encrypted_content:
                    # Only check the first choice for reasoning content
                    return [
                        GenericResponseOutputItem(
                            type="reasoning",
                            id=mint_reasoning_item_id(),
                            status=LiteLLMCompletionResponsesConfig.responses_status_for_choice(choice),
                            role="assistant",
                            content=[
                                OutputText(
                                    type="output_text",
                                    text=text,
                                    annotations=[],
                                )
                                for text in (reasoning_content,)
                                if text
                            ],
                            encrypted_content=encrypted_content,
                        )
                    ]
        return []

    @staticmethod
    def _server_steps_in_written_order(
        choices: Sequence[Choices],
        reasoning_items: Sequence[GenericResponseOutputItem],
        message_items: Sequence[GenericResponseOutputItem | OutputImageGenerationCall],
        server_steps: Sequence[OutputCodeInterpreterCall],
    ) -> tuple[GenericResponseOutputItem | OutputCodeInterpreterCall, ...]:
        """
        Claude signs each thinking block over everything written before it,
        hosted steps included, so a reply that runs code becomes reasoning,
        message, and step items in the order written, as its stream did and as
        a later turn replays it. Empty when a step has no recorded position.
        """
        match choices, reasoning_items:
            case [choice], [] | [_]:
                pass
            case _:
                return ()
        reasoning: Final = reasoning_items[0] if reasoning_items else None
        content: Final = _written_message_text(message_items)
        if content is None:
            return ()
        message: Final = choice.message
        blocks: Final = tuple(
            filter(None, map(as_str_mapping, as_object_list(getattr(message, "thinking_blocks", None)) or ()))
        )
        positions: Final = _server_step_positions(getattr(message, "provider_specific_fields", None))
        placed_steps: Final = tuple(
            _WrittenMark(min(position[0], len(content)), position[1], 0, step)
            for step in server_steps
            if (position := positions.get(step.id)) is not None
        )
        if not placed_steps or len(placed_steps) < len(server_steps):
            return ()
        if blocks and reasoning is None:
            return ()
        marks: Final = tuple(
            sorted(
                (
                    *(
                        _WrittenMark(min(_thinking_text_offset(block), len(content)), index, 1, block)
                        for index, block in enumerate(blocks)
                    ),
                    *placed_steps,
                ),
                key=lambda mark: (mark.text_position, mark.thinking_position, mark.after_steps),
            )
        )
        cuts: Final = tuple(mark.text_position for mark in marks)
        pieces: Final[tuple[str | _WrittenMark, ...]] = (
            *chain.from_iterable(
                (*((content[start:end],) if end > start else ()), mark)
                for start, end, mark in zip((0, *cuts), cuts, marks)
            ),
            *((content[cuts[-1] :],) if len(content) > cuts[-1] else ()),
        )
        groups: Final = tuple((kind, tuple(group)) for kind, group in groupby(pieces, key=_written_piece_kind))
        kinds: Final = tuple(kind for kind, _ in groups)
        late_results: Final = decode_late_hosted_tool_results(getattr(reasoning, "encrypted_content", None))
        return tuple(
            chain.from_iterable(
                _written_items(
                    _WrittenGroup(
                        kind=_written_piece_kind(group[0]),
                        pieces=group,
                        ordinal=kinds[:index].count(kind),
                        is_last_of_kind=kind not in kinds[index + 1 :],
                        follows_text="text" in kinds[:index],
                        ends_the_reply=index == len(groups) - 1,
                    ),
                    reasoning,
                    message_items[0] if message_items else None,
                    late_results,
                )
                for index, (kind, group) in enumerate(groups)
            )
        )

    @staticmethod
    def _reasoning_and_text_in_written_order(
        choices: Sequence[Choices],
        reasoning_items: Sequence[GenericResponseOutputItem],
        message_items: Sequence[GenericResponseOutputItem | OutputImageGenerationCall],
    ) -> tuple[GenericResponseOutputItem, ...] | None:
        """
        A model can write thinking, text, thinking, text in one turn, and each
        thinking block is signed over what came before it. Such a turn becomes
        one reasoning item per run of thinking blocks and one message item per
        text, in the order written, so a client that sends the output back
        returns every block to its place. A block written after text keeps
        ``text_offset`` as 0, since its text sits in the message items before it,
        which tells the request builders it does not open the turn. ``None`` when
        no thinking follows text.
        """
        match reasoning_items, message_items:
            case [reasoning], [
                GenericResponseOutputItem(content=[OutputText() as output_text, *other_parts]) as message
            ]:
                pass
            case _:
                return None
        chat_message: Final = choices[0].message
        written: Final = text_split_at_thinking_blocks(
            chat_message.content, getattr(chat_message, "thinking_blocks", None)
        )
        if written is None:
            return None
        texts: Final = tuple(text for text, _ in written if text)
        text_counts: Final = tuple(accumulate(1 if text else 0 for text, _ in written))
        blocks_by_text_count: Final = MappingProxyType(
            {
                texts_before: tuple(block for _, (_, block) in run if block is not None)
                for texts_before, run in groupby(zip(text_counts, written), key=lambda counted: counted[0])
            }
        )
        runs: Final = tuple(
            tuple(
                {
                    **{key: value for key, value in block.items() if key != "text_offset"},
                    **({"text_offset": 0} if texts_before else {}),
                }
                for block in blocks_by_text_count.get(texts_before, ())
            )
            for texts_before in range(len(texts) + 1)
        )
        first_run: Final = next(index for index, run in enumerate(runs) if run)
        parts_after_last_thinking: Final = bool(other_parts) and not written[-1][0]
        late_results: Final = decode_late_hosted_tool_results(getattr(reasoning, "encrypted_content", None))
        reasoning_by_run: Final = tuple(
            reasoning.model_copy(
                update={
                    "id": reasoning.id if index == first_run else mint_reasoning_item_id(),
                    "content": [
                        OutputText(type="output_text", text=text, annotations=[])
                        for text in ("".join(str(block.get("thinking") or "") for block in run),)
                        if text
                    ],
                    "encrypted_content": encode_thinking_blocks(run, late_results if index == first_run else ()),
                }
            )
            for index, run in enumerate(runs)
        )
        text_ends: Final = tuple(accumulate(map(len, texts)))
        messages: Final = tuple(
            message.model_copy(
                update={
                    "id": message.id if index == 0 else f"msg_{uuid.uuid4()}",
                    "status": message.status if index == len(texts) - 1 and written[-1][0] else "completed",
                    "content": [
                        OutputText(
                            type="output_text",
                            text=text,
                            annotations=[
                                *annotations_within_text(
                                    output_text.annotations or (),
                                    text_ends[index - 1] if index else 0,
                                    text_ends[index] if index < len(texts) - 1 else None,
                                )
                            ],
                        ),
                        *(other_parts if index == len(texts) - 1 and not parts_after_last_thinking else ()),
                    ],
                }
            )
            for index, text in enumerate(texts)
        )
        return (
            *chain.from_iterable(
                (*messages[max(index - 1, 0) : index], *((reasoning_by_run[index],) if run else ()))
                for index, run in enumerate(runs)
            ),
            *(
                (message.model_copy(update={"id": f"msg_{uuid.uuid4()}", "content": [*other_parts]}),)
                if parts_after_last_thinking
                else ()
            ),
        )

    @staticmethod
    def _extract_image_generation_output_items(
        choice: Choices,
    ) -> list[OutputImageGenerationCall]:
        """
        Extract image generation outputs from a choice that contains images.

        Transforms message.images from chat completion format:
        {
            'image_url': {'url': 'data:image/png;base64,iVBORw0...'},
            'type': 'image_url',
            'index': 0
        }

        To Responses API format:
        {
            'type': 'image_generation_call',
            'id': 'ig_...',
            'status': 'completed',
            'result': 'iVBORw0...'  # Pure base64 without data: prefix
        }
        """
        image_generation_items: Final[list[OutputImageGenerationCall]] = []

        images: Final = getattr(choice.message, "images", [])
        if not images:
            return image_generation_items

        for image_item in _DICT_ITEMS_LIST_ADAPTER.validate_python(images):
            # Extract base64 from data URL
            image_url = _TEXT_ADAPTER.validate_python(
                _ANY_KEY_DICT_ADAPTER.validate_python(image_item.get("image_url", {})).get("url", "")
            )
            base64_data = LiteLLMCompletionResponsesConfig._extract_base64_from_data_url(image_url)

            if base64_data:
                image_generation_items.append(
                    OutputImageGenerationCall(
                        type="image_generation_call",
                        id=f"ig_{uuid.uuid4()}",
                        status=LiteLLMCompletionResponsesConfig._map_finish_reason_to_image_generation_status(
                            choice.finish_reason
                        ),
                        result=base64_data,
                    )
                )

        return image_generation_items

    @staticmethod
    def _map_finish_reason_to_image_generation_status(
        finish_reason: str | None,
    ) -> Literal["in_progress", "completed", "incomplete", "failed"]:
        """
        Map finish_reason to image generation status.

        Image generation status only supports: in_progress, completed, incomplete, failed
        (does not support: cancelled, queued like general ResponsesAPIStatus)
        """
        if finish_reason == "stop":
            return "completed"
        elif finish_reason == "length":
            return "incomplete"
        elif finish_reason in ["content_filter", "error"]:
            return "failed"
        else:
            # Default to completed for other cases
            return "completed"

    @staticmethod
    def _extract_base64_from_data_url(data_url: str) -> str | None:
        """
        Extract pure base64 string from a data URL.

        Input: 'data:image/png;base64,iVBORw0KGgoAAAANS...'
        Output: 'iVBORw0KGgoAAAANS...'

        If input is already pure base64 (no prefix), return as-is.
        """
        if not data_url:
            return None

        # Check if it's a data URL with prefix
        if data_url.startswith("data:"):
            # Split by comma to separate prefix from base64 data
            parts: Final = data_url.split(",", 1)
            if len(parts) == 2:
                return parts[1]  # Return the base64 part
            return None
        else:
            # Already pure base64
            return data_url

    @staticmethod
    def _extract_message_output_items(
        chat_completion_response: ModelResponse,
        choices: list[Choices],
    ) -> list[GenericResponseOutputItem | OutputImageGenerationCall]:
        message_output_items: Final[list[GenericResponseOutputItem | OutputImageGenerationCall]] = []
        for choice in choices:
            if hasattr(choice.message, "images") and choice.message.images:
                image_generation_items = LiteLLMCompletionResponsesConfig._extract_image_generation_output_items(
                    choice=choice,
                )
                message_output_items.extend(image_generation_items)
                if not choice.message.content:
                    continue
                if (get_hidden_params(chat_completion_response) or {}).get("custom_llm_provider") != "databricks":
                    continue
            if content := LiteLLMCompletionResponsesConfig._message_output_content(choice.message):
                message_output_items.append(
                    GenericResponseOutputItem(
                        type="message",
                        id=f"msg_{uuid.uuid4()}",
                        status=LiteLLMCompletionResponsesConfig.responses_status_for_choice(choice),
                        role=choice.message.role,
                        content=list(content),
                    )
                )
        return message_output_items

    @staticmethod
    def _message_output_content(message: Message) -> tuple[OutputText | ResponseOutputRefusal, ...]:
        refusal: Final = openai_chat_refusal_text(message)
        refusal_parts: Final = (ResponseOutputRefusal(type="refusal", refusal=refusal),) if refusal is not None else ()
        has_text_part: Final = (
            bool(message.content)
            or bool(getattr(message, "annotations", None))
            or (message.content is not None and not refusal_parts)
        )
        text_parts: Final = (
            (LiteLLMCompletionResponsesConfig._transform_chat_message_to_response_output_text(message),)
            if has_text_part
            else ()
        )
        return (*text_parts, *refusal_parts)

    @staticmethod
    def _transform_chat_message_to_response_output_text(
        message: Message,
    ) -> OutputText:
        annotations: Final = getattr(message, "annotations", None)
        transformed_annotations: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_annotations_to_response_output_annotations(
                annotations=annotations
            )
        )

        return OutputText(
            type="output_text",
            text=message.content or "",
            annotations=transformed_annotations,
        )

    @staticmethod
    def transform_chat_completion_annotations_to_response_output_annotations(
        annotations: Sequence[ChatCompletionAnnotation] | None,
    ) -> list[GenericResponseOutputItemContentAnnotation]:
        response_output_annotations: Final[list[GenericResponseOutputItemContentAnnotation]] = []

        if annotations is None:
            return response_output_annotations

        for annotation in annotations:
            annotation_type = annotation.get("type")
            if annotation_type == "url_citation" and "url_citation" in annotation:
                url_citation = annotation["url_citation"]
                response_output_annotations.append(
                    GenericResponseOutputItemContentAnnotation(
                        type=annotation_type,
                        start_index=url_citation.get("start_index"),
                        end_index=url_citation.get("end_index"),
                        url=url_citation.get("url"),
                        title=url_citation.get("title"),
                    )
                )
            # Handle other annotation types here

        return response_output_annotations

    _transform_chat_completion_annotations_to_response_output_annotations = (
        transform_chat_completion_annotations_to_response_output_annotations
    )

    @staticmethod
    def transform_chat_completion_usage_to_responses_usage(
        chat_completion_response: ModelResponse | Usage,
    ) -> ResponseAPIUsage:
        if isinstance(chat_completion_response, ModelResponse):
            usage: Usage | None = getattr(chat_completion_response, "usage", None)
        else:
            usage = chat_completion_response
        if usage is None:
            return ResponseAPIUsage(
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            )

        speed: Final[object] = getattr(usage, "speed", None)
        response_usage: Final = ResponseAPIUsage.model_validate(
            {
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
                **({} if speed is None else {"speed": speed}),
            }
        )

        # Preserve cost field if it exists (for streaming usage with cost calculation)
        if hasattr(usage, "cost") and usage.cost is not None:
            setattr(response_usage, "cost", usage.cost)

        # Translate prompt_tokens_details to input_tokens_details
        if hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details is not None:
            prompt_details: Final = usage.prompt_tokens_details
            cached_tokens_details: Final = getattr(prompt_details, "cached_tokens_details", None)
            cache_write_tokens: Final = getattr(prompt_details, "cache_write_tokens", None) or getattr(
                prompt_details, "cache_creation_tokens", None
            )
            cache_write_extra: Final[Mapping[str, int]] = (
                MappingProxyType({"cache_write_tokens": cache_write_tokens})
                if cache_write_tokens is not None
                else MappingProxyType({})
            )
            cache_type: Final = getattr(prompt_details, "cache_type", None)
            cache_type_extra: Final[Mapping[str, str]] = (
                MappingProxyType({"cache_type": cache_type}) if cache_type is not None else MappingProxyType({})
            )
            # The cost path reads the grounding counters off the input details, and a realtime
            # session's usage is rebuilt from its own response.done, so dropping them here bills
            # no per-query grounding fee at all.
            grounding_request_counts: Final[Mapping[str, int]] = MappingProxyType(
                {
                    counter: count
                    for counter, count in (
                        ("web_search_requests", getattr(prompt_details, "web_search_requests", None)),
                        (
                            "google_maps_grounding_requests",
                            getattr(prompt_details, "google_maps_grounding_requests", None),
                        ),
                    )
                    if count is not None
                }
            )
            response_usage.input_tokens_details = InputTokensDetails.model_validate(
                {
                    "cached_tokens": prompt_details.cached_tokens if prompt_details.cached_tokens is not None else 0,
                    "text_tokens": prompt_details.text_tokens,
                    "audio_tokens": prompt_details.audio_tokens,
                    "image_tokens": prompt_details.image_tokens,
                    "video_tokens": prompt_details.video_tokens,
                    "cached_tokens_details": (
                        cached_tokens_details if isinstance(cached_tokens_details, CachedTokensDetails) else None
                    ),
                    **cache_write_extra,
                    **cache_type_extra,
                    **grounding_request_counts,
                }
            )

        # Translate completion_tokens_details to output_tokens_details
        if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details is not None:
            completion_details: Final = usage.completion_tokens_details
            reasoning_token_count: Final = getattr(completion_details, "reasoning_tokens", None)
            optional_output_details: Final[dict[str, int]] = {
                field: value
                for field, value in (
                    ("audio_tokens", getattr(completion_details, "audio_tokens", None)),
                    ("text_tokens", getattr(completion_details, "text_tokens", None)),
                    ("image_tokens", getattr(completion_details, "image_tokens", None)),
                )
                if value is not None
            }
            response_usage.output_tokens_details = OutputTokensDetails(
                reasoning_tokens=reasoning_token_count if reasoning_token_count is not None else 0,
                **optional_output_details,
            )

        return response_usage

    _transform_chat_completion_usage_to_responses_usage = transform_chat_completion_usage_to_responses_usage

    @staticmethod
    def transform_text_format_to_response_format(
        text_param: object,
    ) -> dict[str, object] | None:
        """
        Transform Responses API text.format parameter to Chat Completion response_format parameter.

        Responses API text parameter structure:
        {
            "format": {
                "type": "json_schema",
                "name": "schema_name",
                "schema": {...},
                "strict": True
            }
        }

        Chat Completion response_format structure:
        {
            "type": "json_schema",
            "json_schema": {
                "name": "schema_name",
                "schema": {...},
                "strict": True
            }
        }
        """
        if not text_param:
            return None

        if isinstance(text_param, dict):
            format_param: Final = text_param.get("format")
            if format_param and isinstance(format_param, dict):
                format_type: Final = format_param.get("type")

                if format_type == "json_schema":
                    return {
                        "type": "json_schema",
                        "json_schema": {
                            "name": format_param.get("name", "response_schema"),
                            "schema": format_param.get("schema", {}),
                            "strict": format_param.get("strict", False),
                        },
                    }
                elif format_type == "json_object":
                    return {"type": "json_object"}
                elif format_type == "text":
                    return None

        return None
