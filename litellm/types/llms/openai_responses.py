import builtins
import math
from collections.abc import ItemsView, Mapping, Sequence
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Optional, Protocol, TypeAlias, Union

from openai.types.responses.response import (
    IncompleteDetails,
    ResponseOutputItem,
    Tool,
)

if TYPE_CHECKING:
    from openai.types.responses.response_text_config_param import ResponseTextConfigParam as ResponseText
else:
    try:
        from openai.types.responses.response_create_params import Text as ResponseText
    except (ImportError, AttributeError):
        from openai.types.responses.response_text_config_param import ResponseTextConfigParam as ResponseText
from typing import Annotated

from openai.types.responses.response_compaction_item import ResponseCompactionItem
from openai.types.responses.response_create_params import (
    Reasoning,
    ResponseIncludable,
    ResponseInputParam,
    ToolChoice,
    ToolParam,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import (
    ConfigDict,
    Discriminator,
    Field,
    FieldSerializationInfo,
    NonNegativeInt,
    PrivateAttr,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
)
from typing_extensions import (
    ReadOnly,
    Required,
    TypedDict,
)

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject, LiteLLMBaseModel
from litellm.types.llms.openai import (
    OpenAIChatCompletionLogprobsContent,
    PromptCacheOptions,
    _as_json_object,  # pyright: ignore[reportPrivateUsage]  # one helper shared with the module these types moved out of
)
from litellm.types.responses.main import (
    CustomToolCallOutputItem,
    GenericResponseOutputItem,
    OutputCodeInterpreterCall,
    OutputFunctionToolCall,
    OutputImageGenerationCall,
    OutputToolSearchCall,
    OutputToolSearchOutput,
)

from .base import CachedTokensDetails

_JsonValue: TypeAlias = object
"""Alias for ``object``, usable inside model bodies that declare a field named ``object``."""


class _ModelDumpable(Protocol):
    def model_dump(self) -> object: ...


class _SerializeHandler(Protocol):
    def __call__(self, value: object, /) -> object: ...


def _serialized_by(handler: _SerializeHandler, value: object) -> object:
    return handler(value)


def _as_json_array(value: object) -> Sequence[object] | None:
    return value if isinstance(value, list) else None


class ComputerToolParam(TypedDict, total=False):
    display_height: Required[float]
    """The height of the computer display."""

    display_width: Required[float]
    """The width of the computer display."""

    environment: Required[Literal["mac", "windows", "ubuntu", "browser"] | str]
    """The type of computer environment to control."""

    type: Required[Literal["computer_use_preview"] | str]


class ShellToolParam(TypedDict, total=False):
    """
    Shell tool for Responses API: run commands in hosted containers or local runtime.
    See https://developers.openai.com/api/docs/guides/tools-shell.
    """

    type: Required[Literal["shell"] | str]
    """The type of tool. Use ``\"shell\"``."""

    environment: Required[dict[str, object]]
    """Environment config: ``type`` (e.g. ``\"container_auto\"``, ``\"container_reference\"``, ``\"local\"``), optional ``container_id``, ``network_policy``, ``domain_secrets``, ``skills``."""


class OpenAIToolSearchToolParam(TypedDict, total=False):
    type: Required[ReadOnly[Literal["tool_search"]]]
    execution: ReadOnly[str]


ALL_RESPONSES_API_TOOL_PARAMS: TypeAlias = ToolParam | ComputerToolParam | ShellToolParam | OpenAIToolSearchToolParam


class PromptObject(TypedDict, total=False):
    """Reference to a stored prompt template."""

    id: Required[str]
    """The unique identifier of the prompt template to use."""

    variables: dict | None
    """Variables to substitute into the prompt template."""

    version: str | None
    """Optional version of the prompt template."""


class ContextManagementEntry(TypedDict, total=False):
    """
    Context management configuration entry for a request.
    See https://developers.openai.com/api/docs/guides/compaction.
    """

    type: str
    """The context management entry type. Currently only ``'compaction'`` is supported."""

    compact_threshold: int
    """Token threshold at which compaction is triggered for this entry. Minimum 1000."""


class ResponsesAPIStreamOptions(TypedDict, total=False):
    include_obfuscation: bool


class ResponsesAPIModeration(TypedDict, total=False):
    model: Required[ReadOnly[str]]


class ResponsesAPIBackgroundOptions(TypedDict, total=False):
    completion_window: ReadOnly[Literal["soonest", "2h", "8h"]]
    continuation_id: ReadOnly[str]


class ResponsesAPIOptionalRequestParams(TypedDict, total=False):
    """TypedDict for Optional parameters supported by the responses API."""

    include: list[ResponseIncludable] | None
    instructions: str | None
    max_output_tokens: int | None
    metadata: Mapping[str, object] | None
    parallel_tool_calls: bool | None
    previous_response_id: str | None
    reasoning: Reasoning | None
    store: bool | None
    background: bool | None
    background_options: ReadOnly[ResponsesAPIBackgroundOptions | None]
    stream: bool | None
    temperature: float | None
    text: Optional["ResponseText"]
    tool_choice: ToolChoice | None
    tools: list[ALL_RESPONSES_API_TOOL_PARAMS] | None
    top_p: float | None
    truncation: Literal["auto", "disabled"] | None
    user: str | None
    service_tier: str | None
    safety_identifier: str | None
    prompt: PromptObject | None
    max_tool_calls: int | None
    prompt_cache_key: str | None
    prompt_cache_retention: str | None
    prompt_cache_options: ReadOnly[PromptCacheOptions | None]
    moderation: ReadOnly[ResponsesAPIModeration | None]
    stream_options: ResponsesAPIStreamOptions | None
    top_logprobs: int | None
    partial_images: int | None  # Number of partial images to generate (1-3) for streaming image generation
    context_management: list[ContextManagementEntry] | None
    """Context management configuration. E.g. [{\"type\": \"compaction\", \"compact_threshold\": 200000}] for server-side compaction (minimum 1000)."""


class ResponsesAPIRequestParams(ResponsesAPIOptionalRequestParams, total=False):
    """TypedDict for request parameters supported by the responses API."""

    input: Required[ReadOnly[str | ResponseInputParam]]
    model: Required[ReadOnly[str]]


class OutputTokensDetails(BaseLiteLLMOpenAIResponseObject):
    audio_tokens: int | None = None

    reasoning_tokens: int | None = None

    text_tokens: int | None = None

    model_config = {"extra": "allow"}


class CacheWriteTokensDetails(BaseLiteLLMOpenAIResponseObject):
    ttl_30m_tokens: int
    ttl_12h_tokens: int

    model_config = ConfigDict(extra="allow", frozen=True)


def _is_none(value: object) -> bool:
    return value is None


class InputTokensDetails(BaseLiteLLMOpenAIResponseObject):
    audio_tokens: int | None = None
    cached_tokens: int = 0
    cached_tokens_details: CachedTokensDetails | None = None
    cache_write_tokens: int | None = Field(default=None, exclude_if=_is_none)
    cache_write_tokens_details: CacheWriteTokensDetails | None = Field(default=None, exclude_if=_is_none)
    image_tokens: int | None = None
    text_tokens: int | None = None
    video_tokens: int | None = None

    model_config = {"extra": "allow"}


class ResponseAPIUsage(BaseLiteLLMOpenAIResponseObject):
    input_tokens: int
    """The number of input tokens."""

    input_tokens_details: InputTokensDetails | None = None
    """A detailed breakdown of the input tokens."""

    output_tokens: int
    """The number of output tokens."""

    output_tokens_details: OutputTokensDetails | None = None
    """A detailed breakdown of the output tokens."""

    total_tokens: int
    """The total number of tokens used."""

    cost: float | None = None
    """The cost of the request."""

    @field_validator("cost", mode="before")
    @classmethod
    def parse_cost(cls, v: object) -> object:
        """Normalise cost: accept either a float or a dict with a ``total_cost`` key."""
        cost: Final = v.get("total_cost") if isinstance(v, dict) else v
        if isinstance(cost, float) and not math.isfinite(cost):
            verbose_logger.warning("Dropping a non-finite provider usage cost")
            return None
        return cost

    model_config = ConfigDict(extra="allow")


class WebSearchToolUsage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    num_requests: NonNegativeInt


class ImageGenTokenDetails(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    image_tokens: NonNegativeInt = 0
    text_tokens: NonNegativeInt = 0


class ImageGenToolUsage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    total_tokens: NonNegativeInt = 0
    input_tokens_details: ImageGenTokenDetails | None = None
    output_tokens_details: ImageGenTokenDetails | None = None


class ResponsesToolUsage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    web_search: WebSearchToolUsage | None = None
    image_gen: ImageGenToolUsage | None = None


ResponsesAPIStatus = Literal["completed", "failed", "in_progress", "cancelled", "queued", "incomplete"]


"""
The status of the response generation.
One of: completed, failed, in_progress, cancelled, queued, or incomplete.
"""


_NULL_DROPPED_REASONING_ITEM_KEYS: Final = frozenset(("status", "content", "encrypted_content"))


def _drops_created_by(value: object, *, drops_set_created_by: bool) -> bool:
    return value is None or drops_set_created_by


def _drops(item_type: object, key: object, value: object, *, drops_set_created_by: bool) -> bool:
    if key == "created_by":
        return _drops_created_by(value, drops_set_created_by=drops_set_created_by)
    return value is None and item_type == "reasoning" and key in _NULL_DROPPED_REASONING_ITEM_KEYS


def _without_created_by(entry: object, *, drops_set_created_by: bool) -> object:
    entry_object: Final = _as_json_object(entry)
    if entry_object is None:
        return entry
    return {
        k: v
        for k, v in entry_object.items()
        if k != "created_by" or not _drops_created_by(v, drops_set_created_by=drops_set_created_by)
    }


def _replayable_output_value(item_type: object, key: object, value: object, *, drops_set_created_by: bool) -> object:
    entries: Final = _as_json_array(value)
    if item_type != "shell_call_output" or key != "output" or entries is None:
        return value
    return [_without_created_by(entry, drops_set_created_by=drops_set_created_by) for entry in entries]


def replayable_responses_item(
    item: Mapping[str, object], *, drops_set_created_by: bool = False
) -> Mapping[str, object]:
    item_type: Final = item.get("type")
    return {
        k: _replayable_output_value(item_type, k, v, drops_set_created_by=drops_set_created_by)
        for k, v in item.items()
        if not _drops(item_type, k, v, drops_set_created_by=drops_set_created_by)
    }


def replayable_responses_input(value: object, *, drops_set_created_by: bool = False) -> object:
    items: Final = _as_json_array(value)
    if items is None:
        return value
    return [
        replayable_responses_item(obj, drops_set_created_by=drops_set_created_by)
        if (obj := _as_json_object(item)) is not None
        else item
        for item in items
    ]


class ResponsesAPIResponse(BaseLiteLLMOpenAIResponseObject):
    id: str
    created_at: int
    error: dict | None = None
    incomplete_details: IncompleteDetails | None = None
    instructions: str | None = None
    metadata: dict | None = None
    model: str | None = None
    object: str | None = None
    output: (
        list[ResponseOutputItem | dict]
        | list[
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
        ]
    )
    parallel_tool_calls: bool | None = None
    temperature: float | None = None
    tool_choice: ToolChoice | None = None
    tools: list[Tool] | list[ResponseFunctionToolCall] | list[dict[str, builtins.object]] | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    previous_response_id: str | None = None
    reasoning: dict[str, builtins.object] | None = None
    status: str | None = None
    text: Union["ResponseText", dict[str, builtins.object]] | None = None
    truncation: Literal["auto", "disabled"] | None = None
    usage: ResponseAPIUsage | None = None
    user: str | None = None
    store: bool | None = None
    # Define private attributes using PrivateAttr
    _hidden_params: dict[str, _JsonValue] = PrivateAttr(default_factory=dict)

    @property
    def hidden_params(self) -> dict[str, builtins.object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, builtins.object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    @field_validator("reasoning", mode="before")
    @classmethod
    def validate_reasoning_to_dict(cls, value: builtins.object) -> builtins.object:
        """Accept API reasoning dict (including effort 'none'/'xhigh'); always store as dict."""
        if value is None:
            return None
        if isinstance(value, dict):
            return value
        if has_attributes(value, _ModelDumpable, "model_dump"):
            return value.model_dump()
        return value

    @field_validator("usage", mode="before")
    @classmethod
    def validate_usage(cls, value: _JsonValue) -> _JsonValue:
        """Convert usage dict to ResponseAPIUsage object if needed"""
        if value is None:
            return value
        if isinstance(value, dict):
            return ResponseAPIUsage(**value)
        return value

    @field_serializer("output", mode="wrap")
    @classmethod
    def _serialize_output_as_replayable(
        cls, value: builtins.object, handler: SerializerFunctionWrapHandler, _info: FieldSerializationInfo
    ):
        """
        Drop the nulls the SDK types default in but providers never send: created_by on every output item
        (OpenAI rejects it when `output` is replayed as `input`), and status/content/encrypted_content on
        reasoning items (the OpenAI C# SDK crashes on status=null, issue #16824).
        """
        serialized: Final = _serialized_by(handler, value)
        return replayable_responses_input(serialized)

    @property
    def output_text(self) -> str:
        """
        Convenience property that aggregates all `output_text` items from the `output` list.

        If no `output_text` content blocks exist, then an empty string is returned.

        This matches the OpenAI SDK's Response.output_text behavior.
        """
        texts: Final[list[str]] = []
        for output_item in self.output:
            # Handle both dict and object access patterns
            if isinstance(output_item, dict):
                item_type = output_item.get("type")
                content = output_item.get("content", [])
            else:
                item_type = getattr(output_item, "type", None)
                content = getattr(output_item, "content", [])

            if item_type == "message" and content:
                for content_item in content:
                    if isinstance(content_item, dict):
                        content_type = content_item.get("type")
                        text = content_item.get("text", "") or ""
                    else:
                        content_type = getattr(content_item, "type", None)
                        text = getattr(content_item, "text", "") or ""

                    if content_type == "output_text":
                        texts.append(text)

        return "".join(texts)


class ResponsesAPIStreamEvents(str, Enum):
    """
    Enum representing all supported OpenAI stream event types for the Responses API.

    Inherits from str to allow direct string comparison and usage as dictionary keys.
    """

    # Response lifecycle events
    RESPONSE_CREATED = "response.created"
    RESPONSE_IN_PROGRESS = "response.in_progress"
    RESPONSE_COMPLETED = "response.completed"
    RESPONSE_FAILED = "response.failed"
    RESPONSE_INCOMPLETE = "response.incomplete"

    # Reasoning summary events
    RESPONSE_PART_ADDED = "response.reasoning_summary_part.added"
    REASONING_SUMMARY_TEXT_DELTA = "response.reasoning_summary_text.delta"
    REASONING_SUMMARY_TEXT_DONE = "response.reasoning_summary_text.done"
    REASONING_SUMMARY_PART_DONE = "response.reasoning_summary_part.done"

    # Output item events
    OUTPUT_ITEM_ADDED = "response.output_item.added"
    OUTPUT_ITEM_DONE = "response.output_item.done"

    # Content part events
    CONTENT_PART_ADDED = "response.content_part.added"
    CONTENT_PART_DONE = "response.content_part.done"

    # Output text events
    OUTPUT_TEXT_DELTA = "response.output_text.delta"
    OUTPUT_TEXT_ANNOTATION_ADDED = "response.output_text.annotation.added"
    OUTPUT_TEXT_DONE = "response.output_text.done"

    # Refusal events
    REFUSAL_DELTA = "response.refusal.delta"
    REFUSAL_DONE = "response.refusal.done"

    # Function call events
    FUNCTION_CALL_ARGUMENTS_DELTA = "response.function_call_arguments.delta"
    FUNCTION_CALL_ARGUMENTS_DONE = "response.function_call_arguments.done"

    # Custom tool call events (grammar/freeform tools, e.g. Cursor agent tools)
    CUSTOM_TOOL_CALL_INPUT_DELTA = "response.custom_tool_call_input.delta"
    CUSTOM_TOOL_CALL_INPUT_DONE = "response.custom_tool_call_input.done"

    # File search events
    FILE_SEARCH_CALL_IN_PROGRESS = "response.file_search_call.in_progress"
    FILE_SEARCH_CALL_SEARCHING = "response.file_search_call.searching"
    FILE_SEARCH_CALL_COMPLETED = "response.file_search_call.completed"

    # Web search events
    WEB_SEARCH_CALL_IN_PROGRESS = "response.web_search_call.in_progress"
    WEB_SEARCH_CALL_SEARCHING = "response.web_search_call.searching"
    WEB_SEARCH_CALL_COMPLETED = "response.web_search_call.completed"

    # MCP events - matching OpenAI's official specification
    MCP_LIST_TOOLS_IN_PROGRESS = "response.mcp_list_tools.in_progress"
    MCP_LIST_TOOLS_COMPLETED = "response.mcp_list_tools.completed"
    MCP_LIST_TOOLS_FAILED = "response.mcp_list_tools.failed"
    MCP_CALL_IN_PROGRESS = "response.mcp_call.in_progress"
    MCP_CALL_ARGUMENTS_DELTA = "response.mcp_call_arguments.delta"
    MCP_CALL_ARGUMENTS_DONE = "response.mcp_call_arguments.done"
    MCP_CALL_COMPLETED = "response.mcp_call.completed"
    MCP_CALL_FAILED = "response.mcp_call.failed"

    # Image generation events
    IMAGE_GENERATION_PARTIAL_IMAGE = "image_generation.partial_image"

    # Shell tool events (Responses API; passthrough via GenericEvent)
    SHELL_CALL_IN_PROGRESS = "response.shell_call.in_progress"
    SHELL_CALL_COMPLETED = "response.shell_call.completed"
    SHELL_CALL_OUTPUT = "response.shell_call_output.done"

    # Error event
    ERROR = "error"


_NO_EXTRAS: Final[Mapping[str, object]] = MappingProxyType({})


class BaseResponsesStreamEvent(BaseLiteLLMOpenAIResponseObject):  # frozen-ok: guardrails rewrite events in place
    def __getitem__(self, key: str) -> object:
        return self._mapping_holding(key)[key]

    def get(self, key: str, default: object = None) -> object:
        return self._mapping_holding(key).get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.__dict__ or key in self._extras()

    def items(self) -> ItemsView[str, object]:
        return MappingProxyType({**self.__dict__, **self._extras()}).items()

    def _extras(self) -> Mapping[str, object]:
        return self.__pydantic_extra__ or _NO_EXTRAS

    def _mapping_holding(self, key: str) -> Mapping[str, object]:
        return self.__dict__ if key in self.__dict__ else self._extras()


class ResponseCreatedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.RESPONSE_CREATED]
    response: ResponsesAPIResponse


class ResponseInProgressEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS]
    response: ResponsesAPIResponse


class ResponseCompletedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.RESPONSE_COMPLETED]
    response: ResponsesAPIResponse
    _hidden_params: dict[str, _JsonValue] = PrivateAttr(default_factory=dict)

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params


class ResponseFailedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.RESPONSE_FAILED]
    response: ResponsesAPIResponse


class ResponseIncompleteEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE]
    response: ResponsesAPIResponse


ResponsesTerminalEvent: TypeAlias = ResponseCompletedEvent | ResponseIncompleteEvent | ResponseFailedEvent


class ResponsePartAddedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.RESPONSE_PART_ADDED]
    item_id: str
    output_index: int
    summary_index: int = 0
    part: dict


class ReasoningSummaryTextDeltaEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA]
    item_id: str
    output_index: int
    summary_index: int = 0
    delta: str


class ReasoningSummaryTextDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DONE]
    item_id: str
    output_index: int
    sequence_number: int
    summary_index: int = 0
    text: str


class ReasoningSummaryPartDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.REASONING_SUMMARY_PART_DONE]
    item_id: str
    output_index: int
    sequence_number: int
    summary_index: int = 0
    part: BaseLiteLLMOpenAIResponseObject


class OutputItemAddedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED]
    output_index: int
    item: BaseLiteLLMOpenAIResponseObject | None


class OutputItemDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE]
    output_index: int
    sequence_number: int = 1
    item: BaseLiteLLMOpenAIResponseObject


class ContentPartAddedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.CONTENT_PART_ADDED]
    item_id: str
    output_index: int
    content_index: int
    part: SerializeAsAny[BaseLiteLLMOpenAIResponseObject]


class ContentPartDonePartOutputText(BaseLiteLLMOpenAIResponseObject):
    type: Literal["output_text"]
    text: str
    annotations: list[BaseLiteLLMOpenAIResponseObject]
    logprobs: list[OpenAIChatCompletionLogprobsContent] | None = None


class ContentPartDonePartRefusal(BaseLiteLLMOpenAIResponseObject):
    type: Literal["refusal"]
    refusal: str


class ContentPartDonePartReasoningText(BaseLiteLLMOpenAIResponseObject):
    type: Literal["reasoning_text"]
    reasoning: str


PART_UNION_TYPES = ContentPartDonePartOutputText | ContentPartDonePartRefusal | ContentPartDonePartReasoningText


class ContentPartDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.CONTENT_PART_DONE]
    item_id: str
    output_index: int
    content_index: int
    part: PART_UNION_TYPES


class OutputTextDeltaEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA]
    item_id: str
    output_index: int
    content_index: int
    delta: str


class OutputTextAnnotationAddedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED]
    item_id: str
    output_index: int
    content_index: int
    annotation_index: int
    annotation: dict


class OutputTextDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE]
    item_id: str
    output_index: int
    content_index: int
    text: str


class RefusalDeltaEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.REFUSAL_DELTA]
    item_id: str
    output_index: int
    content_index: int
    delta: str


class RefusalDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.REFUSAL_DONE]
    item_id: str
    output_index: int
    content_index: int
    refusal: str


class FunctionCallArgumentsDeltaEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA]
    item_id: str
    output_index: int
    delta: str


class FunctionCallArgumentsDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE]
    item_id: str
    output_index: int
    arguments: str


class FileSearchCallInProgressEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.FILE_SEARCH_CALL_IN_PROGRESS]
    output_index: int
    item_id: str


class FileSearchCallSearchingEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.FILE_SEARCH_CALL_SEARCHING]
    output_index: int
    item_id: str


class FileSearchCallCompletedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.FILE_SEARCH_CALL_COMPLETED]
    output_index: int
    item_id: str


class WebSearchCallInProgressEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS]
    output_index: int
    item_id: str


class WebSearchCallSearchingEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.WEB_SEARCH_CALL_SEARCHING]
    output_index: int
    item_id: str


class WebSearchCallCompletedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.WEB_SEARCH_CALL_COMPLETED]
    output_index: int
    item_id: str


# MCP List Tools Events
class MCPListToolsInProgressEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_LIST_TOOLS_IN_PROGRESS]
    sequence_number: int
    output_index: int
    item_id: str


class MCPListToolsCompletedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_LIST_TOOLS_COMPLETED]
    sequence_number: int
    output_index: int
    item_id: str


class MCPListToolsFailedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_LIST_TOOLS_FAILED]
    sequence_number: int
    output_index: int
    item_id: str


# MCP Call Events
class MCPCallInProgressEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_CALL_IN_PROGRESS]
    sequence_number: int
    output_index: int
    item_id: str


class MCPCallArgumentsDeltaEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA]
    output_index: int
    item_id: str
    delta: str  # JSON string containing partial update to arguments
    sequence_number: int


class MCPCallArgumentsDoneEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DONE]
    output_index: int
    item_id: str
    arguments: str  # JSON string containing finalized arguments
    sequence_number: int


class MCPCallCompletedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_CALL_COMPLETED]
    sequence_number: int
    item_id: str
    output_index: int


class MCPCallFailedEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.MCP_CALL_FAILED]
    sequence_number: int
    item_id: str
    output_index: int


class ImageGenerationPartialImageEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.IMAGE_GENERATION_PARTIAL_IMAGE]
    partial_image_index: int
    b64_json: str


class ErrorEventError(BaseLiteLLMOpenAIResponseObject):
    """Nested error object within ErrorEvent."""

    type: str  # e.g., 'invalid_request_error'
    code: str  # e.g., 'context_length_exceeded'
    message: str
    param: str | dict[str, object] | None = None


class ErrorEvent(BaseResponsesStreamEvent):
    type: Literal[ResponsesAPIStreamEvents.ERROR]
    sequence_number: int
    error: ErrorEventError | None = None
    code: str | int | None = None
    message: str | None = None
    param: str | Mapping[str, object] | None = None


class GenericEvent(BaseResponsesStreamEvent):
    type: str

    model_config = ConfigDict(extra="allow", protected_namespaces=())


# Union type for all possible streaming responses
ResponsesAPIStreamingResponse = Annotated[
    ResponseCreatedEvent
    | ResponseInProgressEvent
    | ResponseCompletedEvent
    | ResponseFailedEvent
    | ResponseIncompleteEvent
    | ResponsePartAddedEvent
    | ReasoningSummaryTextDeltaEvent
    | ReasoningSummaryTextDoneEvent
    | ReasoningSummaryPartDoneEvent
    | OutputItemAddedEvent
    | OutputItemDoneEvent
    | ContentPartAddedEvent
    | ContentPartDoneEvent
    | OutputTextDeltaEvent
    | OutputTextAnnotationAddedEvent
    | OutputTextDoneEvent
    | RefusalDeltaEvent
    | RefusalDoneEvent
    | FunctionCallArgumentsDeltaEvent
    | FunctionCallArgumentsDoneEvent
    | FileSearchCallInProgressEvent
    | FileSearchCallSearchingEvent
    | FileSearchCallCompletedEvent
    | WebSearchCallInProgressEvent
    | WebSearchCallSearchingEvent
    | WebSearchCallCompletedEvent
    | MCPListToolsInProgressEvent
    | MCPListToolsCompletedEvent
    | MCPListToolsFailedEvent
    | MCPCallInProgressEvent
    | MCPCallArgumentsDeltaEvent
    | MCPCallArgumentsDoneEvent
    | MCPCallCompletedEvent
    | MCPCallFailedEvent
    | ImageGenerationPartialImageEvent
    | ErrorEvent
    | GenericEvent
    | BaseLiteLLMOpenAIResponseObject,
    Discriminator("type"),
]

__all__ = [
    "ALL_RESPONSES_API_TOOL_PARAMS",
    "PART_UNION_TYPES",
    "_NO_EXTRAS",
    "_NULL_DROPPED_REASONING_ITEM_KEYS",
    "BaseResponsesStreamEvent",
    "CacheWriteTokensDetails",
    "ComputerToolParam",
    "ContentPartAddedEvent",
    "ContentPartDoneEvent",
    "ContentPartDonePartOutputText",
    "ContentPartDonePartReasoningText",
    "ContentPartDonePartRefusal",
    "ContextManagementEntry",
    "ErrorEvent",
    "ErrorEventError",
    "FileSearchCallCompletedEvent",
    "FileSearchCallInProgressEvent",
    "FileSearchCallSearchingEvent",
    "FunctionCallArgumentsDeltaEvent",
    "FunctionCallArgumentsDoneEvent",
    "GenericEvent",
    "ImageGenTokenDetails",
    "ImageGenToolUsage",
    "ImageGenerationPartialImageEvent",
    "InputTokensDetails",
    "MCPCallArgumentsDeltaEvent",
    "MCPCallArgumentsDoneEvent",
    "MCPCallCompletedEvent",
    "MCPCallFailedEvent",
    "MCPCallInProgressEvent",
    "MCPListToolsCompletedEvent",
    "MCPListToolsFailedEvent",
    "MCPListToolsInProgressEvent",
    "OpenAIToolSearchToolParam",
    "OutputItemAddedEvent",
    "OutputItemDoneEvent",
    "OutputTextAnnotationAddedEvent",
    "OutputTextDeltaEvent",
    "OutputTextDoneEvent",
    "OutputTokensDetails",
    "PromptObject",
    "ReasoningSummaryPartDoneEvent",
    "ReasoningSummaryTextDeltaEvent",
    "ReasoningSummaryTextDoneEvent",
    "RefusalDeltaEvent",
    "RefusalDoneEvent",
    "ResponseAPIUsage",
    "ResponseCompletedEvent",
    "ResponseCreatedEvent",
    "ResponseFailedEvent",
    "ResponseInProgressEvent",
    "ResponseIncompleteEvent",
    "ResponsePartAddedEvent",
    "ResponsesAPIBackgroundOptions",
    "ResponsesAPIModeration",
    "ResponsesAPIOptionalRequestParams",
    "ResponsesAPIRequestParams",
    "ResponsesAPIResponse",
    "ResponsesAPIStatus",
    "ResponsesAPIStreamEvents",
    "ResponsesAPIStreamOptions",
    "ResponsesAPIStreamingResponse",
    "ResponsesTerminalEvent",
    "ResponsesToolUsage",
    "ShellToolParam",
    "WebSearchCallCompletedEvent",
    "WebSearchCallInProgressEvent",
    "WebSearchCallSearchingEvent",
    "WebSearchToolUsage",
    "_drops",
    "_drops_created_by",
    "_is_none",
    "_replayable_output_value",
    "_without_created_by",
    "replayable_responses_input",
    "replayable_responses_item",
]
