import builtins
import math
from collections.abc import ItemsView, Iterable, Mapping, Sequence
from enum import Enum
from os import PathLike
from types import MappingProxyType
from typing import IO, TYPE_CHECKING, Any, Final, Generic, Literal, Optional, Protocol, TypeAlias, Union

import httpx
from openai._types import Omit
from openai._legacy_response import (
    HttpxBinaryResponseContent as _HttpxBinaryResponseContent,
)
from openai._types import Response as SDKResponse
from openai.pagination import AsyncCursorPage, SyncCursorPage
from openai.types.batch import Batch
from openai.types.embedding_create_params import EmbeddingCreateParams
from openai.types.file_object import FileObject
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from openai.types.chat.chat_completion_audio_param import ChatCompletionAudioParam
from openai.types.chat.chat_completion_modality import ChatCompletionModality
from openai.types.chat.chat_completion_prediction_content_param import (
    ChatCompletionPredictionContentParam,
)
from openai.types.embedding import Embedding as OpenAIEmbedding
from openai.types.fine_tuning.fine_tuning_job import FineTuningJob
from openai.types.responses.response import (
    IncompleteDetails,
    Response,
    ResponseOutputItem,
    Tool,
)

# Handle OpenAI SDK version compatibility for Text type
try:
    from openai.types.responses.response_create_params import Text as ResponseText  # fmt: skip # isort: skip
except (ImportError, AttributeError):
    # Fall back to the concrete config type available in all SDK versions
    from openai.types.responses.response_text_config_param import (
        ResponseTextConfigParam as ResponseText,
    )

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
    TypeAdapter,
    field_serializer,
    field_validator,
    model_serializer,
)
from typing_extensions import (
    NotRequired,
    ReadOnly,
    Required,
    TypedDict,
    TypeVar,
    override,
)

from litellm._logging import verbose_logger
from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject, LiteLLMBaseModel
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

if TYPE_CHECKING:
    from openai.lib.streaming._assistants import (
        AssistantEventHandler,
        AssistantStreamManager,
        AsyncAssistantEventHandler,
        AsyncAssistantStreamManager,
    )
    from openai.types.beta.assistant import Assistant
    from openai.types.beta.assistant_tool_param import AssistantToolParam
    from openai.types.beta.thread_create_params import (
        Message as OpenAICreateThreadParamsMessage,
    )
    from openai.types.beta.threads.message import Message as OpenAIMessage
    from openai.types.beta.threads.message_content import MessageContent
    from openai.types.beta.threads.run import Run

    from litellm.types.utils import Usage


from litellm.types.llms.openai import *  # noqa: F403
from litellm.types.llms import openai as _openai_types

globals().update({k: v for k, v in vars(_openai_types).items() if not k.startswith("__")})


ALL_RESPONSES_API_TOOL_PARAMS = ToolParam | ComputerToolParam | ShellToolParam | OpenAIToolSearchToolParam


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
        from litellm.litellm_core_utils.core_helpers import has_attributes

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
