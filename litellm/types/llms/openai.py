import builtins
import math
from collections.abc import ItemsView, Iterable, Mapping, Sequence
from enum import Enum
from os import PathLike
from types import MappingProxyType
from typing import IO, TYPE_CHECKING, Any, Final, Generic, Literal, Optional, Protocol, TypeAlias, Union

import httpx
from openai import Omit
from openai._legacy_response import (
    HttpxBinaryResponseContent as _HttpxBinaryResponseContent,
)
from openai._types import Response as SDKResponse
from openai.pagination import AsyncCursorPage, SyncCursorPage
from openai.types import Batch, EmbeddingCreateParams, FileObject
from openai.types.chat import ChatCompletionChunk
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


def __getattr__(name: str) -> builtins.object:
    from litellm._lazy_imports import resolve_lazy_attribute

    return resolve_lazy_attribute(__name__, name)


FileContent = IO[bytes] | bytes | PathLike[str]

FileTypes = (
    # file (or bytes)
    FileContent
    # (filename, file (or bytes))
    | tuple[str | None, FileContent]
    # (filename, file (or bytes), content_type)
    | tuple[str | None, FileContent, str | None]
    # (filename, file (or bytes), content_type, headers)
    | tuple[str | None, FileContent, str | None, Mapping[str, str]]
)


EmbeddingInput = str | list[str]


class BinaryResponseSummary(TypedDict):
    """What logging keeps of a binary response (speech audio, file content): size and media type, never the bytes."""

    object: ReadOnly[Literal["binary"]]
    content_type: ReadOnly[str | None]
    num_bytes: ReadOnly[int]
    usage: NotRequired[ReadOnly[Mapping[str, builtins.object]]]


_ResponseT = TypeVar("_ResponseT", bound=httpx.Response | SDKResponse, default=httpx.Response)


class BatchInputFormat(str, Enum):
    """Expected layout of batch input retrieved from a file reader."""

    OPENAI = "openai"
    VERTEX = "vertex"
    BEDROCK = "bedrock"
    UNKNOWN = "unknown"


def _header_value(headers: Mapping[str, str], name: str) -> str | None:
    return headers.get(name)


class HttpxBinaryResponseContent(_HttpxBinaryResponseContent, Generic[_ResponseT]):
    _hidden_params: dict[str, builtins.object]
    usage: "Usage | None"
    response: _ResponseT  # pyright: ignore[reportIncompatibleVariableOverride]  # SDK accepts both backends at runtime

    @property
    def hidden_params(self) -> dict[str, builtins.object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, builtins.object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    def __init__(
        self,
        response: _ResponseT,
        usage: "Usage | None" = None,
        *,
        batch_input_format: BatchInputFormat = BatchInputFormat.UNKNOWN,
    ) -> None:
        super().__init__(response)  # pyright: ignore[reportArgumentType]  # SDK accepts both backends at runtime
        self._hidden_params = {}
        self.usage = usage
        self.batch_input_format = batch_input_format

    @property
    def content_type(self) -> str | None:
        return _header_value(self.response.headers, "content-type")

    def logging_summary(self) -> BinaryResponseSummary:
        summary: Final[BinaryResponseSummary] = {
            "object": "binary",
            "content_type": self.content_type,
            "num_bytes": self._num_bytes(),
        }
        return summary if self.usage is None else {**summary, "usage": self.usage.model_dump()}

    def _num_bytes(self) -> int:
        try:
            content: Final = self.response.content
        except RuntimeError:
            return self.response.num_bytes_downloaded
        return len(content)

    def unread_response(self) -> httpx.Response | None:
        return None if self.response.is_stream_consumed else self.response

    def close(self) -> None:
        if isinstance(self.response.stream, httpx.AsyncByteStream):
            from litellm.llms.custom_httpx.stream_close import close_async_stream

            close_async_stream(self.aclose)
        else:
            super().close()

    def set_response_cost(self, response_cost: float | None) -> None:
        if response_cost is None:
            self._hidden_params.pop("response_cost", None)
            return
        self._hidden_params["response_cost"] = response_cost


class NotGiven:
    """
    A sentinel singleton class used to distinguish omitted keyword arguments
    from those passed in with the value None (which may have different behavior).

    For example:

    ```py
    def get(timeout: Union[int, NotGiven, None] = NotGiven()) -> Response:
        ...


    get(timeout=1)  # 1s timeout
    get(timeout=None)  # No timeout
    get()  # Default timeout behavior, which may not be statically known at the method definition.
    ```
    """

    def __bool__(self) -> Literal[False]:
        return False

    @override
    def __repr__(self) -> str:
        return "NOT_GIVEN"


NOT_GIVEN: Final = NotGiven()


class ToolResourcesCodeInterpreter(TypedDict, total=False):
    file_ids: list[str]
    """
    A list of [file](https://platform.openai.com/docs/api-reference/files) IDs made
    available to the `code_interpreter` tool. There can be a maximum of 20 files
    associated with the tool.
    """


class ToolResourcesFileSearchVectorStore(TypedDict, total=False):
    file_ids: list[str]
    """
    A list of [file](https://platform.openai.com/docs/api-reference/files) IDs to
    add to the vector store. There can be a maximum of 10000 files in a vector
    store.
    """

    metadata: object
    """Set of 16 key-value pairs that can be attached to a vector store.

    This can be useful for storing additional information about the vector store in
    a structured format. Keys can be a maximum of 64 characters long and values can
    be a maxium of 512 characters long.
    """


class ToolResourcesFileSearch(TypedDict, total=False):
    vector_store_ids: list[str]
    """
    The
    [vector store](https://platform.openai.com/docs/api-reference/vector-stores/object)
    attached to this thread. There can be a maximum of 1 vector store attached to
    the thread.
    """

    vector_stores: Iterable[ToolResourcesFileSearchVectorStore]
    """
    A helper to create a
    [vector store](https://platform.openai.com/docs/api-reference/vector-stores/object)
    with file_ids and attach it to this thread. There can be a maximum of 1 vector
    store attached to the thread.
    """


class OpenAICreateThreadParamsToolResources(TypedDict, total=False):
    code_interpreter: ToolResourcesCodeInterpreter

    file_search: ToolResourcesFileSearch


class FileSearchToolParam(TypedDict, total=False):
    type: Required[Literal["file_search"]]
    """The type of tool being defined: `file_search`"""


class CodeInterpreterToolParam(TypedDict, total=False):
    type: Required[Literal["code_interpreter"]]
    """The type of tool being defined: `code_interpreter`"""


AttachmentTool = CodeInterpreterToolParam | FileSearchToolParam


class Attachment(TypedDict, total=False):
    file_id: str
    """The ID of the file to attach to the message."""

    tools: Iterable[AttachmentTool]
    """The tools to add this file to."""


class ImageFileObject(TypedDict):
    file_id: Required[str]
    detail: str | None


class ImageURLObject(TypedDict, total=False):
    url: Required[str]
    detail: str | None


class ImageURLListItem(TypedDict):
    image_url: ImageURLObject
    index: int
    type: Literal["image_url"]


class MessageContentTextObject(TypedDict):
    type: Required[Literal["text"]]
    text: str


class MessageContentImageFileObject(TypedDict):
    type: Literal["image_file"]
    image_file: ImageFileObject


class MessageContentImageURLObject(TypedDict):
    type: Required[str]
    image_url: ImageURLObject


class MessageData(TypedDict):
    role: Literal["user", "assistant"]
    content: str | list[MessageContentTextObject | MessageContentImageFileObject | MessageContentImageURLObject]
    attachments: list[Attachment] | None
    metadata: dict | None


class Thread(LiteLLMBaseModel):
    id: str
    """The identifier, which can be referenced in API endpoints."""

    created_at: int
    """The Unix timestamp (in seconds) for when the thread was created."""

    metadata: object | None = None
    """Set of 16 key-value pairs that can be attached to an object.

    This can be useful for storing additional information about the object in a
    structured format. Keys can be a maximum of 64 characters long and values can be
    a maxium of 512 characters long.
    """

    object: Literal["thread"]
    """The object type, which is always `thread`."""


OpenAICreateFileRequestOptionalParams = Literal["purpose"]

OpenAIFilesPurpose = Literal[
    "assistants",
    "assistants_output",
    "batch",
    "batch_output",
    "fine-tune",
    "fine-tune-results",
    "vision",
    "user_data",
    "evals",
    "messages",
]


class BatchGuardrailRecord(LiteLLMBaseModel):
    """One batch input record a guardrail acted on."""

    line: int
    """The 1-based line of the uploaded file the record started on."""

    custom_id: str | None = None
    """The record's own `custom_id`, when it carried one."""

    action: Literal["redacted", "dropped"]
    """`redacted` means the record was submitted with the guardrail's rewrite applied.

    `dropped` means the guardrail blocked it and it was left out of the submitted file.
    """

    guardrail: str | None = None
    """Which guardrail dropped the record, when it named itself.

    Set for dropped records only. A guardrail refusing content and a guardrail that is
    unreachable under a fail-closed setting raise the same way, so this names the guardrail
    to check rather than claiming a reason it cannot distinguish.
    """


class BatchGuardrailReport(LiteLLMBaseModel):
    """What guardrails did to a batch input file, per record."""

    submitted_records: int
    """How many records reached the provider."""

    modified_records: tuple[BatchGuardrailRecord, ...]
    """Every record that was redacted or dropped, in file order."""


_JsonValue: TypeAlias = object
"""Alias for ``object``, usable inside model bodies that declare a field named ``object``."""

_ATTRIBUTE_VALUE: Final = TypeAdapter(_JsonValue)


class _ModelDumpable(Protocol):
    def model_dump(self) -> builtins.object: ...


BATCH_GUARDRAIL_RESPONSE_FIELD: Final = "litellm_batch_guardrail"
LITELLM_DETAILS_FALLBACK_RESPONSE_FIELD: Final = "litellm_details_fallback"


class _SerializeHandler(Protocol):
    def __call__(self, value: builtins.object, /) -> builtins.object: ...


def _serialized_by(handler: _SerializeHandler, value: builtins.object) -> builtins.object:
    return handler(value)


class OpenAIFileObject(LiteLLMBaseModel):
    id: str
    """The file identifier, which can be referenced in the API endpoints."""

    bytes: int
    """The size of the file, in bytes."""

    created_at: int
    """The Unix timestamp (in seconds) for when the file was created."""

    filename: str
    """The name of the file."""

    object: Literal["file"] = "file"
    """The object type, which is always `file`."""

    purpose: OpenAIFilesPurpose
    """The intended purpose of the file.

    Supported values are `assistants`, `assistants_output`, `batch`, `batch_output`,
    `fine-tune`, `fine-tune-results`, `vision`, and `user_data`.
    """

    status: Literal["uploaded", "processed", "error", "pending", "running", "deleting", "deleted"] | None = None
    """Deprecated.

    The current status of the file, which can be either `uploaded`, `processed`,
    or `error`. Azure also returns `pending`, `running`, `deleting`, and `deleted`.
    """

    expires_at: int | None = None
    """The Unix timestamp (in seconds) for when the file will expire."""

    status_details: str | None = None
    """Deprecated.

    For details on why a fine-tuning training file failed validation, see the
    `error` field on `fine_tuning.job`.
    """

    litellm_batch_guardrail: BatchGuardrailReport | None = None
    """Set by the proxy when guardrails acted on a `purpose=batch` upload.

    Absent on every other upload, so OpenAI-shaped clients see an unchanged response.
    """

    litellm_details_fallback: bool | None = None
    """Set by the LiteLLM proxy on a saved batch output file entry built without provider metadata; stripped from API responses."""

    _hidden_params: dict[str, _JsonValue] = PrivateAttr(default={"response_cost": 0.0})  # no cost for writing a file

    @field_validator("object", mode="before")
    @classmethod
    def _default_missing_object_type(cls, value: _JsonValue) -> _JsonValue:
        return "file" if value is None else value

    @property
    def hidden_params(self) -> dict[str, builtins.object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, builtins.object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    @model_serializer(mode="wrap")
    def _omit_absent_proxy_only_fields(  # noqa: ANN202  # annotating it replaces the model's serialization schema
        self, handler: SerializerFunctionWrapHandler
    ):
        raw: Final = _serialized_by(handler, self)
        serialized: Final = _as_json_object(raw)
        if serialized is None:
            return raw
        fields_to_omit: Final = tuple(
            field_name
            for field_name, value in (
                (BATCH_GUARDRAIL_RESPONSE_FIELD, self.litellm_batch_guardrail),
                (LITELLM_DETAILS_FALLBACK_RESPONSE_FIELD, self.litellm_details_fallback),
            )
            if value is None
        )
        return {key: value for key, value in serialized.items() if key not in fields_to_omit}

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: _JsonValue = None) -> _JsonValue:
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> _JsonValue:
        # Allow dictionary-style access to attributes
        return _ATTRIBUTE_VALUE.validate_python(getattr(self, key))

    def json(self, **kwargs: _JsonValue):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class FileListPage(LiteLLMBaseModel):
    """A page of files, as `GET /v1/files` returns it.

    Post-call hooks and logging callbacks are handed the listing response, and
    the provider SDKs hand them a page object rather than a mapping, so this
    exposes the same ``.data`` attribute while serializing to an identical body.
    """

    object: Literal["list"] = "list"
    data: list[OpenAIFileObject] = Field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False


CREATE_FILE_REQUESTS_PURPOSE = Literal["assistants", "batch", "fine-tune", "messages"]


# File expiration policy
class FileExpiresAfter(TypedDict):
    """
    File expiration policy

    Properties:
        anchor: Anchor timestamp after which the expiration policy applies. Supported anchors: created_at.
        seconds: The number of seconds after the anchor time that the file will expire. Must be between 3600 (1 hour) and 2592000 (30 days).
    """

    anchor: Required[Literal["created_at"]]
    seconds: Required[int]


# OpenAI Files Types
class CreateFileRequest(TypedDict, total=False):
    """
    CreateFileRequest
    Used by Assistants API, Batches API, Fine-Tunes API, and Anthropic Files API

    Required Params:
        file: FileTypes
        purpose: Literal['assistants', 'batch', 'fine-tune', 'messages']

    Optional Params:
        expires_after: Optional[FileExpiresAfter] - The expiration policy for a file
        extra_headers: Optional[Dict[str, str]]
        extra_body: Optional[Dict[str, str]] = None
        timeout: Optional[float] = None
    """

    file: Required[FileTypes]
    purpose: Required[CREATE_FILE_REQUESTS_PURPOSE]
    expires_after: FileExpiresAfter | None
    extra_headers: dict[str, str] | None
    extra_body: dict[str, str] | None
    timeout: float | None


class FileContentRequest(TypedDict, total=False):
    """
    FileContentRequest
    Used by Assistants API, Batches API, and Fine-Tunes API

    Required Params:
        file_id: str

    Optional Params:
        extra_headers: Optional[Dict[str, str]]
        extra_body: Optional[Dict[str, str]] = None
        timeout: Optional[float] = None
    """

    file_id: str
    extra_headers: dict[str, str] | None
    extra_body: dict[str, str] | None
    timeout: float | None


# OpenAI Batches Types
class CreateBatchRequest(TypedDict, total=False):
    """
    CreateBatchRequest
    """

    completion_window: Literal["24h"]
    endpoint: Literal[
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/completions",
        "/v1/responses",
        "/v1/ocr",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/videos/generations",
        "/v1/videos",
        "/v1/videos/edits",
        "/v1/videos/extensions",
    ]
    input_file_id: str
    metadata: dict[str, str] | None
    output_expires_after: FileExpiresAfter
    extra_headers: dict[str, str] | None
    extra_body: dict[str, str] | None
    timeout: float | None


class LiteLLMBatchCreateRequest(CreateBatchRequest, total=False):
    model: str
    disable_fallbacks: ReadOnly[bool]


class CreateFineTuningJobRequest(TypedDict, total=False):
    model: Required[ReadOnly[str]]
    training_file: Required[ReadOnly[str]]
    hyperparameters: ReadOnly[Mapping[str, object]]
    suffix: ReadOnly[str]
    validation_file: ReadOnly[str]
    integrations: ReadOnly[Sequence[str]]
    metadata: ReadOnly[Mapping[str, str] | None]
    method: ReadOnly[Mapping[str, object]]
    seed: ReadOnly[int]
    extra_body: ReadOnly[Mapping[str, object] | None]
    extra_query: ReadOnly[Mapping[str, object]]
    timeout: ReadOnly[float | None]
    extra_headers: Mapping[str, str] | None  # writable-ok: each resend numbers its own copy's headers


class RetrieveBatchRequest(TypedDict, total=False):
    """
    RetrieveBatchRequest
    """

    batch_id: str
    extra_headers: dict[str, str] | None
    extra_body: dict[str, str] | None
    timeout: float | None


class CancelBatchRequest(TypedDict, total=False):
    """
    CancelBatchRequest
    """

    batch_id: str
    extra_headers: dict[str, str] | None
    extra_body: dict[str, str] | None
    timeout: float | None


class ListBatchRequest(TypedDict, total=False):
    """
    ListBatchRequest - List your organization's batches
    Calls https://api.openai.com/v1/batches
    """

    after: str | NotGiven


# OpenAI Batch Result Types
class OpenAIErrorBody(TypedDict, total=False):
    """Error body in OpenAI batch response format."""

    error: dict[str, str]


BatchJobStatus = Literal[
    "validating",
    "failed",
    "in_progress",
    "finalizing",
    "completed",
    "expired",
    "cancelling",
    "cancelled",
]


class ChatCompletionAudioDelta(TypedDict, total=False):
    data: str
    transcript: str
    expires_at: int
    id: str


class ChatCompletionToolCallFunctionChunk(TypedDict, total=False):
    name: str | None
    arguments: str
    provider_specific_fields: dict[str, Any] | None


class ChatCompletionAssistantToolCall(TypedDict):
    id: str | None
    type: Literal["function"]
    function: ChatCompletionToolCallFunctionChunk


class ChatCompletionToolCallChunk(TypedDict):  # result of /chat/completions call
    id: str | None
    type: Literal["function"]
    function: ChatCompletionToolCallFunctionChunk
    index: int


class ChatCompletionDeltaToolCallChunk(TypedDict, total=False):
    id: str
    type: Literal["function"]
    function: ChatCompletionToolCallFunctionChunk
    index: int


class ChatCompletionCachedContent(TypedDict):
    type: Literal["ephemeral"]
    ttl: NotRequired[Literal["5m", "1h"]]


class PromptCacheBreakpoint(TypedDict):
    mode: ReadOnly[Literal["explicit"]]
    ttl: NotRequired[ReadOnly[Literal["30m", "12h"]]]


class ChatCompletionPromptCacheBreakpoint(TypedDict):
    mode: ReadOnly[Literal["explicit"]]


class AzureResponsesPromptCacheBreakpoint(TypedDict):
    mode: ReadOnly[Literal["explicit"]]
    ttl: NotRequired[ReadOnly[Literal["30m"]]]


class PromptCacheOptions(TypedDict, total=False):
    mode: ReadOnly[Literal["implicit", "explicit"]]
    ttl: ReadOnly[Literal["30m", "12h"]]
    comparison_response_id: ReadOnly[str]


class ChatCompletionThinkingBlock(TypedDict, total=False):
    type: Required[Literal["thinking"]]
    thinking: str
    signature: str | None
    cache_control: dict | ChatCompletionCachedContent | None
    index: ReadOnly[int]


class ChatCompletionRedactedThinkingBlock(TypedDict, total=False):
    type: Required[Literal["redacted_thinking"]]
    data: str
    cache_control: dict | ChatCompletionCachedContent | None
    index: ReadOnly[int]


class ChatCompletionReasoningSummaryTextBlock(TypedDict, total=False):
    type: Required[Literal["summary_text"]]
    text: str


class ChatCompletionReasoningTextBlock(TypedDict, total=False):
    type: ReadOnly[Required[Literal["reasoning_text"]]]
    text: ReadOnly[str]


class ChatCompletionReasoningItem(TypedDict, total=False):
    """Represents an OpenAI Responses API reasoning item for round-tripping in conversation history."""

    type: Required[Literal["reasoning"]]
    id: str
    encrypted_content: str | None
    summary: ReadOnly[list[ChatCompletionReasoningSummaryTextBlock]]
    content: ReadOnly[Sequence[ChatCompletionReasoningTextBlock]]


class WebSearchOptionsUserLocationApproximate(TypedDict, total=False):
    city: str
    """Free text input for the city of the user, e.g. `San Francisco`."""

    country: str
    """
    The two-letter [ISO country code](https://en.wikipedia.org/wiki/ISO_3166-1) of
    the user, e.g. `US`.
    """

    region: str
    """Free text input for the region of the user, e.g. `California`."""

    timezone: str
    """
    The [IANA timezone](https://timeapi.io/documentation/iana-timezones) of the
    user, e.g. `America/Los_Angeles`.
    """


class WebSearchOptionsUserLocation(TypedDict, total=False):
    approximate: Required[WebSearchOptionsUserLocationApproximate]
    """Approximate location parameters for the search."""

    type: Required[Literal["approximate"]]
    """The type of location approximation. Always `approximate`."""


class WebSearchOptions(TypedDict, total=False):
    search_context_size: Literal["low", "medium", "high"]
    """
    High level guidance for the amount of context window space to use for the
    search. One of `low`, `medium`, or `high`. `medium` is the default.
    """

    user_location: WebSearchOptionsUserLocation | None
    """Approximate location parameters for the search."""


class FileSearchTool(TypedDict, total=False):
    type: Literal["file_search"]
    """The type of tool being defined: `file_search`"""

    vector_store_ids: list[str] | None
    """The IDs of the vector stores to search."""


class ChatCompletionAnnotationURLCitation(TypedDict, total=False):
    end_index: int
    """The index of the last character of the URL citation in the message."""

    start_index: int
    """The index of the first character of the URL citation in the message."""

    title: str
    """The title of the web resource."""

    url: str
    """The URL of the web resource."""


class ChatCompletionAnnotation(TypedDict, total=False):
    type: Literal["url_citation"]
    """The type of the URL citation. Always `url_citation`."""

    url_citation: ChatCompletionAnnotationURLCitation
    """A URL citation when using web search."""


class OpenAIChatCompletionTextObject(TypedDict):
    type: Literal["text"]
    text: str


class ChatCompletionSpeechMetadata(TypedDict, total=False):
    style: ReadOnly[str]
    speaker: ReadOnly[str]


class ChatCompletionTextObject(
    OpenAIChatCompletionTextObject, total=False
):  # litellm wrapper on top of openai object for handling cached content
    cache_control: ChatCompletionCachedContent
    speech_metadata: ReadOnly[ChatCompletionSpeechMetadata]


class ChatCompletionGuardedTextObject(TypedDict):
    type: ReadOnly[Literal["guarded_text"]]
    text: ReadOnly[str]
    cache_control: NotRequired[ReadOnly[ChatCompletionCachedContent]]


class ChatCompletionImageUrlObject(TypedDict, total=False):
    url: Required[str]
    detail: str
    format: str
    video_metadata: ReadOnly[Mapping[str, object]]
    audio_metadata: ReadOnly[Mapping[str, object]]


class ChatCompletionImageObject(TypedDict):
    type: Literal["image_url"]
    image_url: str | ChatCompletionImageUrlObject


class ChatCompletionVideoUrlObject(TypedDict, total=False):
    url: Required[str]
    detail: str


class ChatCompletionVideoObject(TypedDict):
    type: Literal["video_url"]
    video_url: str | ChatCompletionVideoUrlObject


class ChatCompletionInputAudio(TypedDict):
    data: ReadOnly[str]
    format: ReadOnly[str]
    audio_metadata: NotRequired[ReadOnly[Mapping[str, object]]]


class ChatCompletionAudioObject(TypedDict):
    type: ReadOnly[Literal["input_audio"]]
    input_audio: ReadOnly[ChatCompletionInputAudio]
    audio_metadata: NotRequired[ReadOnly[Mapping[str, object]]]
    cache_control: NotRequired[ChatCompletionCachedContent]  # writable-ok: [LIT012] cache hook mutates blocks


class DocumentObject(TypedDict):
    type: Literal["text"]
    media_type: str
    data: str


class CitationsObject(TypedDict):
    enabled: bool


class ChatCompletionDocumentObject(TypedDict):
    type: Literal["document"]
    source: DocumentObject
    title: str
    context: str
    citations: CitationsObject | None


class ChatCompletionFileObjectFile(TypedDict, total=False):
    file_data: str
    file_id: str
    filename: str
    format: str
    detail: str  # For video/image resolution control (low, medium, high, ultra_high)
    video_metadata: dict[str, object]  # For video-specific metadata (fps, start_offset, end_offset)


class ChatCompletionFileObject(TypedDict):
    type: Literal["file"]
    file: ChatCompletionFileObjectFile


OpenAIMessageContentListBlock = (
    ChatCompletionTextObject
    | ChatCompletionImageObject
    | ChatCompletionAudioObject
    | ChatCompletionDocumentObject
    | ChatCompletionVideoObject
    | ChatCompletionFileObject
)

OpenAIMessageContent = str | Iterable[OpenAIMessageContentListBlock]

# The prompt(s) to generate completions for, encoded as a string, array of strings, array of tokens, or array of token arrays.
AllPromptValues = str | list[str] | Iterable[int] | Iterable[Iterable[int]] | None


class OpenAIChatCompletionUserMessage(TypedDict):
    role: Literal["user"]
    content: OpenAIMessageContent


class OpenAITextCompletionUserMessage(TypedDict):
    role: Literal["user"]
    content: AllPromptValues


class ChatCompletionUserMessage(OpenAIChatCompletionUserMessage, total=False):
    cache_control: ChatCompletionCachedContent


class OpenAIChatCompletionAssistantMessage(TypedDict, total=False):
    role: Required[Literal["assistant"]]
    content: (
        str
        | Iterable[
            ChatCompletionTextObject
            | ChatCompletionThinkingBlock
            | ChatCompletionRedactedThinkingBlock
            | ChatCompletionImageObject
            | ChatCompletionAudioObject
            | ChatCompletionFileObject
        ]
        | None
    )
    name: str | None
    tool_calls: list[ChatCompletionAssistantToolCall] | None
    function_call: ChatCompletionToolCallFunctionChunk | None
    reasoning_content: str | None


class ChatCompletionAssistantMessage(OpenAIChatCompletionAssistantMessage, total=False):
    cache_control: ChatCompletionCachedContent
    thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None
    reasoning_items: list[ChatCompletionReasoningItem] | None


class ChatCompletionToolReferenceObject(TypedDict):
    """Anthropic tool-search result block, carried through untouched so it survives a round trip."""

    type: Literal["tool_reference"]  # writable-ok: Pydantic warns on ReadOnly TypedDict fields
    tool_name: str  # writable-ok: Pydantic warns on ReadOnly TypedDict fields


ToolMessageContentPart: TypeAlias = (
    ChatCompletionTextObject
    | ChatCompletionImageObject
    | ChatCompletionAudioObject
    | ChatCompletionFileObject
    | ChatCompletionToolReferenceObject
)


class ChatCompletionToolMessage(TypedDict):
    role: Literal["tool"]
    content: str | Iterable[ToolMessageContentPart]  # writable-ok: Pydantic warns on ReadOnly TypedDict fields
    tool_call_id: str
    is_error: NotRequired[bool]  # writable-ok: Pydantic warns on ReadOnly TypedDict fields


class ChatCompletionFunctionMessage(TypedDict):
    role: Literal["function"]
    content: str | Iterable[ChatCompletionTextObject] | None
    name: str
    tool_call_id: str | None


class OpenAIChatCompletionSystemMessage(TypedDict, total=False):
    role: Required[Literal["system"]]
    content: Required[str | list]
    name: str


class OpenAIChatCompletionDeveloperMessage(TypedDict, total=False):
    role: Required[Literal["developer"]]
    content: Required[str | list]
    name: str


class ChatCompletionSystemMessage(OpenAIChatCompletionSystemMessage, total=False):
    cache_control: ChatCompletionCachedContent


class ChatCompletionDeveloperMessage(OpenAIChatCompletionDeveloperMessage, total=False):
    cache_control: ChatCompletionCachedContent


class GenericChatCompletionMessage(TypedDict, total=False):
    role: Required[str]
    content: Required[str | list]
    cache_control: ReadOnly[ChatCompletionCachedContent]


ValidUserMessageContentTypes = [
    "text",
    "image_url",
    "input_audio",
    "audio_url",
    "document",
    "guarded_text",
    "grounding_source",
    "query",
    "video_url",
    "file",
]  # used for validating user messages. Prevent users from accidentally sending anthropic messages.

ValidUserMessageContentTypesLiteral = Literal[
    "text",
    "image_url",
    "input_audio",
    "audio_url",
    "document",
    "guarded_text",
    "grounding_source",
    "query",
    "video_url",
    "file",
]

ValidUserMessageContentTypes = [
    "text",
    "image_url",
    "input_audio",
    "audio_url",
    "document",
    "guarded_text",
    "grounding_source",
    "query",
    "video_url",
    "file",
]  # used for validating user messages. Prevent users from accidentally sending anthropic messages.

# Assistant message content types (text, thinking, redacted_thinking, image_url)
ValidAssistantMessageContentTypesLiteral = Literal[
    "text",
    "thinking",
    "redacted_thinking",
    "image_url",
]

ValidAssistantMessageContentTypes: Final = [
    "text",
    "thinking",
    "redacted_thinking",
    "image_url",
]

# Combined valid content types for chat completion messages
ValidChatCompletionMessageContentTypesLiteral = Literal[
    "text",
    "image_url",
    "input_audio",
    "audio_url",
    "document",
    "guarded_text",
    "grounding_source",
    "query",
    "video_url",
    "file",
    "thinking",
    "redacted_thinking",
]

ValidChatCompletionMessageContentTypes: Final = [
    "text",
    "image_url",
    "input_audio",
    "audio_url",
    "document",
    "guarded_text",
    "grounding_source",
    "query",
    "video_url",
    "file",
    "thinking",
    "redacted_thinking",
]

AllMessageValues = (
    ChatCompletionUserMessage
    | ChatCompletionAssistantMessage
    | ChatCompletionToolMessage
    | ChatCompletionSystemMessage
    | ChatCompletionFunctionMessage
    | ChatCompletionDeveloperMessage
)


class ChatCompletionToolChoiceFunctionParam(TypedDict):
    name: str


class ChatCompletionToolChoiceObjectParam(TypedDict):
    type: Literal["function"]
    function: ChatCompletionToolChoiceFunctionParam


ChatCompletionToolChoiceStringValues = Literal["none", "auto", "required"]

ChatCompletionToolChoiceValues = ChatCompletionToolChoiceStringValues | ChatCompletionToolChoiceObjectParam


class ChatCompletionToolParamFunctionChunk(TypedDict, total=False):
    name: Required[str]
    description: str
    parameters: dict
    strict: bool
    eager_input_streaming: ReadOnly[bool]


class OpenAIChatCompletionToolParam(TypedDict):
    type: Literal["function"] | str
    function: ChatCompletionToolParamFunctionChunk


class ChatCompletionToolParam(OpenAIChatCompletionToolParam, total=False):
    cache_control: ChatCompletionCachedContent
    allowed_callers: list[str]
    eager_input_streaming: ReadOnly[bool]
    defer_loading: ReadOnly[bool]


class Function(TypedDict, total=False):
    name: Required[str]
    """The name of the function to call."""


class ChatCompletionNamedToolChoiceParam(TypedDict, total=False):
    function: Required[Function]

    type: Required[Literal["function"]]
    """The type of the tool. Currently, only `function` is supported."""


class ChatCompletionRequest(TypedDict, total=False):
    model: Required[str]
    messages: Required[list[AllMessageValues]]
    frequency_penalty: float
    logit_bias: dict
    logprobs: bool
    top_logprobs: int
    max_tokens: int
    n: int
    presence_penalty: float
    response_format: dict
    seed: int
    service_tier: str
    safety_identifier: str
    prompt_cache_key: str  # writable-ok: the /v1/messages adapter assigns it after construction
    stop: str | list[str]
    stream_options: dict
    temperature: float
    top_p: float
    tools: list[ChatCompletionToolParam]
    tool_choice: ChatCompletionToolChoiceValues
    parallel_tool_calls: bool
    function_call: str | dict
    functions: list
    user: str
    metadata: dict  # litellm specific param
    reasoning_effort: str | Mapping[str, object]  # OpenAI o1/o3 reasoning parameter
    output_config: Mapping[str, object]  # Anthropic adaptive-thinking effort, bridged for Bedrock Claude


class ChatCompletionDeltaChunk(TypedDict, total=False):
    content: str | None
    tool_calls: list[ChatCompletionDeltaToolCallChunk]
    role: str


ChatCompletionAssistantContentValue = str  # keep as var, used in stream_chunk_builder as well


class ChatCompletionResponseMessage(TypedDict, total=False):
    content: ChatCompletionAssistantContentValue | None
    annotations: list[ChatCompletionAnnotation] | None
    tool_calls: list[ChatCompletionToolCallChunk] | None
    role: Literal["assistant"]
    function_call: ChatCompletionToolCallFunctionChunk | None
    provider_specific_fields: dict | None
    reasoning_content: str | None
    thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None


class ChatCompletionUsageBlock(TypedDict, total=False):
    prompt_tokens: Required[int]
    completion_tokens: Required[int]
    total_tokens: Required[int]
    prompt_tokens_details: dict | None
    completion_tokens_details: dict | None


class OpenAIChatCompletionChunk(ChatCompletionChunk):
    def __init__(self, **kwargs) -> None:
        # Set the 'object' kwarg to 'chat.completion.chunk'
        kwargs["object"] = "chat.completion.chunk"
        super().__init__(**kwargs)


class Hyperparameters(LiteLLMBaseModel):
    batch_size: str | int | None = None  # "Number of examples in each batch."
    learning_rate_multiplier: str | float | None = None  # Scaling factor for the learning rate
    n_epochs: str | int | None = None  # "The number of epochs to train the model for"

    model_config = {"extra": "allow"}


class FineTuningJobCreate(LiteLLMBaseModel):
    """
    FineTuningJobCreate - Create a fine-tuning job

    Example Request
    ```
    {
        "model": "gpt-3.5-turbo",
        "training_file": "file-abc123",
        "hyperparameters": {
            "batch_size": "auto",
            "learning_rate_multiplier": 0.1,
            "n_epochs": 3
        },
        "suffix": "custom-model-name",
        "validation_file": "file-xyz789",
        "integrations": ["slack"],
        "seed": 42
    }
    ```
    """

    model: str  # "The name of the model to fine-tune."
    training_file: str  # "The ID of an uploaded file that contains training data."
    hyperparameters: Hyperparameters | None = None  # "The hyperparameters used for the fine-tuning job."
    suffix: str | None = None  # "A string of up to 18 characters that will be added to your fine-tuned model name."
    validation_file: str | None = None  # "The ID of an uploaded file that contains validation data."
    integrations: list[str] | None = None  # "A list of integrations to enable for your fine-tuning job."
    seed: int | None = None  # "The seed controls the reproducibility of the job."


class LiteLLMFineTuningJobCreate(FineTuningJobCreate):
    custom_llm_provider: Literal["openai", "azure", "vertex_ai"] | None = None

    model_config = ConfigDict(extra="allow")  # This allows the model to accept additional fields


AllEmbeddingInputValues = str | list[str] | list[int] | list[list[int]]

OpenAIAudioTranscriptionOptionalParams = Literal[
    "language",
    "languages",
    "keywords",
    "prompt",
    "temperature",
    "response_format",
    "stream",
    "timestamp_granularities",
    "include",
]


OpenAIImageVariationOptionalParams = Literal["n", "size", "response_format", "user"]


OpenAIImageGenerationOptionalParams = Literal[
    "background",
    "moderation",
    "n",
    "output_compression",
    "output_format",
    "partial_images",
    "quality",
    "response_format",
    "size",
    "style",
    "user",
    "seed",
    "safety_tolerance",
    "prompt_upsampling",
    "raw",
    "num_images",
    "image_url",
    "image_prompt",
    "image_prompt_strength",
    "aspect_ratio",
    "area",
    "width",
    "height",
    "guidance",
    "steps",
    "imageConfig",
]

OpenAIImageEditOptionalParams = Literal[
    "background",
    "n",
    "maskoutput_compression",
    "output_format",
    "quality",
    "partial_images",
    "response_format",
    "size",
    "style",
    "user",
]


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


ALL_RESPONSES_API_TOOL_PARAMS = ToolParam | ComputerToolParam | ShellToolParam | OpenAIToolSearchToolParam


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


def _as_json_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _as_json_array(value: object) -> Sequence[object] | None:
    return value if isinstance(value, list) else None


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


class OpenAIChatCompletionLogprobsContentTopLogprobs(TypedDict, total=False):
    bytes: list
    logprob: Required[float]
    token: Required[str]


class OpenAIChatCompletionLogprobsContent(TypedDict, total=False):
    bytes: list
    logprob: Required[float]
    token: Required[str]
    top_logprobs: list[OpenAIChatCompletionLogprobsContentTopLogprobs]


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


REASONING_EFFORT = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class OpenAIRealtimeStreamSession(TypedDict, total=False):
    id: Required[str]
    """
    Unique identifier for the session that looks like sess_1234567890abcdef.
    """

    input_audio_format: str
    """
    The format of input audio. Options are pcm16, g711_ulaw, or g711_alaw. For pcm16, input audio must be 16-bit PCM at a 24kHz sample rate, single channel (mono), and little-endian byte order.
    """

    input_audio_noise_reduction: object
    """
    Configuration for input audio noise reduction. This can be set to null to turn off. Noise reduction filters audio added to the input audio buffer before it is sent to VAD and the model. Filtering the audio can improve VAD and turn detection accuracy (reducing false positives) and model performance by improving perception of the input audio.
    """

    input_audio_transcription: object
    """
    Configuration for input audio transcription, defaults to off and can be set to null to turn off once on. Input audio transcription is not native to the model, since the model consumes audio directly. Transcription runs asynchronously through the /audio/transcriptions endpoint and should be treated as guidance of input audio content rather than precisely what the model heard. The client can optionally set the language and prompt for transcription, these offer additional guidance to the transcription service.
    """

    instructions: str
    """
    The default system instructions (i.e. system message) prepended to model calls. This field allows the client to guide the model on desired responses. The model can be instructed on response content and format, (e.g. "be extremely succinct", "act friendly", "here are examples of good responses") and on audio behavior (e.g. "talk quickly", "inject emotion into your voice", "laugh frequently"). The instructions are not guaranteed to be followed by the model, but they provide guidance to the model on the desired behavior.
    """

    max_response_output_tokens: int | Literal["inf"]
    """
    Maximum number of output tokens for a single assistant response, inclusive of tool calls. Provide an integer between 1 and 4096 to limit output tokens, or inf for the maximum available tokens for a given model. Defaults to inf.
    """

    modalities: list[str]
    """
    The set of modalities the model can respond with. To disable audio, set this to ["text"].
    """

    model: str
    """
    The Realtime model used for this session.
    """

    output_audio_format: str
    """
    The format of output audio. Options are pcm16, g711_ulaw, or g711_alaw. For pcm16, output audio is sampled at a rate of 24kHz.
    """

    temperature: float
    """
    Sampling temperature for the model, limited to [0.6, 1.2]. For audio models a temperature of 0.8 is highly recommended for best performance.
    """

    tool_choice: str
    """
    How the model chooses tools. Options are auto, none, required, or specify a function.
    """

    tools: list
    """
    Tools (functions) available to the model.
    """

    turn_detection: object
    """

    Configuration for turn detection, ether Server VAD or Semantic VAD. This can be set to null to turn off, in which case the client must manually trigger model response. Server VAD means that the model will detect the start and end of speech based on audio volume and respond at the end of user speech. Semantic VAD is more advanced and uses a turn detection model (in conjuction with VAD) to semantically estimate whether the user has finished speaking, then dynamically sets a timeout based on this probability. For example, if user audio trails off with "uhhm", the model will score a low probability of turn end and wait longer for the user to continue speaking. This can be useful for more natural conversations, but may have a higher latency.
    """

    voice: str
    """
    The voice the model uses to respond.
    """


class OpenAIRealtimeStreamSessionEvents(TypedDict):
    event_id: str
    session: OpenAIRealtimeStreamSession
    type: Literal["session.created", "session.updated"]


class OpenAIRealtimeStreamResponseOutputItemContent(TypedDict, total=False):
    audio: str
    """Base64-encoded audio bytes, used for 'input_audio' / 'audio' / 'output_audio' content types"""
    id: str
    """The ID of the previous conversation item for reference"""
    text: str
    """The text content, used for 'input_text' / 'text' / 'output_text' content types"""
    transcript: str | None
    """The transcript content, used for 'input_audio' / 'audio' content types"""
    type: Literal[
        "input_audio",
        "input_text",
        # Beta assistant content types
        "text",
        "audio",
        "item_reference",
        # GA assistant content types (aligns with Responses API)
        "output_text",
        "output_audio",
    ]
    """The type of content"""


class OpenAIRealtimeStreamResponseOutputItem(TypedDict, total=False):
    arguments: str
    """For function call items"""

    call_id: str
    """The ID of the function call"""

    id: str
    """The ID of the previous conversation item for reference"""

    content: list[OpenAIRealtimeStreamResponseOutputItemContent]

    name: str
    """The name of the function call"""

    object: Literal["realtime.item"]
    """The object type"""

    role: Literal["assistant", "user", "system"]
    """The role of the item, only used for 'message' items"""

    status: Literal["completed", "incomplete", "in_progress"]
    """The status of the item"""

    output: str
    """The output of the function call"""

    type: Literal["function_call", "message", "function_call_output"]
    """The type of item"""


class OpenAIRealtimeStreamResponseOutputItemAdded(TypedDict):
    type: Literal["response.output_item.added"]
    response_id: str
    output_index: int
    item: OpenAIRealtimeStreamResponseOutputItem
    event_id: NotRequired[str]


class OpenAIRealtimeStreamResponseBaseObject(TypedDict):
    event_id: str
    response: dict
    type: str


class OpenAIRealtimeConversationObject(TypedDict, total=False):
    id: str
    object: Required[Literal["realtime.conversation"]]


class OpenAIRealtimeConversationCreated(TypedDict, total=False):
    type: Required[Literal["conversation.created"]]
    conversation: OpenAIRealtimeConversationObject
    event_id: str


class OpenAIRealtimeConversationItemCreated(TypedDict, total=False):
    """Beta: single event emitted when a conversation item is created."""

    type: Required[Literal["conversation.item.created"]]
    item: OpenAIRealtimeStreamResponseOutputItem
    event_id: str
    previous_item_id: str | None  # None when this is the first item


class OpenAIRealtimeConversationItemAdded(TypedDict, total=False):
    """GA: emitted immediately when a conversation item is added (replaces .created)."""

    type: Required[Literal["conversation.item.added"]]
    item: OpenAIRealtimeStreamResponseOutputItem
    event_id: str
    previous_item_id: str | None  # None when this is the first item


class OpenAIRealtimeConversationItemDone(TypedDict, total=False):
    """GA: emitted when a conversation item is fully complete (e.g. transcription done)."""

    type: Required[Literal["conversation.item.done"]]
    item: OpenAIRealtimeStreamResponseOutputItem
    event_id: str
    previous_item_id: str | None  # None when this is the first item


class OpenAIRealtimeResponseContentPart(TypedDict, total=False):
    audio: str
    """Base64-encoded audio bytes, if type is 'audio' or 'output_audio'"""

    text: str
    """The text content, if type is 'text' or 'output_text'"""

    transcript: str | None
    """The transcript content, if type is 'audio' or 'output_audio'"""

    type: Literal["audio", "text", "output_audio", "output_text"]
    """The type of content"""


class OpenAIRealtimeResponseContentPartAdded(TypedDict):
    type: Literal["response.content_part.added"]
    content_index: int
    event_id: str
    item_id: str
    output_index: int
    part: OpenAIRealtimeResponseContentPart
    response_id: str


class OpenAIRealtimeResponseDelta(TypedDict):
    content_index: int
    delta: str
    event_id: str
    item_id: str
    output_index: int
    response_id: str
    type: Literal[
        "response.text.delta",
        "response.audio.delta",
        "response.output_text.delta",
        "response.output_audio.delta",
        "response.output_audio_transcript.delta",
    ]


class OpenAIRealtimeResponseTextDone(TypedDict):
    content_index: int
    event_id: str
    item_id: str
    output_index: int
    response_id: str
    text: str
    type: Literal["response.text.done", "response.output_text.done"]


class OpenAIRealtimeResponseAudioDone(TypedDict):
    content_index: int
    event_id: str
    item_id: str
    output_index: int
    response_id: str
    type: Literal["response.audio.done", "response.output_audio.done", "response.output_audio_transcript.done"]


class OpenAIRealtimeContentPartDone(TypedDict):
    content_index: int
    event_id: str
    item_id: str
    output_index: int
    response_id: str
    part: OpenAIRealtimeResponseContentPart
    type: Literal["response.content_part.done"]


class OpenAIRealtimeFunctionCallArgumentsDelta(TypedDict):
    type: ReadOnly[Literal["response.function_call_arguments.delta"]]
    event_id: ReadOnly[str]
    response_id: ReadOnly[str]
    item_id: ReadOnly[str]
    output_index: ReadOnly[int]
    call_id: ReadOnly[str]
    delta: ReadOnly[str]


class OpenAIRealtimeFunctionCallArgumentsDone(TypedDict):
    type: Literal["response.function_call_arguments.done"]
    event_id: str
    response_id: str
    item_id: str
    output_index: int
    call_id: str
    name: str
    arguments: str


class OpenAIRealtimeOutputItemDone(TypedDict):
    event_id: str
    item: OpenAIRealtimeStreamResponseOutputItem
    output_index: int
    response_id: str
    type: Literal["response.output_item.done"]


class OpenAIRealtimeResponseDoneObject(TypedDict, total=False):
    conversation_id: str
    id: str
    max_output_tokens: int
    metadata: dict
    modalities: list
    object: Literal["realtime.response"]
    output: list[OpenAIRealtimeStreamResponseOutputItem]
    output_audio_format: str
    status: Literal["completed", "cancelled", "failed", "incomplete"]
    status_details: dict
    temperature: float
    usage: dict  # ResponseAPIUsage
    voice: str


class OpenAIRealtimeDoneEvent(TypedDict):
    event_id: str
    response: OpenAIRealtimeResponseDoneObject
    type: Literal["response.done"]


class OpenAIRealtimeOutputVideoDelta(TypedDict):
    """A fragmented-MP4 chunk of a Gemini Live avatar stream; the video counterpart of
    response.output_audio.delta. The ids are those of the open response, or None when
    the video flows outside a turn."""

    type: ReadOnly[Literal["response.output_video.delta"]]
    event_id: ReadOnly[str]
    response_id: ReadOnly[str | None]
    item_id: ReadOnly[str | None]
    output_index: ReadOnly[int]
    content_index: ReadOnly[int]
    mime_type: ReadOnly[str | None]
    delta: ReadOnly[str]


class OpenAIRealtimeInputAudioBufferSpeechEvent(TypedDict):
    type: ReadOnly[Literal["input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"]]
    event_id: ReadOnly[str]
    item_id: ReadOnly[str]


class OpenAIRealtimeInputAudioBufferCommitted(TypedDict):
    type: ReadOnly[Literal["input_audio_buffer.committed"]]
    event_id: ReadOnly[str]
    item_id: ReadOnly[str]
    previous_item_id: ReadOnly[str | None]


class OpenAIRealtimeTranscriptionSessionUpdated(TypedDict):
    type: ReadOnly[Literal["session.updated"]]
    event_id: ReadOnly[str]
    session: ReadOnly["OpenAIRealtimeTranscriptionSession"]


class OpenAIRealtimeInputAudioBufferCleared(TypedDict):
    type: ReadOnly[Literal["input_audio_buffer.cleared"]]
    event_id: ReadOnly[str]


class OpenAIRealtimeErrorDetail(TypedDict):
    type: ReadOnly[str]
    message: ReadOnly[str]


class OpenAIRealtimeErrorEvent(TypedDict):
    type: ReadOnly[Literal["error"]]
    error: ReadOnly[OpenAIRealtimeErrorDetail]


class OpenAIRealtimeTranscriptionAudioFormat(TypedDict):
    type: ReadOnly[Literal["audio/pcm"]]
    rate: ReadOnly[int]


class OpenAIRealtimeTranscriptionSettings(TypedDict):
    model: ReadOnly[str]
    language: NotRequired[ReadOnly[str]]


class OpenAIRealtimeServerVadTurnDetection(TypedDict):
    type: ReadOnly[Literal["server_vad"]]


class OpenAIRealtimeTranscriptionAudioInput(TypedDict):
    format: ReadOnly[OpenAIRealtimeTranscriptionAudioFormat]
    transcription: ReadOnly[OpenAIRealtimeTranscriptionSettings]
    turn_detection: ReadOnly[OpenAIRealtimeServerVadTurnDetection | None]


class OpenAIRealtimeTranscriptionAudio(TypedDict):
    input: ReadOnly[OpenAIRealtimeTranscriptionAudioInput]


class OpenAIRealtimeTranscriptionSession(TypedDict):
    id: ReadOnly[str]
    object: ReadOnly[Literal["realtime.transcription_session"]]
    type: ReadOnly[Literal["transcription"]]
    audio: ReadOnly[OpenAIRealtimeTranscriptionAudio]


class OpenAIRealtimeTranscriptionSessionCreated(TypedDict):
    type: ReadOnly[Literal["session.created"]]
    event_id: ReadOnly[str]
    session: ReadOnly[OpenAIRealtimeTranscriptionSession]


class OpenAIRealtimeInputAudioTranscriptionDelta(TypedDict):
    type: ReadOnly[Literal["conversation.item.input_audio_transcription.delta"]]
    event_id: ReadOnly[str]
    item_id: ReadOnly[str]
    content_index: ReadOnly[int]
    delta: ReadOnly[str]


class OpenAIRealtimeInputAudioTranscriptionCompleted(TypedDict):
    type: ReadOnly[Literal["conversation.item.input_audio_transcription.completed"]]
    event_id: ReadOnly[str]
    item_id: ReadOnly[str]
    content_index: ReadOnly[int]
    transcript: ReadOnly[str]
    usage: NotRequired[ReadOnly[Mapping[str, object]]]


class OpenAIRealtimeCachedTokensDetails(TypedDict, total=False):
    text_tokens: ReadOnly[int]
    audio_tokens: ReadOnly[int]
    image_tokens: ReadOnly[int]


class OpenAIRealtimeUsageTokenDetails(TypedDict):
    audio_tokens: ReadOnly[int]
    text_tokens: ReadOnly[int]
    cached_tokens: NotRequired[ReadOnly[int]]
    cached_tokens_details: NotRequired[ReadOnly[OpenAIRealtimeCachedTokensDetails]]


class OpenAIRealtimeResponseUsage(TypedDict):
    input_tokens: ReadOnly[int]
    output_tokens: ReadOnly[int]
    total_tokens: ReadOnly[int]
    input_token_details: NotRequired[ReadOnly[OpenAIRealtimeUsageTokenDetails]]
    output_token_details: NotRequired[ReadOnly[OpenAIRealtimeUsageTokenDetails]]


class OpenAIRealtimeTranslationDurationUsage(TypedDict):
    type: ReadOnly[Literal["duration"]]
    output_seconds: NotRequired[ReadOnly[float]]
    input_seconds: NotRequired[ReadOnly[float]]


class OpenAIRealtimeTranslationClosedEvent(TypedDict):
    type: ReadOnly[Literal["session.closed"]]
    usage: ReadOnly[OpenAIRealtimeTranslationDurationUsage]


class OpenAIRealtimeEventTypes(Enum):
    SESSION_CREATED = "session.created"
    # Beta delta event names
    RESPONSE_TEXT_DELTA = "response.text.delta"
    RESPONSE_AUDIO_DELTA = "response.audio.delta"
    RESPONSE_TEXT_DONE = "response.text.done"
    RESPONSE_AUDIO_DONE = "response.audio.done"
    # GA renamed delta event names
    RESPONSE_OUTPUT_TEXT_DELTA = "response.output_text.delta"
    RESPONSE_OUTPUT_AUDIO_DELTA = "response.output_audio.delta"
    RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DELTA = "response.output_audio_transcript.delta"
    RESPONSE_OUTPUT_TEXT_DONE = "response.output_text.done"
    RESPONSE_OUTPUT_AUDIO_DONE = "response.output_audio.done"
    RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DONE = "response.output_audio_transcript.done"
    RESPONSE_DONE = "response.done"
    RESPONSE_OUTPUT_ITEM_ADDED = "response.output_item.added"
    RESPONSE_CONTENT_PART_ADDED = "response.content_part.added"


OpenAIRealtimeEvents = (
    OpenAIRealtimeStreamResponseBaseObject
    | OpenAIRealtimeStreamSessionEvents
    | OpenAIRealtimeStreamResponseOutputItemAdded
    | OpenAIRealtimeResponseContentPartAdded
    # Beta conversation item event
    | OpenAIRealtimeConversationItemCreated
    # GA conversation item events
    | OpenAIRealtimeConversationItemAdded
    | OpenAIRealtimeConversationItemDone
    | OpenAIRealtimeConversationCreated
    | OpenAIRealtimeResponseDelta
    | OpenAIRealtimeResponseTextDone
    | OpenAIRealtimeResponseAudioDone
    | OpenAIRealtimeContentPartDone
    | OpenAIRealtimeOutputItemDone
    | OpenAIRealtimeFunctionCallArgumentsDelta
    | OpenAIRealtimeFunctionCallArgumentsDone
    | OpenAIRealtimeDoneEvent
    | OpenAIRealtimeInputAudioBufferSpeechEvent
    | OpenAIRealtimeInputAudioBufferCleared
    | OpenAIRealtimeOutputVideoDelta
    | OpenAIRealtimeInputAudioTranscriptionDelta
    | OpenAIRealtimeInputAudioTranscriptionCompleted
    | OpenAIRealtimeTranscriptionSessionCreated
    | OpenAIRealtimeTranscriptionSessionUpdated
    | OpenAIRealtimeInputAudioBufferCommitted
    | OpenAIRealtimeErrorEvent
    | OpenAIRealtimeTranslationClosedEvent
)

OpenAIRealtimeStreamList = list[OpenAIRealtimeEvents]


class ImageGenerationRequestQuality(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    AUTO = "auto"
    STANDARD = "standard"
    HD = "hd"


class OpenAIModerationResult(BaseLiteLLMOpenAIResponseObject):
    categories: dict | None
    category_applied_input_types: dict | None
    category_scores: dict | None
    flagged: bool | None


class OpenAIModerationResponse(BaseLiteLLMOpenAIResponseObject):
    """
    Response from the OpenAI Moderation API.
    """

    id: str
    """The unique identifier for the moderation request."""

    model: str
    """The model used to generate the moderation results."""

    results: list[OpenAIModerationResult]
    """A list of moderation objects."""

    # Define private attributes using PrivateAttr
    _hidden_params: dict[str, _JsonValue] = PrivateAttr(default_factory=dict)

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params


class OpenAIChatCompletionLogprobs(TypedDict, total=False):
    content: list[OpenAIChatCompletionLogprobsContent]
    refusal: list[OpenAIChatCompletionLogprobsContent]


class OpenAIChatCompletionChoices(TypedDict, total=False):
    finish_reason: Required[str]
    index: Required[int]
    logprobs: OpenAIChatCompletionLogprobs | None
    message: Required[ChatCompletionResponseMessage]


class OpenAIChatCompletionResponse(TypedDict, total=False):
    id: Required[str]
    object: Required[str]
    created: Required[int]
    model: Required[str]
    choices: Required[list[OpenAIChatCompletionChoices]]
    usage: Required[ChatCompletionUsageBlock]
    system_fingerprint: str
    service_tier: str


# OpenAI Batch Result Types (defined after OpenAIChatCompletionResponse for forward reference)
class OpenAIBatchResponse(TypedDict, total=False):
    """Response wrapper in OpenAI batch result format."""

    status_code: int
    request_id: str
    body: OpenAIChatCompletionResponse | OpenAIErrorBody


class OpenAIBatchResult(TypedDict, total=False):
    """OpenAI batch result format."""

    custom_id: str
    response: OpenAIBatchResponse


OpenAIChatCompletionFinishReason = Literal[
    "stop",
    "content_filter",
    "function_call",
    "tool_calls",
    "length",
    "guardrail_intervened",
    "eos",
    "finish_reason_unspecified",
    "malformed_function_call",  # last 2 are vertex ai specific, guardrail_intervened is bedrock specific
]


class OpenAIWebSearchUserLocationApproximate(TypedDict):
    city: str
    country: str
    region: str
    timezone: str


class OpenAIWebSearchUserLocation(TypedDict):
    approximate: OpenAIWebSearchUserLocationApproximate
    type: Literal["approximate"]


class OpenAIWebSearchOptions(TypedDict, total=False):
    search_context_size: Literal["low", "medium", "high"] | None
    user_location: OpenAIWebSearchUserLocation | None


class OpenAIRealtimeTurnDetection(TypedDict, total=False):
    create_response: bool
    eagerness: str
    interrupt_response: bool
    prefix_padding_ms: int
    silence_duration_ms: int
    threshold: int
    type: str


class OpenAIMcpServerTool(TypedDict, total=False):
    type: Required[Literal["mcp"]]
    server_label: Required[str]
    server_url: Required[str]
    require_approval: str
    allowed_tools: list[str] | None
    headers: dict[str, str] | None


# Video Generation Types
class CreateVideoRequest(TypedDict, total=False):
    """
    CreateVideoRequest for OpenAI video generation API

    Required Params:
        prompt: str - Text prompt that describes the video to generate

    Optional Params:
        input_reference: Optional[str] - Optional image reference that guides generation
        model: Optional[str] - The video generation model to use (defaults to sora-2)
        seconds: Optional[str] - Clip duration in seconds (defaults to 4 seconds)
        size: Optional[str] - Output resolution formatted as width x height (defaults to 720x1280)
        characters: Optional[List[Dict[str, str]]] - Character references to include in generation
        user: Optional[str] - A unique identifier representing your end-user
        extra_headers: Optional[Dict[str, str]] - Additional headers
        extra_body: Optional[Dict[str, str]] - Additional body parameters
        timeout: Optional[float] - Request timeout
    """

    prompt: Required[str]
    input_reference: str | None
    model: str | None
    seconds: str | None
    size: str | None
    characters: list[dict[str, str]] | None
    user: str | None
    extra_headers: dict[str, str] | None
    extra_body: dict[str, str] | None
    timeout: float | None


class OpenAIVideoObject(LiteLLMBaseModel):
    """OpenAI Video Object representing a video generation job."""

    id: str
    """Unique identifier for the video job."""

    object: Literal["video"]
    """The object type, which is always 'video'."""

    status: str
    """Current lifecycle status of the video job."""

    created_at: int
    """Unix timestamp (seconds) for when the job was created."""

    completed_at: int | None = None
    """Unix timestamp (seconds) for when the job completed, if finished."""

    expires_at: int | None = None
    """Unix timestamp (seconds) for when the downloadable assets expire, if set."""

    error: dict[str, _JsonValue] | None = None
    """Error payload that explains why generation failed, if applicable."""

    progress: int | None = None
    """Approximate completion percentage for the generation task."""

    remixed_from_video_id: str | None = None
    """Identifier of the source video if this video is a remix."""

    seconds: str | None = None
    """Duration of the generated clip in seconds."""

    size: str | None = None
    """The resolution of the generated video."""

    model: str | None = None
    """The video generation model that produced the job."""

    _hidden_params: dict[str, _JsonValue] = PrivateAttr(default={})

    @property
    def hidden_params(self) -> dict[str, _JsonValue]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, _JsonValue]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: _JsonValue = None) -> _JsonValue:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> _JsonValue:
        return _ATTRIBUTE_VALUE.validate_python(getattr(self, key))

    def json(self, **kwargs):
        try:
            return self.model_dump(**kwargs)
        except Exception:
            return self.dict()
