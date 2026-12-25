from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import Final, Literal, TypeAlias

from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import ConfigDict, NonNegativeInt, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.responses.main import hosted_web_tool_call, web_search_call_tool_id

from .openai import (
    ChatCompletionCachedContent,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    PromptCacheBreakpoint,
)


class AnthropicMessagesToolChoice(TypedDict, total=False):
    type: Required[Literal["auto", "any", "tool", "none"]]
    name: str
    disable_parallel_tool_use: bool  # default is false


AnthropicInputSchema = TypedDict(
    "AnthropicInputSchema",
    {
        "type": str | None,
        "properties": dict | None,
        "additionalProperties": bool | None,
        "required": list[str] | None,
        "$defs": dict | None,
        "strict": bool | None,
    },
    total=False,
)


class AnthropicOutputSchema(TypedDict, total=False):
    type: Required[Literal["json_schema"]]
    schema: Required[dict]
    strict: ReadOnly[bool]


class AnthropicOutputConfig(TypedDict, total=False):
    """Configuration for controlling Claude's output behavior."""

    effort: Literal["high", "medium", "low", "xhigh", "max"]
    format: AnthropicOutputSchema


class AnthropicMessagesTool(TypedDict, total=False):
    name: Required[str]
    description: str
    input_schema: AnthropicInputSchema | None
    strict: ReadOnly[bool]
    type: Literal["custom"]
    cache_control: dict | ChatCompletionCachedContent | None
    defer_loading: bool
    allowed_callers: list[str] | None
    input_examples: list[dict[str, object]] | None
    eager_input_streaming: ReadOnly[bool]


class AnthropicComputerTool(TypedDict, total=False):
    display_width_px: Required[int]
    display_height_px: Required[int]
    display_number: int
    cache_control: dict | ChatCompletionCachedContent | None
    type: Required[str]
    name: Required[str]


class AnthropicWebSearchUserLocation(TypedDict, total=False):
    city: str | None
    country: str | None
    region: str | None
    timezone: str | None
    type: Required[Literal["approximate"]]


class AnthropicWebSearchTool(TypedDict, total=False):
    name: Required[Literal["web_search"]]
    type: Required[str]
    cache_control: dict | ChatCompletionCachedContent | None
    max_uses: int | None
    user_location: AnthropicWebSearchUserLocation | None
    allowed_domains: ReadOnly[Sequence[str] | None]
    blocked_domains: ReadOnly[Sequence[str] | None]
    defer_loading: bool | None
    allowed_callers: list[str] | None
    input_examples: list[dict[str, object]] | None


class AnthropicHostedTools(TypedDict, total=False):  # for bash_tool and text_editor
    type: Required[str]
    name: Required[str]
    cache_control: dict | ChatCompletionCachedContent | None
    defer_loading: bool | None
    allowed_callers: list[str] | None
    input_examples: list[dict[str, object]] | None


class AnthropicCodeExecutionTool(TypedDict, total=False):
    type: Required[str]
    name: Required[Literal["code_execution"]]
    cache_control: dict | ChatCompletionCachedContent | None
    defer_loading: bool | None
    allowed_callers: list[str] | None
    input_examples: list[dict[str, object]] | None


class AnthropicMemoryTool(TypedDict, total=False):
    type: Required[str]
    name: Required[Literal["memory"]]
    cache_control: dict | ChatCompletionCachedContent | None
    defer_loading: bool | None
    allowed_callers: list[str] | None
    input_examples: list[dict[str, object]] | None


class AnthropicToolSearchToolRegex(TypedDict, total=False):
    """Tool search tool using regex patterns for tool discovery."""

    type: Required[Literal["tool_search_tool_regex_20251119"]]
    name: Required[str]


class AnthropicToolSearchToolBM25(TypedDict, total=False):
    """Tool search tool using BM25 algorithm for tool discovery."""

    type: Required[Literal["tool_search_tool_bm25_20251119"]]
    name: Required[str]
    cache_control: dict | ChatCompletionCachedContent | None
    defer_loading: bool | None
    allowed_callers: list[str] | None
    input_examples: list[dict[str, object]] | None


ANTHROPIC_ADVISOR_TOOL_TYPE: Final = "advisor_20260301"


class AnthropicAdvisorCacheCreation(TypedDict):
    ephemeral_5m_input_tokens: ReadOnly[NotRequired[NonNegativeInt | None]]
    ephemeral_1h_input_tokens: ReadOnly[NotRequired[NonNegativeInt | None]]


class AnthropicAdvisorIteration(TypedDict):
    type: ReadOnly[Literal["advisor_message"]]
    model: ReadOnly[str]
    input_tokens: ReadOnly[NotRequired[NonNegativeInt | None]]
    output_tokens: ReadOnly[NotRequired[NonNegativeInt | None]]
    cache_creation_input_tokens: ReadOnly[NotRequired[NonNegativeInt | None]]
    cache_read_input_tokens: ReadOnly[NotRequired[NonNegativeInt | None]]
    cache_creation: ReadOnly[NotRequired[AnthropicAdvisorCacheCreation | None]]


_ADVISOR_ITERATION: Final[TypeAdapter[AnthropicAdvisorIteration]] = TypeAdapter(AnthropicAdvisorIteration)


def advisor_iteration(iteration: object) -> AnthropicAdvisorIteration | None:
    """A ``usage.iterations`` entry read as an advisor sub-inference, the model that ran it and its token counts.

    None for any other entry, and for an advisor entry that names no model or reports counts that are not whole
    non-negative numbers: such an entry stays in the executor's counts, so its tokens are still billed."""
    try:
        return _ADVISOR_ITERATION.validate_python(iteration)
    except ValidationError:
        return None


class AnthropicAdvisorTool(TypedDict, total=False):
    """Advisor tool — pairs a fast executor model with a high-intelligence advisor model."""

    type: Required[Literal["advisor_20260301"]]
    name: Required[Literal["advisor"]]
    model: Required[str]
    max_uses: int | None
    caching: dict | None


class ToolReference(TypedDict, total=False):
    """Reference to a tool that should be expanded from deferred tools."""

    type: Required[Literal["tool_reference"]]
    tool_name: Required[str]


class AnthropicToolReferenceBlock(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_reference"] = "tool_reference"
    tool_name: str


class AnthropicToolSearchResultContent(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    tool_references: tuple[AnthropicToolReferenceBlock, ...] = ()


class AnthropicToolSearchToolResultBlock(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_search_tool_result"] = "tool_search_tool_result"
    tool_use_id: str
    content: AnthropicToolSearchResultContent

    @property
    def found_tools(self) -> bool:
        return self.content.type == ANTHROPIC_TOOL_SEARCH_RESULT_CONTENT_TYPE

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(reference.tool_name for reference in self.content.tool_references)


class DirectToolCaller(TypedDict, total=False):
    """Indicates a tool was called directly by Claude."""

    type: Required[Literal["direct"]]


class CodeExecutionToolCaller(TypedDict):
    """Indicates a tool was called programmatically from code execution."""

    type: ReadOnly[str]
    tool_id: ReadOnly[str]  # ID of the code execution tool that made the call


ToolCaller = DirectToolCaller | CodeExecutionToolCaller


class AnthropicContainer(TypedDict, total=False):
    """Container metadata for code execution."""

    id: Required[str]
    expires_at: str | None  # ISO 8601 timestamp


AllAnthropicToolsValues = (
    AnthropicComputerTool
    | AnthropicHostedTools
    | AnthropicMessagesTool
    | AnthropicWebSearchTool
    | AnthropicCodeExecutionTool
    | AnthropicMemoryTool
    | AnthropicToolSearchToolRegex
    | AnthropicToolSearchToolBM25
    | AnthropicAdvisorTool
)


class AnthropicMcpServerToolConfiguration(TypedDict, total=False):
    allowed_tools: list[str] | None
    enabled: ReadOnly[bool | None]


class AnthropicMcpServerTool(TypedDict, total=False):
    type: Required[Literal["url"]]
    url: Required[str]
    name: Required[str]
    tool_configuration: AnthropicMcpServerToolConfiguration
    authorization_token: str


class AnthropicMcpToolConfig(TypedDict, total=False):
    enabled: ReadOnly[bool]
    defer_loading: ReadOnly[bool]


class AnthropicMcpToolset(TypedDict, total=False):
    type: Required[ReadOnly[Literal["mcp_toolset"]]]
    mcp_server_name: Required[ReadOnly[str]]
    default_config: ReadOnly[AnthropicMcpToolConfig]
    configs: ReadOnly[Mapping[str, AnthropicMcpToolConfig]]


class AnthropicMessagesTextParam(TypedDict, total=False):
    type: Required[Literal["text"]]
    text: Required[str]
    cache_control: dict | ChatCompletionCachedContent | None
    prompt_cache_breakpoint: ReadOnly[PromptCacheBreakpoint]


class AnthropicSearchResultParam(TypedDict, total=False):
    type: Required[ReadOnly[Literal["search_result"]]]
    source: Required[ReadOnly[str]]
    title: Required[ReadOnly[str]]
    content: Required[ReadOnly[Iterable[AnthropicMessagesTextParam]]]
    citations: ReadOnly["CitationsObject"]
    cache_control: ReadOnly[ChatCompletionCachedContent]


class AnthropicMessagesToolUseParam(TypedDict, total=False):
    type: Required[Literal["tool_use"]]
    id: str
    name: str
    input: ReadOnly[object]
    cache_control: dict | ChatCompletionCachedContent | None
    caller: ReadOnly[NotRequired[ToolCaller]]


class CompactionBlock(TypedDict, total=False):
    """Native compaction block, signed for on-demand compaction."""

    type: Required[ReadOnly[Literal["compaction"]]]
    content: ReadOnly[str | None]
    signature: ReadOnly[str]


AnthropicMessagesAssistantMessageValues = (
    AnthropicMessagesTextParam
    | AnthropicMessagesToolUseParam
    | ChatCompletionThinkingBlock
    | ChatCompletionRedactedThinkingBlock
    | CompactionBlock
)


class AnthopicMessagesAssistantMessageParam(TypedDict, total=False):
    content: Required[str | Iterable[AnthropicMessagesAssistantMessageValues]]
    """The contents of the system message."""

    role: Required[Literal["assistant"]]
    """The role of the messages author, in this case `author`."""

    name: str
    """An optional name for the participant.

    Provides the model information to differentiate between participants of the same
    role.
    """


class AnthropicContentParamSource(TypedDict):
    type: Literal["base64"]
    media_type: str
    data: str


class AnthropicContentParamSourceUrl(TypedDict):
    type: Literal["url"]
    url: str


class AnthropicContentParamSourceFileId(TypedDict):
    type: Literal["file"]
    file_id: str


class AnthropicContentParamSourceText(TypedDict):
    type: ReadOnly[Literal["text"]]
    media_type: ReadOnly[Literal["text/plain"]]
    data: ReadOnly[str]


class AnthropicContentParamSourceContent(TypedDict):
    type: ReadOnly[Literal["content"]]
    content: ReadOnly[str | Sequence["AnthropicMessagesTextParam | AnthropicMessagesImageParam"]]


class AnthropicMessagesContainerUploadParam(TypedDict, total=False):
    type: Required[Literal["container_upload"]]
    file_id: str
    cache_control: dict | ChatCompletionCachedContent | None


class AnthropicMessagesImageParam(TypedDict, total=False):
    type: Required[Literal["image"]]
    source: Required[AnthropicContentParamSource | AnthropicContentParamSourceFileId | AnthropicContentParamSourceUrl]
    cache_control: dict | ChatCompletionCachedContent | None
    prompt_cache_breakpoint: ReadOnly[PromptCacheBreakpoint]


class CitationsObject(TypedDict):
    enabled: bool


class AnthropicCitationPageLocation(TypedDict, total=False):
    """
    Anthropic citation for page-based references.
    Used when citing from documents with page numbers.
    """

    type: Literal["page_location"]
    cited_text: str  # The exact text being cited (not counted towards output tokens)
    document_index: int  # Index referencing the cited document
    document_title: str | None  # Title of the cited document
    start_page_number: int  # 1-indexed starting page
    end_page_number: int  # Exclusive ending page


class AnthropicCitationCharLocation(TypedDict, total=False):
    """
    Anthropic citation for character-based references.
    Used when citing from text with character positions.
    """

    type: Literal["char_location"]
    cited_text: str  # The exact text being cited (not counted towards output tokens)
    document_index: int  # Index referencing the cited document
    document_title: str | None  # Title of the cited document
    start_char_index: int  # Starting character index for the citation
    end_char_index: int  # Ending character index for the citation


# Union type for all citation formats
AnthropicCitation = AnthropicCitationPageLocation | AnthropicCitationCharLocation


class AnthropicMessagesDocumentParam(TypedDict, total=False):
    type: Required[Literal["document"]]
    source: Required[
        AnthropicContentParamSource
        | AnthropicContentParamSourceFileId
        | AnthropicContentParamSourceUrl
        | AnthropicContentParamSourceText
        | AnthropicContentParamSourceContent
    ]
    cache_control: dict | ChatCompletionCachedContent | None
    title: str
    context: str
    citations: CitationsObject | None


class AnthropicMessagesToolResultContent(TypedDict, total=False):
    type: Required[Literal["text"]]
    text: Required[str]
    cache_control: dict | ChatCompletionCachedContent | None


class AnthropicMessagesToolResultParam(TypedDict, total=False):
    type: Required[Literal["tool_result"]]
    tool_use_id: Required[str]
    is_error: bool
    content: (
        str
        | Iterable[
            AnthropicMessagesToolResultContent
            | AnthropicMessagesImageParam
            | AnthropicMessagesDocumentParam
            | AnthropicSearchResultParam
            | ToolReference
        ]
    )
    cache_control: dict | ChatCompletionCachedContent | None


AnthropicMessagesUserMessageValues = (
    AnthropicMessagesTextParam
    | AnthropicMessagesImageParam
    | AnthropicMessagesToolResultParam
    | AnthropicMessagesDocumentParam
    | AnthropicSearchResultParam
    | AnthropicMessagesContainerUploadParam
)


class AnthropicMessagesUserMessageParam(TypedDict, total=False):
    role: Required[Literal["user"]]
    content: Required[str | Iterable[AnthropicMessagesUserMessageValues]]


class AnthropicMetadata(TypedDict, total=False):
    user_id: str


class AnthropicSystemMessageContent(TypedDict, total=False):
    type: str
    text: str
    cache_control: dict | ChatCompletionCachedContent | None
    prompt_cache_breakpoint: ReadOnly[PromptCacheBreakpoint]


class AnthropicMessagesSystemMessageParam(TypedDict, total=False):
    role: Required[Literal["system"]]
    content: Required[str | Iterable[AnthropicSystemMessageContent]]


AllAnthropicMessageValues = AnthropicMessagesUserMessageParam | AnthopicMessagesAssistantMessageParam

# role=system inside messages is accepted after a user turn on models flagged
# supports_mid_conversation_system; pass-through adapters and the chat translator both emit it.
AllAnthropicPassThroughMessageValues: TypeAlias = (
    AnthropicMessagesUserMessageParam | AnthopicMessagesAssistantMessageParam | AnthropicMessagesSystemMessageParam
)


class AnthropicCompaction(TypedDict, total=False):
    type: Required[ReadOnly[Literal["summarize"]]]
    instructions: ReadOnly[str]


class AnthropicMessageThread(TypedDict, total=False):
    """``thread`` body field of the message-threads beta: ``{"type": "create"}`` opens a server-side
    thread, ``{"type": "continue", "previous_message_id": "msg_..."}`` appends only the new messages to it."""

    type: Required[ReadOnly[Literal["create", "continue"]]]
    previous_message_id: ReadOnly[str]


class AnthropicMessagesDiagnostics(TypedDict):
    previous_message_id: ReadOnly[str | None]


class AnthropicMessagesRequestOptionalParams(TypedDict, total=False):
    max_tokens: int | None
    metadata: AnthropicMetadata | dict | None
    stop_sequences: list[str] | None
    stream: bool | None
    system: str | list | None
    temperature: float | None
    thinking: dict | None
    tool_choice: AnthropicMessagesToolChoice | dict | None
    tools: list[AllAnthropicToolsValues | dict] | None
    top_k: int | None
    inference_geo: str | None
    top_p: float | None
    mcp_servers: list[AnthropicMcpServerTool] | None
    context_management: dict[str, object] | None
    compaction: ReadOnly[AnthropicCompaction | None]
    container: ReadOnly[str | dict[str, object] | None]  # Container id, or config with skills for code execution
    output_format: AnthropicOutputSchema | None  # Structured outputs support
    speed: str | None  # Fast mode support for Opus models
    output_config: AnthropicOutputConfig | None  # Configuration for Claude's output behavior
    cache_control: dict[str, object] | None  # Automatic prompt caching
    reasoning_effort: str | None
    safeguards: ReadOnly[list[dict[str, object]] | None]
    service_tier: ReadOnly[str | None]
    thread: ReadOnly[AnthropicMessageThread | None]
    resumption: ReadOnly[Mapping[str, object] | None]
    server_timeout_minutes: ReadOnly[int | None]
    diagnostics: ReadOnly[AnthropicMessagesDiagnostics | None]


class AnthropicMessagesRequest(AnthropicMessagesRequestOptionalParams, total=False):
    model: Required[str]
    messages: Required[list[AllAnthropicMessageValues] | list[dict]]
    # litellm param - used for tracking litellm proxy metadata in the request
    litellm_metadata: dict


class ContentTextBlockDelta(TypedDict):
    """
    'delta': {'type': 'text_delta', 'text': 'Hello'}
    """

    type: str
    text: str


class ContentCitationsBlockDelta(TypedDict):
    type: Literal["citations"]
    citation: dict


class ContentJsonBlockDelta(TypedDict):
    """
    "delta": {"type": "input_json_delta","partial_json": "{\"location\": \"San Fra"}}
    """

    type: str
    partial_json: str


class ContentThinkingBlockDelta(TypedDict):
    """
    "delta": {"type": "thinking_delta", "thinking": "Let me solve this step by step:"}}
    """

    type: Literal["thinking_delta"]
    thinking: str


class ContentThinkingSignatureBlockDelta(TypedDict):
    """
    "delta": {"type": "signature_delta", "signature": "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds..."}}
    """

    type: Literal["signature_delta"]
    signature: str


class ContentCompactionBlockDelta(TypedDict):
    type: ReadOnly[Literal["compaction_delta"]]
    content: ReadOnly[str | None]


StreamingContentBlockDeltaType = Literal["text_delta", "input_json_delta", "thinking_delta", "signature_delta"]


class ContentBlockDelta(TypedDict):
    type: Literal["content_block_delta"]
    index: int
    delta: (
        ContentTextBlockDelta
        | ContentJsonBlockDelta
        | ContentCitationsBlockDelta
        | ContentThinkingBlockDelta
        | ContentThinkingSignatureBlockDelta
        | ContentCompactionBlockDelta
    )


class ContentBlockStop(TypedDict):
    type: Literal["content_block_stop"]
    index: int


class ToolUseBlock(TypedDict):
    """
    "content_block":{"type":"tool_use","id":"toolu_01T1x1fJ34qAmk2tNTrN7Up6","name":"get_weather","input":{}}
    """

    id: str

    input: dict

    name: str

    type: Literal["tool_use"]
    caller: ToolCaller | None


class TextBlock(TypedDict):
    text: str

    type: Literal["text"]


class ContentBlockStartToolUse(TypedDict):
    type: Literal["content_block_start"]
    id: str
    name: str
    input: dict
    content_block: ToolUseBlock


class ContentBlockStartText(TypedDict):
    type: Literal["content_block_start"]
    index: int
    content_block: TextBlock


ContentBlockContentBlockDict = (
    ToolUseBlock | TextBlock | ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock
)

ContentBlockStart = ContentBlockStartToolUse | ContentBlockStartText


class AnthropicStopDetails(TypedDict, total=False):
    type: ReadOnly[Literal["refusal"]]
    category: ReadOnly[str | None]
    explanation: ReadOnly[str | None]


class SafeguardToolUseEvaluated(TypedDict):
    type: ReadOnly[Literal["evaluated"]]
    outcome: ReadOnly[Literal["flagged", "not_flagged"]]
    explanation: NotRequired[ReadOnly[str]]


class SafeguardToolUseUnavailable(TypedDict):
    type: ReadOnly[Literal["unavailable"]]
    reason: ReadOnly[Literal["timeout", "error", "refused", "input_too_long", "truncated"]]


SafeguardToolUseVerdict: TypeAlias = SafeguardToolUseEvaluated | SafeguardToolUseUnavailable


class SafeguardStatusAvailable(TypedDict):
    type: ReadOnly[Literal["available"]]
    tool_uses: ReadOnly[Mapping[str, SafeguardToolUseVerdict]]


class SafeguardStatusUnsupported(TypedDict):
    type: ReadOnly[Literal["unsupported"]]


class SafeguardResult(TypedDict):
    type: ReadOnly[Literal["dangerous_tool_use"]]
    status: ReadOnly[SafeguardStatusAvailable | SafeguardStatusUnsupported]


class MessageDelta(TypedDict, total=False):
    stop_reason: str | None
    stop_details: ReadOnly[AnthropicStopDetails]
    safeguard_results: ReadOnly[Sequence[SafeguardResult]]


class ServerToolUsage(TypedDict, total=False):
    web_search_requests: ReadOnly[int]


class UsageDelta(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    server_tool_use: ReadOnly[ServerToolUsage]


class AppliedEdit(TypedDict, total=False):
    """One applied context_management edit (Anthropic response shape)."""

    type: str
    cleared_input_tokens: int
    cleared_tool_uses: int
    cleared_thinking_turns: int
    # compact_20260112 fields
    summary_input_tokens: int
    summary_output_tokens: int
    error: str
    warnings: list[str]


class ContextManagementResponse(TypedDict, total=False):
    """Response ``context_management`` with ``applied_edits``."""

    applied_edits: list[AppliedEdit]


class UsageIteration(TypedDict, total=False):
    """One sampling iteration's token usage (compact_20260112)."""

    type: Required[Literal["compaction", "message"]]
    input_tokens: int
    output_tokens: int


class MessageBlockDelta(TypedDict):
    """
    Anthropic
    chunk = {'type': 'message_delta', 'delta': {'stop_reason': 'max_tokens', 'stop_sequence': None}, 'usage': {'output_tokens': 10}}
    """

    type: Literal["message_delta"]
    delta: MessageDelta
    usage: NotRequired[ReadOnly[UsageDelta]]
    context_management: NotRequired[ContextManagementResponse]


class MessageChunk(TypedDict, total=False):
    id: str
    type: str
    role: str
    model: str
    content: list
    stop_reason: str | None
    stop_sequence: str | None
    usage: UsageDelta
    safeguard_results: ReadOnly[Sequence[SafeguardResult]]
    input_transformations: ReadOnly[Sequence[Mapping[str, object]]]


class MessageStartBlock(TypedDict):
    """
        Anthropic
        chunk = {
        "type": "message_start",
        "message": {
            "id": "msg_vrtx_011PqREFEMzd3REdCoUFAmdG",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-sonnet-20240229",
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {
                "input_tokens": 270,
                "output_tokens": 1
            }
        }
    }
    """

    type: Literal["message_start"]
    message: MessageChunk


class AnthropicResponseContentBlockText(LiteLLMBaseModel):
    type: Literal["text"]
    text: str


class AnthropicResponseContentBlockToolUse(LiteLLMBaseModel):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict
    provider_specific_fields: dict[str, object] | None = None

    model_config = ConfigDict(extra="allow")  # Allow provider_specific_fields


class AnthropicResponseContentBlockThinking(LiteLLMBaseModel):
    type: Literal["thinking"]
    thinking: str
    signature: str


class AnthropicResponseContentBlockRedactedThinking(LiteLLMBaseModel):
    type: Literal["redacted_thinking"]
    data: str


class AnthropicResponseContentBlockCompaction(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["compaction"]
    content: str | None = None
    signature: str | None = None


class AnthropicResponseContentBlockServerToolUse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["server_tool_use"]
    id: str
    name: str
    input: Mapping[str, object]


class AnthropicResponseContentBlockWebSearchToolResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["web_search_tool_result"]
    tool_use_id: str
    content: Sequence[Mapping[str, object]] | Mapping[str, object]


class AnthropicResponseUsageBlock(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    input_tokens: int
    output_tokens: int


class AnthropicOutputTokensDetails(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    thinking_tokens: int | None = None


AnthropicFinishReason = Literal[
    "end_turn",
    "max_tokens",
    "stop_sequence",
    "tool_use",
    "refusal",
    "pause_turn",
    "compaction",
    "schema_enforcement_failed",
]


class AnthropicResponse(LiteLLMBaseModel):
    id: str
    """Unique object identifier."""

    type: Literal["message"]
    """For Messages, this is always "message"."""

    role: Literal["assistant"]
    """Conversational role of the generated message. This will always be "assistant"."""

    content: list[
        AnthropicResponseContentBlockText
        | AnthropicResponseContentBlockToolUse
        | AnthropicResponseContentBlockThinking
        | AnthropicResponseContentBlockRedactedThinking
        | AnthropicResponseContentBlockCompaction
        | AnthropicResponseContentBlockServerToolUse
        | AnthropicResponseContentBlockWebSearchToolResult
    ]
    """Content generated by the model."""

    model: str
    """The model that handled the request."""

    stop_reason: AnthropicFinishReason | None
    """The reason that we stopped."""

    stop_sequence: str | None
    """Which custom stop sequence was generated, if any."""

    usage: AnthropicResponseUsageBlock
    """Billing and rate-limit usage."""


from .openai import ChatCompletionUsageBlock


class AnthropicChatCompletionUsageBlock(ChatCompletionUsageBlock, total=False):
    cache_creation_input_tokens: int
    cache_read_input_tokens: int


ANTHROPIC_API_HEADERS: Final = {
    "anthropic-version",
    "anthropic-beta",
}

ANTHROPIC_API_ONLY_HEADERS: Final = {  # fails if calling anthropic on vertex ai / bedrock
    "anthropic-beta",
}


class AnthropicThinkingBlockBinding(TypedDict, total=False):
    prefix_mismatch_behavior: ReadOnly[Literal["error", "drop_block"]]


class AnthropicThinkingParam(TypedDict, total=False):
    type: ReadOnly[Literal["enabled", "adaptive", "disabled", "between_tools"]]
    budget_tokens: int
    display: ReadOnly[Literal["summarized", "omitted", "updates"]]
    block_binding: ReadOnly[AnthropicThinkingBlockBinding]


FIRST_PARTY_ANTHROPIC_API_PROVIDERS: Final = frozenset({"anthropic", "anthropic_google_cloud"})

LEGACY_THINKING_DISPLAY_UPDATES_PROVIDERS: Final = FIRST_PARTY_ANTHROPIC_API_PROVIDERS | {"azure_ai", "vertex_ai"}


class ANTHROPIC_HOSTED_TOOLS(str, Enum):
    WEB_SEARCH = "web_search"
    BASH = "bash"
    TEXT_EDITOR = "text_editor"
    CODE_EXECUTION = "code_execution"
    WEB_FETCH = "web_fetch"
    MEMORY = "memory"
    TOOL_SEARCH_TOOL = "tool_search_tool"


ANTHROPIC_UNRENDERED_BLOCK_TYPES: Final = frozenset({"fallback"})


class ANTHROPIC_BETA_HEADER_VALUES(str, Enum):
    """
    Known beta header values for Anthropic.
    """

    WEB_FETCH_2025_09_10 = "web-fetch-2025-09-10"
    WEB_SEARCH_2025_03_05 = "web-search-2025-03-05"
    CONTEXT_MANAGEMENT_2025_06_27 = "context-management-2025-06-27"
    COMPACT_2026_01_12 = "compact-2026-01-12"
    COMPACT_2026_09_04 = "compact-2026-09-04"
    INLINE_TOOLS_2026_09_15 = "inline-tools-2026-09-15"
    STRUCTURED_OUTPUT_2025_09_25 = "structured-outputs-2025-11-13"
    ADVANCED_TOOL_USE_2025_11_20 = "advanced-tool-use-2025-11-20"
    FAST_MODE_2026_02_01 = "fast-mode-2026-02-01"
    ADVISOR_TOOL_2026_03_01 = "advisor-tool-2026-03-01"
    PER_TURN_CONTROL_2026_07_01 = "per-turn-control-2026-07-01"
    SERVER_SIDE_FALLBACK_2026_06_01 = "server-side-fallback-2026-06-01"
    DANGEROUS_TOOL_USE_2026_09_03 = "dangerous-tool-use-2026-09-03"
    MCP_CLIENT_2025_04_04 = "mcp-client-2025-04-04"
    MESSAGE_THREADS_2026_08_12 = "message-threads-2026-08-12"
    RESUMPTION_2026_10_08 = "resumption-2026-10-08"


# Tool search beta header constant (for Anthropic direct API and Microsoft Foundry)
ANTHROPIC_TOOL_SEARCH_BETA_HEADER: Final = "advanced-tool-use-2025-11-20"

ANTHROPIC_TOOL_SEARCH_TOOL_TYPES: Final = frozenset(
    {"tool_search_tool_regex_20251119", "tool_search_tool_bm25_20251119"}
)
ANTHROPIC_TOOL_SEARCH_TOOL_NAMES: Final = frozenset({"tool_search_tool_regex", "tool_search_tool_bm25"})
ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX: Final = "srvtoolu_"
ANTHROPIC_TOOL_SEARCH_RESULT_CONTENT_TYPE: Final = "tool_search_tool_search_result"
ANTHROPIC_CODE_EXECUTION_RESULT_TYPES: Final = frozenset(
    {"bash_code_execution_tool_result", "text_editor_code_execution_tool_result", "code_execution_tool_result"}
)
ANTHROPIC_CODE_EXECUTION_TOOL_NAMES: Final = frozenset(
    {"bash_code_execution", "text_editor_code_execution", "code_execution"}
)
CODE_EXECUTION_POSITIONS_FIELD: Final = "code_execution_positions"


class AnthropicCodeExecutionPosition(TypedDict):
    id: ReadOnly[str]
    text_offset: ReadOnly[int]
    thinking_offset: ReadOnly[int]
    block_offset: ReadOnly[int]
    result_text_offset: ReadOnly[int]
    result_thinking_offset: ReadOnly[int]
    result_block_offset: ReadOnly[int]


def claude_hosted_web_tool_call(search: ResponseFunctionWebSearch) -> tuple[str, str, str] | None:
    tool_id: Final = web_search_call_tool_id(search.id)
    if tool_id is None or not tool_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX):
        return None
    hosted_call: Final = hosted_web_tool_call(search.action)
    return None if hosted_call is None else (tool_id, *hosted_call)


# Effort beta header constant
ANTHROPIC_EFFORT_BETA_HEADER: Final = "effort-2025-11-24"

ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER: Final = "mid-conversation-output-config-2026-07-01"

ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER: Final = "thinking-display-updates-2026-08-18"

MESSAGE_THREAD_NOT_FOUND_ERROR_CODE: Final = "thread_not_found"
MESSAGE_THREAD_UNSUPPORTED_ERROR_CODE: Final = "thread_unsupported_request"
ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER: Final = "thinking-binding-controls-2026-08-01"
ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER: Final = "mid-conversation-tool-changes-2026-07-01"

ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER: Final = "fine-grained-tool-streaming-2025-05-14"

# OAuth constants
ANTHROPIC_OAUTH_TOKEN_PREFIX: Final = "sk-ant-oat"
ANTHROPIC_OAUTH_BETA_HEADER: Final = "oauth-2025-04-20"
ANTHROPIC_TOKEN_EXCHANGE_PATH: Final = "/v1/oauth/token"

ANTHROPIC_PROMPT_CACHING_SCOPE_BETA_HEADER: Final = "prompt-caching-scope-2026-01-05"
