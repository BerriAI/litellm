from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.types.llms.anthropic import (
    AnthropicResponseContentBlockText,
    AnthropicResponseContentBlockToolUse,
    AnthropicStopDetails,
    CompactionBlock,
    ContextManagementResponse,
    SafeguardResult,
    ServerToolUsage,
    UsageIteration,
)


class AnthropicResponseTextBlock(TypedDict, total=False):
    """
    Anthropic Response Text Block: https://docs.anthropic.com/en/api/messages
    """

    citations: list[dict[str, object]] | None
    text: str
    type: Literal["text"]


class AnthropicResponseToolUseBlock(TypedDict, total=False):
    """
    Anthropic Response Tool Use Block: https://docs.anthropic.com/en/api/messages
    """

    id: str | None
    input: str | None
    name: str | None
    type: Literal["tool_use"]


class AnthropicResponseThinkingBlock(TypedDict, total=False):
    """
    Anthropic Response Thinking Block: https://docs.anthropic.com/en/api/messages
    """

    signature: str | None
    thinking: str | None
    type: Literal["thinking"]


class AnthropicResponseRedactedThinkingBlock(TypedDict, total=False):
    """
    Anthropic Response Redacted Thinking Block: https://docs.anthropic.com/en/api/messages
    """

    data: str | None
    type: Literal["redacted_thinking"]


class AnthropicResponseMCPToolUseBlock(TypedDict):
    """
    Anthropic MCP Tool Use Block: https://docs.anthropic.com/en/docs/agents-and-tools/mcp-connector
    """

    type: ReadOnly[Literal["mcp_tool_use"]]
    id: ReadOnly[str]
    name: ReadOnly[str]
    server_name: ReadOnly[str]
    input: ReadOnly[object]


class AnthropicResponseMCPToolResultBlock(TypedDict):
    """
    Anthropic MCP Tool Result Block: https://docs.anthropic.com/en/docs/agents-and-tools/mcp-connector
    """

    type: ReadOnly[Literal["mcp_tool_result"]]
    tool_use_id: ReadOnly[str]
    is_error: ReadOnly[bool]
    content: ReadOnly[Sequence[AnthropicResponseTextBlock]]


AnthropicResponseContentBlock: TypeAlias = (
    AnthropicResponseTextBlock
    | AnthropicResponseToolUseBlock
    | AnthropicResponseThinkingBlock
    | AnthropicResponseRedactedThinkingBlock
    | CompactionBlock
)


class AnthropicOutputTokensDetails(TypedDict, total=False):
    thinking_tokens: ReadOnly[int]


class AnthropicUsage(TypedDict, total=False):
    """
    Input and output tokens used in the request
    """

    input_tokens: int
    output_tokens: int
    iterations: ReadOnly[Sequence[UsageIteration]]

    """
    Cache Tokens Used
    """
    cache_creation_input_tokens: int
    cache_read_input_tokens: int

    """
    Server-side tool usage (e.g. web search request counts)
    """
    server_tool_use: NotRequired[ReadOnly[ServerToolUsage]]

    output_tokens_details: NotRequired[ReadOnly[AnthropicOutputTokensDetails]]


class AnthropicMessagesResponse(TypedDict, total=False):
    """
    Anthropic Messages API Response: https://docs.anthropic.com/en/api/messages
    """

    content: (
        list[
            AnthropicResponseContentBlock
            | AnthropicResponseContentBlockText
            | AnthropicResponseContentBlockToolUse
            | AnthropicResponseMCPToolUseBlock
            | AnthropicResponseMCPToolResultBlock
        ]
        | None
    )
    id: str
    model: str | None  # This represents the Model type from Anthropic
    role: Literal["assistant"] | None
    stop_reason: ReadOnly[
        Literal[
            "end_turn",
            "max_tokens",
            "stop_sequence",
            "tool_use",
            "refusal",
            "compaction",
            "pause_turn",
            "schema_enforcement_failed",
        ]
        | None
    ]
    stop_details: NotRequired[ReadOnly[AnthropicStopDetails | None]]
    stop_sequence: str | None
    type: Literal["message"] | None
    usage: AnthropicUsage | None
    context_management: NotRequired[ContextManagementResponse]
    safeguard_results: NotRequired[ReadOnly[Sequence[SafeguardResult]]]
    input_transformations: NotRequired[ReadOnly[Sequence[Mapping[str, object]]]]
