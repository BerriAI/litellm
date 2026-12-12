from collections.abc import Sequence
from typing import Literal

from pydantic import AliasPath, BaseModel, ConfigDict, Field
from typing_extensions import ReadOnly, Required, TypedDict


class CallObject(TypedDict):
    name: ReadOnly[str]
    parameters: ReadOnly[object]


class ToolResultObject(TypedDict):
    call: ReadOnly[CallObject]
    outputs: ReadOnly[Sequence[object]]


class ChatHistoryToolResult(TypedDict, total=False):
    role: Required[Literal["TOOL"]]
    tool_results: list[ToolResultObject]


class ToolCallObject(TypedDict):
    name: str
    parameters: dict


class ChatHistoryUser(TypedDict, total=False):
    role: Required[Literal["USER"]]
    message: str
    tool_calls: list[ToolCallObject]


class ChatHistorySystem(TypedDict, total=False):
    role: Required[Literal["SYSTEM"]]
    message: str
    tool_calls: list[ToolCallObject]


class ChatHistoryChatBot(TypedDict, total=False):
    role: Required[Literal["CHATBOT"]]
    message: str
    tool_calls: list[ToolCallObject]


ChatHistory = list[ChatHistorySystem | ChatHistoryChatBot | ChatHistoryUser | ChatHistoryToolResult]


class CohereV2ChatResponseMessageToolCallFunction(TypedDict, total=False):
    name: str
    parameters: dict


class CohereV2ChatResponseMessageToolCall(TypedDict):
    id: str
    type: Literal["function"]
    function: CohereV2ChatResponseMessageToolCallFunction


class CohereV2ChatResponseMessageContent(TypedDict):
    id: str
    type: Literal["tool"]
    tool: str


class CohereV2ChatResponseMessage(TypedDict, total=False):
    role: Required[Literal["assistant"]]
    tool_calls: list[CohereV2ChatResponseMessageToolCall]
    tool_plan: str
    content: list[CohereV2ChatResponseMessageContent]
    citations: list[dict]


class CohereV2ChatResponseUsageBilledUnits(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    search_units: int
    classifications: int


class CohereV2ChatResponseUsageTokens(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    reasoning_tokens: ReadOnly[int]


class CohereV2ChatResponseUsage(TypedDict, total=False):
    billed_units: CohereV2ChatResponseUsageBilledUnits
    tokens: CohereV2ChatResponseUsageTokens


class CohereV2ChatResponseLogProbs(TypedDict, total=False):
    token_ids: Required[list[int]]
    text: str
    logprobs: list[float]


class CohereV2ChatResponse(TypedDict):
    id: str
    finish_reason: str
    message: CohereV2ChatResponseMessage
    usage: CohereV2ChatResponseUsage
    logprobs: CohereV2ChatResponseLogProbs


class CohereV2StreamedToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | None = Field(default=None, validation_alias=AliasPath("delta", "message", "tool_calls", "id"))
    name: str | None = Field(
        default=None, validation_alias=AliasPath("delta", "message", "tool_calls", "function", "name")
    )
    arguments: str = Field(
        default="", validation_alias=AliasPath("delta", "message", "tool_calls", "function", "arguments")
    )


class CohereV2StreamedContent(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str = Field(default="", validation_alias=AliasPath("delta", "message", "content", "text"))
    thinking: str = Field(default="", validation_alias=AliasPath("delta", "message", "content", "thinking"))


class CohereV2Tokens(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None


class CohereV2BilledUnits(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0


class CohereV2Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    billed_units: CohereV2BilledUnits | None = None
    tokens: CohereV2Tokens | None = None


class CohereV2StreamedMessageEnd(BaseModel):
    model_config = ConfigDict(frozen=True)

    finish_reason: str | None = Field(default=None, validation_alias=AliasPath("delta", "finish_reason"))
    usage: CohereV2Usage | None = Field(default=None, validation_alias=AliasPath("delta", "usage"))
