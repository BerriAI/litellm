from typing import Annotated, Final, Literal, TypeAlias

from pydantic import AwareDatetime, ConfigDict, StringConstraints, model_validator

from litellm.types.llms.base_model import LiteLLMBaseModel

Identifier: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
DEFAULT_CHAT_TITLE: Final = "New chat"


class Record(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TextPart(Record):
    type: Literal["text", "reasoning"] = "text"
    text: str


class SourcePart(Record):
    type: Literal["source"] = "source"
    id: Identifier
    title: str


class ToolPart(Record):
    type: Literal["tool"] = "tool"
    id: Identifier
    name: Identifier
    arguments: str
    output: str
    step: int
    failed: bool = False
    mcp_server_id: str | None = None


MessagePart: TypeAlias = TextPart | SourcePart | ToolPart
TurnStatus: TypeAlias = Literal["complete", "failed", "aborted"]


class ModelAttribution(Record):
    requested_model: Identifier
    resolved_model: str | None = None


class Message(Record):
    id: Identifier
    role: Literal["user", "assistant"]
    parts: tuple[MessagePart, ...]
    model: ModelAttribution | None = None
    a2a_agent_id: Identifier | None = None
    status: TurnStatus = "complete"


class ChatDraft(Record):
    title: Identifier = DEFAULT_CHAT_TITLE
    default_model: Identifier | None = None
    a2a_agent_id: Identifier | None = None

    @model_validator(mode="after")
    def validate_backend(self) -> "ChatDraft":
        if (self.default_model is None) == (self.a2a_agent_id is None):
            raise ValueError("Choose a model or an A2A agent")
        return self


class ChatPatch(Record):
    title: Identifier | None = None
    default_model: Identifier | None = None
    pinned: bool | None = None
    archived: bool | None = None


class ChatSummary(ChatDraft):
    id: Identifier
    pinned: bool = False
    archived: bool = False


class ChatRecord(ChatSummary):
    revision: int = 0
    messages: tuple[Message, ...] = ()
    a2a_context_id: str | None = None
    a2a_task_id: str | None = None


class ChatPage(Record):
    items: tuple[ChatSummary, ...]
    next_cursor: str | None = None


class TurnRequest(Record):
    message_id: Identifier
    text: Annotated[str, StringConstraints(min_length=1)]
    model: Identifier | None = None


class TurnReservation(Record):
    id: Identifier
    requested_model: Identifier | None = None
    request: TurnRequest
    expires_at: AwareDatetime | None = None


class StoredTurn(Record):
    status: TurnStatus
    assistant: Message
    user: Message | None = None
    a2a_context_id: str | None = None
    a2a_task_id: str | None = None


EventType: TypeAlias = Literal[
    "start",
    "finish",
    "text-start",
    "text-delta",
    "text-end",
    "reasoning-start",
    "reasoning-delta",
    "reasoning-end",
    "tool-input-start",
    "tool-input-available",
    "tool-output-available",
    "tool-output-error",
    "source",
    "start-step",
    "finish-step",
    "error",
    "abort",
]


class ChatEvent(Record):
    type: EventType
    id: str | None = None
    delta: str | None = None
    title: str | None = None
    tool_name: str | None = None
    mcp_server_id: str | None = None
    model: ModelAttribution | None = None
    finish_reason: str | None = None
