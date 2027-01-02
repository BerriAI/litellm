import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Discriminator, JsonValue, Tag, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_utils import content_leaves

_SCANNED_FRAMES: Final = frozenset({"prompt", "tool_call"})
_KNOWN_BLOCKS: Final = frozenset({"text", "tool_use", "tool_result", "attachment"})

AnthropicBlock: TypeAlias = Mapping[str, object]


class _Wire(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _TextBlock(_Wire):
    type: Literal["text"]
    text: str


class _ToolUseBlock(_Wire):
    type: Literal["tool_use"]
    id: str | None = None
    tool_name: str | None = None
    input: JsonValue = None


class _ToolResultBlock(_Wire):
    type: Literal["tool_result"]
    content: str | None = None
    is_error: bool | None = None
    tool_use_id: str | None = None


class _AttachmentBlock(_Wire):
    type: Literal["attachment"]
    file_name: str | None = None
    text: str | None = None


class _UnknownBlock(_Wire):
    type: str


def _wire_type(value: object) -> object:
    fields: Final = as_str_mapping(value)
    return None if fields is None else fields.get("type")


def _block_tag(block: object) -> str | None:
    match _wire_type(block):
        case str() as block_type:
            return block_type if block_type in _KNOWN_BLOCKS else "unknown"
        case _:
            return None


_Block: TypeAlias = Annotated[
    Annotated[_TextBlock, Tag("text")]
    | Annotated[_ToolUseBlock, Tag("tool_use")]
    | Annotated[_ToolResultBlock, Tag("tool_result")]
    | Annotated[_AttachmentBlock, Tag("attachment")]
    | Annotated[_UnknownBlock, Tag("unknown")],
    Discriminator(_block_tag),
]


class _Message(_Wire):
    role: str
    content: tuple[_Block, ...]


class _Frame(_Wire):
    actor: JsonValue = None
    source: JsonValue = None


class TranscriptFrame(_Frame):
    type: Literal["prompt", "tool_call"]
    model: str | None = None
    messages: tuple[_Message, ...]


class UnscannedFrame(_Frame):
    """A frame that holds no transcript: a ``file`` frame, or an event type Anthropic added later."""

    type: str


@dataclass(frozen=True, slots=True)
class MalformedFrame:
    reason: str


def _frame_tag(frame: object) -> str | None:
    match _wire_type(frame):
        case str() as frame_type:
            return "transcript" if frame_type in _SCANNED_FRAMES else "unscanned"
        case _:
            return None


HookFrame: TypeAlias = TranscriptFrame | UnscannedFrame

_FRAME: Final[TypeAdapter[HookFrame]] = TypeAdapter(
    Annotated[
        Annotated[TranscriptFrame, Tag("transcript")] | Annotated[UnscannedFrame, Tag("unscanned")],
        Discriminator(_frame_tag),
    ]
)


def parse_frame(body: bytes) -> HookFrame | MalformedFrame:
    try:
        return _FRAME.validate_json(body)
    except ValidationError as error:
        first: Final = error.errors(include_url=False, include_context=False, include_input=False)[0]
        location: Final = ".".join(map(str, first["loc"]))
        return MalformedFrame(f"{location}: {first['msg']}" if location else first["msg"])


def _argument_text(arguments: JsonValue) -> str:
    leaves: Final = reversed(content_leaves(arguments))
    return "\n".join(str(leaf) for leaf in leaves if leaf is not None)


def _anthropic_blocks(block: _Block) -> Iterator[AnthropicBlock]:
    match block:
        case _TextBlock(text=text):
            yield {"type": "text", "text": text}
        case _ToolUseBlock(id=tool_use_id, tool_name=tool_name, input=arguments):
            # The text copy is for guardrails that read only the texts of a request, never its tool calls
            if spelled_out := _argument_text(arguments):
                yield {"type": "text", "text": spelled_out}
            yield {
                "type": "tool_use",
                "id": tool_use_id or "",
                "name": tool_name or "",
                "input": copy.deepcopy(arguments) if isinstance(arguments, dict) else {},
            }
        case _ToolResultBlock(content=content, is_error=is_error, tool_use_id=tool_use_id):
            yield {
                "type": "tool_result",
                "tool_use_id": tool_use_id or "",
                "content": content or "",
                "is_error": is_error is True,
            }
        case _AttachmentBlock(file_name=file_name, text=text):
            if described := "\n".join(part for part in (file_name, text) if part):
                yield {"type": "text", "text": described}
        case _UnknownBlock():
            return


def _anthropic_message(message: _Message) -> dict[str, object]:  # mutable-ok: the shape of a Messages API request
    return {
        "role": "assistant" if message.role == "assistant" else "user",
        "content": list(chain.from_iterable(map(_anthropic_blocks, message.content))),
    }


def anthropic_request(frame: TranscriptFrame) -> dict[str, object]:  # mutable-ok: the shape of a Messages API request
    """The frame's transcript as a new Anthropic Messages API request, the shape guardrails already read.

    It shares nothing mutable with the frame, so a guardrail can rewrite it in place.
    """
    scanned: Final = frame.messages[-1:] if frame.type == "tool_call" else frame.messages
    messages: Final = tuple(map(_anthropic_message, scanned))
    return {"model": frame.model or "", "messages": [message for message in messages if message["content"]]}
