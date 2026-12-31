"""One reply as the blocks the model wrote, in the order it wrote them, read the same way from every endpoint.

A launch case asks the model for a shape (two calls at once, thinking after text, a call with no text before it) and
has to know whether the model wrote it before the replay of that shape proves anything. Each endpoint returns the
blocks in its own form: /v1/messages as ordered content blocks, /v1/responses as ordered output items whose bridged
reasoning items carry LiteLLM's JSON array of signed blocks, and chat completions as one string with each thinking block
placed by its `text_offset`, the length of the text written before it."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Final

from anthropic.types import (
    ContentBlock,
    Message,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from openai.types.chat import ChatCompletion
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseReasoningItem,
)
from pydantic import TypeAdapter, ValidationError


@dataclass(frozen=True, slots=True)
class Thinking:
    redacted: bool
    summarized: bool


@dataclass(frozen=True, slots=True)
class Text:
    text: str


@dataclass(frozen=True, slots=True)
class Call:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ServerCall:
    """A call the provider or the gateway runs itself, like web search, which the client never answers."""

    name: str


@dataclass(frozen=True, slots=True)
class SafeguardVerdict:
    """What the proxy's safeguard classifier said about the tool call with `call_id`, like `evaluated` or
    `unavailable (error)`, or with no `call_id` the status of a review that covered no call, like `unsupported`."""

    label: str
    call_id: str | None = None


type Block = Thinking | Text | Call | ServerCall


@dataclass(frozen=True, slots=True)
class Reply:
    blocks: tuple[Block, ...]
    capped: bool
    cached_input_tokens: int
    input_tokens: int = 0
    cache_write_tokens: int = 0
    applied_guardrails: frozenset[str] = frozenset()
    safeguard_verdicts: tuple[SafeguardVerdict, ...] = ()
    deployment_id: str | None = None

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.blocks if isinstance(block, Text))

    @property
    def calls(self) -> tuple[Call, ...]:
        return tuple(block for block in self.blocks if isinstance(block, Call))

    @property
    def server_calls(self) -> tuple[ServerCall, ...]:
        return tuple(block for block in self.blocks if isinstance(block, ServerCall))

    @property
    def thinking(self) -> tuple[Thinking, ...]:
        return tuple(block for block in self.blocks if isinstance(block, Thinking))

    @property
    def unevaluated_calls(self) -> tuple[Call, ...]:
        """The tool calls with no `evaluated` verdict of their own from the proxy's safeguard classifier."""
        evaluated: Final = frozenset(
            verdict.call_id for verdict in self.safeguard_verdicts if verdict.label == "evaluated"
        )
        return tuple(call for call in self.calls if call.id not in evaluated)

    def longest_thinking_run_after_text(self) -> int:
        """The most thinking blocks written in a row after some text, 0 when no thinking follows text."""
        return max(_thinking_runs_after_text(self.blocks), default=0)

    def outline(self) -> str:
        """The blocks in written order, like `thinking text thinking call`, with `(cut)` when the output cap stopped it."""
        return " ".join((*(_outline(block) for block in self.blocks), *(("(cut)",) if self.capped else ())))

    def text_before_first_call(self) -> str:
        blocks_before: Final = tuple(_until_call(self.blocks))
        return "".join(block.text for block in blocks_before if isinstance(block, Text))


def _outline(block: Block) -> str:
    match block:
        case Thinking(redacted=True):
            return "redacted"
        case Thinking():
            return "thinking" if block.summarized else "thinking(no text)"
        case Text():
            return "text" if block.text.strip() else "text(empty)"
        case Call():
            return f"call({block.name})"
        case ServerCall():
            return f"server({block.name})"


def _until_call(blocks: Sequence[Block]) -> Iterator[Block]:
    for block in blocks:
        if isinstance(block, Call):
            return
        yield block


def _thinking_runs_after_text(blocks: Sequence[Block]) -> Iterator[int]:
    seen_text = False  # rebind-ok: turns true at the first text written
    run = 0  # rebind-ok: thinking blocks in a row since the last other block
    for block in blocks:
        if isinstance(block, Thinking):
            run += 1
            continue
        if seen_text and run:
            yield run
        run = 0
        seen_text = seen_text or (isinstance(block, Text) and bool(block.text.strip()))
    if seen_text and run:
        yield run


_JSON_BLOCKS: Final = TypeAdapter(list[dict[str, object]])


def _bridged_blocks(encrypted_content: str | None) -> tuple[Mapping[str, object], ...] | None:
    """The signed blocks the Responses bridge packs into one reasoning item, None for a provider's opaque blob."""
    if not encrypted_content:
        return None
    try:
        return tuple(_JSON_BLOCKS.validate_json(encrypted_content))
    except ValidationError:
        return None


def _reasoning_blocks(item: ResponseReasoningItem) -> tuple[Thinking, ...]:
    summarized: Final = any(part.text.strip() for part in item.summary or ())
    bridged: Final = _bridged_blocks(item.encrypted_content)
    if bridged is None:
        return (Thinking(redacted=False, summarized=summarized),)
    return tuple(
        Thinking(redacted=block.get("type") == "redacted_thinking", summarized=summarized)
        for block in bridged
        if block.get("type") in ("thinking", "redacted_thinking")
    )


def _response_item_blocks(item: object) -> tuple[Block, ...]:
    match item:
        case ResponseReasoningItem():
            return _reasoning_blocks(item)
        case ResponseOutputMessage():
            return (Text("".join(part.text for part in item.content if part.type == "output_text")),)
        case ResponseFunctionToolCall():
            return (Call(item.call_id, item.name, item.arguments),)
        case _:
            return ()


def responses_reply(response: Response, *, deployment_id: str | None = None) -> Reply:
    details: Final = response.incomplete_details
    usage: Final = response.usage
    return Reply(
        blocks=tuple(block for item in response.output for block in _response_item_blocks(item)),
        capped=response.status == "incomplete" and details is not None and details.reason == "max_output_tokens",
        cached_input_tokens=usage.input_tokens_details.cached_tokens if usage is not None else 0,
        input_tokens=usage.input_tokens if usage is not None else 0,
        deployment_id=deployment_id,
    )


def _chat_thinking_blocks(extra: Mapping[str, object] | None) -> tuple[Mapping[str, object], ...]:
    if extra is None or not isinstance(extra.get("thinking_blocks"), list):
        return ()
    try:
        return tuple(_JSON_BLOCKS.validate_python(extra["thinking_blocks"]))
    except ValidationError:
        return ()


def _text_offset(block: Mapping[str, object]) -> int:
    offset: Final = block.get("text_offset")
    return offset if isinstance(offset, int) else 0


def chat_written_order(content: str, thinking_blocks: Sequence[Mapping[str, object]]) -> tuple[Block, ...]:
    """Each thinking block sits after the first `text_offset` characters of the content, the way LiteLLM replays it."""
    cuts: Final = tuple(accumulate((min(_text_offset(block), len(content)) for block in thinking_blocks), max))
    texts: Final = tuple(content[start:end] for start, end in zip((0, *cuts), (*cuts, len(content))))
    blocks: Final = tuple(
        Thinking(redacted=block.get("type") == "redacted_thinking", summarized=bool(block.get("thinking")))
        for block in thinking_blocks
    )
    return (
        *(part for text, thinking in zip(texts, blocks) for part in (*((Text(text),) if text else ()), thinking)),
        *((Text(texts[-1]),) if texts[-1] else ()),
    )


def _cache_writes(extra: Mapping[str, object] | None) -> int:
    written: Final = extra.get("cache_creation_input_tokens") if extra is not None else None
    return written if isinstance(written, int) else 0


def chat_reply(completion: ChatCompletion) -> Reply:
    choice: Final = completion.choices[0]
    message: Final = choice.message
    usage: Final = completion.usage
    details: Final = usage.prompt_tokens_details if usage is not None else None
    return Reply(
        blocks=(
            *chat_written_order(message.content or "", _chat_thinking_blocks(message.model_extra)),
            *(
                Call(call.id, call.function.name, call.function.arguments)
                for call in message.tool_calls or ()
                if call.type == "function"
            ),
        ),
        capped=choice.finish_reason == "length",
        cached_input_tokens=(details.cached_tokens or 0) if details is not None else 0,
        input_tokens=usage.prompt_tokens if usage is not None else 0,
        cache_write_tokens=_cache_writes(usage.model_extra if usage is not None else None),
    )


def _message_block(block: ContentBlock) -> tuple[Block, ...]:
    match block:
        case ThinkingBlock():
            return (Thinking(redacted=False, summarized=bool(block.thinking)),)
        case RedactedThinkingBlock():
            return (Thinking(redacted=True, summarized=False),)
        case TextBlock():
            return (Text(block.text),)
        case ToolUseBlock():
            return (Call(block.id, block.name, json.dumps(block.input)),)
        case ServerToolUseBlock():
            return (ServerCall(block.name),)
        case _:
            return ()


def messages_reply(
    message: Message,
    *,
    applied_guardrails: frozenset[str] = frozenset(),
    safeguard_verdicts: tuple[SafeguardVerdict, ...] = (),
    deployment_id: str | None = None,
) -> Reply:
    return Reply(
        blocks=tuple(part for block in message.content for part in _message_block(block)),
        capped=message.stop_reason == "max_tokens",
        cached_input_tokens=message.usage.cache_read_input_tokens or 0,
        input_tokens=message.usage.input_tokens
        + (message.usage.cache_read_input_tokens or 0)
        + (message.usage.cache_creation_input_tokens or 0),
        cache_write_tokens=message.usage.cache_creation_input_tokens or 0,
        applied_guardrails=applied_guardrails,
        safeguard_verdicts=safeguard_verdicts,
        deployment_id=deployment_id,
    )
