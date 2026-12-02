from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, pairwise
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import Field, NonNegativeInt, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_items, attribute_or_none
from litellm.types.utils import Message

THINKING_TEXT_LAYOUT_KEY: Final = "thinking_text_layout"


@dataclass(frozen=True, slots=True)
class ThinkingRun:
    blocks: NonNegativeInt
    chars: NonNegativeInt
    type: Literal["thinking"] = "thinking"


@dataclass(frozen=True, slots=True)
class TextRun:
    chars: NonNegativeInt
    type: Literal["text"] = "text"


LayoutRun: TypeAlias = ThinkingRun | TextRun
ThinkingTextLayout: TypeAlias = tuple[LayoutRun, ...]

_LAYOUT_ADAPTER: Final = TypeAdapter(tuple[Annotated[LayoutRun, Field(discriminator="type")], ...])


def _is_empty(run: LayoutRun) -> bool:
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            return blocks == 0 and chars == 0
        case TextRun(chars=chars):
            return chars == 0


def _merged(first: LayoutRun, second: LayoutRun) -> LayoutRun | None:
    match first, second:
        case ThinkingRun(), ThinkingRun():
            return ThinkingRun(blocks=first.blocks + second.blocks, chars=first.chars + second.chars)
        case TextRun(), TextRun():
            return TextRun(chars=first.chars + second.chars)
        case _:
            return None


def extend_layout(layout: ThinkingTextLayout, run: LayoutRun) -> ThinkingTextLayout:
    if _is_empty(run):
        return layout
    merged: Final = _merged(layout[-1], run) if layout else None
    if merged is None:
        return (*layout, run)
    return (*layout[:-1], merged)


def interleaved_layout(runs: Iterable[LayoutRun]) -> ThinkingTextLayout | None:
    layout: Final[ThinkingTextLayout] = reduce(extend_layout, runs, ())
    if not any(isinstance(prior, TextRun) and isinstance(run, ThinkingRun) for prior, run in pairwise(layout)):
        return None
    return layout


def _run_json(run: LayoutRun) -> Mapping[str, str | int]:
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            return {"type": run.type, "blocks": blocks, "chars": chars}
        case TextRun(chars=chars):
            return {"type": run.type, "chars": chars}


def layout_hidden_param(layout: ThinkingTextLayout) -> tuple[Mapping[str, str | int], ...]:
    return tuple(map(_run_json, layout))


def read_thinking_text_layout(hidden_params: Mapping[str, object] | None) -> ThinkingTextLayout | None:
    if hidden_params is None or THINKING_TEXT_LAYOUT_KEY not in hidden_params:
        return None
    try:
        validated: Final = _LAYOUT_ADAPTER.validate_python(hidden_params[THINKING_TEXT_LAYOUT_KEY])
    except ValidationError:
        return None
    return interleaved_layout(validated)


def _run_sizes(run: LayoutRun) -> tuple[int, int, int]:
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            return blocks, chars, 0
        case TextRun(chars=chars):
            return 0, 0, chars


def _summed(first: tuple[int, int, int], second: tuple[int, int, int]) -> tuple[int, int, int]:
    return first[0] + second[0], first[1] + second[1], first[2] + second[2]


def _thinking_text(blocks: Sequence[Mapping[str, object]]) -> str:
    return "".join(text for text in (block.get("thinking") for block in blocks) if isinstance(text, str))


@dataclass(frozen=True, slots=True)
class _MessageParts:
    thinking_blocks: tuple[Mapping[str, object], ...]
    reasoning: str
    content: str

    def sizes(self) -> tuple[int, int, int]:
        return len(self.thinking_blocks), len(self.reasoning), len(self.content)


def _message_parts(message: Message) -> _MessageParts | None:
    content: Final = message.content or ""
    reasoning: Final = attribute_or_none(message, "reasoning_content") or ""
    blocks: Final = tuple(map(as_str_mapping, attribute_items(message, "thinking_blocks")))
    thinking_blocks: Final = tuple(block for block in blocks if block is not None)
    return (
        _MessageParts(thinking_blocks=thinking_blocks, reasoning=reasoning, content=content)
        if isinstance(reasoning, str) and len(thinking_blocks) == len(blocks)
        else None
    )


def _run_message(message: Message, parts: _MessageParts, run: LayoutRun, end: tuple[int, int, int]) -> Message | None:
    blocks_end, reasoning_end, content_end = end
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            run_blocks: Final = parts.thinking_blocks[blocks_end - blocks : blocks_end]
            run_reasoning: Final = parts.reasoning[reasoning_end - chars : reasoning_end]
            if _thinking_text(run_blocks) != run_reasoning:
                return None
            return message.model_copy(update={"thinking_blocks": list(run_blocks), "reasoning_content": run_reasoning})
        case TextRun(chars=chars):
            return message.model_copy(update={"content": parts.content[content_end - chars : content_end]})


def split_message_by_layout(
    message: Message, layout: ThinkingTextLayout
) -> tuple[tuple[LayoutRun, Message], ...] | None:
    parts: Final = _message_parts(message)
    ends: Final = tuple(accumulate((_run_sizes(run) for run in layout), _summed))
    if parts is None or not ends or ends[-1] != parts.sizes():
        return None
    run_messages: Final = tuple(_run_message(message, parts, run, end) for run, end in zip(layout, ends, strict=True))
    split: Final = tuple(
        (run, run_message) for run, run_message in zip(layout, run_messages, strict=True) if run_message is not None
    )
    return split if len(split) == len(layout) else None
