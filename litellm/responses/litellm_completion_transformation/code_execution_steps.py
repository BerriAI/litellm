from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain
from operator import itemgetter
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.anthropic import (
    ANTHROPIC_CODE_EXECUTION_RESULT_TYPES,
    CODE_EXECUTION_POSITIONS_FIELD,
    AnthropicCodeExecutionPosition,
)

_POSITION: Final = TypeAdapter(AnthropicCodeExecutionPosition)
_TOOL_INPUT: Final = TypeAdapter(dict[str, object])


class _ServerToolFunction(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: str


class _ServerToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    function: _ServerToolFunction


@dataclass(frozen=True, slots=True)
class CodeExecutionStep:
    id: str
    text_offset: int
    thinking_offset: int
    blocks: tuple[Mapping[str, object], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class WrittenPiece:
    text: str
    blocks: tuple[Mapping[str, object], ...]


def is_code_execution_result(block: Mapping[str, object]) -> bool:
    return block.get("type") in ANTHROPIC_CODE_EXECUTION_RESULT_TYPES and isinstance(block.get("tool_use_id"), str)


def _position(entry: object) -> AnthropicCodeExecutionPosition | None:
    try:
        return _POSITION.validate_python(entry)
    except ValidationError:
        return None


def _server_tool_use(entry: object) -> Mapping[str, object] | None:
    try:
        call: Final = _ServerToolCall.model_validate(entry)
        tool_input: Final = _TOOL_INPUT.validate_json(call.function.arguments or "{}")
    except ValidationError:
        return None
    return {"type": "server_tool_use", "id": call.id, "name": call.function.name, "input": tool_input}


def code_execution_positions(provider_specific_fields: object) -> tuple[AnthropicCodeExecutionPosition, ...]:
    fields: Final = as_str_mapping(provider_specific_fields) or {}
    return tuple(filter(None, map(_position, as_object_list(fields.get(CODE_EXECUTION_POSITIONS_FIELD)) or ())))


def code_execution_steps(provider_specific_fields: object) -> tuple[CodeExecutionStep, ...]:
    positions: Final = code_execution_positions(provider_specific_fields)
    if not positions:
        return ()
    fields: Final = as_str_mapping(provider_specific_fields) or {}
    uses: Final = {
        str(use["id"]): use
        for use in map(_server_tool_use, as_object_list(fields.get("server_tool_calls")) or ())
        if use is not None
    }
    results: Final = {
        str(result["tool_use_id"]): result
        for result in filter(None, map(as_str_mapping, as_object_list(fields.get("tool_results")) or ()))
        if is_code_execution_result(result)
    }
    return tuple(
        CodeExecutionStep(
            id=position["id"],
            text_offset=position["text_offset"],
            thinking_offset=position["thinking_offset"],
            blocks=(uses[position["id"]], results[position["id"]]),
        )
        for position in positions
        if position["id"] in uses and position["id"] in results
    )


def text_offset_of(block: Mapping[str, object]) -> int:
    offset: Final = block.get("text_offset")
    return offset if isinstance(offset, int) and not isinstance(offset, bool) and offset > 0 else 0


def blocks_in_written_order(
    thinking: Sequence[tuple[int, Mapping[str, object]]], steps: Sequence[CodeExecutionStep]
) -> tuple[Mapping[str, object], ...]:
    keyed: Final = chain(
        (((index, 1, 0), (block,)) for index, block in thinking),
        (((step.thinking_offset, 0, order), step.blocks) for order, step in enumerate(steps)),
    )
    return tuple(chain.from_iterable(blocks for _, blocks in sorted(keyed, key=itemgetter(0))))


def thinking_not_requested() -> bool:
    return False


def _between_texts(step: CodeExecutionStep, text_length: int) -> bool:
    return 0 < min(step.text_offset, text_length) < text_length


def _joins_a_segment(
    step: CodeExecutionStep, thinking_at: frozenset[int], text_length: int, request_thinks: bool
) -> bool:
    return min(step.text_offset, text_length) in thinking_at or (
        (step.thinking_offset > 0 or request_thinks) and _between_texts(step, text_length)
    )


def _piece_at(
    cut: int,
    text: str,
    thinking: Sequence[tuple[int, int, Mapping[str, object]]],
    steps: Sequence[CodeExecutionStep],
    text_length: int,
) -> WrittenPiece:
    return WrittenPiece(
        text=text,
        blocks=blocks_in_written_order(
            tuple((index, block) for index, at, block in thinking if at == cut),
            tuple(step for step in steps if min(step.text_offset, text_length) == cut),
        ),
    )


def turn_in_written_order(
    content: str,
    thinking_blocks: Sequence[Mapping[str, object]],
    steps: Sequence[CodeExecutionStep],
    request_thinks: Callable[[], bool] = thinking_not_requested,
) -> tuple[WrittenPiece, ...] | None:
    """
    Claude signs each thinking block over every block written before it, its
    code execution steps included. Splits the turn into the text written between
    segments, where a segment is the thinking blocks and code steps written with
    no text between them. A code step joins the thinking written at its place,
    and once the turn has thinking, or the request makes Claude think, a code
    step with text on both sides is a segment of its own. Other code steps stay
    out. ``None`` when every code step stays out.
    """
    text_length: Final = len(content)
    thinking_at: Final = tuple(accumulate((min(text_offset_of(block), text_length) for block in thinking_blocks), max))
    thinks: Final = any(step.thinking_offset == 0 and _between_texts(step, text_length) for step in steps) and (
        request_thinks()
    )
    placed: Final = tuple(step for step in steps if _joins_a_segment(step, frozenset(thinking_at), text_length, thinks))
    if not placed:
        return None
    cuts: Final = tuple(sorted(frozenset((*thinking_at, *(min(step.text_offset, text_length) for step in placed)))))
    thinking: Final = tuple((index, at, block) for index, (at, block) in enumerate(zip(thinking_at, thinking_blocks)))
    return (
        *(_piece_at(cut, content[start:cut], thinking, placed, text_length) for start, cut in zip((0, *cuts), cuts)),
        WrittenPiece(text=content[cuts[-1] :], blocks=()),
    )
