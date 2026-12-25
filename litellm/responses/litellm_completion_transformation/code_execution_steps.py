from collections.abc import Mapping, Sequence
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
class CodeExecutionBlock:
    step_id: str
    text_offset: int
    thinking_offset: int
    block_offset: int
    block: Mapping[str, object]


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


def at_text_offset(position: AnthropicCodeExecutionPosition, text_offset: int) -> AnthropicCodeExecutionPosition:
    return AnthropicCodeExecutionPosition(
        id=position["id"],
        text_offset=text_offset,
        thinking_offset=position["thinking_offset"],
        block_offset=position["block_offset"],
        result_text_offset=text_offset,
        result_thinking_offset=position["result_thinking_offset"],
        result_block_offset=position["result_block_offset"],
    )


def _step_blocks(
    position: AnthropicCodeExecutionPosition, use: Mapping[str, object] | None, result: Mapping[str, object] | None
) -> tuple[CodeExecutionBlock, ...]:
    return (
        *(
            ()
            if use is None
            else (
                CodeExecutionBlock(
                    step_id=position["id"],
                    text_offset=position["text_offset"],
                    thinking_offset=position["thinking_offset"],
                    block_offset=position["block_offset"],
                    block=use,
                ),
            )
        ),
        *(
            ()
            if result is None
            else (
                CodeExecutionBlock(
                    step_id=position["id"],
                    text_offset=position["result_text_offset"],
                    thinking_offset=position["result_thinking_offset"],
                    block_offset=position["result_block_offset"],
                    block=result,
                ),
            )
        ),
    )


def _server_tool_call_id(entry: object) -> object:
    return (as_str_mapping(entry) or {}).get("id")


def code_execution_blocks(provider_specific_fields: object) -> tuple[CodeExecutionBlock, ...]:
    """
    The blocks of each code execution step a reply wrote, the step's call, its
    result, or both: Claude runs a call written beside a client tool call only
    once the client answers, so its result comes in the next reply. A step whose
    call LiteLLM cannot rebuild stays out whole.
    """
    positions: Final = code_execution_positions(provider_specific_fields)
    if not positions:
        return ()
    fields: Final = as_str_mapping(provider_specific_fields) or {}
    server_tool_calls: Final = as_object_list(fields.get("server_tool_calls")) or ()
    called_ids: Final = frozenset(map(_server_tool_call_id, server_tool_calls))
    uses: Final = {str(use["id"]): use for use in map(_server_tool_use, server_tool_calls) if use is not None}
    results: Final = {
        str(result["tool_use_id"]): result
        for result in filter(None, map(as_str_mapping, as_object_list(fields.get("tool_results")) or ()))
        if is_code_execution_result(result)
    }
    return tuple(
        chain.from_iterable(
            _step_blocks(position, uses.get(position["id"]), results.get(position["id"]))
            for position in positions
            if position["id"] in uses or position["id"] not in called_ids
        )
    )


def text_offset_of(block: Mapping[str, object]) -> int:
    offset: Final = block.get("text_offset")
    return offset if isinstance(offset, int) and not isinstance(offset, bool) and offset > 0 else 0


def blocks_in_written_order(
    thinking: Sequence[tuple[int, Mapping[str, object]]], code_blocks: Sequence[CodeExecutionBlock]
) -> tuple[Mapping[str, object], ...]:
    keyed: Final = chain(
        (((index, 1, 0), block) for index, block in thinking),
        (((code.thinking_offset, 0, code.block_offset), code.block) for code in code_blocks),
    )
    return tuple(block for _, block in sorted(keyed, key=itemgetter(0)))


def _piece_at(
    cut: int,
    text: str,
    thinking: Sequence[tuple[int, int, Mapping[str, object]]],
    code_blocks: Sequence[CodeExecutionBlock],
    text_length: int,
) -> WrittenPiece:
    return WrittenPiece(
        text=text,
        blocks=blocks_in_written_order(
            tuple((index, block) for index, at, block in thinking if at == cut),
            tuple(code for code in code_blocks if min(code.text_offset, text_length) == cut),
        ),
    )


def turn_in_written_order(
    content: str, thinking_blocks: Sequence[Mapping[str, object]], code_blocks: Sequence[CodeExecutionBlock]
) -> tuple[WrittenPiece, ...] | None:
    """
    Claude signs each thinking block over every block written before it, its
    code execution calls and results included, and reads a turn without a step
    it ran as one that never ran it. Splits the turn into the text written
    between segments, where a segment is the thinking blocks and code blocks
    written with no text between them, so every code block goes back once at
    its place: with the thinking written there, or on its own. ``None`` when the
    turn ran no code step.
    """
    if not code_blocks:
        return None
    text_length: Final = len(content)
    thinking_at: Final = tuple(accumulate((min(text_offset_of(block), text_length) for block in thinking_blocks), max))
    cuts: Final = tuple(
        sorted(frozenset((*thinking_at, *(min(code.text_offset, text_length) for code in code_blocks))))
    )
    thinking: Final = tuple((index, at, block) for index, (at, block) in enumerate(zip(thinking_at, thinking_blocks)))
    return (
        *(
            _piece_at(cut, content[start:cut], thinking, code_blocks, text_length)
            for start, cut in zip((0, *cuts), cuts)
        ),
        WrittenPiece(text=content[cuts[-1] :], blocks=()),
    )
