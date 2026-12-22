from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate, chain, groupby
from typing import Final, NamedTuple

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicResponseMCPToolResultBlock,
    AnthropicResponseMCPToolUseBlock,
)

_SURFACED_ID_PREFIX: Final = "litellm_mcp_"
_CONTENT_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_USER_CONTENT: Final = TypeAdapter(tuple[object, ...])


class _Round(NamedTuple):
    calls: Sequence[Mapping[str, object]]
    results: Sequence[Mapping[str, object]]


class _Replay(NamedTuple):
    messages: Sequence[object]
    trailing_results: Sequence[Mapping[str, object]]


def surfaced_call(tool_use: Mapping[str, object], server_name: str) -> AnthropicResponseMCPToolUseBlock:
    return AnthropicResponseMCPToolUseBlock(
        type="mcp_tool_use",
        id=f"{_SURFACED_ID_PREFIX}{tool_use.get('id') or ''}",
        name=str(tool_use.get("name") or ""),
        server_name=server_name,
        input=tool_use.get("input", {}),
    )


def surfaced_result(tool_result: Mapping[str, object]) -> AnthropicResponseMCPToolResultBlock:
    return AnthropicResponseMCPToolResultBlock(
        type="mcp_tool_result",
        tool_use_id=f"{_SURFACED_ID_PREFIX}{tool_result.get('tool_use_id') or ''}",
        is_error=False,
        content=[{"type": "text", "text": str(tool_result.get("content") or "")}],
    )


def _is_surfaced_call(block: Mapping[str, object]) -> bool:
    return block.get("type") == "mcp_tool_use" and str(block.get("id")).startswith(_SURFACED_ID_PREFIX)


def _is_answer(block: Mapping[str, object], answered: frozenset[object]) -> bool:
    return block.get("type") == "mcp_tool_result" and block.get("tool_use_id") in answered


def _model_id(surfaced_id: object) -> str:
    return str(surfaced_id).removeprefix(_SURFACED_ID_PREFIX)


def _round(blocks: Sequence[Mapping[str, object]], answered: frozenset[object]) -> _Round:
    return _Round(
        calls=tuple(
            {
                "type": "tool_use",
                "id": _model_id(block.get("id")),
                "name": block.get("name"),
                "input": block.get("input", {}),
            }
            if _is_surfaced_call(block)
            else block
            for block in blocks
            if not _is_answer(block, answered)
        ),
        results=tuple(
            {
                "type": "tool_result",
                "tool_use_id": _model_id(block.get("tool_use_id")),
                "content": block.get("content", []),
                "is_error": block.get("is_error") is True,
            }
            for block in blocks
            if _is_answer(block, answered)
        ),
    )


def _results_message(results: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {"role": "user", "content": list(results)}


def _round_messages(message: Mapping[str, object], round_: _Round) -> Iterator[Mapping[str, object]]:
    if round_.calls:
        yield {**message, "content": list(round_.calls)}
    if round_.results:
        yield _results_message(round_.results)


def content_blocks(message: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    try:
        return _CONTENT_BLOCKS.validate_python(message.get("content"))
    except ValidationError:
        return ()


def _assistant_blocks(message: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
        return ()
    return content_blocks(message)


def _replayed(message: object) -> _Replay:
    mapping: Final = as_str_mapping(message)
    blocks: Final = () if mapping is None else _assistant_blocks(mapping)
    call_ids: Final = frozenset(block.get("id") for block in blocks if _is_surfaced_call(block))
    if mapping is None or not call_ids:
        return _Replay(messages=(message,), trailing_results=())
    answered: Final = call_ids.intersection(
        block.get("tool_use_id") for block in blocks if block.get("type") == "mcp_tool_result"
    )
    kept: Final = tuple(block for block in blocks if not (_is_surfaced_call(block) and block.get("id") not in answered))
    after_answers: Final = tuple(_is_answer(block, answered) for block in kept)
    round_of_block: Final = accumulate(
        int(previous and not current) for previous, current in zip((False, *after_answers), after_answers)
    )
    rounds: Final = tuple(
        _round(tuple(block for _, block in round_blocks), answered)
        for _, round_blocks in groupby(zip(round_of_block, kept), key=lambda numbered: numbered[0])
    )
    if not rounds:
        return _Replay(messages=(), trailing_results=())
    return _Replay(
        messages=tuple(
            chain(
                chain.from_iterable(_round_messages(mapping, round_) for round_ in rounds[:-1]),
                _round_messages(mapping, rounds[-1]._replace(results=())),
            )
        ),
        trailing_results=rounds[-1].results,
    )


def _after_results(results: Sequence[Mapping[str, object]], messages: Sequence[object]) -> Sequence[object]:
    if not results:
        return messages
    first: Final = as_str_mapping(messages[0]) if messages else None
    if first is None or first.get("role") != "user" or not isinstance(first.get("content"), list):
        return (_results_message(results), *messages)
    return ({**first, "content": [*results, *_USER_CONTENT.validate_python(first.get("content"))]}, *messages[1:])


def with_gateway_calls_replayed(messages: Sequence[object]) -> Sequence[object]:
    replays: Final = tuple(_replayed(message) for message in messages)
    carried: Final = ((), *(replay.trailing_results for replay in replays))
    return tuple(
        chain(
            chain.from_iterable(_after_results(results, replay.messages) for results, replay in zip(carried, replays)),
            _after_results(carried[-1], ()),
        )
    )
