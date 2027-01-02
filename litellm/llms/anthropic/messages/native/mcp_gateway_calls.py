import re
from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from typing import Final, NamedTuple

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicResponseMCPToolResultBlock,
    AnthropicResponseMCPToolUseBlock,
)

_SURFACED_ID_PREFIX: Final = "litellm_mcp_"
_ROUND_TAGGED_ID: Final = re.compile(r"([0-9]+)_(.*)", re.DOTALL)
_U64_MAX: Final = str(2**64 - 1)
_CONTENT_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_USER_CONTENT: Final = TypeAdapter(tuple[object, ...])


class _Round(NamedTuple):
    calls: Sequence[Mapping[str, object]]
    results: Sequence[Mapping[str, object]]


class _Replay(NamedTuple):
    messages: Sequence[object]
    trailing_results: Sequence[Mapping[str, object]]


def surfaced_call(
    tool_use: Mapping[str, object], server_name: str, rounds_before_turn: int
) -> AnthropicResponseMCPToolUseBlock:
    return AnthropicResponseMCPToolUseBlock(
        type="mcp_tool_use",
        id=f"{_SURFACED_ID_PREFIX}{rounds_before_turn}_{tool_use.get('id') or ''}",
        name=str(tool_use.get("name") or ""),
        server_name=server_name,
        input=tool_use.get("input", {}),
    )


def surfaced_result(tool_result: Mapping[str, object], rounds_before_turn: int) -> AnthropicResponseMCPToolResultBlock:
    return AnthropicResponseMCPToolResultBlock(
        type="mcp_tool_result",
        tool_use_id=f"{_SURFACED_ID_PREFIX}{rounds_before_turn}_{tool_result.get('tool_use_id') or ''}",
        is_error=tool_result.get("is_error") is True,
        content=[{"type": "text", "text": str(tool_result.get("content") or "")}],
    )


def _is_surfaced_call(block: Mapping[str, object]) -> bool:
    return block.get("type") == "mcp_tool_use" and str(block.get("id")).startswith(_SURFACED_ID_PREFIX)


def is_surfaced_result(block: Mapping[str, object]) -> bool:
    return block.get("type") == "mcp_tool_result" and str(block.get("tool_use_id")).startswith(_SURFACED_ID_PREFIX)


def _is_answer(block: Mapping[str, object], answered: frozenset[object]) -> bool:
    return block.get("type") == "mcp_tool_result" and block.get("tool_use_id") in answered


def _u64_round(digits: str) -> int | None:
    significant: Final = digits.lstrip("0")
    if (len(significant), significant) > (len(_U64_MAX), _U64_MAX):
        return None
    return int(significant or "0")


def _round_and_model_id(surfaced_id: object) -> tuple[int, str]:
    tagged: Final = str(surfaced_id).removeprefix(_SURFACED_ID_PREFIX)
    match: Final = _ROUND_TAGGED_ID.fullmatch(tagged)
    round_: Final = None if match is None else _u64_round(match.group(1))
    if match is None or round_ is None:
        return (0, tagged)
    return (round_, match.group(2))


def _model_id(surfaced_id: object) -> str:
    return _round_and_model_id(surfaced_id)[1]


def _round_of(block: Mapping[str, object], answered: frozenset[object]) -> int:
    if _is_surfaced_call(block):
        return _round_and_model_id(block.get("id"))[0]
    if _is_answer(block, answered):
        return _round_and_model_id(block.get("tool_use_id"))[0]
    return 0


def _blocks_of_round(
    blocks: Sequence[Mapping[str, object]], round_: int, answered: frozenset[object]
) -> Sequence[Mapping[str, object]]:
    return tuple(block for block in blocks if _round_of(block, answered) == round_)


def _cache_breakpoint(block: Mapping[str, object]) -> Mapping[str, object]:
    return {"cache_control": block["cache_control"]} if "cache_control" in block else {}


def _round(blocks: Sequence[Mapping[str, object]], answered: frozenset[object]) -> _Round:
    return _Round(
        calls=tuple(
            {
                "type": "tool_use",
                "id": _model_id(block.get("id")),
                "name": block.get("name"),
                "input": block.get("input", {}),
                **_cache_breakpoint(block),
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
                **_cache_breakpoint(block),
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
    earlier_rounds: Final = tuple(
        _round(_blocks_of_round(kept, round_, answered), answered)
        for round_ in sorted({_round_of(block, answered) for block in kept}.difference({0}), reverse=True)
    )
    turn: Final = _round(_blocks_of_round(kept, 0, answered), answered)
    return _Replay(
        messages=tuple(
            chain(
                chain.from_iterable(_round_messages(mapping, round_) for round_ in earlier_rounds),
                _round_messages(mapping, turn._replace(results=())),
            )
        ),
        trailing_results=turn.results,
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


def with_request_gateway_calls_replayed(request: Mapping[str, object]) -> Mapping[str, object]:
    messages: Final = as_object_list(request.get("messages"))
    if messages is None:
        return request
    return {**request, "messages": list(with_gateway_calls_replayed(messages))}
