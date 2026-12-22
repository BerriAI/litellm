from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate, chain, groupby
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicResponseMCPToolResultBlock,
    AnthropicResponseMCPToolUseBlock,
)

_SURFACED_ID_PREFIX: Final = "litellm_mcp_"
_CONTENT_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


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


def _replayed_round(
    message: Mapping[str, object], blocks: Sequence[Mapping[str, object]], answered: frozenset[object]
) -> Iterator[Mapping[str, object]]:
    calls: Final = tuple(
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
    )
    results: Final = tuple(
        {
            "type": "tool_result",
            "tool_use_id": _model_id(block.get("tool_use_id")),
            "content": block.get("content", []),
            "is_error": block.get("is_error") is True,
        }
        for block in blocks
        if _is_answer(block, answered)
    )
    if calls:
        yield {**message, "content": list(calls)}
    if results:
        yield {"role": "user", "content": list(results)}


def content_blocks(message: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    try:
        return _CONTENT_BLOCKS.validate_python(message.get("content"))
    except ValidationError:
        return ()


def _assistant_blocks(message: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
        return ()
    return content_blocks(message)


def _replayed(message: object) -> Sequence[object]:
    mapping: Final = as_str_mapping(message)
    blocks: Final = () if mapping is None else _assistant_blocks(mapping)
    call_ids: Final = frozenset(block.get("id") for block in blocks if _is_surfaced_call(block))
    if mapping is None or not call_ids:
        return (message,)
    answered: Final = call_ids.intersection(
        block.get("tool_use_id") for block in blocks if block.get("type") == "mcp_tool_result"
    )
    kept: Final = tuple(block for block in blocks if not (_is_surfaced_call(block) and block.get("id") not in answered))
    after_answers: Final = tuple(_is_answer(block, answered) for block in kept)
    round_of_block: Final = accumulate(
        int(previous and not current) for previous, current in zip((False, *after_answers), after_answers)
    )
    return tuple(
        chain.from_iterable(
            _replayed_round(mapping, tuple(block for _, block in round_blocks), answered)
            for _, round_blocks in groupby(zip(round_of_block, kept), key=lambda numbered: numbered[0])
        )
    )


def with_gateway_calls_replayed(messages: Sequence[object]) -> Sequence[object]:
    return tuple(chain.from_iterable(_replayed(message) for message in messages))
