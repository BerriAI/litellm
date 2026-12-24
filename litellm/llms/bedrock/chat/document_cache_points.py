"""Keep Converse cache points where Bedrock accepts them around non-PDF documents."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import takewhile
from typing import Final

from litellm.integrations.anthropic_cache_control_hook import MAX_CACHE_CONTROL_BLOCKS
from litellm.types.llms.bedrock import (
    CommonRequestObject,
    ContentBlock,
    MessageBlock,
    SystemContentBlock,
    ToolBlock,
)


@dataclass(frozen=True, slots=True)
class _Placed:
    blocks: tuple[ContentBlock, ...]
    spare_cache_points: int


@dataclass(frozen=True, slots=True)
class _PlacedMessages:
    messages: tuple[MessageBlock, ...]
    spare_cache_points: int


def place_document_cache_points(
    messages: Sequence[MessageBlock], request: CommonRequestObject
) -> tuple[MessageBlock, ...]:
    """
    Bedrock refuses a cachePoint right after a non-PDF document unless an earlier cachePoint sits in the
    same message ("Cache point cannot be inserted after the preceding content block", issue #50923,
    checked live on Claude and Nova on 2026-12-23). So a second cachePoint goes ahead of the trailing
    documents while the request stays within its cache point limit, else the cachePoint moves there.
    """
    used: Final = (
        _cache_points(_system(request))
        + _cache_points(_tools(request))
        + sum(_cache_points(message["content"]) for message in messages)
    )
    start: Final = _PlacedMessages((), max(MAX_CACHE_CONTROL_BLOCKS - used, 0))
    return reduce(_with_message_placed, messages, start).messages


def _with_message_placed(placed: _PlacedMessages, message: MessageBlock) -> _PlacedMessages:
    content: Final = tuple(message["content"])
    blocks: Final = reduce(_with_block_placed, content, _Placed((), placed.spare_cache_points))
    kept: Final = (
        message if blocks.blocks == content else MessageBlock(role=message["role"], content=list(blocks.blocks))
    )
    return _PlacedMessages((*placed.messages, kept), blocks.spare_cache_points)


def _with_block_placed(placed: _Placed, block: ContentBlock) -> _Placed:
    if not _refused_after(placed.blocks, block):
        return _Placed((*placed.blocks, block), placed.spare_cache_points)
    slot: Final = len(placed.blocks) - sum(1 for _ in takewhile(_is_non_pdf_document, reversed(placed.blocks)))
    if slot == 0:
        return placed
    ahead: Final = (*placed.blocks[:slot], block, *placed.blocks[slot:])
    if placed.spare_cache_points == 0:
        return _Placed(ahead, 0)
    return _Placed((*ahead, block), placed.spare_cache_points - 1)


def _refused_after(blocks: Sequence[ContentBlock], block: ContentBlock) -> bool:
    return "cachePoint" in block and bool(blocks) and _is_non_pdf_document(blocks[-1]) and _cache_points(blocks) == 0


def _is_non_pdf_document(block: ContentBlock) -> bool:
    return "document" in block and block["document"].get("format") != "pdf"


def _system(request: CommonRequestObject) -> Sequence[SystemContentBlock]:
    match request:
        case {"system": system}:
            return system
        case _:
            return ()


def _tools(request: CommonRequestObject) -> Sequence[ToolBlock]:
    match request:
        case {"toolConfig": {"tools": tools}}:
            return tools
        case _:
            return ()


def _cache_points(blocks: Iterable[Mapping[str, object]]) -> int:
    return sum(1 for block in blocks if "cachePoint" in block)
