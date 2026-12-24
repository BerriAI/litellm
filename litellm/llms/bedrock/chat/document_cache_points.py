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
    carried: ContentBlock | None = None
    landed: bool = False


@dataclass(frozen=True, slots=True)
class _PlacedMessages:
    messages: tuple[MessageBlock, ...]
    spare_cache_points: int


def place_document_cache_points(
    messages: Sequence[MessageBlock], request: CommonRequestObject
) -> tuple[MessageBlock, ...]:
    """
    Claude on Bedrock refuses a cachePoint right after a non-PDF document unless an earlier cachePoint sits
    in the same message ("Cache point cannot be inserted after the preceding content block", issue #50923,
    checked live on 2026-12-23). A trailing document gets a second cachePoint ahead of it, newest message
    first, while the request stays within its cache point limit, and the cachePoint moves there at the
    limit. With nothing cacheable ahead, the cachePoint moves past the documents to the next block.
    """
    used: Final = (
        _cache_points(_system(request))
        + _cache_points(_tools(request))
        + sum(_cache_points(message["content"]) for message in messages)
    )
    start: Final = _PlacedMessages((), max(MAX_CACHE_CONTROL_BLOCKS - used, 0))
    return reduce(_with_message_placed, reversed(messages), start).messages


def _with_message_placed(placed: _PlacedMessages, message: MessageBlock) -> _PlacedMessages:
    content: Final = tuple(message["content"])
    blocks: Final = reduce(_with_block_placed, content, _Placed((), placed.spare_cache_points))
    kept: Final = (
        message if blocks.blocks == content else MessageBlock(role=message["role"], content=list(blocks.blocks))
    )
    return _PlacedMessages((kept, *placed.messages), blocks.spare_cache_points)


def _with_block_placed(placed: _Placed, block: ContentBlock) -> _Placed:
    if placed.carried is None:
        return _with_free_block(placed, block)
    if "cachePoint" in block:
        return _with_free_block(_Placed(placed.blocks, placed.spare_cache_points), block)
    if _is_non_pdf_document(block):
        return _Placed((*placed.blocks, block), placed.spare_cache_points, carried=placed.carried)
    return _Placed((*placed.blocks, block, placed.carried), placed.spare_cache_points, landed=True)


def _with_free_block(placed: _Placed, block: ContentBlock) -> _Placed:
    if "cachePoint" in block and placed.landed:
        return _Placed((*placed.blocks[:-1], block), placed.spare_cache_points)
    if not _refused_after(placed.blocks, block):
        return _Placed((*placed.blocks, block), placed.spare_cache_points)
    slot: Final = len(placed.blocks) - sum(1 for _ in takewhile(_is_non_pdf_document, reversed(placed.blocks)))
    if slot == 0:
        return _Placed(placed.blocks, placed.spare_cache_points, carried=block)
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
