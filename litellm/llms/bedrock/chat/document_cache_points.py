"""Keep Converse cache points where Bedrock accepts them around non-PDF documents."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from typing import Final

from litellm.llms.bedrock.common_utils import bedrock_converse_supports_cache_point_after_non_pdf_document
from litellm.types.llms.bedrock import ContentBlock, MessageBlock


@dataclass(frozen=True, slots=True)
class _Stripped:
    blocks: tuple[ContentBlock, ...]
    refused: tuple[ContentBlock, ...]
    settled: bool = False


def place_document_cache_points(
    messages: Sequence[MessageBlock], model: str, model_info: Mapping[str, object] | None
) -> tuple[MessageBlock, ...]:
    """
    Claude on Bedrock answers 400 to a cachePoint right after a non-PDF document unless an earlier cachePoint
    sits in the same message (issue #50923, checked live on 2026-12-24). A cachePoint placed anywhere inside a
    message the next turn resends without it changes how Bedrock reads that message, so the cache misses and a
    replayed thinking signature is refused. So a refused cachePoint only moves to a message end: its own
    message's when that ends with a block that takes one, else the previous assistant message's, else it goes.
    """
    if bedrock_converse_supports_cache_point_after_non_pdf_document(model, model_info):
        return tuple(messages)
    return reduce(_with_message_placed, messages, ())


def _with_message_placed(placed: tuple[MessageBlock, ...], message: MessageBlock) -> tuple[MessageBlock, ...]:
    content: Final = tuple(message["content"])
    stripped: Final = reduce(_with_block_stripped, content, _Stripped((), ()))
    if not stripped.refused:
        return (*placed, message)
    point: Final = stripped.refused[0]
    if _takes_cache_point_at_end(stripped.blocks):
        return (*placed, _with_content(message, (*stripped.blocks, point)))
    kept: Final = _with_content(message, stripped.blocks)
    if stripped.blocks and "cachePoint" in stripped.blocks[-1]:
        return (*placed, kept)
    if placed and placed[-1]["role"] == "assistant" and _takes_cache_point_at_end(tuple(placed[-1]["content"])):
        return (*placed[:-1], _with_content(placed[-1], (*placed[-1]["content"], point)), kept)
    return (*placed, kept)


def _with_block_stripped(stripped: _Stripped, block: ContentBlock) -> _Stripped:
    if stripped.settled or "cachePoint" not in block:
        return _Stripped((*stripped.blocks, block), stripped.refused, stripped.settled)
    if stripped.blocks and _is_non_pdf_document(stripped.blocks[-1]):
        return _Stripped(stripped.blocks, (*stripped.refused, block))
    return _Stripped((*stripped.blocks, block), stripped.refused, settled=True)


def _takes_cache_point_at_end(blocks: Sequence[ContentBlock]) -> bool:
    return bool(blocks) and (
        "text" in blocks[-1] or "image" in blocks[-1] or "toolUse" in blocks[-1] or _is_pdf(blocks[-1])
    )


def _with_content(message: MessageBlock, blocks: Sequence[ContentBlock]) -> MessageBlock:
    return MessageBlock(role=message["role"], content=list(blocks))


def _is_non_pdf_document(block: ContentBlock) -> bool:
    return "document" in block and block["document"].get("format") != "pdf"


def _is_pdf(block: ContentBlock) -> bool:
    return "document" in block and block["document"].get("format") == "pdf"
