"""Keep Converse cache points where Bedrock accepts them around non-PDF documents."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, reduce
from typing import Final

from litellm._logging import verbose_logger
from litellm.llms.bedrock.common_utils import (
    BEDROCK_NON_PDF_DOCUMENT_CACHE_POINT_FLAG,
    bedrock_converse_supports_cache_point_after_non_pdf_document,
    bedrock_converse_target_unidentified,
)
from litellm.types.llms.bedrock import ContentBlock, MessageBlock


@dataclass(frozen=True, slots=True)
class _Stripped:
    blocks: tuple[ContentBlock, ...]
    refused: tuple[ContentBlock, ...]
    settled: bool = False


@dataclass(frozen=True, slots=True)
class _Placed:
    message: MessageBlock
    for_previous_answer: ContentBlock | None = None


def place_document_cache_points(
    messages: Sequence[MessageBlock], model: str, model_info: Mapping[str, object] | None
) -> tuple[MessageBlock, ...]:
    """
    Claude on Bedrock answers 400 to a cachePoint right after a non-PDF document unless an earlier cachePoint
    sits in the same message (issue #50923, checked live on 2026-12-24). A cachePoint placed anywhere inside a
    message the next turn resends without it changes how Bedrock reads that message, so the cache misses and a
    replayed thinking signature is refused. So a refused cachePoint only moves to a message end: its own
    message's when that ends with a block that takes one, else the previous assistant message's, else it goes.
    It also goes when a later cachePoint in its message stays, which already caches the document, since moving
    past that one could put a one hour cachePoint after a five minute one, which Bedrock refuses.
    """
    if bedrock_converse_supports_cache_point_after_non_pdf_document(model, model_info):
        _warn_when_the_model_is_unidentified(messages, model, model_info)
        return tuple(messages)
    if not any(map(_refuses_a_cache_point, messages)):
        return tuple(messages)
    verbose_logger.debug(
        "Bedrock refuses a cachePoint right after a non-PDF document on %s, so litellm moved it to a message end "
        "or dropped it",
        model,
    )
    placed: Final = tuple(map(_placed, messages))
    return tuple(
        _with_point_from_the_next_message(entry.message, placed[index + 1].for_previous_answer)
        if index + 1 < len(placed)
        else entry.message
        for index, entry in enumerate(placed)
    )


def _warn_when_the_model_is_unidentified(
    messages: Sequence[MessageBlock], model: str, model_info: Mapping[str, object] | None
) -> None:
    declared: Final = model_info is not None and BEDROCK_NON_PDF_DOCUMENT_CACHE_POINT_FLAG in model_info
    if declared or not bedrock_converse_target_unidentified(model, None):
        return
    if not any(map(_refuses_a_cache_point, messages)):
        return
    _warn_once(model)


@lru_cache(maxsize=256)
def _warn_once(model: str) -> None:
    verbose_logger.warning(
        "%s names no model the cost map knows, so a cachePoint right after a non-PDF document goes to Bedrock as the "
        "caller placed it, which Claude answers with a 400. Set model_info.%s to false for a Claude deployment or "
        "true for a Nova one, or set model_info.base_model on an application inference profile.",
        model,
        BEDROCK_NON_PDF_DOCUMENT_CACHE_POINT_FLAG,
    )


def _refuses_a_cache_point(message: MessageBlock) -> bool:
    blocks: Final = message["content"]
    first: Final = next((index for index, block in enumerate(blocks) if "cachePoint" in block), None)
    return first is not None and first > 0 and _is_non_pdf_document(blocks[first - 1])


def _placed(message: MessageBlock) -> _Placed:
    if not _refuses_a_cache_point(message):
        return _Placed(message)
    stripped: Final = reduce(_with_block_stripped, tuple(message["content"]), _Stripped((), ()))
    if stripped.settled:
        return _Placed(_with_content(message, stripped.blocks))
    if _takes_cache_point_at_end(stripped.blocks):
        return _Placed(_with_content(message, (*stripped.blocks, stripped.refused[0])))
    return _Placed(_with_content(message, stripped.blocks), stripped.refused[0])


def _with_point_from_the_next_message(message: MessageBlock, point: ContentBlock | None) -> MessageBlock:
    if point is None or message["role"] != "assistant" or not _takes_cache_point_at_end(message["content"]):
        return message
    return _with_content(message, (*message["content"], point))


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
