"""
Replace messages with compact stubs and extract human-readable keys.
"""

import itertools
import re
from collections.abc import Mapping
from typing import Final

from litellm.compression.content_detection import detect_content_type
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_TRUNCATION_MARKER: Final = "\n...[truncated for context window]...\n"

# Patterns for extracting file paths from content
_FILE_PATH_PATTERNS: Final = [
    re.compile(r"^#\s*(\S+\.\w+)", re.MULTILINE),  # # filename.py
    re.compile(r"^//\s*(\S+\.\w+)", re.MULTILINE),  # // filename.js
    re.compile(r"^File:\s*(\S+)", re.MULTILINE),  # File: path/to/file
    re.compile(r"^---\s*(\S+\.\w+)", re.MULTILINE),  # --- filename.ext
    re.compile(r"`(\S+\.\w{1,5})`"),  # `filename.ext` in backticks
]


def extract_key(message: dict, fallback_index: int, used_keys: set[str]) -> str:
    """
    Extract a human-readable key for the message.

    Looks for file path patterns in the content. Falls back to message_{index}.
    Handles duplicates by appending _2, _3, etc.
    """
    content = message.get("content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)

    key = None
    for pattern in _FILE_PATH_PATTERNS:
        match = pattern.search(content[:2000])  # Only search the beginning
        if match:
            # Use just the filename, not full path
            path = match.group(1)
            key = path.split("/")[-1]
            break

    if key is None:
        key = f"message_{fallback_index}"

    # Handle duplicates
    base_key: Final = key
    counter = 2
    while key in used_keys:
        key = f"{base_key}_{counter}"
        counter += 1

    used_keys.add(key)
    return key


def stub_message(message: dict, key: str) -> dict[str, object]:
    """
    Replace message content with a compact stub.

    Returns a new message dict with the same role but content replaced
    with a short description referencing the retrieval tool.
    """
    content = message.get("content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)

    line_count: Final = content.count("\n") + 1
    content_type: Final = detect_content_type(content)

    stub_content: Final = (
        f"[Compressed: {key} — {line_count} lines, {content_type}. "
        f"Use litellm_content_retrieve tool to get full content.]"
    )

    return {**message, "content": stub_content}


def truncate_message(message: Mapping[str, object], max_chars: int) -> dict[str, object]:
    """
    Truncate a message's text to at most max_chars characters by keeping a 70%
    head and a 30% tail around a marker.

    It cuts by characters so the result fills the budget whatever the line
    layout, moving each cut to a nearby line break when there is one. Content
    blocks keep their order: text blocks that fall in the cut middle are
    dropped, non-text blocks such as images are kept as they are, and the text
    inside tool results is cut like any other text while every tool result
    block stays so it still answers its tool call.

    Used when a message is too large to fit entirely in the budget but
    too relevant to fully stub out.
    """
    content: Final = message.get("content", "")
    if isinstance(content, str):
        return {**message, "content": _truncate_text(content, max_chars)}
    blocks: Final = as_object_list(content)
    if blocks is None:
        return dict(message)

    texts_by_block: Final = tuple(_block_texts(block) for block in blocks)
    texts: Final = tuple(itertools.chain.from_iterable(texts_by_block))
    joined: Final = "".join(text for text in texts if text is not None)
    if len(joined) <= max_chars:
        return dict(message)
    head_end, tail_start = _kept_text_range(joined, max_chars)
    ends: Final = tuple(itertools.accumulate(len(text or "") for text in texts))
    marker_text: Final = next(i for i, text in enumerate(texts) if text is not None and ends[i] >= head_end)
    kept_texts: Final = tuple(
        None
        if text is None
        else _kept_block_text(joined, ends[i] - len(text), ends[i], (head_end, tail_start), i == marker_text)
        for i, text in enumerate(texts)
    )
    starts: Final = tuple(itertools.accumulate((len(block_texts) for block_texts in texts_by_block), initial=0))
    rebuilt: Final = (_rebuild_block(block, kept_texts[starts[i] : starts[i + 1]]) for i, block in enumerate(blocks))
    return {**message, "content": [block for block in rebuilt if block is not None]}


def _block_texts(block: object) -> tuple[str | None, ...]:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") != "tool_result":
        return (_block_text(block),)
    result: Final = fields.get("content")
    if isinstance(result, str):
        return (result,)
    return tuple(_block_text(nested) for nested in as_object_list(result) or ())


def _rebuild_block(block: object, kept_texts: tuple[str | None, ...]) -> object | None:
    fields: Final = as_str_mapping(block)
    if fields is None or not kept_texts:
        return block
    if fields.get("type") != "tool_result":
        return _rebuild_text_block(block, kept_texts[0])
    result: Final = fields.get("content")
    if isinstance(result, str):
        return {**fields, "content": kept_texts[0] or _TRUNCATION_MARKER.strip()}
    nested: Final = tuple(
        _rebuild_text_block(nested_block, text) for nested_block, text in zip(as_object_list(result) or (), kept_texts)
    )
    kept_nested: Final = [nested_block for nested_block in nested if nested_block is not None]
    return {**fields, "content": kept_nested or [{"type": "text", "text": _TRUNCATION_MARKER.strip()}]}


def _rebuild_text_block(block: object, text: str | None) -> object | None:
    fields: Final = as_str_mapping(block)
    if fields is None or text is None:
        return block
    return None if text == "" else {**fields, "text": text}


def _block_text(block: object) -> str | None:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") != "text":
        return None
    text: Final = fields.get("text")
    return text if isinstance(text, str) else None


def _kept_text_range(text: str, max_chars: int) -> tuple[int, int]:
    kept_chars: Final = max(0, max_chars - len(_TRUNCATION_MARKER))
    head_chars: Final = kept_chars * 7 // 10
    tail_chars: Final = kept_chars - head_chars
    head: Final = _cut_head_at_line_break(text[:head_chars])
    tail: Final = _cut_tail_at_line_break(text[len(text) - tail_chars :])
    return len(head), len(text) - len(tail)


def _kept_block_text(joined: str, start: int, end: int, kept_range: tuple[int, int], has_marker: bool) -> str:
    head_end, tail_start = kept_range
    head: Final = joined[start : min(end, head_end)]
    tail: Final = joined[max(start, tail_start) : end]
    return head + _TRUNCATION_MARKER + tail if has_marker else head + tail


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head_end, tail_start = _kept_text_range(text, max_chars)
    return text[:head_end] + _TRUNCATION_MARKER + text[tail_start:]


def _cut_head_at_line_break(head: str) -> str:
    line_break: Final = head.rfind("\n")
    return head[:line_break] if line_break >= len(head) * 4 // 5 else head


def _cut_tail_at_line_break(tail: str) -> str:
    line_break: Final = tail.find("\n")
    return tail[line_break + 1 :] if 0 <= line_break < len(tail) // 5 else tail
