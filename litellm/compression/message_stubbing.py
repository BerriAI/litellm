"""
Replace messages with compact stubs and extract human-readable keys.
"""

import re
from typing import Final

from litellm.compression.content_detection import detect_content_type
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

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


def truncation_marker(key: str) -> str:
    return f"\n...[Truncated: {key}. Use litellm_content_retrieve tool to get full content.]...\n"


def truncate_message(message: dict[str, object], max_chars: int, key: str) -> dict[str, object]:
    """
    Truncate a message's text to at most max_chars characters by keeping a 70%
    head and a 30% tail around a marker naming the key its full content is
    retrievable under.

    It cuts by characters so the result fills the budget whatever the line
    layout, moving each cut to a nearby line break when there is one. Non-text
    content blocks such as images are kept as they are.

    Used when a message is too large to fit entirely in the budget but
    too relevant to fully stub out.
    """
    content: Final = message.get("content", "")
    if isinstance(content, str):
        return {**message, "content": _truncate_text(content, max_chars, key)}
    blocks: Final = as_object_list(content)
    if blocks is None:
        return message

    texts: Final = tuple(_block_text(block) for block in blocks)
    text_positions: Final = tuple(i for i, text in enumerate(texts) if text is not None)
    if not text_positions:
        return message
    first_text: Final = text_positions[0]
    truncated_text: Final = _truncate_text(" ".join(text for text in texts if text is not None), max_chars, key)
    return {
        **message,
        "content": [
            {**(as_str_mapping(block) or {}), "text": truncated_text} if i == first_text else block
            for i, block in enumerate(blocks)
            if i == first_text or texts[i] is None
        ],
    }


def _block_text(block: object) -> str | None:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") != "text":
        return None
    text: Final = fields.get("text")
    return text if isinstance(text, str) else None


def _truncate_text(text: str, max_chars: int, key: str) -> str:
    if len(text) <= max_chars:
        return text
    marker: Final = truncation_marker(key)
    kept_chars: Final = max(0, max_chars - len(marker))
    head_chars: Final = kept_chars * 7 // 10
    tail_chars: Final = kept_chars - head_chars
    head: Final = text[:head_chars]
    tail: Final = text[len(text) - tail_chars :]
    return _cut_head_at_line_break(head) + marker + _cut_tail_at_line_break(tail)


def _cut_head_at_line_break(head: str) -> str:
    line_break: Final = head.rfind("\n")
    return head[:line_break] if line_break >= len(head) * 4 // 5 else head


def _cut_tail_at_line_break(tail: str) -> str:
    line_break: Final = tail.find("\n")
    return tail[line_break + 1 :] if 0 <= line_break < len(tail) // 5 else tail
