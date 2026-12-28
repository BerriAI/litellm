"""
Replace messages with compact stubs and extract human-readable keys.
"""

import re
from collections.abc import Mapping
from typing import Final

from litellm.compression.content_detection import detect_content_type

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


TRUNCATION_MARKER: Final = "...[truncated for context window]..."


def with_retrieval_hint(truncated: str, key: str) -> str:
    return truncated.replace(
        TRUNCATION_MARKER,
        f'...[truncated for context window, call litellm_content_retrieve on "{key}" for the full text]...',
        1,
    )


UNREADABLE_TOOL_RESULT_STUB: Final = (
    "[Compressed after you read it: this tool result held an image or file that is no longer in the conversation.]"
)


def stub_tool_result_text(content: str, key: str) -> str:
    """
    Stub for a tool result the model already read, worded so it does not take the stub for what the tool returned.
    """
    line_count: Final = content.count("\n") + 1
    return (
        f"[Compressed after you read it: this tool result had {line_count} lines. "
        f'Call litellm_content_retrieve on "{key}" to read it again.]'
    )


NON_TEXT_REMOVED_NOTE: Final = (
    "[Compressed after you read it: a part of this message that was not text, such as an image, is no longer here.]"
)


def _cut_head_at_line_break(head: str) -> str:
    line_break: Final = head.rfind("\n")
    return head[:line_break] if line_break >= len(head) * 4 // 5 else head


def _cut_tail_at_line_break(tail: str) -> str:
    line_break: Final = tail.find("\n")
    return tail[line_break + 1 :] if 0 <= line_break < len(tail) // 5 else tail


def _shortened_text(content: str, max_chars: int) -> str:
    if len(content) <= max_chars:
        return content
    marker: Final = f"\n{TRUNCATION_MARKER}\n"
    kept_chars: Final = max(0, max_chars - len(marker))
    head_chars: Final = kept_chars * 7 // 10
    head: Final = _cut_head_at_line_break(content[:head_chars])
    tail: Final = _cut_tail_at_line_break(content[len(content) - (kept_chars - head_chars) :])
    return head + marker + tail


def truncate_message(
    message: Mapping[str, object], max_chars: int, notes_removed_parts: bool = True
) -> dict[str, object]:
    """
    Truncate a message's text to at most max_chars characters by keeping a 70%
    head and a 30% tail around a marker, cutting by characters so a message on
    one long line is cut too, and moving each cut to a nearby line break when
    there is one.

    Used when a message is too large to fit entirely in the budget but
    too relevant to fully stub out.
    """
    content: Final = message.get("content", "")
    if not isinstance(content, list):
        return {**message, "content": _shortened_text(str(content), max_chars)}

    text: Final = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    shortened: Final = _shortened_text(text, max_chars)
    drops_non_text: Final = notes_removed_parts and any(
        isinstance(p, dict) and p.get("type") != "text" for p in content
    )
    return {**message, "content": f"{shortened}\n{NON_TEXT_REMOVED_NOTE}" if drops_non_text else shortened}
