"""
Replace messages with compact stubs and extract human-readable keys.
"""

import re
from collections.abc import Iterable
from itertools import accumulate
from typing import Final

from litellm.compression.content_detection import detect_content_type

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


def _count_lines_within(lines: Iterable[str], char_budget: int) -> int:
    return sum(1 for used in accumulate(len(line) + 1 for line in lines) if used <= char_budget)


def truncate_message(message: dict, max_tokens: int) -> dict:
    """
    Truncate a message's content to at most max_tokens * 3 characters by keeping
    a 70% head and a 30% tail with a separator in between.

    Whole lines are kept to preserve code structure. When a line is too long
    for either side, as with minified JSON or one-line logs, it cuts by
    characters instead so the result still fits.

    Used when a message is too large to fit entirely in the budget but
    too relevant to fully stub out.
    """
    content = message.get("content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)

    target_chars: Final = max(100, max_tokens * 3)

    if len(content) <= target_chars:
        return {**message, "content": content}

    kept_chars: Final = target_chars - len(_TRUNCATION_MARKER)
    head_chars: Final = kept_chars * 7 // 10
    tail_chars: Final = kept_chars - head_chars

    lines: Final = content.split("\n")
    head_lines: Final = _count_lines_within(lines, head_chars)
    tail_lines: Final = _count_lines_within(reversed(lines), tail_chars)

    truncated: Final = (
        "\n".join(lines[:head_lines]) + _TRUNCATION_MARKER + "\n".join(lines[-tail_lines:])
        if head_lines and tail_lines
        else content[:head_chars] + _TRUNCATION_MARKER + content[len(content) - tail_chars :]
    )
    return {**message, "content": truncated}
