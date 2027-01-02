"""
Replace messages with compact stubs and extract human-readable keys.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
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


_LINE_CUT_TOLERANCE: Final = 2
_CUT_SIZES_PER_DOUBLING: Final = 16


def _shortened_by_lines(content: str, target_chars: int) -> str:
    lines: Final = content.split("\n")

    # Estimate target line count from character budget
    avg_line_len: Final = max(1, len(content) // max(1, len(lines)))
    target_lines: Final = max(2, target_chars // avg_line_len)

    if len(lines) <= target_lines:
        return content

    first_count: Final = (target_lines * 7) // 10
    last_count: Final = target_lines - first_count
    return "\n".join(lines[:first_count]) + f"\n{TRUNCATION_MARKER}\n" + "\n".join(lines[-last_count:])


def _cut_head_at_line_break(head: str) -> str:
    line_break: Final = head.rfind("\n")
    return head[:line_break] if line_break >= len(head) * 4 // 5 else head


def _cut_tail_at_line_break(tail: str) -> str:
    line_break: Final = tail.find("\n")
    return tail[line_break + 1 :] if 0 <= line_break < len(tail) // 5 else tail


def _stable_cut_size(chars: int) -> int:
    """
    Round a cut size down to a fixed grid of sizes about 4% apart, so a cut
    whose budget drifts a little as the conversation grows keeps the same
    bytes from turn to turn and still matches the provider's prompt cache.
    """
    return int(2 ** (math.floor(_CUT_SIZES_PER_DOUBLING * math.log2(chars)) / _CUT_SIZES_PER_DOUBLING))


def _shortened_by_chars(content: str, target_chars: int) -> str:
    marker: Final = f"\n{TRUNCATION_MARKER}\n"
    kept_chars: Final = max(0, target_chars - len(marker))
    head_chars: Final = kept_chars * 7 // 10
    head: Final = _cut_head_at_line_break(content[:head_chars])
    tail: Final = _cut_tail_at_line_break(content[len(content) - (kept_chars - head_chars) :])
    return head + marker + tail


@dataclass(frozen=True, slots=True)
class MessageCut:
    message: Mapping[str, object]
    by_characters: bool


def _shortened_text(
    content: str, max_tokens: int, text_tokens: int | None, cuts_by_characters: bool
) -> tuple[str, bool]:
    """
    Keep whole lines when that lands near the target. When lines are too long
    or too few for it, as with minified JSON, a one-line log, or a code fence
    around one, cut by characters near a line break instead, sized from the
    text's own characters per token when its token count is known. Whole
    lines are kept only when they fit that size and fill at least half of it.
    """
    # Rough conversion: 1 token ≈ 3 characters
    target_chars: Final = max(100, max_tokens * 3)
    budget_chars: Final = max(100, len(content) * max_tokens // text_tokens) if text_tokens else target_chars

    if len(content) <= (budget_chars if cuts_by_characters else target_chars):
        return content, False

    by_lines: Final = _shortened_by_lines(content, target_chars)
    fits_budget: Final = by_lines != content and budget_chars // _LINE_CUT_TOLERANCE <= len(by_lines) <= budget_chars
    if not cuts_by_characters or fits_budget:
        return by_lines, False
    return _shortened_by_chars(content, _stable_cut_size(budget_chars)), True


def _part_text(part: object) -> str:
    fields: Final = as_str_mapping(part)
    return str(part) if fields is None else str(fields.get("text", ""))


def cut_message(
    message: Mapping[str, object],
    max_tokens: int,
    notes_removed_parts: bool = True,
    text_tokens: int | None = None,
    cuts_by_characters: bool = True,
) -> MessageCut:
    """
    The message truncate_message returns, and whether it was cut by characters.
    """
    content: Final = message.get("content", "")
    parts: Final = as_object_list(content)
    if parts is None:
        shortened_content, content_by_characters = _shortened_text(
            str(content), max_tokens, text_tokens, cuts_by_characters
        )
        return MessageCut({**message, "content": shortened_content}, content_by_characters)

    text: Final = " ".join(map(_part_text, parts))
    shortened, by_characters = _shortened_text(text, max_tokens, text_tokens, cuts_by_characters)
    drops_non_text: Final = notes_removed_parts and any(
        fields is not None and fields.get("type") != "text" for fields in map(as_str_mapping, parts)
    )
    return MessageCut(
        {**message, "content": f"{shortened}\n{NON_TEXT_REMOVED_NOTE}" if drops_non_text else shortened},
        by_characters,
    )


def truncate_message(
    message: dict,
    max_tokens: int,
    notes_removed_parts: bool = True,
    text_tokens: int | None = None,
    cuts_by_characters: bool = True,
) -> dict:
    """
    Truncate a message's content to approximately max_tokens by keeping
    the first 70% and last 30% of lines with a separator in between.

    Uses line-based splitting to preserve code structure (function
    boundaries, indentation) rather than word-based splitting which
    mangles code, and cuts by characters when lines are too long for it.
    text_tokens is the text's own token count, which sizes that cut, and
    cuts_by_characters False keeps the line cut alone.

    Used when a message is too large to fit entirely in the budget but
    too relevant to fully stub out.
    """
    return dict(cut_message(message, max_tokens, notes_removed_parts, text_tokens, cuts_by_characters).message)
