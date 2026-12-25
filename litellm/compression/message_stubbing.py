"""
Replace messages with compact stubs and extract human-readable keys.
"""

import re
from collections.abc import Mapping
from typing import Final

from litellm.compression.content_detection import detect_content_type
from litellm.litellm_core_utils.core_helpers import as_str_mapping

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


_RESPONSES_TOOL_OUTPUT_TYPES: Final = frozenset(
    {
        "function_call_output",
        "custom_tool_call_output",
        "local_shell_call_output",
    }
)
_RESPONSES_STRUCTURED_BLOCK_TYPES: Final = frozenset({"input_text", "output_text", "refusal"})


def _flatten_content(raw: object) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: Final[list[str]] = []
        for item in raw:
            mapping = as_str_mapping(item)
            if mapping is not None:
                parts.append(str(mapping.get("text") or mapping.get("refusal") or ""))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return ""


def _is_responses_structured_content(raw: object) -> bool:
    if not isinstance(raw, list):
        return False
    for item in raw:
        mapping = as_str_mapping(item)
        if mapping is not None and mapping.get("type") in _RESPONSES_STRUCTURED_BLOCK_TYPES:
            return True
    return False


def _replace_message_text(message: Mapping[str, object], new_text: str) -> Mapping[str, object]:
    if message.get("type") in _RESPONSES_TOOL_OUTPUT_TYPES:
        if isinstance(message.get("output"), list):
            return {**message, "output": [{"type": "input_text", "text": new_text}]}
        return {**message, "output": new_text}

    raw_content: Final = message.get("content")
    if _is_responses_structured_content(raw_content):
        if message.get("role") == "assistant":
            return {**message, "content": [{"type": "output_text", "text": new_text, "annotations": []}]}
        return {**message, "content": [{"type": "input_text", "text": new_text}]}

    return {**message, "content": new_text}


def _raw_message_text(message: Mapping[str, object]) -> str:
    if message.get("type") in _RESPONSES_TOOL_OUTPUT_TYPES:
        return _flatten_content(message.get("output", ""))
    return _flatten_content(message.get("content", ""))


def stub_message(message: Mapping[str, object], key: str) -> dict[str, object]:
    """
    Replace message content with a compact stub.

    Returns a new message dict with the same role/type/call_id metadata and its
    text payload replaced with a short description referencing the retrieval tool.
    """
    content: Final = _raw_message_text(message)
    line_count: Final = content.count("\n") + 1
    content_type: Final = detect_content_type(content)

    stub_content: Final = (
        f"[Compressed: {key} — {line_count} lines, {content_type}. "
        f"Use litellm_content_retrieve tool to get full content.]"
    )

    return dict(_replace_message_text(message, stub_content))


def truncate_message(message: Mapping[str, object], max_tokens: int) -> dict[str, object]:
    """
    Truncate a message's content to approximately max_tokens by keeping
    the first 70% and last 30% of lines with a separator in between.

    Uses line-based splitting to preserve code structure (function
    boundaries, indentation) rather than word-based splitting which
    mangles code.

    Used when a message is too large to fit entirely in the budget but
    too relevant to fully stub out.
    """
    content: Final = _raw_message_text(message)

    # Rough conversion: 1 token ≈ 3 characters
    target_chars: Final = max(100, max_tokens * 3)

    if len(content) <= target_chars:
        return dict(_replace_message_text(message, content))

    lines: Final = content.split("\n")

    # Estimate target line count from character budget
    avg_line_len: Final = max(1, len(content) // max(1, len(lines)))
    target_lines: Final = max(2, target_chars // avg_line_len)

    if len(lines) <= target_lines:
        return dict(_replace_message_text(message, content))

    first_count: Final = (target_lines * 7) // 10
    last_count: Final = target_lines - first_count
    truncated: Final = (
        "\n".join(lines[:first_count]) + "\n...[truncated for context window]...\n" + "\n".join(lines[-last_count:])
    )
    return dict(_replace_message_text(message, truncated))
