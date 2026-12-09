# Derived from tm-v1-ai-guard-litellm-plugin revision 6cafc143f62962a98d4eb5abe9f608c61ff194d4.
# This file has been modified for integration into LiteLLM.

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, islice
from typing import Final

from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts
from litellm.types.llms.openai import AllMessageValues

from ._models import TrendAITextWindow


@dataclass(frozen=True, slots=True)
class TextGroup:
    parts: tuple[str, ...]
    content: str
    spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CombinedTexts:
    content: str
    groups: tuple[TextGroup, ...]


def utf8_windows(
    content: str,
    *,
    chunk_size_bytes: int,
    overlap_chars: int,
    max_windows: int | None = None,
) -> tuple[TrendAITextWindow, ...]:
    """Split ``content`` into windows of at most ``chunk_size_bytes`` UTF-8 bytes.

    Consecutive windows share their last ``overlap_chars`` characters so a finding that straddles a
    window boundary is still seen whole by one scan. The overlap is capped below the window length so
    every window makes forward progress. When ``max_windows`` is set, generation stops lazily after
    that many windows so rejected inputs do not allocate unbounded memory.
    """
    windows: Final = _iter_utf8_windows(content, chunk_size_bytes, overlap_chars)
    if max_windows is None:
        return tuple(windows)
    return tuple(islice(windows, max_windows))


def _iter_utf8_windows(content: str, chunk_size_bytes: int, overlap_chars: int) -> Iterator[TrendAITextWindow]:
    encoded: Final = content.encode("utf-8")
    byte_offset = 0  # rebind-ok: window cursor advances across the loop
    char_offset = 0  # rebind-ok: window cursor advances across the loop
    while byte_offset < len(encoded):
        text = (
            encoded[byte_offset : byte_offset + chunk_size_bytes].decode("utf-8", errors="ignore")
            or content[char_offset]
        )
        yield TrendAITextWindow(text=text, start=char_offset)
        end_byte_offset = byte_offset + len(text.encode("utf-8"))
        if end_byte_offset >= len(encoded):
            return
        overlap = min(max(overlap_chars, 0), len(text) - 1)
        byte_offset = end_byte_offset - len(text[len(text) - overlap :].encode("utf-8"))
        char_offset += len(text) - overlap


def merge_redaction(original: str, current: str, redacted: str) -> str | None:
    """Apply the masks ``redacted`` adds over ``original`` on top of the masks already in ``current``.

    Returns None when the three texts do not line up character for character, since a positional
    merge would then scramble the output.
    """
    if len(original) != len(current) or len(redacted) != len(original):
        return None
    return "".join(
        redacted_char if redacted_char != original_char else current_char
        for original_char, current_char, redacted_char in zip(original, current, redacted, strict=True)
    )


def apply_window_redaction(content: str, window: TrendAITextWindow, redacted: str) -> str | None:
    end: Final = window.start + len(window.text)
    merged: Final = merge_redaction(window.text, content[window.start : end], redacted)
    if merged is None:
        return None
    return f"{content[: window.start]}{merged}{content[end:]}"


def _aligned_message_slot_counts(
    texts: Sequence[str],
    structured_messages: Sequence[AllMessageValues] | None,
) -> tuple[int, ...] | None:
    if not structured_messages:
        return None
    slots_per_message: Final = tuple(message_slot_texts(message) for message in structured_messages)
    if tuple(chain.from_iterable(slots_per_message)) != tuple(texts):
        return None
    return tuple(len(slots) for slots in slots_per_message if slots)


def _group_counts(
    texts: Sequence[str],
    structured_messages: Sequence[AllMessageValues] | None,
) -> tuple[int, ...]:
    counts: Final = _aligned_message_slot_counts(texts, structured_messages)
    if counts is not None:
        return counts
    return (1,) * len(texts)


def _build_group(parts: tuple[str, ...]) -> TextGroup:
    content: Final = "".join(parts)
    starts: Final = (0, *accumulate(len(part) for part in parts[:-1]))
    spans: Final = tuple((start, start + len(part)) for start, part in zip(starts, parts, strict=True))
    return TextGroup(parts=parts, content=content, spans=spans)


def combine_texts(
    texts: Sequence[str],
    structured_messages: Sequence[AllMessageValues] | None = None,
) -> CombinedTexts:
    """Group same-message multipart texts together and join distinct groups with newlines."""
    parts: Final = tuple(texts)
    if not parts:
        return CombinedTexts(content="", groups=())
    counts: Final = _group_counts(parts, structured_messages)
    starts: Final = (0, *accumulate(counts[:-1]))
    groups: Final = tuple(
        _build_group(parts[start : start + count]) for start, count in zip(starts, counts, strict=True)
    )
    return CombinedTexts(content="\n".join(group.content for group in groups), groups=groups)


def split_group_redaction(group: TextGroup, redacted: str) -> tuple[str, ...] | None:
    """Map a single group's redacted text back onto its original text slots."""
    if len(group.spans) == 1:
        return (redacted,)
    if len(redacted) != len(group.content):
        return None
    return tuple(redacted[start:end] for start, end in group.spans)
