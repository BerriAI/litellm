"""
OpenAI Audio Transcription Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's audio transcription endpoint.
The handler processes the output transcribed text (input is audio, so no text to guardrail).
"""

import asyncio
import re
import string
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import partial
from itertools import accumulate, chain, groupby, islice, pairwise, product, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException, ModifyResponseException
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.utils import TranscriptionResponse


_TRANSCRIPT_ENTRIES: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_LINE_SEPARATOR: Final = "\n"
_ENTRY_TEXT_KEYS: Final = (("segments", "text", _LINE_SEPARATOR), ("words", "word", " "))
_SENTENCE_ENDS: Final = ".,;:!?"
_FULLWIDTH_ENDS: Final = "。、，．！？；："
_WORD_END_MARKS: Final = _SENTENCE_ENDS + "…" + _FULLWIDTH_ENDS
_ASCII_MARKS: Final = str.maketrans("，、。．！？；：（）［］｛｝", ",,..!?;:()[]{}")
_ASCII_ENDS: Final = str.maketrans(_FULLWIDTH_ENDS, ".,,.!?;:")
_UNSPACED_SCRIPTS: Final = "\u3001-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
_ANCHOR_WIDTHS: Final = (1, 2, 4, 8, 16, 32)
_PAIRED_ANCHOR_WIDTHS: Final = (32, 16, 8, 4)
_TOKEN: Final = re.compile(f"[{_UNSPACED_SCRIPTS}]|[^\\s{_UNSPACED_SCRIPTS}]+")
_UNSPACED: Final = re.compile(f"[{_UNSPACED_SCRIPTS}]")
_LINE_BREAK_BY_UNSPACED: Final = re.compile(f"(?<=[{_UNSPACED_SCRIPTS}])\n|\n(?=[{_UNSPACED_SCRIPTS}])")
_SPACE_BY_UNSPACED: Final = re.compile(f"(?<=\\S) +(?=[{_UNSPACED_SCRIPTS}])|(?<=[{_UNSPACED_SCRIPTS}]) +(?=\\S)")
_ALNUM_RUN: Final = re.compile(r"[^\W_]+")
_ALNUM_RUN_OR_MARK: Final = re.compile(r"[^\W_]+|[\W_]")
_SPACED_UNIT: Final = re.compile(f"[^\\W_{_UNSPACED_SCRIPTS}]+|(?=[{_UNSPACED_SCRIPTS}])[^\\W_]")
_SHORTEST_INNER_MASK: Final = 3
_SOURCE_AGREEMENT: Final = 0.75
_MASK_TOKEN: Final = "\0"
_BRACKET_PAIRS: Final = ("()", "[]", "{}", "<>", "（）", "［］", "｛｝", "〈〉", "《》", "「」", "『』", "【】", "〔〕")
_OPENING_BRACKETS: Final = "".join(pair[0] for pair in _BRACKET_PAIRS)
_INNERMOST_BRACKETED: Final = re.compile(
    "|".join(
        f"{re.escape(opening)}[^{re.escape(''.join(_BRACKET_PAIRS))}]*{re.escape(closing)}"
        for opening, closing in _BRACKET_PAIRS
    )
)
_GLUED_MASK: Final = re.compile(rf"{_INNERMOST_BRACKETED.pattern}|\*+")
_MASK_RUN: Final = re.compile(rf"(?:{_INNERMOST_BRACKETED.pattern}|\*)+")
_MARK: Final = f"[^\\w*{re.escape(''.join(_BRACKET_PAIRS))}]"
_TRAILING_MARKS: Final = re.compile(f"(?<!{_MARK}){_MARK}+$")
_EDGE_MARKS: Final = re.compile(f"^{_MARK}+|{_TRAILING_MARKS.pattern}")
_JOINED_LETTERS: Final = re.compile(r"[^\W_]+(?:[^\w\s][^\W_]+)*")
_ONE_SIDED_OPENING_SPACE: Final = re.compile(
    "|".join(
        f"(?<={re.escape(opening)}) +(?=[^{re.escape(''.join(_BRACKET_PAIRS))}]*"
        f"[^\\s{re.escape(''.join(_BRACKET_PAIRS))}]{re.escape(closing)})"
        for opening, closing in _BRACKET_PAIRS
    )
)
_SPACE_BEFORE_MARK: Final = re.compile(r" +(?=[,.](?:\s|$))")
_SPACE_BEFORE_FULLWIDTH_END: Final = re.compile(f" +(?=[{_FULLWIDTH_ENDS}])")
_SPACED_FULLWIDTH_END: Final = re.compile(f"\\s[{_FULLWIDTH_ENDS}]")
_UNSPACED_MARK: Final = f"[{re.escape(''.join(filter(_UNSPACED.match, ''.join(_BRACKET_PAIRS))))}]"
_SPACED_LETTER: Final = f"[^\\W_{_UNSPACED_SCRIPTS}]"
_MARK_BEFORE_LETTER: Final = re.compile(f"(?P<mark>{_UNSPACED_MARK})(?P<gap> *)(?={_SPACED_LETTER})")
_END_AFTER_TEXT: Final = re.compile(f"(?<=[^\\s{_FULLWIDTH_ENDS}])(?P<gap> *)(?P<mark>[{_FULLWIDTH_ENDS}])")


@dataclass(frozen=True, slots=True)
class _ReplySpacing:
    spaces_fullwidth_ends: bool
    marks_spaced_before_letters: frozenset[str]
    ends_spaced_after_text: frozenset[str]
    mask_gaps: Mapping[tuple[str, str], str]


def _gapped_marks(pattern: re.Pattern[str], texts: tuple[str, ...], spaced: bool) -> frozenset[str]:
    found: Final = chain.from_iterable(map(pattern.finditer, texts))
    return frozenset(match["mark"] for match in found if bool(match["gap"]) == spaced)


def _mask_gaps(text: str) -> Iterator[tuple[tuple[str, str], str]]:
    pairs: Final = pairwise(_GLUED_MASK.finditer(text))
    return (((left.group(), right.group()), text[left.end() : right.start()]) for left, right in pairs)


def _usual_mask_gaps(returned_texts: tuple[str, ...]) -> Mapping[tuple[str, str], str]:
    counts: Final = Counter(
        gap for gap in chain.from_iterable(map(_mask_gaps, returned_texts)) if not gap[1].strip(" ")
    )
    return MappingProxyType(dict(sorted(counts, key=counts.__getitem__)))


def _reply_spacing(sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]) -> _ReplySpacing:
    tight_before_letters: Final = _gapped_marks(_MARK_BEFORE_LETTER, (*sent_texts, *returned_texts), spaced=False)
    spaced_ends: Final = _gapped_marks(_END_AFTER_TEXT, returned_texts, spaced=True)
    return _ReplySpacing(
        spaces_fullwidth_ends=any(map(_SPACED_FULLWIDTH_END.search, returned_texts)),
        marks_spaced_before_letters=_gapped_marks(_MARK_BEFORE_LETTER, returned_texts, spaced=True)
        - tight_before_letters,
        ends_spaced_after_text=spaced_ends
        - _gapped_marks(_END_AFTER_TEXT, returned_texts, spaced=False)
        - _gapped_marks(_END_AFTER_TEXT, sent_texts, spaced=True),
        mask_gaps=_usual_mask_gaps(returned_texts),
    )


def _transcript_entries(response: "TranscriptionResponse", field: str) -> tuple[Mapping[str, object], ...]:
    try:
        return _TRANSCRIPT_ENTRIES.validate_python(getattr(response, field, None) or ())
    except ValidationError:
        return ()


def _field_texts(response: "TranscriptionResponse", field: str, key: str) -> tuple[str, ...]:
    return tuple(text for entry in _transcript_entries(response, field) if isinstance(text := entry.get(key), str))


def _joined_entry_texts(response: "TranscriptionResponse") -> Iterator[str]:
    return (
        separator.join(texts)
        for field, key, separator in _ENTRY_TEXT_KEYS
        if (texts := _field_texts(response, field, key))
    )


def _common_prefix_length(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> int:
    return next(
        (index for index, (original, text) in enumerate(zip(originals, guardrailed)) if original != text),
        min(len(originals), len(guardrailed)),
    )


def _gap(left: str, right: str) -> str:
    symbol_pair: Final = len(left) == len(right) == 1 and not left.isalnum() and not right.isalnum()
    return "" if symbol_pair or _UNSPACED.match(left[-1:]) or _UNSPACED.match(right) else " "


def _joined(tokens: tuple[str, ...]) -> str:
    gaps: Final = tuple(_gap(left, right) for left, right in pairwise(tokens))
    return "".join(chain.from_iterable(zip(tokens, (*gaps, ""))))


_NAME_JOINERS: Final = frozenset("·・")


def _merged_into_first(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_joined(guardrailed) if index == 0 else "" for index in range(len(originals)))


def _word_masks(word: str) -> tuple[str, ...]:
    bare: Final = _TRAILING_MARKS.sub("", word)
    masks: Final = tuple(_GLUED_MASK.findall(bare))
    if not masks or "".join(masks) != bare:
        return (word,)
    return (*masks[:-1], masks[-1] + word[len(bare) :])


def _spaced_copies(piece: str) -> tuple[str, ...]:
    return tuple(chain.from_iterable((f" {masks[0]}", *masks[1:]) for masks in map(_word_masks, piece.split())))


def _mask_copies(piece: str) -> tuple[str, ...]:
    return tuple(copy.lstrip() for copy in _spaced_copies(piece))


def _owned_copies(piece: str, owners: tuple[int, ...]) -> tuple[tuple[int, str], ...]:
    return tuple(
        (owner, "".join(copy for _, copy in group).lstrip())
        for owner, group in groupby(zip(owners, _spaced_copies(piece), strict=True), key=lambda pair: pair[0])
    )


def _holds_letters(word: str) -> bool:
    return _ALNUM_RUN.search(word) is not None


def _opens_name(words: tuple[str, ...], index: int) -> bool:
    previous: Final = words[index - 1] if index else ""
    initial: Final = len(previous) == 2 and previous[0].isupper()
    if previous in _NAME_JOINERS:
        return False
    return not _holds_letters(previous) or (previous.endswith(tuple(_WORD_END_MARKS)) and not initial)


def _is_mask(copy: str) -> bool:
    bare: Final = _EDGE_MARKS.sub("", copy)
    return _INNERMOST_BRACKETED.fullmatch(bare) is not None or not _holds_letters(bare)


def _spread_owners(piece: str, words: tuple[str, ...]) -> tuple[int, ...]:
    copies: Final = _mask_copies(piece)
    if len(frozenset(copy.rstrip(_WORD_END_MARKS) for copy in copies)) != 1 and not all(map(_is_mask, copies)):
        return ()
    named: Final = tuple(index for index, word in enumerate(words) if _holds_letters(word))
    names: Final = tuple(index for index in named if _opens_name(words, index))
    if len(names) == len(copies):
        return names
    if _group_count(piece, copies) == len(names):
        return _owners_by_name(len(copies) // len(names), named, names)
    fits: Final = len(copies) <= len(named) or all(map(_is_mask, copies))
    if not named or not fits:
        return ()
    return _spread_over(named, len(copies))


def _group_count(piece: str, copies: tuple[str, ...]) -> int | None:
    units: Final = tuple(piece.split())
    if len(units) > 1 and len(frozenset(units)) == 1 and len(copies) > len(units):
        return len(units)
    period: Final = next((size for size in range(1, len(copies)) if copies[:size] * (len(copies) // size) == copies), 0)
    return len(copies) // period if period > 1 else None


def _spread_over(words: tuple[int, ...], count: int) -> tuple[int, ...]:
    return tuple(words[index * len(words) // count] for index in range(count))


def _owners_by_name(count: int, named: tuple[int, ...], names: tuple[int, ...]) -> tuple[int, ...]:
    bounds: Final = (*map(named.index, names), len(named))
    return tuple(chain.from_iterable(_spread_over(named[start:end], count) for start, end in pairwise(bounds)))


def _spread_masks(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    joined: Final = _joined(guardrailed)
    first_named: Final = next((index for index, original in enumerate(originals) if _holds_letters(original)), 0)
    owners: Final = _spread_owners(joined, originals) or (first_named,)
    if len(owners) == 1:
        return tuple(joined if index == owners[0] else "" for index in range(len(originals)))
    owned: Final = _owned_copies(joined, owners)
    return tuple(next((copy for owner, copy in owned if owner == index), "") for index in range(len(originals)))


def _with_added(texts: tuple[str, ...], leading: tuple[str, ...], trailing: tuple[str, ...]) -> tuple[str, ...]:
    if not texts:
        return texts
    if len(texts) == 1:
        return (_joined((*leading, texts[0], *trailing)),)
    return (_joined((*leading, texts[0])), *texts[1:-1], _joined((texts[-1], *trailing)))


def _glued_count(originals: tuple[str, ...], glued: str) -> int:
    ends: Final = tuple(accumulate(len(original) for original in originals[:-1]))
    return next(
        (
            index
            for index, (original, end) in enumerate(zip(originals, ends))
            if end >= len(glued) or not glued.startswith(original, end - len(original))
        ),
        len(ends),
    )


def _reversed_texts(texts: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(text[::-1] for text in reversed(texts))


def _word_start(ends: tuple[int, ...], index: int) -> int:
    return ends[index - 1] if index else 0


def _first_letter(original: str, start: int, end: int) -> int:
    return next((index for index in range(start, end) if original[index].isalnum()), start)


def _replaced_pieces(piece: str, first: int, words: tuple[str, ...]) -> Iterator[tuple[int, str]]:
    owners: Final = _spread_owners(piece, words)
    if len(owners) < 2:
        return iter(((first, piece),))
    return ((first + owner, copy) for owner, copy in _owned_copies(piece, owners))


def _owned_pieces(
    opcode: tuple[str, int, int, int, int], glued: str, ends: tuple[int, ...], original: str
) -> Iterator[tuple[int, str]]:
    tag, glued_start, glued_end, start, end = opcode
    if tag != "equal":
        owner: Final = bisect_right(ends, _first_letter(original, start, end) if end > start else max(start - 1, 0))
        last: Final = bisect_right(ends, end - 1) if end > start else owner
        words: Final = tuple(
            original[_word_start(ends, index) : ends[index]] for index in range(owner, min(last + 1, len(ends)))
        )
        return _replaced_pieces(glued[glued_start:glued_end], owner, words)
    return (
        (
            index,
            glued[
                glued_start + max(start, _word_start(ends, index)) - start : glued_start + min(end, ends[index]) - start
            ],
        )
        for index in range(bisect_right(ends, start), bisect_right(ends, end - 1) + 1)
    )


def _spans_words(opcode: tuple[str, int, int, int, int], ends: tuple[int, ...]) -> bool:
    tag, _, _, start, end = opcode
    return tag == "equal" and bisect_right(ends, start) != bisect_right(ends, end - 1)


def _keeps_a_piece_of_each(
    opcodes: tuple[tuple[str, int, int, int, int], ...], ends: tuple[int, ...], original: str
) -> bool:
    kept: Final = tuple((start, end) for tag, _, _, start, end in opcodes if tag == "equal")
    return all(_keeps_a_piece(kept, original, word_start, word_end) for word_start, word_end in pairwise((0, *ends)))


def _holds_a_whole_word(opcode: tuple[str, int, int, int, int], word: tuple[int, int], glued: str) -> bool:
    _, glued_start, _, start, end = opcode
    word_start, word_end = word
    if not start <= word_start < word_end <= end:
        return False
    before: Final = glued[glued_start + word_start - start - 1 : glued_start + word_start - start]
    after: Final = glued[glued_start + word_end - start : glued_start + word_end - start + 1]
    return not before.isalnum() and not after.isalnum()


def _unmarked_word(original: str, word: tuple[int, int]) -> tuple[int, int]:
    start, end = word
    return start, start + (len(original[start:end].rstrip(_WORD_END_MARKS)) or end - start)


def _keeps_a_whole_word(
    opcodes: tuple[tuple[str, int, int, int, int], ...], ends: tuple[int, ...], glued: str, original: str
) -> bool:
    kept: Final = tuple(opcode for opcode in opcodes if opcode[0] == "equal")
    words: Final = tuple(_unmarked_word(original, word) for word in pairwise((0, *ends)))
    return any(_holds_a_whole_word(opcode, word, glued) for opcode, word in product(kept, words))


def _stray(opcode: tuple[str, int, int, int, int], ends: tuple[int, ...], original: str) -> bool:
    tag, _, _, start, end = opcode
    word: Final = bisect_right(ends, start)
    return (
        tag == "equal"
        and original[start:end].isalnum()
        and not _keeps_a_piece(((start, end),), original, _word_start(ends, word), ends[word])
    )


def _without_stray_letters(
    opcodes: tuple[tuple[str, int, int, int, int], ...], ends: tuple[int, ...], original: str
) -> tuple[tuple[str, int, int, int, int], ...]:
    demoted: Final = tuple(("replace", *opcode[1:]) if _stray(opcode, ends, original) else opcode for opcode in opcodes)
    groups: Final = groupby(demoted, key=lambda opcode: opcode[0] == "equal")
    return tuple(chain.from_iterable(group if kept else (_one_replace(tuple(group)),) for kept, group in groups))


def _keeps_a_piece(kept: tuple[tuple[int, int], ...], original: str, word_start: int, word_end: int) -> bool:
    shortest: Final = 1 if sum(map(str.isalnum, original[word_start:word_end])) == 1 else 2
    return any(start < word_end and end > word_start and end - start >= shortest for start, end in kept)


def _one_replace(group: tuple[tuple[str, int, int, int, int], ...]) -> tuple[str, int, int, int, int]:
    if len(group) == 1:
        return group[0]
    return ("replace", group[0][1], group[-1][2], group[0][3], group[-1][4])


def _inserted_brackets(opcodes: tuple[tuple[str, int, int, int, int], ...], glued: str) -> tuple[tuple[int, int], ...]:
    kept: Final = tuple((glued_start, glued_end) for tag, glued_start, glued_end, _, _ in opcodes if tag == "equal")
    kept_ends: Final = tuple(end for _, end in kept)
    return tuple(
        match.span()
        for match in _INNERMOST_BRACKETED.finditer(glued)
        if _first_overlapping(kept, kept_ends, match.start(), match.start() + 1) is None
    )


def _brackets_kept_whole(
    opcodes: tuple[tuple[str, int, int, int, int], ...], glued: str
) -> tuple[tuple[str, int, int, int, int], ...]:
    spans: Final = _inserted_brackets(opcodes, glued)
    span_ends: Final = tuple(end for _, end in spans)
    groups: Final = groupby(opcodes, key=lambda opcode: _first_overlapping(spans, span_ends, opcode[1], opcode[2]))
    return tuple(
        chain.from_iterable(group if span is None else (_one_replace(tuple(group)),) for span, group in groups)
    )


def _marked_characters(text: str) -> tuple[str, ...]:
    return tuple(text.translate(_ASCII_MARKS))


def _folded_characters(text: str) -> tuple[str, ...]:
    return tuple(map(str.casefold, _marked_characters(text)))


def _glued_opcodes(
    glued: str, original: str, ends: tuple[int, ...], characters: Callable[[str], tuple[str, ...]]
) -> tuple[tuple[str, int, int, int, int], ...]:
    anchored: Final = tuple(_anchored_opcodes(characters(glued), characters(original), 0, 0, 0))
    return _brackets_kept_whole(_without_stray_letters(anchored, ends, original), glued)


def _lines_up(
    opcodes: tuple[tuple[str, int, int, int, int], ...], ends: tuple[int, ...], glued: str, original: str
) -> bool:
    return (
        any(_spans_words(opcode, ends) for opcode in opcodes)
        or _keeps_a_piece_of_each(opcodes, ends, original)
        or _keeps_a_whole_word(opcodes, ends, glued, original)
    )


def _marks_a_word_edge(opcode: tuple[str, int, int, int, int], ends: tuple[int, ...], original: str) -> bool:
    _, _, _, start, end = opcode
    return not any(map(str.isalnum, original[start:end])) and (end in ends or start in (0, *ends))


def _breaks_at_word_edges(
    opcodes: tuple[tuple[str, int, int, int, int], ...], ends: tuple[int, ...], original: str
) -> bool:
    kept: Final = tuple(opcode for opcode in opcodes if opcode[0] == "equal")
    return bool(kept) and all(_marks_a_word_edge(opcode, ends, original) for opcode in kept)


def _joins_previous(
    previous: tuple[str, int, int, int, int], opcode: tuple[str, int, int, int, int], ends: tuple[int, ...]
) -> bool:
    return (opcode[0] == "equal" and opcode[4] in ends) or (previous[0] == "equal" and previous[4] not in ends)


def _edge_marks_joined(
    opcodes: tuple[tuple[str, int, int, int, int], ...], ends: tuple[int, ...]
) -> tuple[tuple[str, int, int, int, int], ...]:
    groups: Final = accumulate(
        (not _joins_previous(previous, opcode, ends) for previous, opcode in pairwise(opcodes)), initial=0
    )
    return tuple(
        _one_replace(tuple(opcode for _, opcode in group))
        for _, group in groupby(zip(groups, opcodes), key=lambda pair: pair[0])
    )


def _glued_alignment(
    glued: str, original: str, ends: tuple[int, ...]
) -> tuple[tuple[str, int, int, int, int], ...] | None:
    marked: Final = _glued_opcodes(glued, original, ends, _marked_characters)
    if _lines_up(marked, ends, glued, original):
        return marked
    folded: Final = _glued_opcodes(glued, original, ends, _folded_characters)
    if _lines_up(folded, ends, glued, original):
        return folded
    return _edge_marks_joined(marked, ends) if _breaks_at_word_edges(marked, ends, original) else None


def _glued_texts(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    glued: Final = _joined(guardrailed)
    original: Final = "".join(originals)
    ends: Final = tuple(accumulate(map(len, originals)))
    opcodes: Final = _glued_alignment(glued, original, ends)
    if opcodes is None:
        return _spread_masks(originals, guardrailed)
    pieces: Final = chain.from_iterable(_owned_pieces(opcode, glued, ends, original) for opcode in opcodes)
    owned: Final = MappingProxyType(
        {index: "".join(piece for _, piece in group) for index, group in groupby(pieces, key=lambda piece: piece[0])}
    )
    return tuple(owned.get(index, "").strip() for index in range(len(originals)))


def _peeled_texts(
    originals: tuple[str, ...], guardrailed: tuple[str, ...], depth: int, keep_added: bool
) -> tuple[str, ...] | None:
    leading: Final = _glued_count(originals, guardrailed[0])
    if leading:
        rest: Final = guardrailed[0][sum(map(len, originals[:leading])) :]
        return (
            *originals[:leading],
            *_aligned_texts(originals[leading:], (rest, *guardrailed[1:]), depth + 1, keep_added),
        )
    trailing: Final = _glued_count(_reversed_texts(originals), guardrailed[-1][::-1])
    if trailing:
        kept: Final = guardrailed[-1][: len(guardrailed[-1]) - sum(map(len, originals[-trailing:]))]
        return (
            *_aligned_texts(originals[:-trailing], (*guardrailed[:-1], kept), depth + 1, keep_added),
            *originals[-trailing:],
        )
    return None


def _inserted(
    opcodes: tuple[tuple[str, int, int, int, int], ...], index: int, guardrailed: tuple[str, ...]
) -> tuple[str, ...]:
    if not 0 <= index < len(opcodes) or opcodes[index][0] != "insert":
        return ()
    _, _, _, start, end = opcodes[index]
    return guardrailed[start:end]


def _opcode_texts(
    opcodes: tuple[tuple[str, int, int, int, int], ...],
    index: int,
    originals: tuple[str, ...],
    guardrailed: tuple[str, ...],
    depth: int,
    keep_added: bool,
) -> tuple[str, ...]:
    tag, i1, i2, j1, j2 = opcodes[index]
    if tag != "equal":
        return _unanchored_texts(originals[i1:i2], guardrailed[j1:j2], depth + 1, keep_added)
    if not keep_added:
        return guardrailed[j1:j2]
    leading: Final = _inserted(opcodes, index - 1, guardrailed) if index == 1 else ()
    return _with_added(guardrailed[j1:j2], leading, _inserted(opcodes, index + 1, guardrailed))


def _matched_texts(
    originals: tuple[str, ...], guardrailed: tuple[str, ...], depth: int, keep_added: bool
) -> tuple[str, ...] | None:
    folded: Final = (tuple(map(str.casefold, originals)), tuple(map(str.casefold, guardrailed)))
    opcodes: Final = tuple(SequenceMatcher(None, *folded).get_opcodes())
    if not any(tag == "equal" for tag, _, _, _, _ in opcodes):
        return None
    return tuple(
        chain.from_iterable(
            _opcode_texts(opcodes, index, originals, guardrailed, depth, keep_added) for index in range(len(opcodes))
        )
    )


def _unanchored_texts(
    originals: tuple[str, ...], guardrailed: tuple[str, ...], depth: int, keep_added: bool
) -> tuple[str, ...]:
    if not guardrailed or depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return _merged_into_first(originals, guardrailed)
    peeled: Final = _peeled_texts(originals, guardrailed, depth, keep_added)
    if peeled is not None:
        return peeled
    matched: Final = _matched_texts(originals, guardrailed, depth, keep_added)
    return _glued_texts(originals, guardrailed) if matched is None else matched


def _runs(tokens: tuple[str, ...], width: int) -> tuple[tuple[str, ...], ...]:
    return tuple(zip(*(tokens[offset:] for offset in range(width))))


def _unique_anchors(
    originals: tuple[str, ...], guardrailed: tuple[str, ...], width: int
) -> tuple[tuple[int, int], ...]:
    original_runs: Final = _runs(originals, width)
    guardrailed_runs: Final = _runs(guardrailed, width)
    original_counts: Final = Counter(original_runs)
    guardrailed_counts: Final = Counter(guardrailed_runs)
    guardrailed_positions: Final = MappingProxyType(
        {run: index for index, run in enumerate(guardrailed_runs) if guardrailed_counts[run] == 1}
    )
    return tuple(
        (index, guardrailed_positions[run])
        for index, run in enumerate(original_runs)
        if original_counts[run] == 1 and run in guardrailed_positions
    )


def _middle_anchor(
    first: tuple[str, ...], second: tuple[str, ...], widths: tuple[int, ...]
) -> tuple[int, int, int] | None:
    found: Final = next(
        ((width, anchors) for width in widths if (anchors := _unique_anchors(first, second, width))),
        None,
    )
    if found is None:
        return None
    width, matches = found
    first_index, second_index = matches[len(matches) // 2]
    return first_index, second_index, width


def _run_positions(runs: tuple[tuple[str, ...], ...]) -> Mapping[tuple[str, ...], tuple[int, ...]]:
    ordered: Final = sorted(range(len(runs)), key=runs.__getitem__)
    return MappingProxyType({run: tuple(indexes) for run, indexes in groupby(ordered, key=runs.__getitem__)})


def _paired_anchor(first: tuple[str, ...], second: tuple[str, ...], width: int) -> tuple[int, int, int] | None:
    first_positions: Final = _run_positions(_runs(first, width))
    second_positions: Final = _run_positions(_runs(second, width))
    pairs: Final = tuple(
        sorted(
            chain.from_iterable(
                zip(indexes, second_positions[run])
                for run, indexes in first_positions.items()
                if len(second_positions.get(run, ())) == len(indexes)
            )
        )
    )
    if not pairs:
        return None
    first_index, second_index = pairs[len(pairs) // 2]
    return first_index, second_index, width


def _long_anchor(first: tuple[str, ...], second: tuple[str, ...]) -> tuple[int, int, int] | None:
    return _middle_anchor(first, second, _ANCHOR_WIDTHS) or next(
        filter(None, (_paired_anchor(first, second, width) for width in _PAIRED_ANCHOR_WIDTHS)), None
    )


def _strands_a_mark(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> bool:
    return any(
        (
            len(change) == 1
            and change in _FULLWIDTH_ENDS
            and _letters_and_digits((original,))
            and not _UNSPACED.search(original)
        )
        or (not original.strip(_WORD_END_MARKS) and bool(change.strip(_WORD_END_MARKS)))
        for original, change in zip(originals, guardrailed)
    )


def _splits_a_bracket_pair(tokens: tuple[str, ...]) -> bool:
    present: Final = frozenset(tokens)
    return any(opening in present and closing in present for opening, closing in _BRACKET_PAIRS)


def _anchored_texts(
    originals: tuple[str, ...], guardrailed: tuple[str, ...], depth: int, keep_added: bool
) -> tuple[str, ...]:
    same_length: Final = len(guardrailed) == len(originals)
    anchor: Final = (
        (_middle_anchor(originals, guardrailed, (1,)) if same_length else _long_anchor(originals, guardrailed))
        if depth < DEFAULT_MAX_RECURSE_DEPTH
        else None
    )
    if anchor is None:
        return (
            guardrailed
            if same_length and not _splits_a_bracket_pair(guardrailed) and not _strands_a_mark(originals, guardrailed)
            else _unanchored_texts(originals, guardrailed, depth, keep_added)
        )
    original_index, guardrailed_index, width = anchor
    before: Final = guardrailed[:guardrailed_index]
    after: Final = guardrailed[guardrailed_index + width :]
    return (
        *_aligned_texts(originals[:original_index], before, depth + 1, keep_added),
        *_with_added(
            guardrailed[guardrailed_index : guardrailed_index + width],
            () if original_index or not keep_added else before,
            () if originals[original_index + width :] or not keep_added else after,
        ),
        *_aligned_texts(originals[original_index + width :], after, depth + 1, keep_added),
    )


def _aligned_texts(
    originals: tuple[str, ...], guardrailed: tuple[str, ...], depth: int = 0, keep_added: bool = True
) -> tuple[str, ...]:
    prefix: Final = _common_prefix_length(originals, guardrailed)
    suffix: Final = _common_prefix_length(originals[prefix:][::-1], guardrailed[prefix:][::-1])
    leading: Final = guardrailed[:prefix]
    middle: Final = guardrailed[prefix : len(guardrailed) - suffix]
    trailing: Final = guardrailed[len(guardrailed) - suffix :]
    if keep_added and prefix + suffix == len(originals) and middle:
        return (*_with_added(leading, (), middle), *trailing) if leading else _with_added(trailing, middle, ())
    return (
        *leading,
        *_anchored_texts(originals[prefix : len(originals) - suffix], middle, depth, keep_added),
        *trailing,
    )


def _split_symbols(match: re.Match[str]) -> tuple[str, ...]:
    run: Final = match.group()
    before: Final = match.string[match.start() - 1 : match.start()]
    after: Final = match.string[match.end() : match.end() + 1]
    beside_unspaced: Final = _UNSPACED.match(before) or _UNSPACED.match(after)
    return tuple(run) if beside_unspaced and not any(map(str.isalnum, run)) else (run,)


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(chain.from_iterable(map(_split_symbols, _TOKEN.finditer(text))))


def _with_tokens(text: str, tokens: Iterator[str]) -> str:
    return _TOKEN.sub(lambda match: "".join(islice(tokens, len(_split_symbols(match)))), text)


def _normalized(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple((token.strip(string.punctuation + _FULLWIDTH_ENDS) or token).casefold() for token in tokens)


def _is_punctuation(character: str) -> bool:
    return unicodedata.category(character)[0] in "PS"


def _punctuation_around(token: str) -> tuple[str, str]:
    lead: Final = "".join(takewhile(_is_punctuation, token))
    trail: Final = "".join(takewhile(_is_punctuation, reversed(token[len(lead) :])))[::-1]
    return lead, trail


def _changed(original: str, change: str) -> bool:
    return _normalized((original,)) != _normalized((change,))


def _edges(original: str, change: str) -> tuple[tuple[str, str], tuple[str, str]]:
    original_lead, original_trail = _punctuation_around(original)
    change_lead, change_trail = _punctuation_around(change)
    return (original_lead, change_lead), (original_trail, change_trail)


def _holds_edge(copy_edge: str, original_edge: str, change_edge: str, part_of_original: bool) -> bool:
    return copy_edge == original_edge or (bool(copy_edge) and original_edge != change_edge and part_of_original)


def _with_edges(copy: str, lead: tuple[str, str], trail: tuple[str, str]) -> str:
    copy_lead, copy_trail = _punctuation_around(copy)
    original_lead, change_lead = lead
    original_trail, change_trail = trail
    return (
        (
            change_lead
            if _holds_edge(copy_lead, original_lead, change_lead, original_lead.endswith(copy_lead))
            else copy_lead
        )
        + copy[len(copy_lead) : len(copy) - len(copy_trail)]
        + (
            change_trail
            if _holds_edge(copy_trail, original_trail, change_trail, original_trail.startswith(copy_trail))
            else copy_trail
        )
    )


def _core(token: str) -> str:
    lead, trail = _punctuation_around(token)
    return token[len(lead) : len(token) - len(trail)]


def _recased(copy: str, original: str, change: str) -> str:
    core: Final = _core(copy)
    return copy.replace(core, _core(change), 1) if core and core == _core(original) else copy


def _repunctuated(copy: str, original: str, change: str) -> str:
    return _with_edges(_recased(copy, original, change), *_edges(original, change))


def _carried_marks(copy: str, original: str, change: str) -> str:
    before, found, after = original.partition(copy)
    if found:
        return change.removeprefix(before).removesuffix(after)
    lead, kept, trail = copy.partition(original)
    if not kept:
        return change
    return ("" if change.startswith(lead) else lead) + change + ("" if change.endswith(trail) else trail)


def _carried_token(copy: str, original: str, change: str) -> str:
    if original == change:
        return copy
    if copy == original:
        return change
    if not _changed(original, change):
        return _repunctuated(copy, original, change)
    if change.startswith(original):
        return copy + change.removeprefix(original)
    if not _letters_and_digits((copy,)):
        return _carried_marks(copy, original, change)
    copy_lead, copy_trail = _punctuation_around(copy)
    original_lead, original_trail = _punctuation_around(original)
    lead: Final = copy_lead if change.startswith(original_lead) or not original_lead.endswith(copy_lead) else ""
    trail: Final = copy_trail if change.endswith(original_trail) or not original_trail.startswith(copy_trail) else ""
    return lead + change.removeprefix(original_lead).removesuffix(original_trail) + trail


def _letters_and_digits(tokens: tuple[str, ...]) -> str:
    return "".join(filter(str.isalnum, "".join(tokens))).casefold()


def _spelled_alike(copies: tuple[str, ...], originals: tuple[str, ...]) -> bool:
    return _letters_and_digits(copies) == _letters_and_digits(originals)


def _letter_spans(tokens: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    ends: Final = tuple(accumulate(len(_letters_and_digits((token,))) for token in tokens))
    return tuple(zip((0, *ends[:-1]), ends))


def _first_overlapping(
    spans: tuple[tuple[int, int], ...], span_ends: tuple[int, ...], start: int, end: int
) -> int | None:
    index: Final = bisect_right(span_ends, start)
    return index if index < len(spans) and spans[index][0] < end else None


def _touching(start: int, end: int) -> tuple[int, int]:
    return (start - 1, end + 1) if start == end else (start, end)


def _holds(letters: str, runs: frozenset[str], masked_word: str) -> bool:
    if masked_word.isascii() and len(masked_word) < _SHORTEST_INNER_MASK:
        return masked_word in runs
    return masked_word in letters


def _held_count(tokens: tuple[str, ...], masked_word: str) -> int:
    if masked_word.isascii() and len(masked_word) < _SHORTEST_INNER_MASK:
        return _ALNUM_RUN.findall(" ".join(tokens).casefold()).count(masked_word)
    return _letters_and_digits(tokens).count(masked_word)


def _unkept(copies: tuple[str, ...], originals: tuple[str, ...], masked: frozenset[str]) -> frozenset[str]:
    return frozenset(word for word in masked if _held_count(copies, word) > _held_count(originals, word))


def _unmasked(copy: str, masked: frozenset[str]) -> str:
    letters: Final = _letters_and_digits((copy,))
    runs: Final = frozenset(_ALNUM_RUN.findall(copy.casefold()))
    return "" if any(_holds(letters, runs, word) for word in masked) else copy


def _resplit_copy(copy: str, owned: str | None, overlaps_change: bool, exposed: frozenset[str]) -> str | None:
    if owned is not None:
        return owned
    if overlaps_change:
        return ""
    return copy if _unmasked(copy, exposed) else None


def _cuts_a_token(span: tuple[int, int], boundaries: frozenset[int]) -> bool:
    start, end = span
    return start not in boundaries or end not in boundaries


def _claimed_pieces(
    copies: tuple[str, ...],
    claims: tuple[tuple[tuple[int, int], str], ...],
    boundaries: frozenset[int],
    masked: frozenset[str],
) -> tuple[str | None, ...]:
    claimed_spans: Final = tuple(span for span, _ in claims)
    claimed_ends: Final = tuple(end for _, end in claimed_spans)
    letter_spans: Final = _letter_spans(copies)
    copy_spans: Final = tuple(_touching(*span) for span in letter_spans)
    copy_ends: Final = tuple(end for _, end in copy_spans)
    owners: Final = tuple(_first_overlapping(copy_spans, copy_ends, *_touching(*span)) for span in claimed_spans)
    owned: Final = MappingProxyType(
        {
            owner: _joined(tuple(filter(None, (change for _, (_, change) in group))))
            for owner, group in groupby(zip(owners, claims), key=lambda pair: pair[0])
        }
    )
    return tuple(
        _resplit_copy(
            copy,
            owned.get(index),
            _first_overlapping(claimed_spans, claimed_ends, *span) is not None,
            masked if _cuts_a_token(letters, boundaries) else frozenset(),
        )
        for index, (copy, span, letters) in enumerate(zip(copies, copy_spans, letter_spans))
    )


def _punctuated_only(original: str, change: str) -> bool:
    letters: Final = "".join(filter(str.isalnum, original))
    return original == change or (bool(letters) and letters == "".join(filter(str.isalnum, change)))


def _adds_symbols(pieces: tuple[str, ...], changes: tuple[str, ...]) -> bool:
    joined_pieces: Final = "".join(pieces)
    joined_changes: Final = "".join(changes)
    return any(
        joined_pieces.count(character) > joined_changes.count(character)
        for character in frozenset(joined_pieces)
        if not (character.isalnum() or character.isspace())
    )


def _repunctuated_pieces(
    copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...]
) -> tuple[str, ...]:
    worded: Final = tuple(
        (span, _edges(original, change))
        for span, original, change in zip(_letter_spans(originals), originals, changes)
        if span[0] < span[1]
    )
    leads: Final = MappingProxyType({start: lead for (start, _), (lead, _) in worded})
    trails: Final = MappingProxyType({end: trail for (_, end), (_, trail) in worded})
    return tuple(
        _with_edges(copy, leads.get(start, ("", "")), trails.get(end, ("", ""))) if start < end else copy
        for copy, (start, end) in zip(copies, _letter_spans(copies))
    )


def _repunctuated_span(
    copies: tuple[str, ...],
    originals: tuple[str, ...],
    changes: tuple[str, ...],
    boundaries: frozenset[int],
    masked: frozenset[str],
) -> tuple[str, ...] | None:
    if not all(map(_punctuated_only, originals, changes)):
        return None
    if None in _claimed_pieces(copies, (), boundaries, masked):
        return None
    pieces: Final = _repunctuated_pieces(copies, originals, changes)
    return None if _adds_symbols(pieces, changes) else pieces


def _resplit_span(
    copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...], masked: frozenset[str]
) -> tuple[str, ...]:
    original_spans: Final = _letter_spans(originals)
    claims: Final = tuple(zip(original_spans, changes))
    changed: Final = tuple(claim for claim, original in zip(claims, originals) if original != claim[1])
    if changed and not _letters_and_digits(copies):
        return tuple("" for _ in copies)
    boundaries: Final = frozenset((0, *(end for _, end in original_spans)))
    repunctuated: Final = _repunctuated_span(copies, originals, changes, boundaries, masked)
    if repunctuated is not None:
        return repunctuated
    resplit: Final = _claimed_pieces(copies, changed, boundaries, masked)
    keeps_every_word: Final = None not in resplit and _letters_and_digits(
        tuple(filter(None, resplit))
    ) == _letters_and_digits(changes)
    pieces: Final = resplit if keeps_every_word else _claimed_pieces(copies, claims, boundaries, masked)
    return tuple(piece or "" for piece in pieces)


def _glues_a_symbol(copy: str, original: str, symbols: frozenset[str]) -> bool:
    return any(copy.count(symbol) > original.count(symbol) for symbol in symbols)


def _symbol_run(originals: tuple[str, ...], changes: tuple[str, ...], indexes: range) -> tuple[tuple[str, str], ...]:
    return tuple(
        takewhile(
            lambda pair: not _letters_and_digits((pair[0],)), ((originals[index], changes[index]) for index in indexes)
        )
    )


def _glue_change(originals: tuple[str, ...], changes: tuple[str, ...], indexes: range, glue: str) -> str | None:
    run: Final = _symbol_run(originals, changes, indexes[: len(glue)])
    widths: Final = tuple(accumulate(len(original) for original, _ in run))
    if len(glue) not in widths:
        return None
    taken: Final = run[: widths.index(len(glue)) + 1][:: indexes.step]
    return "".join(change for _, change in taken) if "".join(original for original, _ in taken) == glue else None


def _symbol_glue(glue: str, glue_change: str | None, symbol_characters: frozenset[str], rewritten: bool) -> str:
    if glue_change is not None:
        return glue_change
    if rewritten:
        return ""
    return "".join(character for character in glue if character not in symbol_characters)


def _glue_around(
    originals: tuple[str, ...], changes: tuple[str, ...], index: int
) -> tuple[Callable[[str], str | None], Callable[[str], str | None]]:
    return (
        partial(_glue_change, originals, changes, range(index - 1, -1, -1)),
        partial(_glue_change, originals, changes, range(index + 1, len(originals))),
    )


def _previous_changes(originals: tuple[str, ...], changes: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    kept: Final = accumulate(zip(originals, changes), lambda last, pair: pair if pair[1] else last, initial=("", ""))
    return tuple(islice(kept, len(originals)))


def _reglued(
    copy: str,
    original: str,
    change: str,
    glue: tuple[Callable[[str], str | None], Callable[[str], str | None]],
    previous: tuple[str, str],
    symbols: frozenset[str],
) -> str | None:
    copy_lead, copy_trail = _punctuation_around(copy)
    (original_lead, change_lead), (original_trail, change_trail) = _edges(original, change)
    if not (copy_lead.endswith(original_lead) and copy_trail.startswith(original_trail)):
        return None if _glues_a_symbol(copy, original, symbols) else _carried_token(copy, original, change)
    before, after = glue
    lead_glue: Final = copy_lead.removesuffix(original_lead)
    trail_glue: Final = copy_trail.removeprefix(original_trail)
    symbol_characters: Final = frozenset("".join(symbols))
    carried: Final = _carried_token(copy[len(lead_glue) : len(copy) - len(trail_glue)], original, change)
    repunctuated: Final = not _changed(original, change)
    previous_original, previous_change = (original, carried) if carried else previous
    lead_written: Final = (repunctuated and change_lead != original_lead) or (
        carried.startswith(lead_glue) and not original.startswith(lead_glue)
    )
    trail_written: Final = (repunctuated and change_trail != original_trail) or (
        previous_change.endswith(trail_glue) and not previous_original.endswith(trail_glue)
    )
    return (
        _symbol_glue(lead_glue, before(lead_glue), symbol_characters, lead_written)
        + carried
        + _symbol_glue(trail_glue, after(trail_glue), symbol_characters, trail_written)
    )


def _carried_word(
    copy: str,
    originals: tuple[str, ...],
    changes: tuple[str, ...],
    index: int,
    symbols: frozenset[str],
    previous: tuple[str, str],
) -> str:
    return (
        _reglued(copy, originals[index], changes[index], _glue_around(originals, changes, index), previous, symbols)
        or ""
    )


def _masks_per_piece(copies: tuple[str, ...], change: str) -> tuple[str, ...] | None:
    bare: Final = change.rstrip(_WORD_END_MARKS)
    masks: Final = tuple(chain.from_iterable(map(_GLUED_MASK.findall, _bare_mask_runs(bare))))
    if len(copies) < 2 or len(masks) < 2 or not all(map(_holds_letters, copies)):
        return None
    used: Final = min(len(masks), len(copies))
    pieces: Final = (*masks[: used - 1], _glued_masks(" ".join(masks[used - 1 :])), *("" for _ in copies[used:]))
    return (*pieces[:-1], pieces[-1] + change[len(bare) :])


def _carried_span(
    copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...], masked: frozenset[str]
) -> tuple[str, ...]:
    per_piece: Final = _masks_per_piece(copies, changes[0]) if len(originals) == 1 else None
    if per_piece is not None:
        return per_piece
    if _spelled_alike(copies, originals):
        return _resplit_span(copies, originals, changes, masked)
    if originals == changes:
        unkept: Final = _unkept(copies, originals, masked)
        return tuple(_unmasked(copy, unkept) for copy in copies)
    return _merged_into_first(copies, tuple(change for change in changes if change))


def _anchored_opcodes(
    copies: tuple[str, ...], originals: tuple[str, ...], copy_offset: int, original_offset: int, depth: int
) -> Iterator[tuple[str, int, int, int, int]]:
    anchor: Final = _long_anchor(copies, originals) if depth < DEFAULT_MAX_RECURSE_DEPTH else None
    if anchor is None:
        return (
            (tag, i1 + copy_offset, i2 + copy_offset, j1 + original_offset, j2 + original_offset)
            for tag, i1, i2, j1, j2 in SequenceMatcher(None, copies, originals).get_opcodes()
        )
    copy_index, original_index, width = anchor
    before: Final = _common_prefix_length(copies[:copy_index][::-1], originals[:original_index][::-1])
    after: Final = _common_prefix_length(copies[copy_index + width :], originals[original_index + width :])
    copy_start, copy_end = copy_index - before, copy_index + width + after
    original_start, original_end = original_index - before, original_index + width + after
    return chain(
        _anchored_opcodes(copies[:copy_start], originals[:original_start], copy_offset, original_offset, depth + 1),
        (
            (
                "equal",
                copy_offset + copy_start,
                copy_offset + copy_end,
                original_offset + original_start,
                original_offset + original_end,
            ),
        ),
        _anchored_opcodes(
            copies[copy_end:],
            originals[original_end:],
            copy_offset + copy_end,
            original_offset + original_end,
            depth + 1,
        ),
    )


def _chunk_ranges(ends: tuple[int, ...], shared: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    chunk_ids: Final = tuple(bisect_left(shared, end) for end in ends)
    starts: Final = tuple(
        index for index, (previous, current) in enumerate(pairwise((-1, *chunk_ids))) if previous != current
    )
    return tuple(zip(starts, (*starts[1:], len(chunk_ids))))


def _chunk_opcodes(
    copies: tuple[str, ...], originals: tuple[str, ...], copy_range: tuple[int, int], original_range: tuple[int, int]
) -> Iterator[tuple[str, int, int, int, int]]:
    i1, i2 = copy_range
    j1, j2 = original_range
    if copies[i1:i2] == originals[j1:j2]:
        return iter((("equal", i1, i2, j1, j2),))
    return (
        (tag, a1 + i1, a2 + i1, b1 + j1, b2 + j1)
        for tag, a1, a2, b1, b2 in SequenceMatcher(None, copies[i1:i2], originals[j1:j2]).get_opcodes()
    )


def _letter_opcodes(
    copies: tuple[str, ...],
    originals: tuple[str, ...],
    normalized_copies: tuple[str, ...],
    normalized_originals: tuple[str, ...],
) -> Iterator[tuple[str, int, int, int, int]]:
    copy_ends: Final = tuple(end for _, end in _letter_spans(copies))
    original_ends: Final = tuple(end for _, end in _letter_spans(originals))
    shared: Final = tuple(sorted(frozenset(copy_ends) & frozenset(original_ends)))
    return chain.from_iterable(
        _chunk_opcodes(normalized_copies, normalized_originals, copy_range, original_range)
        for copy_range, original_range in zip(_chunk_ranges(copy_ends, shared), _chunk_ranges(original_ends, shared))
    )


def _copy_opcodes(copies: tuple[str, ...], originals: tuple[str, ...]) -> Iterator[tuple[str, int, int, int, int]]:
    normalized_copies: Final = _normalized(copies)
    normalized_originals: Final = _normalized(originals)
    if normalized_copies == normalized_originals:
        return iter((("equal", 0, len(copies), 0, len(originals)),))
    if _spelled_alike(copies, originals):
        return _letter_opcodes(copies, originals, normalized_copies, normalized_originals)
    return _anchored_opcodes(normalized_copies, normalized_originals, 0, 0, 0)


def _unchanged_punctuation(originals: tuple[str, ...], changes: tuple[str, ...], index: int) -> Iterator[str]:
    if 0 < index <= len(originals) and originals[index - 1] == changes[index - 1]:
        yield _punctuation_around(originals[index - 1])[1]
    if index < len(originals) and originals[index] == changes[index]:
        yield _punctuation_around(originals[index])[0]


def _hides(original: str, change: str, symbols_only: bool) -> bool:
    return original != change if symbols_only else _changed(original, change)


def _exposes_a_change(
    copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...], index: int
) -> bool:
    copied: Final = "".join(copies)
    symbols_only: Final = not _letters_and_digits(copies)
    if symbols_only and any(copied in punctuation for punctuation in _unchanged_punctuation(originals, changes, index)):
        return False
    return any(
        _hides(originals[i], changes[i], symbols_only) and copied not in changes[i]
        for i in (index - 1, index)
        if 0 <= i < len(originals)
    )


def _carried_opcode(
    copies: tuple[str, ...],
    originals: tuple[str, ...],
    changes: tuple[str, ...],
    masked: frozenset[str],
    symbols: frozenset[str],
    previous_changes: tuple[tuple[str, str], ...],
    opcode: tuple[str, int, int, int, int],
) -> tuple[str, ...]:
    tag, i1, i2, j1, j2 = opcode
    if j1 == j2 and _exposes_a_change(copies[i1:i2], originals, changes, j1):
        return tuple("" for _ in copies[i1:i2])
    if tag != "equal":
        return _carried_span(copies[i1:i2], originals[j1:j2], changes[j1:j2], masked)
    return tuple(
        _carried_word(copy, originals, changes, index, symbols, previous_changes[index])
        for index, copy in enumerate(copies[i1:i2], j1)
    )


def _character_changes(original: str, change: str) -> tuple[str, ...]:
    if len(change) == len(original):
        return tuple(change)
    return (change, *("" for _ in original[1:]))


def _split_changes(
    copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...]
) -> tuple[tuple[str, str], ...]:
    boundaries: Final = frozenset(accumulate(map(len, copies)))
    ends: Final = accumulate(map(len, originals))
    return tuple(
        (original, change)
        for original, change, end in zip(originals, changes, ends)
        if original != change and not boundaries.isdisjoint(range(end - len(original) + 1, end))
    )


def _swaps_split_characters(copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...]) -> bool:
    if "".join(copies) != "".join(originals):
        return False
    split: Final = _split_changes(copies, originals, changes)
    return bool(split) and all(len(original) == len(change) for original, change in split)


def _respaced_text(copy: str, originals: tuple[str, ...], changes: tuple[str, ...]) -> str:
    characters: Final = chain.from_iterable(map(_character_changes, originals, changes))
    return re.sub(r"\S", lambda _: next(characters), copy)


def _carried_text(copy: str, originals: tuple[str, ...], changes: tuple[str, ...]) -> str:
    copies: Final = _tokens(copy)
    if _swaps_split_characters(copies, originals, changes):
        return _respaced_text(copy, originals, changes)
    masked: Final = frozenset(
        filter(
            None,
            (
                _letters_and_digits((original,))
                for original, change in zip(originals, changes)
                if _changed(original, change)
            ),
        )
    )
    symbols: Final = frozenset(
        original
        for original, change in zip(originals, changes)
        if _changed(original, change) and not _letters_and_digits((original,))
    )
    previous_changes: Final = _previous_changes(originals, changes)
    carried: Final = chain.from_iterable(
        _carried_opcode(copies, originals, changes, masked, symbols, previous_changes, opcode)
        for opcode in _copy_opcodes(copies, originals)
    )
    return _with_tokens(copy, iter(carried))


def _keeps_most(originals: tuple[str, ...], placed: tuple[str, ...], returned: tuple[str, ...]) -> bool:
    kept: Final = sum(original == change for original, change in zip(_normalized(originals), _normalized(placed)))
    return 2 * kept >= min(len(originals), len(returned))


def _mostly_kept(originals: tuple[str, ...], changes: tuple[str, ...], returned: tuple[str, ...]) -> bool:
    return _keeps_most(originals, changes, returned) or _keeps_most(
        originals, _aligned_texts(originals, returned, keep_added=False), returned
    )


def _places_every_word(originals: tuple[str, ...], returned: tuple[str, ...]) -> bool:
    placed: Final = _aligned_texts(originals, returned, keep_added=False)
    return _letters_and_digits(placed) == _letters_and_digits(returned)


def _runs_and_marks(text: str) -> Mapping[str, int]:
    return Counter(chain.from_iterable(map(_ALNUM_RUN_OR_MARK.findall, _tokens(text.translate(_ASCII_ENDS)))))


def _overlaps(sent: tuple[Mapping[str, int], ...], returned: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(_shared(counts, returned) for counts in sent)


def _space_before(gap: str) -> str:
    last: Final = gap.rstrip(_OPENING_BRACKETS)[-1:]
    return last if last.isspace() else ""


def _spaced_units(text: str) -> Mapping[str, int]:
    units: Final = tuple(_SPACED_UNIT.finditer(text))
    ends: Final = (0, *(unit.end() for unit in units))
    return Counter(f"{_space_before(text[end : unit.start()])}{unit.group()}" for end, unit in zip(ends, units))


def _pieces(text: str) -> Mapping[str, int]:
    return Counter(text.split(" "))


def _best_shared(counts: Callable[[str], Mapping[str, int]], text: str, replies: tuple[str, ...]) -> int:
    return max(_shared(counts(text), counts(reply)) for reply in replies)


def _source_index(sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]) -> int:
    if len(returned_texts) != 1:
        return 0
    returned: Final = _tokens(returned_texts[0])
    run_overlaps: Final = _overlaps(tuple(map(_runs_and_marks, sent_texts)), _runs_and_marks(returned_texts[0]))
    sent_tokens: Final = tuple(Counter(_tokens(text)) for text in sent_texts)
    token_overlaps: Final = _overlaps(sent_tokens, Counter(returned))
    readings: Final = (
        (
            returned_texts[0].replace("\n", " "),
            _LINE_BREAK_BY_UNSPACED.sub("", returned_texts[0]).replace("\n", " "),
        ),
        *((returned_texts[0],),) * (len(sent_texts) - 1),
    )
    piece_overlaps: Final = tuple(_best_shared(_pieces, text, replies) for text, replies in zip(sent_texts, readings))
    spacing: Final = tuple(_best_shared(_spaced_units, text, replies) for text, replies in zip(sent_texts, readings))
    best: Final = max(
        range(len(sent_texts)),
        key=lambda index: (run_overlaps[index], spacing[index], token_overlaps[index], piece_overlaps[index]),
    )
    if best == 0 or not token_overlaps[best] or token_overlaps[best] < _SOURCE_AGREEMENT * sent_tokens[best].total():
        return 0
    return best if _places_every_word(_tokens(sent_texts[best]), returned) else 0


def _shared(first: Mapping[str, int], second: Mapping[str, int]) -> int:
    return sum(min(count, second.get(token, 0)) for token, count in first.items())


def _resembles(first: Mapping[str, int], second: Mapping[str, int], masks: int = 0) -> bool:
    return 0 < 2 * (_shared(first, second) + masks) >= min(sum(first.values()), sum(second.values()))


def _copies(text: Mapping[str, int], copy: Mapping[str, int]) -> bool:
    return _resembles(text, copy, copy.get(_MASK_TOKEN, 0))


def _fits(
    sent: tuple[Mapping[str, int], ...], window: tuple[Mapping[str, int], ...], extra: tuple[Mapping[str, int], ...]
) -> bool:
    if not all(map(_copies, sent, window)):
        return False
    uncopied: Final = sum((Counter(text) - Counter(copy) for text, copy in zip(sent, window)), Counter[str]())
    return not any(_resembles(piece, uncopied) for piece in extra)


def _closely_copies(text: Mapping[str, int], copy: Mapping[str, int]) -> bool:
    return 2 * (_shared(text, copy) + copy.get(_MASK_TOKEN, 0)) >= max(sum(text.values()), sum(copy.values()))


def _keeps_edges(text: str, copy: str) -> bool:
    closing: Final = text.rstrip()[-1:]
    return text[:1].isspace() == copy[:1].isspace() and (closing.isalnum() or copy.rstrip().endswith(closing))


def _echoes(sent_texts: tuple[str, ...], window: tuple[str, ...]) -> bool:
    return all(map(_keeps_edges, sent_texts, window)) and all(
        map(_closely_copies, map(_masked_counts, sent_texts), map(_masked_counts, window))
    )


def _edge_windows(texts: tuple[str, ...], size: int) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    return tuple(
        (texts[start : start + size], texts[:start] + texts[start + size :]) for start in (0, len(texts) - size)
    )


def _echo_windows(
    sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]
) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    size: Final = len(sent_texts)
    if size < 2 or len(returned_texts) < 2 * size:
        return ()
    echo: Final = next(
        (
            start
            for start in range(len(returned_texts) - size + 1)
            if returned_texts[start : start + size] == sent_texts
        ),
        None,
    )
    return () if echo is None else _edge_windows(returned_texts[:echo] + returned_texts[echo + size :], size)


def _fits_texts(sent: tuple[Mapping[str, int], ...], window: tuple[str, ...], extra: tuple[str, ...]) -> bool:
    return _fits(sent, tuple(map(_masked_counts, window)), tuple(map(_masked_counts, extra)))


def _masked_counts(text: str) -> Mapping[str, int]:
    return Counter(_normalized(_tokens(_INNERMOST_BRACKETED.sub(_MASK_TOKEN, text))))


def _verbatim_changes(sent_texts: tuple[str, ...], window: tuple[str, ...]) -> int:
    return sum((Counter(_tokens(text)) - Counter(_tokens(copy))).total() for text, copy in zip(sent_texts, window))


def _masks(window: tuple[Mapping[str, int], ...]) -> int:
    return sum(copy.get(_MASK_TOKEN, 0) for copy in window)


def _symbols(text: str) -> Iterator[str]:
    return (char for char in text if not (char.isalnum() or char.isspace()))


def _layout_change(text: str, copy: str) -> int:
    sent, copied = Counter(_symbols(text)), Counter(_symbols(copy))
    moved_space: Final = text[:1].isspace() != copy[:1].isspace()
    return moved_space + (sent - copied).total() + (copied - sent).total()


def _layout_changes(sent_texts: tuple[str, ...], window: tuple[str, ...]) -> int:
    return sum(map(_layout_change, sent_texts, window))


def _windowed_texts(sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]) -> tuple[str, ...] | None:
    sent: Final = tuple(map(_masked_counts, sent_texts))
    fitting: Final = (
        *(
            window
            for window, extra in _edge_windows(returned_texts, len(sent_texts))
            if _fits_texts(sent, window, extra)
        ),
        *(
            window
            for window, extra in _echo_windows(sent_texts, returned_texts)
            if _echoes(sent_texts, window) and _fits_texts(sent, window, extra)
        ),
    )
    return min(
        fitting,
        key=lambda window: (
            -_masks(tuple(map(_masked_counts, window))),
            _verbatim_changes(sent_texts, window),
            _layout_changes(sent_texts, window),
        ),
        default=None,
    )


def _written_indexes(returned_texts: tuple[str, ...], source: int) -> range:
    return range(source, source + 1) if source else range(len(returned_texts))


def _bare_mask_runs(text: str) -> tuple[str, ...]:
    units: Final = tuple(text.split())
    bare: Final = (*units[:-1], units[-1].rstrip(_WORD_END_MARKS)) if units else ()
    return units if all(map(_MASK_RUN.fullmatch, bare)) else ()


def _mask_joint(left: str, right: str) -> str:
    return " " if left.endswith("*") and right.startswith("*") else ""


def _glued_masks(change: str) -> str:
    runs: Final = _bare_mask_runs(change)
    return "".join(_mask_joint(left, right) + right for left, right in pairwise(("", *runs))) or change


def _respaced_masks(original: str, text: str, spacing: _ReplySpacing) -> str:
    bare: Final = text.rstrip(_WORD_END_MARKS)
    spoken: Final = original.strip().rstrip(_WORD_END_MARKS)
    glued_to_marks: Final = _holds_letters(spoken) and _JOINED_LETTERS.fullmatch(spoken) is None
    if glued_to_marks or not _MASK_RUN.fullmatch(bare):
        return text
    masks: Final = tuple(_GLUED_MASK.findall(bare))
    gaps: Final = tuple(spacing.mask_gaps.get(pair, "") for pair in pairwise(masks))
    return "".join(chain.from_iterable(zip(masks, (*gaps, "")))) + text[len(bare) :]


def _applied_texts(
    sent_texts: tuple[str, ...], returned_texts: tuple[str, ...], source: int, word_list: int | None
) -> tuple[str, ...]:
    if returned_texts == sent_texts[: len(returned_texts)]:
        return sent_texts
    if len(returned_texts) == len(sent_texts):
        return returned_texts
    if len(returned_texts) > len(sent_texts):
        windowed: Final = _windowed_texts(sent_texts, returned_texts)
        return _aligned_texts(sent_texts, returned_texts, keep_added=False) if windowed is None else windowed
    originals: Final = _tokens(sent_texts[source])
    returned: Final = _tokens(returned_texts[0])
    changes: Final = _aligned_texts(originals, returned)
    written: Final = _written_indexes(returned_texts, source)
    kept: Final = _mostly_kept(originals, changes, returned)
    word_changes: Final = tuple(map(_glued_masks, changes))
    return tuple(
        returned_texts[index - written.start]
        if index in written
        else (_carried_text(copy, originals, word_changes if index == word_list else changes) if kept else "")
        for index, copy in enumerate(sent_texts)
    )


def _entry_line_spans(texts: tuple[str, ...], separator: str) -> tuple[tuple[int, int], ...]:
    ends: Final = tuple(accumulate(text.count(separator) + 1 for text in texts))
    return tuple(zip((0, *ends[:-1]), ends))


def _lines_lost(texts: tuple[str, ...], joined: str, separator: str) -> bool:
    return separator == _LINE_SEPARATOR and joined.count(separator) != separator.join(texts).count(separator)


def _token_changes(spoken: str, joined: str) -> tuple[str, ...] | None:
    originals: Final = _tokens(spoken)
    returned: Final = _tokens(joined)
    changes: Final = _aligned_texts(originals, returned)
    return changes if _mostly_kept(originals, changes, returned) else None


def _line_tokens(spoken: str, joined: str) -> tuple[str, ...]:
    changes: Final = _token_changes(spoken, joined)
    return _merged_into_first(_tokens(spoken), _tokens(joined)) if changes is None else changes


def _aligned_words(spoken: str, joined: str, separator: str) -> tuple[str, ...] | None:
    words: Final = tuple(spoken.split(separator))
    pieces: Final = tuple(joined.split(separator))
    changes: Final = _aligned_texts(words, pieces)
    if len(pieces) == len(words) or not frozenset(words).isdisjoint(pieces):
        return changes
    return None if _token_changes(spoken, joined) is None else changes


def _regrouped_entry_texts(texts: tuple[str, ...], joined: str, separator: str) -> Iterator[str]:
    spoken: Final = separator.join(texts)
    if _lines_lost(texts, joined, separator):
        tokens: Final = iter(_line_tokens(spoken, joined))
        return (_with_tokens(text, tokens) for text in texts)
    aligned: Final = (
        tuple(joined.split(separator)) if separator == _LINE_SEPARATOR else _aligned_words(spoken, joined, separator)
    )
    if aligned is None:
        return iter(_merged_into_first(texts, (joined,)))
    return (separator.join(aligned[start:end]) for start, end in _entry_line_spans(texts, separator))


def _polished_text(response: "TranscriptionResponse") -> tuple[str, ...]:
    polished: Final = getattr(response, "polished_text", None)
    return (polished,) if isinstance(polished, str) else ()


def _rebuilt_space(original: str, match: re.Match[str]) -> str:
    opening: Final = match.string[match.start() - 1]
    kept: Final = any(original[own.start() - 1] == opening for own in _ONE_SIDED_OPENING_SPACE.finditer(original))
    return match.group() if kept or opening not in original else ""


def _snug_marks(text: str, spaces_fullwidth_ends: bool) -> str:
    snug: Final = _SPACE_BEFORE_MARK.sub("", text)
    return snug if spaces_fullwidth_ends else _SPACE_BEFORE_FULLWIDTH_END.sub("", snug)


def _spaced_before_letters(text: str, spaced_marks: frozenset[str]) -> str:
    return _MARK_BEFORE_LETTER.sub(
        lambda match: f"{match['mark']} " if match["mark"] in spaced_marks else match.group(), text
    )


def _spaced_ends(text: str, spaced_ends: frozenset[str]) -> str:
    return _END_AFTER_TEXT.sub(
        lambda match: f" {match['mark']}" if match["mark"] in spaced_ends else match.group(), text
    )


def _tidied(original: str, text: str, punctuated: bool, spacing: _ReplySpacing) -> str:
    if not original.strip():
        return text
    if text == original:
        return _spaced_ends(text, spacing.ends_spaced_after_text)
    collapsed: Final = _snug_marks(re.sub(" {2,}", " ", text), spacing.spaces_fullwidth_ends)
    unspaced: Final = _UNSPACED.search(original) and not _SPACE_BY_UNSPACED.search(original)
    spaced: Final = _SPACE_BY_UNSPACED.sub("", collapsed) if unspaced else collapsed
    opened: Final = _spaced_ends(
        _spaced_before_letters(
            _ONE_SIDED_OPENING_SPACE.sub(lambda match: _rebuilt_space(original, match), spaced),
            spacing.marks_spaced_before_letters,
        ),
        spacing.ends_spaced_after_text,
    )
    trimmed: Final = opened if original[-1].isspace() else opened.rstrip()
    if punctuated or original.rstrip()[-1] in _WORD_END_MARKS:
        return trimmed
    fullwidth_free: Final = frozenset(original).isdisjoint(_FULLWIDTH_ENDS)
    return trimmed.rstrip(_SENTENCE_ENDS + _FULLWIDTH_ENDS if fullwidth_free else _SENTENCE_ENDS) or trimmed


def _guardrailed_entry(entry: Mapping[str, object], key: str, guardrailed: Iterator[str]) -> Mapping[str, object]:
    original: Final = entry.get(key)
    return {**entry, key: next(guardrailed, original)} if isinstance(original, str) else entry


def _entry_replacements(
    texts: tuple[str, ...], joined: str, separator: str, derived: bool, spacing: _ReplySpacing
) -> Iterator[str]:
    replacements: Final = _regrouped_entry_texts(texts, joined, separator)
    if not derived and not _lines_lost(texts, joined, separator):
        return replacements
    punctuated: Final = not derived or any(text.rstrip().endswith(tuple(_SENTENCE_ENDS)) for text in texts)
    return (
        _respaced_masks(text, _tidied(text, replacement, punctuated, spacing), spacing)
        for text, replacement in zip(texts, replacements)
    )


def _guardrailed_entries(
    response: "TranscriptionResponse",
    field: str,
    key: str,
    separator: str,
    guardrailed: Iterator[tuple[str, bool]],
    spacing: _ReplySpacing,
) -> tuple[tuple[str, object], ...]:
    texts: Final = _field_texts(response, field, key)
    applied: Final = next(guardrailed, None) if texts else None
    if applied is None:
        return ()
    joined, derived = applied
    entry_spacing: Final = replace(spacing, ends_spaced_after_text=frozenset()) if field == "words" else spacing
    replacements: Final = _entry_replacements(texts, joined, separator, derived, entry_spacing)
    entries: Final = _transcript_entries(response, field)
    return ((field, [_guardrailed_entry(entry, key, replacements) for entry in entries]),)


def _guardrailed_text(original: str, guardrailed: Iterator[tuple[str, bool]], spacing: _ReplySpacing) -> str:
    text, derived = next(guardrailed, (original, False))
    return _tidied(original, text, False, spacing) if derived else text


def _guardrailed_fields(
    response: "TranscriptionResponse",
    original_text: str,
    guardrailed: Iterator[tuple[str, bool]],
    spacing: _ReplySpacing,
) -> tuple[tuple[str, object], ...]:
    polished: Final = _polished_text(response)
    text: Final = (("text", _guardrailed_text(original_text, guardrailed, spacing)),)
    polished_field: Final = (
        (("polished_text", _guardrailed_text(polished[0], guardrailed, spacing)),) if polished else ()
    )
    entry_fields: Final = tuple(
        chain.from_iterable(
            _guardrailed_entries(response, field, key, separator, guardrailed, spacing)
            for field, key, separator in _ENTRY_TEXT_KEYS
        )
    )
    return (*text, *polished_field, *entry_fields)


def _drops_only(copied: str, said: str) -> bool:
    bare: Final = said.strip(_WORD_END_MARKS)
    return copied in (said, said.lower(), bare, bare.lower())


def _says_the_same(copy: str, scanned: str) -> bool:
    """True when the copy only drops capitals or sentence marks, so a scan of it can find nothing new"""
    copied: Final = _tokens(copy)
    spoken: Final = _tokens(scanned)
    if not all(word.strip(_WORD_END_MARKS) for word in copied):
        return len(copied) == len(spoken) and all(word in (said, said.lower()) for word, said in zip(copied, spoken))
    worded: Final = tuple(said for said in spoken if said.strip(_WORD_END_MARKS))
    return len(copied) == len(worded) and all(map(_drops_only, copied, worded))


def _word_changes(sent: str, returned: str) -> tuple[tuple[str, str], ...]:
    originals: Final = _tokens(sent)
    changes: Final = _aligned_texts(originals, _tokens(returned), keep_added=False)
    return tuple((word, change) for word, change in zip(originals, changes) if word.strip(_WORD_END_MARKS))


def _hides_as_well(word: str, shown: str, other: str) -> bool:
    """True when the shown form of a word hides it, or the other form never did, or both are the same edit"""
    return _changed(word, shown) or shown.casefold() == other.casefold() or other.casefold() == word.casefold()


def _hides_all(sent: str, shown: str, other: str) -> bool:
    """True when every word of the sent copy that the other text hides is hidden in the shown text too"""
    return all(
        _hides_as_well(word, kept, mask)
        for (word, kept), (_, mask) in zip(_word_changes(sent, shown), _word_changes(sent, other), strict=True)
    )


def _hidden_by_either(word: str, kept: str, scanned: str, said: frozenset[str]) -> str:
    """One word as its own scan shows it, as the only edit made to it, or empty when the edits differ or may show a word"""
    edits: Final = {change for change in (kept, scanned) if _changed(word, change)}
    if not edits:
        return scanned
    edit: Final = next(iter(edits))
    plain: Final = len(edits) == 1 and len(_tokens(edit)) <= 1 and not said & frozenset(_normalized((edit,)))
    return edit if plain else ""


def _unplaced_repeats(said: tuple[str, ...], reply: str, aligned: tuple[str, ...]) -> frozenset[str]:
    """Words said more than once that a reply with a different word count hid somewhere, so which one it hid is a guess"""
    if len(_tokens(reply)) == len(said):
        return frozenset()
    times: Final = Counter(said)
    return frozenset(
        word for word, shown in zip(said, _normalized(aligned)) if times[word] > 1 and word and shown != word
    )


def _may_misplace(
    repeats: frozenset[str], originals: tuple[str, ...], shown: tuple[str, ...], other: tuple[str, ...]
) -> bool:
    """True when the reply still shows a repeated word that it hid somewhere and the other scan hid somewhere too"""
    said: Final = _normalized(originals)
    still_shown: Final = frozenset(
        word for word, original, kept in zip(said, originals, shown) if word in repeats and not _changed(original, kept)
    )
    return any(
        _changed(original, hidden) for word, original, hidden in zip(said, originals, other) if word in still_shown
    )


def _confirmed(sent: str, carried: str, own: str) -> str:
    """A copy in another form keeps what it carried unless its own scan hides more, and hides what either one hid"""
    originals: Final = _tokens(sent)
    kept: Final = _aligned_texts(originals, _tokens(carried), keep_added=False)
    scanned: Final = _aligned_texts(originals, _tokens(own), keep_added=False)
    said: Final = _normalized(originals)
    unplaced_kept: Final = _unplaced_repeats(said, carried, kept)
    unplaced_scanned: Final = _unplaced_repeats(said, own, scanned)
    if _hides_all(sent, carried, own):
        return _with_tokens(sent, iter(kept)) if _may_misplace(unplaced_kept, originals, kept, scanned) else carried
    if _hides_all(sent, own, carried):
        return _with_tokens(sent, iter(scanned)) if _may_misplace(unplaced_scanned, originals, scanned, kept) else own
    unplaced: Final = unplaced_kept | unplaced_scanned
    hidden: Final = partial(_hidden_by_either, said=frozenset(said))
    return _with_tokens(
        sent,
        (
            "" if word in unplaced and not _changed(original, shown) else shown
            for word, original, shown in zip(said, originals, map(hidden, originals, kept, scanned))
        ),
    )


def _refuses(error: Exception) -> bool:
    """True when the guardrail turned the text down, False when the scan itself broke or timed out"""
    if isinstance(error, (GuardrailRaisedException, ModifyResponseException, BlockedPiiEntityError)):
        return True
    status: Final = getattr(error, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 429)


async def _scanned_alone(
    scan: Callable[[tuple[str, ...]], Awaitable[tuple[str, ...]]], text: str, required: bool = False
) -> str | None:
    """What the guardrail shows for one copy, or None when the scan of a copy the reply can do without breaks"""
    try:
        replies: Final = await scan((text,))
    except Exception as error:
        if required or _refuses(error):
            raise
        verbose_proxy_logger.warning(
            "OpenAI Audio Transcription: guardrail failed on a transcript copy, returning it empty: %s",
            error,
        )
        return None
    return (await asyncio.to_thread(_applied_texts, (text,), replies, 0, None))[0]


def _carried_texts(
    response: "TranscriptionResponse", sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]
) -> tuple[tuple[str, ...], frozenset[int], frozenset[int]]:
    """The text for each copy, the copies the guardrail never saw as worded, and those it saw only in another form"""
    source: Final = _source_index(sent_texts, returned_texts)
    word_list: Final = len(sent_texts) - 1 if _field_texts(response, "words", "word") else None
    applied: Final = _applied_texts(sent_texts, returned_texts, source, word_list)
    if not 0 < len(returned_texts) < sum(map(bool, sent_texts)):
        return applied, frozenset(), frozenset()
    written: Final = _written_indexes(returned_texts, source)
    omitted: Final = frozenset(
        index
        for index, (sent, text) in enumerate(zip(sent_texts, applied))
        if index not in written and _holds_letters(text) and sent.strip() != sent_texts[source].strip()
    )
    reworded: Final = frozenset(index for index in omitted if not _says_the_same(sent_texts[index], sent_texts[source]))
    return applied, reworded, omitted - reworded


def _guardrailed_response_fields(
    response: "TranscriptionResponse",
    sent_texts: tuple[str, ...],
    returned_texts: tuple[str, ...],
    applied: tuple[str, ...],
) -> tuple[tuple[str, object], ...]:
    spacing: Final = _reply_spacing(sent_texts, returned_texts)
    if len(returned_texts) == sum(map(bool, sent_texts)) < len(sent_texts):
        filled: Final = iter(returned_texts)
        return _guardrailed_fields(
            response,
            sent_texts[0],
            ((next(filled) if text else text, False) for text in sent_texts),
            spacing,
        )
    written: Final = _written_indexes(returned_texts, _source_index(sent_texts, returned_texts))
    return _guardrailed_fields(
        response,
        sent_texts[0],
        ((text, index not in written) for index, text in enumerate(applied)),
        spacing,
    )


class OpenAIAudioTranscriptionHandler(BaseTranslation):
    """
    Handler for processing OpenAI audio transcription responses with guardrails.

    This class provides methods to:
    1. Process output transcription text (post-call hook)

    Note: Input processing is not applicable since the input is an audio file,
    not text. Only the transcribed text output is processed.
    """

    async def process_input_messages(
        self,
        data: Mapping[str, object],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        """
        Process input - not applicable for audio transcription.

        The input is an audio file, not text, so there's nothing to apply
        guardrails to. This method returns the data unchanged.

        Args:
            data: Request data dictionary containing audio file
            guardrail_to_apply: The guardrail instance (unused)

        Returns:
            Unmodified data (audio files don't need text guardrails)
        """
        verbose_proxy_logger.debug(
            "OpenAI Audio Transcription: Input processing not applicable (input is audio file, not text)"
        )
        return data

    async def process_output_response(
        self,
        response: "TranscriptionResponse",
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,
    ) -> "TranscriptionResponse":
        """
        Process output transcription by applying guardrails to transcribed text.

        Args:
            response: Transcription response object containing transcribed text
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata to pass to guardrails

        Returns:
            Modified response with guardrails applied to transcribed text
        """
        if not hasattr(response, "text") or response.text is None:
            verbose_proxy_logger.debug("OpenAI Audio Transcription: No text in response to process")
            return response

        if isinstance(response.text, str):
            original_text: Final = response.text
            # Use the real request_data if provided (proxy path), otherwise
            # create a standalone dict (SDK / direct-call path).
            if request_data is None:
                request_data = {"response": response}
            else:
                if "response" not in request_data:
                    request_data["response"] = response

            # Add user API key metadata with prefixed keys
            if "litellm_metadata" not in request_data:
                user_metadata: Final = self.transform_user_api_key_dict_to_metadata(user_api_key_dict)
                if user_metadata:
                    request_data["litellm_metadata"] = user_metadata

            sent_texts: Final = (original_text, *_polished_text(response), *_joined_entry_texts(response))
            guardrail_request: Final = request_data

            async def scan(texts: tuple[str, ...]) -> tuple[str, ...]:
                inputs: Final = GenericGuardrailAPIInputs(texts=list(texts))
                # Include model information from the response if available
                if hasattr(response, "model") and response.model:
                    inputs["model"] = response.model
                guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                    inputs=inputs,
                    request_data=guardrail_request,
                    input_type="response",
                    logging_obj=litellm_logging_obj,
                )
                return tuple(guardrailed_inputs.get("texts") or ())

            async def rescanned(index: int, text: str) -> str:
                return await _scanned_alone(scan, text, required=index == 0) or ""

            async def confirmed(index: int, carried_text: str) -> str:
                own: Final = await _scanned_alone(scan, sent_texts[index], required=index == 0)
                return "" if own is None else await asyncio.to_thread(_confirmed, sent_texts[index], carried_text, own)

            returned_texts: Final = await scan(sent_texts)
            carried, unscanned, reformed = await asyncio.to_thread(_carried_texts, response, sent_texts, returned_texts)
            applied: Final = tuple(
                [
                    await rescanned(index, text)
                    if index in unscanned
                    else await confirmed(index, text)
                    if index in reformed
                    else text
                    for index, text in enumerate(carried)
                ]
            )
            fields: Final = await asyncio.to_thread(
                _guardrailed_response_fields, response, sent_texts, returned_texts, applied
            )
            for field, value in fields:
                response[field] = value

            verbose_proxy_logger.debug(
                "OpenAI Audio Transcription: Applied guardrail to transcribed text. "
                "Original length: %d, New length: %d",
                len(original_text),
                len(response.text),
            )
        else:
            verbose_proxy_logger.debug(
                "OpenAI Audio Transcription: Unexpected text type: %s. Expected string.",
                type(response.text),
            )

        return response
