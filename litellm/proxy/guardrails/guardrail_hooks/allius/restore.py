"""Putting real values back into a reply, on the proxy.

Allius returns a map from each stand-in to the real value it replaced. The
reply is restored here from that map, so neither the reply nor the map goes
back to Allius.

Streamed replies are restored as they arrive. The framework emits each round's
restored text minus a trailing holdback and cannot take back what it emitted,
so ``restore`` withholds the tail of the text that a stand-in could still be
arriving in.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

_WORD: Final = re.compile(r"^[^\W\d_]+(?:['-][^\W\d_]+)*$")


@dataclass(frozen=True)
class Restored:
    text: str
    """The text with every complete stand-in put back."""
    holdback: int
    """How many trailing characters of ``text`` a longer stream could still change."""


def _same_case(like: str, real: str) -> str:
    if like == like.lower() and like != like.upper():
        return real.lower()
    if like == like.upper() and like != like.lower():
        return real.upper()
    return real


def _half_names(mapping: Mapping[str, str]) -> dict[str, str]:
    """A first or last name written alone, when the stand-in and the real value are both two-word names.

    A model told about "Sylvie Nakashima" often writes "Sylvie" on its own. A half that is the same in
    both names, that appears in any real name, or that two stand-ins share with different real halves,
    is left out, since replacing it could change text that was never a stand-in.
    """
    real_words: Final = {word for real in mapping.values() for word in real.lower().split()}
    halves: dict[str, str | None] = {}
    for stand_in, real in mapping.items():
        fake_parts = stand_in.split()
        real_parts = real.split()
        if len(fake_parts) != 2 or len(real_parts) != 2:
            continue
        if not all(_WORD.match(part) for part in (*fake_parts, *real_parts)):
            continue
        for fake_half, real_half in zip(fake_parts, real_parts):
            if fake_half == real_half or fake_half.lower() in real_words:
                continue
            seen = halves.get(fake_half, real_half)
            halves[fake_half] = real_half if seen == real_half else None
    return {half: real for half, real in halves.items() if real is not None}


@dataclass(frozen=True)
class _Table:
    whole: dict[str, str]
    """Stand-ins as written, all-lower and all-upper, to their real values."""
    halves: dict[str, str]
    """Name halves, replaced only as whole words."""
    pattern: re.Pattern[str] | None
    longest: int


def build_table(mapping: Mapping[str, str]) -> _Table:
    whole: Final[dict[str, str]] = {}
    for stand_in, real in mapping.items():
        if stand_in and stand_in != real:
            whole.setdefault(stand_in, real)
    for stand_in, real in list(whole.items()):
        whole.setdefault(stand_in.lower(), _same_case(stand_in.lower(), real))
        whole.setdefault(stand_in.upper(), _same_case(stand_in.upper(), real))
    halves: Final = {half: real for half, real in _half_names(mapping).items() if half not in whole}

    alternatives: Final = [(key, re.escape(key)) for key in whole] + [
        (key, rf"(?<![^\W_]){re.escape(key)}(?![^\W_])") for key in halves
    ]
    if not alternatives:
        return _Table(whole=whole, halves=halves, pattern=None, longest=0)
    # Longest first, so a full name wins over the half it starts with.
    alternatives.sort(key=lambda item: -len(item[0]))
    return _Table(
        whole=whole,
        halves=halves,
        pattern=re.compile("|".join(regex for _, regex in alternatives)),
        longest=max(len(key) for key, _ in alternatives),
    )


def _pending_from(text: str, table: _Table) -> int:
    """The earliest index from which the end of ``text`` could still become, or grow into, a stand-in."""
    keys: Final = (*table.whole, *table.halves)
    for start in range(max(0, len(text) - table.longest), len(text)):
        tail = text[start:]
        if any(key.startswith(tail) for key in keys):
            return start
    return len(text)


def restore(text: str, table: _Table) -> Restored:
    if table.pattern is None:
        return Restored(text=text, holdback=0)

    matches: Final = list(table.pattern.finditer(text))
    cut = _pending_from(text, table)
    # A match touching the end may still grow (a half name followed by more letters, a longer stand-in);
    # one that straddles the cut would be rewritten once the stream moves past it.
    for match in reversed(matches):
        if match.end() == len(text) or match.start() < cut < match.end():
            cut = min(cut, match.start())

    pieces: Final[list[str]] = []
    position = 0
    restored_cut = None
    for match in matches:
        if restored_cut is None and match.start() >= cut:
            restored_cut = sum(len(piece) for piece in pieces) + (cut - position)
        pieces.append(text[position : match.start()])
        key = match.group(0)
        pieces.append(table.whole.get(key) or table.halves[key])
        position = match.end()
    pieces.append(text[position:])
    restored: Final = "".join(pieces)
    if restored_cut is None:
        restored_cut = len(restored) - (len(text) - cut)
    return Restored(text=restored, holdback=len(restored) - restored_cut)
