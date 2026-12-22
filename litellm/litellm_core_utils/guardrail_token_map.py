"""The real values a guardrail swapped for placeholders in one request, kept on that request's own
logging object, and their return to the reply."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final, NamedTuple

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none

MAX_TOKEN_MAP_ENTRIES: Final = 1000

_TOKEN_MAP_VALUES: Final = TypeAdapter(
    Annotated[dict[Annotated[str, Field(min_length=1)], str], Field(max_length=MAX_TOKEN_MAP_ENTRIES)] | None,
    config=ConfigDict(strict=True),
)


def token_map_values(returned: object) -> Mapping[str, str] | None:
    """A guardrail's ``token_map`` answer, or None when it sent none. The error for a malformed one names no
    placeholder and no value, since either can be personal data."""
    try:
        return _TOKEN_MAP_VALUES.validate_python(returned)
    except ValidationError:
        raise ValueError(
            f"token_map must map up to {MAX_TOKEN_MAP_ENTRIES} non-empty placeholder strings to string values"
        ) from None


@dataclass(frozen=True, slots=True, repr=False)
class TokenMap:
    values: Mapping[str, str]
    json_values: Mapping[str, str]
    pattern: re.Pattern[str] | None
    ordered: tuple[str, ...]
    longest: int

    def __repr__(self) -> str:
        return f"TokenMap({len(self.values)} placeholders)"


def token_map_of(values: Mapping[str, str]) -> TokenMap:
    longest_first: Final = sorted(values, key=len, reverse=True)
    return TokenMap(
        values=MappingProxyType(dict(values)),
        json_values=MappingProxyType(
            {placeholder: json.dumps(value, ensure_ascii=False)[1:-1] for placeholder, value in values.items()}
        ),
        pattern=re.compile("|".join(map(re.escape, longest_first))) if longest_first else None,
        ordered=tuple(sorted(values)),
        longest=max(map(len, values), default=0),
    )


_DROPPED: Final = token_map_of({})


class RestoredText(NamedTuple):
    """``unsettled`` counts the trailing characters of ``text`` a later chunk of the same stream could still change."""

    text: str
    unsettled: int


def _could_grow_into_a_placeholder(ending: str, ordered: tuple[str, ...]) -> bool:
    following: Final = bisect_right(ordered, ending)
    return following < len(ordered) and ordered[following].startswith(ending)


def _first_unsettled(text: str, start: int, end: int, ordered: tuple[str, ...]) -> int | None:
    return next((at for at in range(start, end) if _could_grow_into_a_placeholder(text[at:], ordered)), None)


def _settled_length(text: str, token_map: TokenMap, pattern: re.Pattern[str]) -> int:
    """Where the text stops being final: the first place outside a finished placeholder from which the rest of
    the text could still grow into a longer one. A finished placeholder that a longer one starts with counts."""
    matches: Final = tuple(pattern.finditer(text))
    window: Final = max(0, len(text) - token_map.longest + 1)
    gap_starts: Final = (0, *(match.end() for match in matches))
    gap_ends: Final = (*(match.start() + 1 for match in matches), len(text))
    unsettled: Final = (
        _first_unsettled(text, max(start, window), end, token_map.ordered)
        for start, end in zip(gap_starts, gap_ends, strict=True)
    )
    return next((at for at in unsettled if at is not None), len(text))


def restored_text(text: str, token_map: TokenMap, *, as_json: bool = False) -> RestoredText:
    """``text`` with every placeholder replaced by its value, the longest placeholder winning where two start
    at the same place. With ``as_json`` each value is escaped for the inside of a JSON string."""
    pattern: Final = token_map.pattern
    if pattern is None:
        return RestoredText(text, 0)
    values: Final = token_map.json_values if as_json else token_map.values

    def value(match: re.Match[str]) -> str:
        return values[match.group()]

    settled: Final = _settled_length(text, token_map, pattern)
    ending: Final = pattern.sub(value, text[settled:])
    return RestoredText(pattern.sub(value, text[:settled]) + ending, len(ending))


class GuardrailTokenMaps:
    """One request's token maps by guardrail name. A name without a map yet marks a guardrail that may keep one."""

    __slots__ = ("_parked",)

    def __init__(self) -> None:
        self._parked: Mapping[str, TokenMap | None] = MappingProxyType({})

    def __repr__(self) -> str:
        return f"GuardrailTokenMaps({sorted(self._parked)})"

    def open_slot(self, guardrail_name: str) -> None:
        if guardrail_name not in self._parked:
            self._parked = MappingProxyType({**self._parked, guardrail_name: None})

    def park(self, guardrail_name: str, values: Mapping[str, str]) -> bool:
        if guardrail_name not in self._parked:
            return False
        parked: Final = self._parked[guardrail_name]
        merged: Final = token_map_of({**(parked.values if parked is not None else {}), **values})
        self._parked = MappingProxyType({**self._parked, guardrail_name: merged})
        return True

    def parked(self, guardrail_name: str) -> TokenMap | None:
        return self._parked.get(guardrail_name)

    def drop(self, guardrail_name: str | None) -> None:
        self._parked = MappingProxyType(
            {
                name: _DROPPED if parked is not None and guardrail_name in (None, name) else parked
                for name, parked in self._parked.items()
            }
        )

    def restores_reply(self) -> bool:
        return any(parked is not None for parked in self._parked.values())


def _token_maps(carrier: object) -> GuardrailTokenMaps | None:
    held: Final = attribute_or_none(carrier, "guardrail_token_maps")
    return held if isinstance(held, GuardrailTokenMaps) else None


def open_token_map_slot(carrier: object, guardrail_name: str | None) -> None:
    """Let this guardrail keep a token_map for the request. Without a slot a token_map is refused."""
    token_maps: Final = _token_maps(carrier)
    if token_maps is not None:
        token_maps.open_slot(guardrail_name or "")


def park_token_map(carrier: object, guardrail_name: str | None, values: Mapping[str, str]) -> bool:
    """Keep ``values`` for the request, added to what the same guardrail already returned for it.
    False when the request has no slot for this guardrail."""
    token_maps: Final = _token_maps(carrier)
    return token_maps is not None and token_maps.park(guardrail_name or "", values)


def parked_token_map(carrier: object, guardrail_name: str | None) -> TokenMap | None:
    token_maps: Final = _token_maps(carrier)
    return None if token_maps is None else token_maps.parked(guardrail_name or "")


def drop_token_maps(carrier: object, guardrail_name: str | None = None) -> None:
    """Forget the real values, for one guardrail or for all of them. The request stays marked as restored."""
    token_maps: Final = _token_maps(carrier)
    if token_maps is not None:
        token_maps.drop(guardrail_name)


def restores_reply_locally(carrier: object) -> bool:
    """Whether a guardrail returned a token_map for this request, so its logs keep the placeholders."""
    token_maps: Final = _token_maps(carrier)
    return token_maps is not None and token_maps.restores_reply()
