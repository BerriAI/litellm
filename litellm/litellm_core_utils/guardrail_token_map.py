from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Final, NamedTuple

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none

MAX_TOKEN_MAP_ENTRIES: Final = 1000
INVALID_TOKEN_MAP: Final = (
    f"the guardrail returned a token_map that does not map up to {MAX_TOKEN_MAP_ENTRIES} non-empty placeholder "
    "strings to string values, so the request was refused"
)
CONFLICTING_TOKEN_MAP: Final = (
    "the guardrail returned a token_map with a placeholder that this request already uses for a different value or "
    "that overlaps a placeholder of another guardrail, so the request was refused"
)
UNRESTORABLE_TOKEN_MAP: Final = (
    "the guardrail returned a token_map, which is only restored on proxy /chat/completions requests that run the "
    "guardrail in pre_call and post_call mode (not in a policy pipeline, with run_in_parallel or with "
    "scan_raw_request), use neither the legacy functions parameter nor custom tools, and set "
    "streaming_transform_mode: incremental_diff on the guardrail when they stream, so the request was refused"
)

_VALUES: Final = TypeAdapter(dict[Annotated[str, Field(min_length=1)], str], config=ConfigDict(strict=True))


@dataclass(frozen=True, slots=True, repr=False)
class _Lookup:
    values: Mapping[str, str]
    pattern: re.Pattern[str]
    ordered: tuple[str, ...]
    longest: int


@dataclass(frozen=True, slots=True, repr=False)
class TokenMap:
    values: Mapping[str, str]
    in_text: _Lookup
    in_json: _Lookup


def _lookup_of(values: Mapping[str, str]) -> _Lookup:
    longest_first: Final = sorted(values, key=len, reverse=True)
    return _Lookup(
        values=MappingProxyType(dict(values)),
        pattern=re.compile("|".join(map(re.escape, longest_first)) or "(?!)"),
        ordered=tuple(sorted(values)),
        longest=max(map(len, values), default=0),
    )


def _inside_json(text: str, *, ascii_only: bool) -> str:
    return json.dumps(text, ensure_ascii=ascii_only)[1:-1]


def token_map_of(values: Mapping[str, str]) -> TokenMap:
    escaped: Final = {placeholder: _inside_json(value, ascii_only=False) for placeholder, value in values.items()}
    in_json: Final = {
        **{_inside_json(placeholder, ascii_only=True): value for placeholder, value in escaped.items()},
        **{_inside_json(placeholder, ascii_only=False): value for placeholder, value in escaped.items()},
    }
    return TokenMap(values=MappingProxyType(dict(values)), in_text=_lookup_of(values), in_json=_lookup_of(in_json))


def _overlaps(placeholders: _Lookup, others: Iterable[str]) -> bool:
    found: Final = ((placeholders.pattern.search(other), other) for other in others)
    return any(match is not None and match.group() != other for match, other in found)


_DROPPED: Final = token_map_of({})


class RestoredText(NamedTuple):
    """``unsettled`` counts the trailing characters of ``text`` a later chunk of the same stream could still change."""

    text: str
    unsettled: int


def _could_grow_into_a_placeholder(ending: str, ordered: tuple[str, ...]) -> bool:
    following: Final = bisect_right(ordered, ending)
    return following < len(ordered) and ordered[following].startswith(ending)


def restored_text(text: str, token_map: TokenMap, *, as_json: bool = False) -> RestoredText:
    """``text`` with every placeholder replaced by its value, the longest placeholder winning where two start
    at the same place. With ``as_json`` both are read and written as the inside of a JSON string."""
    lookup: Final = token_map.in_json if as_json else token_map.in_text

    def value(match: re.Match[str]) -> str:
        return lookup.values[match.group()]

    window: Final = range(max(0, len(text) - lookup.longest + 1), len(text))
    growing: Final = next((at for at in window if _could_grow_into_a_placeholder(text[at:], lookup.ordered)), None)
    if growing is None:
        return RestoredText(lookup.pattern.sub(value, text), 0)
    matches: Final = lookup.pattern.finditer(text)
    cut: Final = next((match.start() for match in matches if match.start() < growing < match.end()), growing)
    ending: Final = lookup.pattern.sub(value, text[cut:])
    return RestoredText(lookup.pattern.sub(value, text[:cut]) + ending, len(ending))


class GuardrailTokenMaps:
    """One request's token maps by guardrail name, None for a guardrail that may still return one."""

    __slots__ = ("_maps",)

    def __init__(self) -> None:
        self._maps: Mapping[str | None, TokenMap | None] = MappingProxyType({})

    def __deepcopy__(self, memo: object) -> GuardrailTokenMaps:
        return self

    def open_slot(self, guardrail_name: str | None) -> None:
        self._maps = MappingProxyType({guardrail_name: None, **self._maps})

    def merged(self, guardrail_name: str | None, returned: object) -> TokenMap | str:
        """What to ``keep`` for this guardrail after it returned a token_map, or why the request has to be refused."""
        try:
            values: Final = _VALUES.validate_python(returned)
        except ValidationError:
            return INVALID_TOKEN_MAP
        if guardrail_name not in self._maps:
            return UNRESTORABLE_TOKEN_MAP if values else _DROPPED
        parked: Final = tuple(token_map for token_map in self._maps.values() if token_map is not None)
        known: Final = token_map_of(dict(chain.from_iterable(token_map.values.items() for token_map in parked)))
        added: Final = {placeholder: restored_text(value, known).text for placeholder, value in values.items()}
        if any(known.values.get(placeholder, value) != value for placeholder, value in added.items()):
            return CONFLICTING_TOKEN_MAP
        kept: Final = token_map_of({**(self._maps[guardrail_name] or _DROPPED).values, **added})
        if len(kept.values) > MAX_TOKEN_MAP_ENTRIES:
            return INVALID_TOKEN_MAP
        others: Final = tuple(held for name, held in self._maps.items() if held is not None and name != guardrail_name)
        if any(_overlaps(kept.in_text, other.values) or _overlaps(other.in_text, kept.values) for other in others):
            return CONFLICTING_TOKEN_MAP
        return kept

    def keep(self, guardrail_name: str | None, token_map: TokenMap) -> None:
        if guardrail_name in self._maps:
            self._maps = MappingProxyType({**self._maps, guardrail_name: token_map})

    def parked(self, guardrail_name: str | None) -> TokenMap | None:
        return self._maps.get(guardrail_name)

    def drop(self, guardrail_name: str | None = None) -> None:
        self._maps = MappingProxyType(
            {
                name: _DROPPED if token_map is not None and guardrail_name in (None, name) else token_map
                for name, token_map in self._maps.items()
            }
        )

    def restoring_guardrails(self) -> tuple[str | None, ...]:
        return tuple(name for name, token_map in self._maps.items() if token_map is not None)

    def restores_reply(self) -> bool:
        return bool(self.restoring_guardrails())


def token_maps_of(carrier: object) -> GuardrailTokenMaps:
    held: Final = attribute_or_none(carrier, "guardrail_token_maps")
    return held if isinstance(held, GuardrailTokenMaps) else GuardrailTokenMaps()


def loggable_reply(carrier: object, reply: object) -> object:
    return "<restored from a token_map, not logged>" if token_maps_of(carrier).restores_reply() else reply
