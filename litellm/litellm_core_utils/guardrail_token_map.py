"""The real values a guardrail swapped for placeholders in one request, kept on that request's own logging
object, and their return to the reply. Both can be personal data, so nothing here prints either."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Mapping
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
    "the guardrail returned a token_map that gives a placeholder this request already uses a different value, "
    "so the request was refused"
)
UNRESTORABLE_TOKEN_MAP: Final = (
    "the guardrail returned a token_map, which is only restored on proxy /chat/completions requests that run the "
    "guardrail in pre_call and post_call mode (not in a policy pipeline, with run_in_parallel or with "
    "scan_raw_request), use neither the legacy functions parameter nor custom tools, and set "
    "streaming_transform_mode: incremental_diff on the guardrail when they stream, so the request was refused"
)

_VALUES: Final = TypeAdapter(dict[Annotated[str, Field(min_length=1)], str], config=ConfigDict(strict=True))


@dataclass(frozen=True, slots=True, repr=False)
class TokenMap:
    values: Mapping[str, str]
    pattern: re.Pattern[str]
    ordered: tuple[str, ...]
    longest: int


def token_map_of(values: Mapping[str, str]) -> TokenMap:
    longest_first: Final = sorted(values, key=len, reverse=True)
    return TokenMap(
        values=MappingProxyType(dict(values)),
        pattern=re.compile("|".join(map(re.escape, longest_first)) or "(?!)"),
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


def restored_text(text: str, token_map: TokenMap, *, as_json: bool = False) -> RestoredText:
    """``text`` with every placeholder replaced by its value, the longest placeholder winning where two start
    at the same place. With ``as_json`` each value is escaped for the inside of a JSON string."""

    def value(match: re.Match[str]) -> str:
        real: Final = token_map.values[match.group()]
        return json.dumps(real, ensure_ascii=False)[1:-1] if as_json else real

    window: Final = range(max(0, len(text) - token_map.longest + 1), len(text))
    growing: Final = next((at for at in window if _could_grow_into_a_placeholder(text[at:], token_map.ordered)), None)
    if growing is None:
        return RestoredText(token_map.pattern.sub(value, text), 0)
    matches: Final = token_map.pattern.finditer(text)
    cut: Final = next((match.start() for match in matches if match.start() < growing < match.end()), growing)
    ending: Final = token_map.pattern.sub(value, text[cut:])
    return RestoredText(token_map.pattern.sub(value, text[:cut]) + ending, len(ending))


class GuardrailTokenMaps:
    """One request's token maps by guardrail name, None for a guardrail that may still return one. A copy of the
    logging object shares them, so dropping them leaves no copy behind."""

    __slots__ = ("_maps",)

    def __init__(self) -> None:
        self._maps: Mapping[str | None, TokenMap | None] = MappingProxyType({})

    def __deepcopy__(self, memo: object) -> GuardrailTokenMaps:
        return self

    def open_slot(self, guardrail_name: str | None) -> None:
        self._maps = MappingProxyType({guardrail_name: None, **self._maps})

    def park(self, guardrail_name: str | None, returned: object) -> str | None:
        """Keep a returned token_map for this guardrail's reply, or say why the request has to be refused. A value
        holding a placeholder of an earlier guardrail is kept restored, since that guardrail may run first."""
        try:
            values: Final = _VALUES.validate_python(returned)
        except ValidationError:
            return INVALID_TOKEN_MAP
        if guardrail_name not in self._maps:
            return UNRESTORABLE_TOKEN_MAP if values else None
        parked: Final = tuple(token_map for token_map in self._maps.values() if token_map is not None)
        known: Final = token_map_of(dict(chain.from_iterable(token_map.values.items() for token_map in parked)))
        added: Final = {placeholder: restored_text(value, known).text for placeholder, value in values.items()}
        if any(known.values.get(placeholder, value) != value for placeholder, value in added.items()):
            return CONFLICTING_TOKEN_MAP
        kept: Final = {**(self._maps[guardrail_name] or _DROPPED).values, **added}
        if len(kept) > MAX_TOKEN_MAP_ENTRIES:
            return INVALID_TOKEN_MAP
        self._maps = MappingProxyType({**self._maps, guardrail_name: token_map_of(kept)})
        return None

    def parked(self, guardrail_name: str | None) -> TokenMap | None:
        return self._maps.get(guardrail_name)

    def drop(self, guardrail_name: str | None = None) -> None:
        """Forget the real values, for one guardrail or for all of them. The request stays marked as restored."""
        self._maps = MappingProxyType(
            {
                name: _DROPPED if token_map is not None and guardrail_name in (None, name) else token_map
                for name, token_map in self._maps.items()
            }
        )

    def restores_reply(self) -> bool:
        """Whether a guardrail returned a token_map for this request, so its logs keep the placeholders."""
        return any(token_map is not None for token_map in self._maps.values())


def token_maps_of(carrier: object) -> GuardrailTokenMaps:
    held: Final = attribute_or_none(carrier, "guardrail_token_maps")
    return held if isinstance(held, GuardrailTokenMaps) else GuardrailTokenMaps()
