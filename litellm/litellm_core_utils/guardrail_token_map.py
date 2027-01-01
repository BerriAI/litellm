from __future__ import annotations

import html
import json
import re
from bisect import bisect_right
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import reduce
from itertools import chain, count, groupby
from types import MappingProxyType
from typing import Annotated, Final, NamedTuple, TypeAlias, TypeVar

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm.exceptions import GuardrailRaisedException
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none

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
    "guardrail in pre_call mode (not in a pre_call policy pipeline, with run_in_parallel, with scan_raw_request or "
    "on a fallback model alone) and use no legacy functions, custom tools, comma-separated models or MCP tools with "
    "require_approval: never, so the request was refused"
)

_HTML_SAFE: Final = str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"})
_VALUES: Final = TypeAdapter(dict[Annotated[str, Field(min_length=1)], str], config=ConfigDict(strict=True))
_JSON_STRINGS: Final = re.compile(r'("(?:[^"\\]+|\\.)*(?:"|\\?\Z))', re.DOTALL)
_JSON_STRING: Final = TypeAdapter(str)
_JSON_DOCUMENT: Final[TypeAdapter[Mapping[str, object] | tuple[object, ...]]] = TypeAdapter(
    Mapping[str, object] | tuple[object, ...]
)


class RefusedTokenMap(GuardrailRaisedException):
    pass


_Run = TypeVar("_Run")


StagedTokenMap: TypeAlias = tuple[str | None, Mapping[str, str]]
_staged_answers: Final[ContextVar[list[StagedTokenMap] | None]] = ContextVar(  # mutable-ok: answers held aside
    "litellm_staged_token_maps", default=None
)


async def with_token_maps_held_aside(run: Awaitable[_Run]) -> tuple[_Run, tuple[StagedTokenMap, ...]]:
    """Awaits ``run`` with the token_map answers of its guardrails held aside instead of joining the request's maps,
    so the caller can join them later with ``GuardrailTokenMaps.adopt``, which renames the placeholders they share."""
    held: Final[list[StagedTokenMap]] = []  # mutable-ok: the answers held aside while ``run`` runs
    token: Final = _staged_answers.set(held)
    try:
        return await run, tuple(held)
    finally:
        _staged_answers.reset(token)


_NUMBERED: Final = re.compile(r"\A(.*?)(\d+)(\D*)\Z", re.DOTALL)
_CLOSING: Final = frozenset(")]}>")


def _spellings_after(placeholder: str) -> Iterator[str]:
    numbered: Final = _NUMBERED.match(placeholder)
    if numbered is not None:
        head, digits, tail = numbered.groups()
        return (f"{head}{number}{tail}" for number in count(int(digits) + 1))
    if placeholder[-1] in _CLOSING:
        return (f"{placeholder[:-1]}_{number}{placeholder[-1]}" for number in count(2))
    return (f"{placeholder}_{number}" for number in count(2))


def _fresh_name(placeholder: str, taken: frozenset[str]) -> str:
    return next(spelling for spelling in _spellings_after(placeholder) if spelling not in taken)


def _renamed(
    renames: tuple[Mapping[str, str], frozenset[str]], answer: tuple[str, str], held: TokenMap
) -> tuple[Mapping[str, str], frozenset[str]]:
    so_far, taken = renames
    placeholder, value = answer
    if held.values.get(placeholder, value) in (value, restored_text(value, held).text):
        return so_far, taken
    fresh: Final = _fresh_name(placeholder, taken)
    return {**so_far, placeholder: fresh}, taken | {fresh}


def with_placeholders_renamed(text: str, placeholders: Iterable[str], renames: Mapping[str, str]) -> str:
    """``text`` with each placeholder of one answer under its new name, the longest one winning where two start at the
    same place."""
    named: Final = {placeholder: renames.get(placeholder, placeholder) for placeholder in placeholders}
    if not renames or not named:
        return text
    return _lookup_of(named).pattern.sub(lambda match: named[match.group()], text)


@dataclass(frozen=True, slots=True, repr=False)
class _Lookup:
    values: Mapping[str, str]
    pattern: re.Pattern[str]
    ordered: tuple[str, ...]
    longest: int


@dataclass(frozen=True, slots=True, repr=False)
class TokenMap:
    """One lookup per guardrail answer, the last answer first, since a guardrail can mask part of a placeholder that
    an earlier one wrote."""

    values: Mapping[str, str]
    in_text: tuple[_Lookup, ...]
    in_json: tuple[_Lookup, ...]


_NOTHING_TO_RESTORE: Final = TokenMap(values=MappingProxyType({}), in_text=(), in_json=())


def _lookup_of(values: Mapping[str, str]) -> _Lookup:
    longest_first: Final = sorted(values, key=len, reverse=True)
    first_characters: Final = re.escape("".join(sorted({placeholder[0] for placeholder in values})))
    return _Lookup(
        values=MappingProxyType(dict(values)),
        pattern=re.compile(
            f"(?=[{first_characters}])(?:{'|'.join(map(re.escape, longest_first))})" if values else "(?!)"
        ),
        ordered=tuple(sorted(values)),
        longest=max(map(len, values), default=0),
    )


def _inside_json(text: str, *, ascii_only: bool = False) -> str:
    return json.dumps(text, ensure_ascii=ascii_only)[1:-1]


def _text_spellings(placeholder: str) -> tuple[str, ...]:
    return (html.escape(placeholder, quote=False), placeholder)


def _json_spellings(placeholder: str) -> tuple[str, ...]:
    in_ascii: Final = _inside_json(placeholder, ascii_only=True)
    in_html: Final = _inside_json(html.escape(placeholder, quote=False))
    return (in_html, in_ascii.translate(_HTML_SAFE), in_ascii, _inside_json(placeholder))


def _spelled(values: Mapping[str, str], spellings: Callable[[str], tuple[str, ...]]) -> Mapping[str, str]:
    """Some models write <EMAIL_1> as &lt;EMAIL_1&gt; and some JSON encoders as \\u003cEMAIL_1\\u003e. Where two
    placeholders meet in one spelling, the one that is really written that way wins."""
    each_spelling: Final = zip(*map(spellings, values), strict=True)
    return dict(chain.from_iterable(zip(spelled, values.values(), strict=True) for spelled in each_spelling))


def token_map_of(values: Mapping[str, str], earlier: TokenMap = _NOTHING_TO_RESTORE) -> TokenMap:
    json_values: Final = {placeholder: _inside_json(value) for placeholder, value in values.items()}
    restored: Final = {placeholder: restored_text(value, earlier).text for placeholder, value in values.items()}
    return TokenMap(
        values=MappingProxyType({**earlier.values, **restored}),
        in_text=(_lookup_of(_spelled(values, _text_spellings)), *earlier.in_text),
        in_json=(_lookup_of(_spelled(json_values, _json_spellings)), *earlier.in_json),
    )


def _overlaps(placeholders: _Lookup, others: Iterable[str]) -> bool:
    found: Final = ((placeholders.pattern.search(other), other) for other in others)
    return any(match is not None and match.group() != other for match, other in found)


class RestoredText(NamedTuple):
    """``unsettled`` counts the trailing characters of ``text`` a later chunk of the same stream could still change."""

    text: str
    unsettled: int


def _could_grow_into_a_placeholder(ending: str, ordered: tuple[str, ...]) -> bool:
    following: Final = bisect_right(ordered, ending)
    return following < len(ordered) and ordered[following].startswith(ending)


def _with_one_answer_undone(so_far: RestoredText, lookup: _Lookup) -> RestoredText:
    text: Final = so_far.text
    settled: Final = len(text) - so_far.unsettled

    def value(match: re.Match[str]) -> str:
        return lookup.values[match.group()]

    window: Final = range(max(0, settled - lookup.longest + 1), settled)
    starts: Final = (at for at in window if _could_grow_into_a_placeholder(text[at:settled], lookup.ordered))
    growing: Final = next(starts, settled)
    if growing == len(text):
        return RestoredText(lookup.pattern.sub(value, text), 0)
    matches: Final = lookup.pattern.finditer(text)
    cut: Final = next((match.start() for match in matches if match.start() < growing < match.end()), growing)
    ending: Final = lookup.pattern.sub(value, text[cut:])
    return RestoredText(lookup.pattern.sub(value, text[:cut]) + ending, len(ending))


def restored_text(text: str, token_map: TokenMap, *, as_json: bool = False) -> RestoredText:
    """``text`` with every placeholder replaced by its value, the longest placeholder winning where two start
    at the same place. With ``as_json`` both are read and written as the inside of a JSON string."""
    lookups: Final = token_map.in_json if as_json else token_map.in_text
    return reduce(_with_one_answer_undone, lookups, RestoredText(text, 0))


def _is_json_document(text: str) -> bool:
    if not text.lstrip().startswith(("{", "[")):
        return False
    try:
        _ = _JSON_DOCUMENT.validate_json(text)
    except ValidationError:
        return False
    return True


def _json_held_in(json_string: str) -> str | None:
    try:
        held: Final = _JSON_STRING.validate_json(json_string)
    except ValidationError:
        return None
    return held if _is_json_document(held) else None


def _restored_string(json_string: str, token_map: TokenMap) -> str:
    """Looks for the placeholders in what the string says. A piece of a placeholder that a later guardrail masked goes
    back in unescaped, and in the JSON itself it would sit next to escaped characters of the same placeholder."""
    try:
        said: Final = _JSON_STRING.validate_json(json_string)
    except ValidationError:
        return restored_text(json_string, token_map, as_json=True).text
    restored: Final = restored_text(said, token_map).text
    return json_string if restored == said else json.dumps(restored, ensure_ascii=False)


def _restored_part(part: str, token_map: TokenMap) -> str:
    held: Final = _json_held_in(part)
    rewritten: Final = part if held is None else json.dumps(restored_json(held, token_map), ensure_ascii=False)
    if held is None or _json_held_in(rewritten) in (None, held):
        return _restored_string(part, token_map)
    return rewritten


def _restored_parts(parts: Iterable[str], token_map: TokenMap, *, are_escaped: bool) -> str:
    if not are_escaped:
        return restored_text("".join(parts), token_map, as_json=True).text
    return "".join(_restored_part(part, token_map) for part in parts)


def restored_json(document: str, token_map: TokenMap) -> str:
    """A whole JSON document with its values restored. In a string that holds JSON itself, such as the body of an HTTP
    tool, a value is escaped for both documents, so it cannot end the string it lands in."""
    if "\\" not in document:
        return restored_text(document, token_map, as_json=True).text
    runs: Final = groupby(_JSON_STRINGS.split(document), key=lambda part: "\\" in part)
    return "".join(_restored_parts(parts, token_map, are_escaped=are_escaped) for are_escaped, parts in runs)


def restored_json_reply(text: str, token_map: TokenMap) -> str:
    """A model asked for JSON can still answer in prose, where quotes do not mark strings."""
    if not _is_json_document(text):
        return restored_text(text, token_map, as_json=True).text
    return restored_json(text, token_map)


class GuardrailTokenMaps:
    """One request's token maps by the name of the guardrail that may return them."""

    __slots__ = ("_returned", "restoring", "serves_a_stream")

    def __init__(self) -> None:
        self._returned: Mapping[str | None, Mapping[str, str]] = MappingProxyType({})
        self.restoring: TokenMap = _NOTHING_TO_RESTORE
        self.serves_a_stream: bool = False

    def __deepcopy__(self, memo: object) -> GuardrailTokenMaps:
        return self

    def open_slot(self, guardrail_name: str | None) -> None:
        self._returned = MappingProxyType({guardrail_name: _NOTHING_TO_RESTORE.values, **self._returned})

    def merged(self, guardrail_name: str | None, returned: object) -> Mapping[str, str] | str:
        try:
            values: Final = _VALUES.validate_python(returned)
            _ = "".join(chain.from_iterable(values.items())).encode()
        except (ValidationError, UnicodeEncodeError):
            return INVALID_TOKEN_MAP
        if guardrail_name not in self._returned:
            return UNRESTORABLE_TOKEN_MAP if values else values
        if _staged_answers.get() is not None:
            return values if len(values) <= MAX_TOKEN_MAP_ENTRIES else INVALID_TOKEN_MAP
        held: Final = self.restoring.values
        if any(
            held.get(placeholder, value) not in (value, restored_text(value, self.restoring).text)
            for placeholder, value in values.items()
        ):
            return CONFLICTING_TOKEN_MAP
        kept: Final = {**self._returned[guardrail_name], **values}
        if len(kept) > MAX_TOKEN_MAP_ENTRIES:
            return INVALID_TOKEN_MAP
        others: Final = tuple(other for name, other in self._returned.items() if other and name != guardrail_name)
        ours: Final = _lookup_of(kept)
        if any(_overlaps(ours, other) or _overlaps(_lookup_of(other), kept) for other in others):
            return CONFLICTING_TOKEN_MAP
        return MappingProxyType(kept)

    def keep(self, guardrail_name: str | None, token_map: Mapping[str, str]) -> None:
        if guardrail_name not in self._returned:
            return
        if (staged := _staged_answers.get()) is not None:
            staged.append((guardrail_name, token_map))
            return
        self._returned = MappingProxyType({**self._returned, guardrail_name: token_map})
        held: Final = self.restoring.values
        if token_map.keys() <= held.keys():
            return
        left_to_earlier_answers: Final = {placeholder: placeholder for placeholder in token_map if placeholder in held}
        self.restoring = token_map_of({**token_map, **left_to_earlier_answers}, self.restoring)

    def adopt(self, guardrail_name: str | None, values: Mapping[str, str]) -> Mapping[str, str] | str:
        """Joins an answer held aside by ``staged_token_maps``. Each of its placeholders that this request already uses
        for a different value gets a fresh name first. Returns those renames, or why the request is refused."""
        taken: Final = frozenset(self.restoring.values) | frozenset(values)
        renames, _ = reduce(
            lambda so_far, answer: _renamed(so_far, answer, self.restoring), values.items(), ({}, taken)
        )
        kept: Final = self.merged(
            guardrail_name, {renames.get(placeholder, placeholder): value for placeholder, value in values.items()}
        )
        if isinstance(kept, str):
            return kept
        self.keep(guardrail_name, kept)
        return MappingProxyType(dict(renames))

    def drop(self) -> None:
        self._returned = MappingProxyType(dict.fromkeys(self._returned, _NOTHING_TO_RESTORE.values))
        self.restoring = _NOTHING_TO_RESTORE

    def drop_after_failure(self) -> None:
        """A stream still holds text to restore while its own failure is reported, and drops the map when it ends."""
        if not self.serves_a_stream:
            self.drop()

    def restores_reply(self) -> bool:
        return bool(self.restoring.values)


def token_maps_of(carrier: object) -> GuardrailTokenMaps:
    held: Final = attribute_or_none(carrier, "guardrail_token_maps")
    return held if isinstance(held, GuardrailTokenMaps) else GuardrailTokenMaps()


def hides_tool_calls(*, tools: object, functions: object, function_call: object) -> bool:
    """Custom and legacy tool calls are never rewritten, so their placeholders would reach the client."""
    offered: Final = (as_str_mapping(tool) or {} for tool in as_object_list(tools) or ())
    return bool(functions or function_call) or any(tool.get("type") == "custom" for tool in offered)


def refuse_hidden_tool_calls(carrier: object, *, tools: object, functions: object, function_call: object) -> None:
    """The router adds a model's own tools after the guardrail answered, so the final ones are checked again."""
    if not token_maps_of(carrier).restores_reply():
        return
    if hides_tool_calls(tools=tools, functions=functions, function_call=function_call):
        raise RefusedTokenMap(message=UNRESTORABLE_TOKEN_MAP, should_wrap_with_default_message=False)


def loggable_reply(carrier: object, reply: object) -> object:
    return "<restored from a token_map, not logged>" if token_maps_of(carrier).restores_reply() else reply
