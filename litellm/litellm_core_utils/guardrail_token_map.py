from __future__ import annotations

import html
import json
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from io import StringIO
from itertools import chain, groupby
from types import MappingProxyType
from typing import Annotated, Final, NamedTuple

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
    "the guardrail returned a token_map, which requires proxy requests that support token restoration, run the "
    "guardrail in pre_call mode (not in a pre_call policy pipeline, with run_in_parallel, with scan_raw_request or "
    "on a fallback model alone) and use no legacy functions, custom tools, comma-separated models or MCP tools with "
    "require_approval: never, so the request was refused"
)

_HTML_SAFE: Final = str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"})
_VALUES: Final = TypeAdapter(dict[Annotated[str, Field(min_length=1)], str], config=ConfigDict(strict=True))
_JSON_STRINGS: Final = re.compile(r'("(?:[^"\\]+|\\.)*(?:"|\\?\Z))', re.DOTALL)
_JSON_BOUNDARIES: Final = re.compile(r'(\\[\s\S]?|")')
_MEMBER_SEPARATOR: Final = re.compile(r"\s*:")
_JSON_STRING: Final = TypeAdapter(str)
_JSON_DOCUMENT: Final[TypeAdapter[Mapping[str, object] | tuple[object, ...]]] = TypeAdapter(
    Mapping[str, object] | tuple[object, ...]
)


class RefusedTokenMap(GuardrailRaisedException):
    pass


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


_JSON_REPLY_FORMATS: Final = ("json_object", "json_schema")


def asks_for_a_json_reply(
    request_data: Mapping[str, object], logging_obj: object, *, request_text: object = None
) -> bool:
    """The model that answered can set the format itself, as ``text`` when it is called through the Responses API."""
    model_params: Final = as_str_mapping(attribute_or_none(logging_obj, "optional_params")) or {}
    text: Final = as_str_mapping(model_params.get("text")) or {}
    text_format: Final = as_str_mapping(request_text) or {}
    asked: Final = (
        request_data.get("response_format"),
        model_params.get("response_format"),
        text.get("format"),
        text_format.get("format"),
    )
    formats: Final = (as_str_mapping(each) or {} for each in asked)
    return any(each.get("type") in _JSON_REPLY_FORMATS for each in formats)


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


def _unsettled_start(text: str, settled: int, lookup: _Lookup) -> int:
    window: Final = range(max(0, settled - lookup.longest + 1), settled)
    starts: Final = (at for at in window if _could_grow_into_a_placeholder(text[at:settled], lookup.ordered))
    growing: Final = next(starts, settled)
    if growing == len(text):
        return growing
    return next((m.start() for m in lookup.pattern.finditer(text) if m.start() < growing < m.end()), growing)


def _substitute(text: str, lookup: _Lookup) -> str:
    return lookup.pattern.sub(lambda match: lookup.values[match.group()], text)


def _with_one_answer_undone(so_far: RestoredText, lookup: _Lookup) -> RestoredText:
    text: Final = so_far.text
    cut: Final = _unsettled_start(text, len(text) - so_far.unsettled, lookup)
    if cut == len(text):
        return RestoredText(_substitute(text, lookup), 0)
    ending: Final = _substitute(text[cut:], lookup)
    return RestoredText(_substitute(text[:cut], lookup) + ending, len(ending))


class _StreamingLookup:
    def __init__(self, lookup: _Lookup) -> None:
        self.lookup: Final = lookup
        self.pending: str = ""

    def take(self, fragment: str, *, final: bool) -> str:
        raw: Final = self.pending + fragment
        cut: Final = len(raw) if final else _unsettled_start(raw, len(raw), self.lookup)
        self.pending = raw[cut:]
        return _substitute(raw[:cut], self.lookup)


class StreamingTokenText:
    """A stream field keeps each guardrail's original ambiguous suffix until the next fragment settles it."""

    def __init__(self, token_map: TokenMap, *, as_json: bool = False) -> None:
        self._lookups: Final = tuple(map(_StreamingLookup, token_map.in_json if as_json else token_map.in_text))

    @property
    def has_pending(self) -> bool:
        return any(lookup.pending for lookup in self._lookups)

    def append(self, text: str) -> str:
        return reduce(lambda piece, lookup: lookup.take(piece, final=False), self._lookups, text)

    def finish(self) -> str:
        return reduce(lambda piece, lookup: lookup.take(piece, final=True), self._lookups, "")


def restored_text(text: str, token_map: TokenMap, *, as_json: bool = False) -> RestoredText:
    """``text`` with every placeholder replaced by its value, the longest placeholder winning where two start
    at the same place. With ``as_json`` both are read and written as the inside of a JSON string."""
    lookups: Final = token_map.in_json if as_json else token_map.in_text
    return reduce(_with_one_answer_undone, lookups, RestoredText(text, 0))


def is_json_document(text: str) -> bool:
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
    return held if is_json_document(held) else None


def _restored_string(json_string: str, token_map: TokenMap) -> str:
    """Looks for the placeholders in what the string says. A piece of a placeholder that a later guardrail masked goes
    back in unescaped, and in the JSON itself it would sit next to escaped characters of the same placeholder."""
    try:
        said: Final = _JSON_STRING.validate_json(json_string)
    except ValidationError:
        return restored_text(json_string, token_map, as_json=True).text
    restored: Final = restored_text(said, token_map).text
    return json_string if restored == said else json.dumps(restored, ensure_ascii=False)


def _restored_part(part: str, token_map: TokenMap, *, strings_only: bool = False) -> str:
    held: Final = _json_held_in(part)
    if strings_only:
        if held is None or held in token_map.values:
            return _restored_string(part, token_map)
        restored: Final = restored_json_fields(held, token_map)
        return part if restored == held else json.dumps(restored, ensure_ascii=False)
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


def restored_json_fields(
    document: str, token_map: TokenMap, *, on_change: Callable[[int, int, str], None] | None = None
) -> str:
    def restore(field: re.Match[str]) -> str:
        if _MEMBER_SEPARATOR.match(document, field.end()):
            return field.group()
        value: Final = _restored_part(field.group(), token_map, strings_only=True)
        if on_change is not None and value != field.group():
            on_change(field.start(), field.end(), value)
        return value

    return _JSON_STRINGS.sub(restore, document)


def restored_json_reply(text: str, token_map: TokenMap, *, strings_only: bool = False) -> str:
    """A model asked for JSON can still answer in prose, where quotes do not mark strings."""
    if not is_json_document(text):
        return restored_text(text, token_map, as_json=True).text
    return restored_json_fields(text, token_map) if strings_only else restored_json(text, token_map)


class StreamingJsonReply:
    """Release the prefix shared by JSON and prose. If their restorations differ, the completed text decides."""

    def __init__(self, token_map: TokenMap, *, source: StringIO | None = None) -> None:
        self._tokens: Final = token_map
        self._value: Final = StreamingTokenText(token_map, as_json=True)
        self._raw: Final = source if source is not None else StringIO()
        self._retain_source: Final = source is not None
        self._outside = ""
        self._released = 0
        self._document: bool | None = None
        self._field: StringIO | None = None
        self._field_released = 0
        self._possible_key = False
        self._held = False
        self._slash = ""
        self._wait = False

    @property
    def has_pending(self) -> bool:
        return self._wait or self._held or bool(self._slash) or self._value.has_pending

    def _piece(self, piece: str, *, boundary: bool) -> str:
        field: Final = self._field
        if field is not None:
            if not field.tell() and (piece.startswith(("[", "{")) or piece[:1].isspace()):
                self._held = True
            _ = field.write(piece)
            if self._held:
                if not boundary:
                    return ""
                raw: Final = field.getvalue()
                prose: Final = restored_text(raw, self._tokens, as_json=True).text
                candidate: Final = (
                    raw if self._possible_key else _restored_part(f'"{raw}"', self._tokens, strings_only=True)[1:-1]
                )
                _ = self._value.finish()
                self._held = False
                self._wait = candidate != prose
                return "" if self._wait else candidate[self._field_released :]
        settled: Final = self._value.append(piece) + (self._value.finish() if boundary else "")
        if field is not None and not self._possible_key:
            self._field_released += len(settled)
            return settled
        written: Final = self._outside + piece
        if not written.startswith(settled) or (not self._value.has_pending and written != settled):
            self._wait = True
            return ""
        self._outside = written[len(settled) :]
        if field is not None:
            self._field_released += len(settled)
        elif syntax := piece.rstrip():
            self._possible_key = syntax.endswith(("{", ","))
        return settled

    def _visible(self, text: str) -> str:
        if self._document is None and (start := text.lstrip()):
            self._document = start.startswith(("{", "["))
        if self._document is False:
            return self._value.append(text)
        visible: Final = StringIO()
        source: Final = self._slash + text
        self._slash = ""
        for part in _JSON_BOUNDARIES.split(source):
            if part == "\\":
                self._slash = part
                break
            if part.startswith("\\"):
                if self._field is None:
                    self._wait = True
                    break
                self._held = True
            _ = visible.write(self._piece("" if (boundary := part == '"') else part, boundary=boundary))
            if self._wait:
                break
            if boundary:
                _ = visible.write('"')
                self._field = StringIO() if self._field is None else None
                self._field_released = 0
        return visible.getvalue()

    def append(self, text: str) -> str:
        if self._retain_source or self._document is not False:
            _ = self._raw.write(text)
        if self._wait:
            return ""
        visible: Final = self._visible(text)
        self._released += len(visible)
        return visible

    def finish(self) -> str:
        if self._document is not False and self.has_pending:
            return restored_json_reply(self._raw.getvalue(), self._tokens, strings_only=True)[self._released :]
        return self._value.finish()


@dataclass(frozen=True, slots=True)
class NativeTokenMapRoute:
    call_type: str
    restore_reply: Callable[[object, TokenMap, Mapping[str, object], object], object]
    rejects_tools: Callable[[Mapping[str, object]], bool] | None = None
    json_reply: Callable[[Mapping[str, object]], bool] | None = None


class GuardrailTokenMaps:
    """One request's token maps by the name of the guardrail that may return them."""

    __slots__ = ("_returned", "native_json_reply", "native_route", "restoring", "serves_a_stream")

    def __init__(self) -> None:
        self._returned: Mapping[str | None, Mapping[str, str]] = MappingProxyType({})
        self.restoring: TokenMap = _NOTHING_TO_RESTORE
        self.serves_a_stream: bool = False
        self.native_route: NativeTokenMapRoute | None = None
        self.native_json_reply: bool = False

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
        self._returned = MappingProxyType({**self._returned, guardrail_name: token_map})
        held: Final = self.restoring.values
        if token_map.keys() <= held.keys():
            return
        left_to_earlier_answers: Final = {placeholder: placeholder for placeholder in token_map if placeholder in held}
        self.restoring = token_map_of({**token_map, **left_to_earlier_answers}, self.restoring)

    def prepare_native_request(self, request: Mapping[str, object]) -> None:
        route: Final = self.native_route
        if route is None or not self.restores_reply():
            return
        if route.rejects_tools is not None and route.rejects_tools(request):
            raise RefusedTokenMap(message=UNRESTORABLE_TOKEN_MAP, should_wrap_with_default_message=False)
        self.native_json_reply = route.json_reply is not None and route.json_reply(request)

    def begin_stream(self) -> TokenMap:
        self.serves_a_stream = True
        return self.restoring

    def drop(self) -> None:
        self._returned = MappingProxyType(dict.fromkeys(self._returned, _NOTHING_TO_RESTORE.values))
        self.restoring = _NOTHING_TO_RESTORE

    def drop_after_failure(self) -> None:
        """A stream still holds text to restore while its own failure is reported, and drops the map when it ends."""
        if not self.serves_a_stream:
            self.drop()

    def restores_reply(self) -> bool:
        return bool(self.restoring.values)

    def restores_native_reply(self, call_type: str) -> bool:
        return self.restores_reply() and self.native_route is not None and self.native_route.call_type == call_type


def token_maps_of(carrier: object) -> GuardrailTokenMaps:
    held: Final = attribute_or_none(carrier, "guardrail_token_maps")
    return held if isinstance(held, GuardrailTokenMaps) else GuardrailTokenMaps()


def hides_tool_calls(*, tools: object, functions: object, function_call: object) -> bool:
    """Custom and legacy tool calls are never rewritten, so their placeholders would reach the client."""
    offered: Final = (as_str_mapping(tool) or {} for tool in as_object_list(tools) or ())
    return bool(functions or function_call) or any(tool.get("type") == "custom" for tool in offered)


def executes_or_hides_tool_calls(data: Mapping[str, object]) -> bool:
    offered: Final = data.get("tools")
    tools: Final = (as_str_mapping(tool) or {} for tool in as_object_list(offered) or ())
    runs: Final = any(tool.get("type") == "mcp" and tool.get("require_approval") == "never" for tool in tools)
    return runs or hides_tool_calls(
        tools=offered, functions=data.get("functions"), function_call=data.get("function_call")
    )


def refuse_hidden_tool_calls(carrier: object, *, tools: object, functions: object, function_call: object) -> None:
    """The router adds a model's own tools after the guardrail answered, so the final ones are checked again."""
    if not token_maps_of(carrier).restores_reply():
        return
    if hides_tool_calls(tools=tools, functions=functions, function_call=function_call):
        raise RefusedTokenMap(message=UNRESTORABLE_TOKEN_MAP, should_wrap_with_default_message=False)


def loggable_reply(carrier: object, reply: object) -> object:
    return "<restored from a token_map, not logged>" if token_maps_of(carrier).restores_reply() else reply
