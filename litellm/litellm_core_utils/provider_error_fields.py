import json
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import redact_internal_details_from_client_fields
from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE, REDACTED_BY_LITELM_STRING, ROUTER_OUTCOME_LEAD
from litellm.litellm_core_utils.core_helpers import http_error_status

_ERROR_BODY: Final = TypeAdapter(dict[str, object])
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[object, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])
_NO_PROVIDER_SPECIFIC_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_OPENAI_ERROR_OBJECT_FIELDS: Final = frozenset(
    {"object", "message", "type", "param", "code", "provider_specific_fields"}
)
PROMPT_BEARING_PROVIDER_ERROR_KEYS: Final = frozenset(
    {"input", "messages", "prompt", "input_value", "contents", "system", "instructions", "content", "flagged_input"}
)


_PROMPT_KEYS: Final = "|".join(sorted(PROMPT_BEARING_PROVIDER_ERROR_KEYS))
_PROMPT_KEY: Final = re.compile(
    r"(\\(?<!\\\\)\\*)[\"'](?i:" + _PROMPT_KEYS + r")(\\+)[\"']\s*:\s*"
    r"|\"(?i:" + _PROMPT_KEYS + r")[\"']\s*:\s*"
    r"|'(?i:" + _PROMPT_KEYS + r")[\"']\s*:\s*"
    r"|c(?<!\wc)(?i:ontents?)\s*=\s*"
    r"|C(?<!\wC)(?i:ontents?)\s*=\s*"
    r"|i(?<!\wi)(?i:nput_value)\s*=\s*"
    r"|I(?<!\wI)(?i:nput_value)\s*=\s*"
)
_QUOTES: Final = ('"', "'")
_CLOSING_BRACKETS: Final = MappingProxyType({"[": "]", "{": "}"})
_BACKSLASH_RUN: Final = re.compile(r"\\*")
_LINE_BREAKS: Final = r"\n\r"
_CLOSES: Final = "(?![A-Za-z0-9_])"
_VALUE_CONTINUES: Final = r"(?:[ \t\n\r]*[}\])])*[ \t\n\r]*(?:,[ \t\n\r]*[\"']|\Z)"
_VALUE_CONTINUES_FROM: Final = re.compile(_VALUE_CONTINUES)
_LITELLM_ADDED_LINE: Final = re.compile(
    re.escape(ROUTER_OUTCOME_LEAD)
    + r"|\n\n(?:The above exception was the direct cause of the following exception"
    + r"|During handling of the above exception, another exception occurred):\n"
)
_FALLBACK_SKIPPED_SENTENCE: Final = (
    r" Fallback to [^ ,\n]+(?:, [^ ,\n]+)* was skipped because (?:the caller is not authorized to call (?:it|them)"
    r"|the caller is over budget for (?:it|them)|the caller is over its per-model rate limit for (?:it|them)"
    r"|(?:it|they) cannot serve this call type)\."
)
_TRUNCATED_DETAIL_NOTE_LEAD: Final = re.compile(r"\.\.\. \[truncated ")
_TRUNCATED_DETAIL_NOTE: Final = re.compile(
    r"\.\.\. \[truncated \d+ characters\](?:" + _FALLBACK_SKIPPED_SENTENCE + r")*\Z"
)


def _backslashes(count: int) -> str:
    return r"\\{" + str(count) + "}"


def _string_body(quote: str, run: int, excluded: str) -> str:
    other: Final = "[^" + quote + r"\\" + excluded + "]"
    escape: Final = (
        _escape(other, quote, run, excluded)
        if run
        else r"(?:\\(?:\\\\)*[^\\]|(?:\\\\)+(?!" + quote + _VALUE_CONTINUES + r")[^\\]|" + quote + "(?=[A-Za-z0-9_]))"
    )
    return other + "*(?:" + escape + other + "*)*"


def _escape(other: str, quote: str, run: int, excluded: str) -> str:
    period: Final = 2 << run.bit_length()
    escaped_quote: Final = _backslashes(run + period // 2) + quote
    partial_period: Final = r"\\{1," + str(period - 1) + "}" + other
    return "(?:" + "|".join((escaped_quote, _backslashes(period), partial_period)) + ")"


def _quoted_string(quote: str, run: int) -> str:
    return _backslashes(run) + quote + _string_rest(quote, run)


def _string_rest(quote: str, run: int) -> str:
    closing: Final = _backslashes(run) + quote
    if not run:
        return (
            _string_body(quote, run, "")
            + "(?:"
            + closing
            + _CLOSES
            + r"|(?:\\\\)+"
            + quote
            + "(?="
            + _VALUE_CONTINUES
            + "))"
        )
    same_line: Final = _string_body(quote, run, _LINE_BREAKS) + closing
    return "(?:" + same_line + "|" + _string_body(quote, run, "") + closing + _CLOSES + ")"


@lru_cache(maxsize=64)
def _string_end(quote: str, run: int) -> re.Pattern[str]:
    return re.compile(_string_rest(quote, run))


@lru_cache(maxsize=64)
def _bracket_skip(opening: str, quote: str, run: int) -> re.Pattern[str]:
    brackets: Final = re.escape(opening + _CLOSING_BRACKETS[opening])
    plain: Final = "[^" + brackets + (r"\\" + quote + r"\n\r" if run else "\"'") + "]*"
    tokens: Final = (
        _quoted_string(quote, run) + r"|\\+[^" + quote + r"\\\n\r]"
        if run
        else "|".join(_quoted_string(plain_quote, 0) for plain_quote in _QUOTES)
    )
    return re.compile(plain + "(?:(?:" + tokens + ")" + plain + ")*")


@dataclass(frozen=True, slots=True)
class _PromptValue:
    end: int
    run: int
    quote: str


def redact_prompt_leaks_in_error_string(text: str, marker: str = REDACTED_BY_LITELM_STRING) -> str:
    """
    Strip echoed request input from provider error strings and from the strings inside a provider error's fields.

    The value after every quoted prompt-bearing key (``"input": ...``, ``'Messages': [...]``, any case) and after
    Pydantic's ``input_value=`` or a repr's ``content=`` is replaced in place. A key written with backslash-escaped
    quotes (a JSON body embedded in a JSON string, at any depth) gets a replacement escaped the same way, so the
    surrounding text stays valid. A quoted value runs to its closing quote, and a quote followed by a letter, digit or
    underscore only closes a backslash-escaped value on its own line. A line LiteLLM or Python added (the router's
    ``LiteLLM: model group`` line, a chained traceback's separator) does not end a value that closes past it before any
    later key, since a prompt can hold that line itself. A value that never closes was cut off, so it runs to the last
    such line before the next key that follows one, else to the end of the text, stopping at the router's truncation
    note when only the router's skipped-fallback sentences sit between that note and that point.
    """
    if not text:
        return text
    return "".join(_pieces_with_prompt_values_redacted(text, marker))


def _pieces_with_prompt_values_redacted(text: str, marker: str) -> Iterator[str]:
    added_lines: Final = tuple(added.start() for added in _LITELLM_ADDED_LINE.finditer(text))
    position = 0  # rebind-ok: scan cursor that moves past each key and redacted value
    while (key := _PROMPT_KEY.search(text, position)) is not None:
        value = _prompt_value(text, key, added_lines)
        yield text[position : key.end()]
        if value is not None:
            yield _redaction(marker, value.run, value.quote)
        position = key.end() if value is None else value.end
    yield text[position:]


def _redaction(marker: str, run: int, quote: str) -> str:
    if run:
        escaped_quote: Final = "\\" * run + quote
        return f"{escaped_quote}{marker}{escaped_quote}"
    return f'"{marker}"'


def _next_added_line(added_lines: tuple[int, ...], position: int, text_end: int) -> int:
    index: Final = bisect_left(added_lines, position)
    return added_lines[index] if index < len(added_lines) else text_end


def _cut_off_limit(text: str, start: int, added_lines: tuple[int, ...]) -> int:
    """Where a value that never closes stops: the last added line before the next key that follows an added line."""
    first: Final = _next_added_line(added_lines, start, len(text))
    if first == len(text):
        return first
    later_key: Final = _PROMPT_KEY.search(text, first)
    return added_lines[bisect_right(added_lines, len(text) if later_key is None else later_key.start()) - 1]


def _structure_follows(text: str, end: int, added_lines: tuple[int, ...]) -> bool:
    return _VALUE_CONTINUES_FROM.match(text, end, _next_added_line(added_lines, end, len(text))) is not None


def _closed_string_end(text: str, start: int, quote: str, run: int, added_lines: tuple[int, ...]) -> int | None:
    """
    The end of a quoted value. An added line only ends the value when no quote closes it: a prompt can hold that
    line itself, so a closing quote past it, before any later key, still ends it when it is backslash-escaped like the
    opening one or the enclosing structure follows it.
    """
    closing: Final = _string_end(quote, run)
    first: Final = _next_added_line(added_lines, start, len(text))
    within: Final = closing.match(text, start, first)
    if within is not None or first == len(text):
        return None if within is None else within.end()
    later_key: Final = _PROMPT_KEY.search(text, first)
    bound: Final = len(text) if later_key is None else later_key.start()
    position = start  # rebind-ok: scan cursor that moves past each quote that does not end the value
    while (closed := closing.match(text, position)) is not None and closed.end() <= bound:
        if run or _structure_follows(text, closed.end(), added_lines):
            return closed.end()
        position = closed.end()
    return None


def _closed_bracket_end(
    text: str, start: int, opening: str, skip: re.Pattern[str], added_lines: tuple[int, ...]
) -> int | None:
    limit: Final = _next_added_line(added_lines, start, len(text))
    within: Final = _bracket_value_end(text, start, opening, skip, limit)
    if within is not None or limit == len(text):
        return within
    beyond: Final = _bracket_value_end(text, start, opening, skip, len(text))
    return beyond if beyond is not None and _structure_follows(text, beyond, added_lines) else None


def _prompt_value(text: str, key: re.Match[str], added_lines: tuple[int, ...]) -> _PromptValue | None:
    key_run: Final = key.end(1) - key.start(1)
    if key_run != key.end(2) - key.start(2):
        return None
    start: Final = key.end()
    value_run: Final = _backslash_run(text, start)
    first: Final = text[start + value_run : start + value_run + 1]
    if first in _QUOTES and value_run >= key_run:
        string_end: Final = _closed_string_end(text, start + value_run + 1, first, value_run, added_lines)
        return _PromptValue(
            _cut_off_end(text, start, added_lines) if string_end is None else string_end, value_run, first
        )
    if first in _CLOSING_BRACKETS and not value_run:
        key_quote: Final = text[key.start() + key_run] if key_run else ""
        skip: Final = _bracket_skip(first, key_quote, key_run)
        bracket_end: Final = _closed_bracket_end(text, start, first, skip, added_lines)
        return _PromptValue(
            _cut_off_end(text, start, added_lines) if bracket_end is None else bracket_end, key_run, key_quote
        )
    return None


def _backslash_run(text: str, position: int) -> int:
    run: Final = _BACKSLASH_RUN.match(text, position)
    return 0 if run is None else run.end() - position


def _cut_off_end(text: str, start: int, added_lines: tuple[int, ...]) -> int:
    limit: Final = _cut_off_limit(text, start, added_lines)
    leads: Final = tuple(lead.start() for lead in _TRUNCATED_DETAIL_NOTE_LEAD.finditer(text, start, limit))
    return next((lead for lead in reversed(leads) if _TRUNCATED_DETAIL_NOTE.match(text, lead, limit)), limit)


def _bracket_value_end(text: str, start: int, opening: str, skip: re.Pattern[str], limit: int) -> int | None:
    closing: Final = _CLOSING_BRACKETS[opening]
    depth = 0  # rebind-ok: nesting depth of the bracket being matched
    position = start  # rebind-ok: scan cursor that jumps from one bracket to the next
    while (stop := _skipped_to(text, position, skip, limit)) < limit:
        if text[stop] == opening:
            depth += 1
        elif text[stop] == closing and depth > 1:
            depth -= 1
        elif text[stop] == closing:
            return stop + 1
        else:
            return None
        position = stop + 1
    return None


def _skipped_to(text: str, position: int, skip: re.Pattern[str], limit: int) -> int:
    skipped: Final = skip.match(text, position, limit)
    return position if skipped is None else skipped.end()


def _validated_error_dict(value: object) -> dict[str, object] | None:  # mutable-ok: validated dict copy
    if not isinstance(value, dict):
        return None
    try:
        return _ERROR_BODY.validate_python(value)
    except ValidationError:
        return None


def relayed_provider_specific_fields(
    exc: object,
) -> dict[str, object] | None:  # mutable-ok: ProxyException.provider_specific_fields is a dict
    carried: Final = _validated_error_dict(getattr(exc, "provider_specific_fields", None))
    relayed: Final = {
        **_error_body_provider_specific_fields(exc),
        **(carried or {}),
    }
    return redacted_provider_specific_fields(relayed) if relayed else None


def redacted_provider_specific_fields(
    carried: object,
) -> dict[str, object] | None:  # mutable-ok: ProxyException.provider_specific_fields is a dict
    validated: Final = _validated_error_dict(carried)
    if validated is None:
        return None
    redacted: Final = _validated_error_dict(redact_internal_details_from_client_fields(validated))
    if redacted is None:
        return None
    return redacted if _is_json_compliant(redacted) else None


def redact_prompt_fields_from_provider_specific_fields(
    fields: Mapping[str, object], marker: str = REDACTED_BY_LITELM_STRING
) -> Mapping[str, object]:
    return _ERROR_BODY.validate_python(redact_prompt_fields_from_provider_error(fields, marker))


def redact_prompt_fields_from_provider_error(
    fields: object,
    marker: str = REDACTED_BY_LITELM_STRING,
) -> object:
    if not isinstance(fields, (Mapping, list)):
        return fields
    return map_nested_error_strings(
        _OBJECT_MAPPING.validate_python(fields)
        if isinstance(fields, Mapping)
        else _OBJECT_LIST.validate_python(fields),
        lambda text: redact_prompt_leaks_in_error_string(text, marker),
        redacted_keys=PROMPT_BEARING_PROVIDER_ERROR_KEYS,
        marker=marker,
    )


def map_nested_error_strings(
    value: object,
    transform: Callable[[str], str] | None = None,
    *,
    redacted_keys: frozenset[str] = frozenset(),
    marker: str = REDACTED_BY_LITELM_STRING,
) -> object:
    if transform is not None and isinstance(value, str):
        return transform(value)
    if not isinstance(value, (Mapping, list)):
        return value
    root: Final[dict[object, object] | list[object]] = (  # mutable-ok: iterative tree copy avoids recursion limit
        {} if isinstance(value, Mapping) else []
    )
    stack: Final[list[tuple[object, dict[object, object] | list[object]]]] = [  # mutable-ok: explicit DFS work stack
        (value, root)
    ]
    while stack:
        current, target = stack.pop()
        if isinstance(current, Mapping) and isinstance(target, dict):
            for key, item in _OBJECT_MAPPING.validate_python(current).items():
                if isinstance(key, str) and key.lower() in redacted_keys:
                    target[key] = marker
                elif transform is not None and isinstance(item, str):
                    target[key] = transform(item)
                elif isinstance(item, Mapping):
                    child_dict: dict[object, object] = {}  # mutable-ok: populated iteratively from work stack
                    target[key] = child_dict
                    stack.append((_OBJECT_MAPPING.validate_python(item), child_dict))
                elif isinstance(item, list):
                    child_list: list[object] = []  # mutable-ok: populated iteratively from work stack
                    target[key] = child_list
                    stack.append((_OBJECT_LIST.validate_python(item), child_list))
                else:
                    target[key] = item
        elif isinstance(current, list) and isinstance(target, list):
            for item in _OBJECT_LIST.validate_python(current):
                if transform is not None and isinstance(item, str):
                    target.append(transform(item))
                elif isinstance(item, Mapping):
                    child_dict_item: dict[object, object] = {}  # mutable-ok: populated iteratively from work stack
                    target.append(child_dict_item)
                    stack.append((_OBJECT_MAPPING.validate_python(item), child_dict_item))
                elif isinstance(item, list):
                    child_list_item: list[object] = []  # mutable-ok: populated iteratively from work stack
                    target.append(child_list_item)
                    stack.append((_OBJECT_LIST.validate_python(item), child_list_item))
                else:
                    target.append(item)
    return root


def _is_dict(value: object) -> bool:
    return isinstance(value, dict)


def _error_body_provider_specific_fields(exc: object) -> Mapping[str, object]:
    body: Final[object] = getattr(exc, "body", None)
    fallback: Final[object] = getattr(exc, PROVIDER_ERROR_BODY_ATTRIBUTE, None)
    error_object: Final = _validated_error_dict(body if _is_dict(body) else fallback)
    if error_object is None:
        return _NO_PROVIDER_SPECIFIC_FIELDS
    declared: Final = _validated_error_dict(error_object.get("provider_specific_fields"))
    if declared is not None:
        return declared
    return _openai_error_object_extras(error_object)


def _is_json_compliant(fields: Mapping[str, object]) -> bool:
    try:
        _ = json.dumps(fields, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _openai_error_object_extras(error_object: Mapping[str, object]) -> Mapping[str, object]:
    relayable: Final = error_object.keys() if isinstance(error_object.get("message"), str) else {"code"}
    return MappingProxyType(
        {key: value for key, value in error_object.items() if key in relayable and _is_provider_specific(key, value)}
    )


def _is_provider_specific(key: str, value: object) -> bool:
    if key == "code":
        return value not in (None, "") and http_error_status(value) is None
    return key not in _OPENAI_ERROR_OBJECT_FIELDS
