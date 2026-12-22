import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import redact_internal_details_from_client_fields
from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE, REDACTED_BY_LITELM_STRING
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
    r"\\[\"'](?i:" + _PROMPT_KEYS + r")\\[\"']\s*:\s*"
    r"|\"(?i:" + _PROMPT_KEYS + r")[\"']\s*:\s*"
    r"|'(?i:" + _PROMPT_KEYS + r")[\"']\s*:\s*"
    r"|i(?<!\wi)(?i:nput_value)\s*=\s*"
    r"|I(?<!\wI)(?i:nput_value)\s*=\s*"
)
_QUOTES: Final = ('"', "'")
_CLOSING_BRACKETS: Final = MappingProxyType({"[": "]", "{": "}"})


def _string_body(quote: str) -> str:
    return "[^" + quote + r"\\]*(?:\\.[^" + quote + r"\\]*)*"


def _backslashed(quote: str) -> str:
    return r"\\" + quote


def _escaped_string_body(quote: str) -> str:
    plain: Final = "[^" + quote + r"\\]"
    return plain + "*(?:(?:" + r"\\" + plain + r"|\\\\(?:\\.|" + plain + "))" + plain + "*)*"


def _bracket_skip(opening: str, escaped_quote: str) -> re.Pattern[str]:
    brackets: Final = re.escape(opening + _CLOSING_BRACKETS[opening])
    plain: Final = "[^" + brackets + (_backslashed(escaped_quote) if escaped_quote else "\"'") + "]*"
    escaped_string: Final = (
        _backslashed(escaped_quote) + _escaped_string_body(escaped_quote) + _backslashed(escaped_quote)
    )
    strings: Final = (
        escaped_string + r"|\\[^" + escaped_quote + "]"
        if escaped_quote
        else "|".join(quote + _string_body(quote) + quote for quote in _QUOTES)
    )
    return re.compile(plain + "(?:(?:" + strings + ")" + plain + ")*", re.DOTALL)


_STRING_END: Final = MappingProxyType({quote: re.compile(_string_body(quote) + quote, re.DOTALL) for quote in _QUOTES})
_ESCAPED_STRING_END: Final = MappingProxyType(
    {quote: re.compile(_escaped_string_body(quote) + _backslashed(quote), re.DOTALL) for quote in _QUOTES}
)
_BRACKET_SKIP: Final = MappingProxyType(
    {
        (opening, escaped_quote): _bracket_skip(opening, escaped_quote)
        for opening, escaped_quote in product(_CLOSING_BRACKETS, ("", *_QUOTES))
    }
)


@dataclass(frozen=True, slots=True)
class _PromptValue:
    end: int
    escaped_quote: str


def redact_prompt_leaks_in_error_string(text: str, marker: str = REDACTED_BY_LITELM_STRING) -> str:
    """
    Strip echoed request input from provider error strings and from the strings inside a provider error's fields.

    The value after every quoted prompt-bearing key (``"input": ...``, ``'Messages': [...]``, any case) and after
    Pydantic's ``input_value=`` is replaced in place. A key written with backslash-escaped quotes (a JSON body
    embedded in a JSON string) gets a replacement escaped the same way, so the surrounding text stays valid.
    """
    if not text:
        return text
    return "".join(_pieces_with_prompt_values_redacted(text, marker))


def _pieces_with_prompt_values_redacted(text: str, marker: str) -> Iterator[str]:
    position = 0  # rebind-ok: scan cursor that moves past each key and redacted value
    while (key := _PROMPT_KEY.search(text, position)) is not None:
        value = _prompt_value(text, key)
        yield text[position : key.end()]
        if value is not None:
            yield _redaction(marker, value.escaped_quote)
        position = key.end() if value is None else value.end
    yield text[position:]


def _redaction(marker: str, escaped_quote: str) -> str:
    if escaped_quote:
        return f"\\{escaped_quote}{marker}\\{escaped_quote}"
    return f'"{marker}"'


def _prompt_value(text: str, key: re.Match[str]) -> _PromptValue | None:
    start: Final = key.end()
    first: Final = text[start : start + 1]
    escaped_value_quote: Final = text[start + 1 : start + 2] if first == "\\" else ""
    key_quote: Final = text[key.start() + 1] if text[key.start()] == "\\" else ""
    if escaped_value_quote in _QUOTES:
        string_end: Final = _ESCAPED_STRING_END[escaped_value_quote].match(text, start + 2)
        return _PromptValue(len(text) if string_end is None else string_end.end(), escaped_value_quote)
    if first in _CLOSING_BRACKETS:
        bracket_end: Final = _bracket_value_end(text, start, first, _BRACKET_SKIP[first, key_quote])
        return _PromptValue(len(text) if bracket_end is None else bracket_end, key_quote)
    if first in _QUOTES and not key_quote:
        quoted_end: Final = _STRING_END[first].match(text, start + 1)
        return _PromptValue(len(text) if quoted_end is None else quoted_end.end(), "")
    return None


def _bracket_value_end(text: str, start: int, opening: str, skip: re.Pattern[str]) -> int | None:
    closing: Final = _CLOSING_BRACKETS[opening]
    depth = 0  # rebind-ok: nesting depth of the bracket being matched
    position = start  # rebind-ok: scan cursor that jumps from one bracket to the next
    while (stop := _skipped_to(text, position, skip)) < len(text):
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


def _skipped_to(text: str, position: int, skip: re.Pattern[str]) -> int:
    skipped: Final = skip.match(text, position)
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
    root: Final[dict[object, object] | list[object]] = (  # mutable-ok: populated iteratively from work stack
        {} if isinstance(fields, Mapping) else []
    )
    initial: Final[object] = (
        _OBJECT_MAPPING.validate_python(fields) if isinstance(fields, Mapping) else _OBJECT_LIST.validate_python(fields)
    )
    stack: Final[list[tuple[object, dict[object, object] | list[object]]]] = [  # mutable-ok: explicit DFS work stack
        (initial, root)
    ]
    while stack:
        current, target = stack.pop()
        if isinstance(current, Mapping) and isinstance(target, dict):
            for key, item in _OBJECT_MAPPING.validate_python(current).items():
                if isinstance(key, str) and key.lower() in PROMPT_BEARING_PROVIDER_ERROR_KEYS:
                    target[key] = marker
                elif isinstance(item, Mapping):
                    child_dict: dict[object, object] = {}  # mutable-ok: populated iteratively from work stack
                    target[key] = child_dict
                    stack.append((_OBJECT_MAPPING.validate_python(item), child_dict))
                elif isinstance(item, list):
                    child_list: list[object] = []  # mutable-ok: populated iteratively from work stack
                    target[key] = child_list
                    stack.append((_OBJECT_LIST.validate_python(item), child_list))
                elif isinstance(item, str):
                    target[key] = redact_prompt_leaks_in_error_string(item, marker)
                else:
                    target[key] = item
        elif isinstance(current, list) and isinstance(target, list):
            for item in _OBJECT_LIST.validate_python(current):
                if isinstance(item, Mapping):
                    child_dict_item: dict[object, object] = {}  # mutable-ok: populated iteratively from work stack
                    target.append(child_dict_item)
                    stack.append((_OBJECT_MAPPING.validate_python(item), child_dict_item))
                elif isinstance(item, list):
                    child_list_item: list[object] = []  # mutable-ok: populated iteratively from work stack
                    target.append(child_list_item)
                    stack.append((_OBJECT_LIST.validate_python(item), child_list_item))
                elif isinstance(item, str):
                    target.append(redact_prompt_leaks_in_error_string(item, marker))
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
