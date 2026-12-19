import json
import re
from collections.abc import Mapping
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
    {"input", "messages", "prompt", "input_value", "contents", "system", "instructions", "content"}
)


# Quoted-key form: ``"input"`` / ``'messages'`` / ``"prompt"`` followed by
# ``:``. Covers JSON bodies and Python dict-reprs in provider error strings.
# ``prompt`` is included for ``/v1/completions``-style payloads where the user
# input lives under a top-level ``prompt`` key rather than ``messages``.
_ERROR_MESSAGE_PROMPT_LEAK_KEYS: Final = ("input", "messages", "prompt")


# Assignment-style keys: Pydantic v2 validation errors render the offending
# value as ``input_value=<repr>`` inside ``[type=..., input_value=...,
# input_type=...]``. The same prompt body that would appear under an
# ``"input"`` JSON key is echoed here as a Python repr, so we redact it
# under the same store_prompts_in_spend_logs gate.
_ERROR_MESSAGE_ASSIGN_LEAK_KEYS: Final = ("input_value",)


_SENSITIVE_KEY_START_PATTERN: Final = re.compile(
    r"(?:"
    r"['\"](?:" + "|".join(_ERROR_MESSAGE_PROMPT_LEAK_KEYS) + r")['\"]\s*:\s*"
    r"|"
    r"\b(?:" + "|".join(_ERROR_MESSAGE_ASSIGN_LEAK_KEYS) + r")\s*=\s*"
    r")"
)


def _scan_quoted_string_end(text: str, start: int, quote: str) -> int:
    """
    Given ``text[start] == quote`` (``'`` or ``"``), return the index just
    past the matching close quote, honoring backslash escapes. Returns
    ``-1`` if unterminated.
    """
    n: Final = len(text)
    i = start + 1
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == quote:
            return i + 1
        i += 1
    return -1


def _scan_balanced_value_end(text: str, start: int) -> int:
    """
    Given ``text[start]`` is ``[``, ``{``, ``'`` or ``"``, return the index
    just past the matching close, accounting for nested brackets and
    quoted strings (with escape sequences). Returns ``-1`` if the
    structure is unterminated.

    Implemented iteratively (no self-recursion): the bracket scanner
    inlines a quote-skip helper rather than re-entering itself, since
    JSON-style values cannot contain another bracket *as a first char*
    inside a quoted string — only the quote-skip case can occur.
    """
    n: Final = len(text)
    if start >= n:
        return -1
    first: Final = text[start]
    if first in ("'", '"'):
        return _scan_quoted_string_end(text, start, first)
    if first == "[":
        close = "]"
    elif first == "{":
        close = "}"
    else:
        return -1
    depth = 0
    i = start
    while i < n:
        c = text[i]
        if c in ("'", '"'):
            end = _scan_quoted_string_end(text, i, c)
            if end == -1:
                return -1
            i = end
            continue
        if c == first:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


_PROVIDER_ERROR_PROMPT_KEY_PATTERN: Final = re.compile(
    r"(?:"
    r"['\"](?:" + "|".join(sorted(PROMPT_BEARING_PROVIDER_ERROR_KEYS)) + r")['\"]\s*:\s*"
    r"|"
    r"\b(?:" + "|".join(_ERROR_MESSAGE_ASSIGN_LEAK_KEYS) + r")\s*=\s*"
    r")",
    re.IGNORECASE,
)


def redact_prompt_leaks_in_error_string(text: str, marker: str = REDACTED_BY_LITELM_STRING) -> str:
    """
    Strip echoed request input from provider error strings.

    Provider validation errors (e.g. OpenAI ``RateLimitError`` carrying 178
    pydantic validation errors, each with its own ``'input': [...]`` field)
    embed the full request body in their message. When prompts must not be
    stored in spend logs, that echo is a back-door leak.

    Two leak shapes are handled:

    - Quoted-key form — ``"<key>": <value>`` where ``key`` is ``input``,
      ``messages`` or ``prompt`` (covers JSON bodies, Python dict-reprs,
      and ``/v1/completions`` payloads).
    - Assignment form — ``input_value=<value>`` from Pydantic v2 validation
      errors, which render the offending value as a Python repr inside
      ``[type=..., input_value=..., input_type=...]``.

    The value scan understands nested ``[]`` / ``{}`` and quoted strings,
    so multi-modal payloads (``'messages': [{'content': [{...}]}]``) and
    user text containing brackets (``"secret[123"``) are handled correctly.
    """
    return _redact_values_after_keys(text, _SENSITIVE_KEY_START_PATTERN, marker)


def redact_prompt_keys_in_provider_error_text(text: str, marker: str = REDACTED_BY_LITELM_STRING) -> str:
    return _redact_values_after_keys(text, _PROVIDER_ERROR_PROMPT_KEY_PATTERN, marker)


def _redact_values_after_keys(text: str, key_pattern: re.Pattern[str], marker: str) -> str:
    if not text:
        return text
    redaction: Final = f'"{marker}"'
    out: Final[list[str]] = []
    n: Final = len(text)
    pos = 0
    while pos < n:
        m = key_pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.end()])
        v_start = m.end()
        if v_start >= n:
            break
        first = text[v_start]
        if first in ("[", "{", "'", '"'):
            v_end = _scan_balanced_value_end(text, v_start)
            if v_end == -1:
                # Unterminated value — redact through the rest of the string
                # so a malformed leak can't slip past.
                out.append(redaction)
                pos = n
                break
            out.append(redaction)
            pos = v_end
        else:
            # Unquoted scalar (number, null, bare identifier) — not a leak
            # carrier, leave intact and resume after the key match.
            pos = v_start
    return "".join(out)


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
                    target[key] = redact_prompt_keys_in_provider_error_text(item, marker)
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
                    target.append(redact_prompt_keys_in_provider_error_text(item, marker))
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
