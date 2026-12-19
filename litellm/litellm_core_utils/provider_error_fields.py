import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import redact_internal_details_from_client_fields
from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE, REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.core_helpers import http_error_status

_ERROR_BODY: Final = TypeAdapter(dict[str, object])
_OBJECT_ADAPTER: Final = TypeAdapter(object)
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[object, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])
_NO_PROVIDER_SPECIFIC_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_OPENAI_ERROR_OBJECT_FIELDS: Final = frozenset(
    {"object", "message", "type", "param", "code", "provider_specific_fields"}
)
PROMPT_BEARING_PROVIDER_ERROR_KEYS: Final = frozenset(
    {"input", "messages", "prompt", "input_value", "contents", "system", "instructions", "content", "flagged_input"}
)
_JSON_STYLES: Final = (
    ((",", ":"), False),
    ((", ", ": "), False),
    ((",", ":"), True),
    ((", ", ": "), True),
)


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


def _redact_json_prompt_string(value: str) -> str:
    stripped: Final = value.strip()
    if not stripped or stripped[0] not in ("{", "["):
        return value
    try:
        parsed: Final[object] = _OBJECT_ADAPTER.validate_json(value)
    except ValueError:
        return value
    if not isinstance(parsed, (Mapping, list)):
        return value
    typed_parsed: Final[object] = (
        _OBJECT_MAPPING.validate_python(parsed) if isinstance(parsed, Mapping) else _OBJECT_LIST.validate_python(parsed)
    )
    redacted: Final = redact_prompt_fields_from_provider_error(typed_parsed)
    if redacted == typed_parsed:
        return value
    separators, ensure_ascii = next(
        (
            style
            for style in _JSON_STYLES
            if json.dumps(typed_parsed, separators=style[0], ensure_ascii=style[1]) == stripped
        ),
        ((", ", ": "), False),
    )
    return json.dumps(redacted, separators=separators, ensure_ascii=ensure_ascii, default=str)


def redact_prompt_fields_from_provider_mapping(fields: Mapping[str, object]) -> Mapping[str, object]:
    return _ERROR_BODY.validate_python(redact_prompt_fields_from_provider_error(fields))


def redact_prompt_fields_from_provider_error(
    fields: object,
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
                    target[key] = REDACTED_BY_LITELM_STRING
                elif isinstance(item, Mapping):
                    child_dict: dict[object, object] = {}  # mutable-ok: populated iteratively from work stack
                    target[key] = child_dict
                    stack.append((_OBJECT_MAPPING.validate_python(item), child_dict))
                elif isinstance(item, list):
                    child_list: list[object] = []  # mutable-ok: populated iteratively from work stack
                    target[key] = child_list
                    stack.append((_OBJECT_LIST.validate_python(item), child_list))
                elif isinstance(item, str):
                    target[key] = _redact_json_prompt_string(item)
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
                    target.append(_redact_json_prompt_string(item))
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
