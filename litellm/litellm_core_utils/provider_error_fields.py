import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm._logging import redact_internal_details_from_client_fields
from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE
from litellm.litellm_core_utils.core_helpers import http_error_status

_ERROR_BODY: Final = TypeAdapter(dict[str, object])
_NO_PROVIDER_SPECIFIC_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_OPENAI_ERROR_OBJECT_FIELDS: Final = frozenset(
    {"object", "message", "type", "param", "code", "provider_specific_fields"}
)


def relayed_provider_specific_fields(
    exc: object,
) -> dict[str, object] | None:  # mutable-ok: ProxyException.provider_specific_fields is a dict
    carried: Final[object] = getattr(exc, "provider_specific_fields", None)
    relayed: Final = {
        **_error_body_provider_specific_fields(exc),
        **(_ERROR_BODY.validate_python(carried) if isinstance(carried, dict) else {}),
    }
    return redacted_provider_specific_fields(relayed) if relayed else None


def redacted_provider_specific_fields(
    carried: object,
) -> dict[str, object] | None:  # mutable-ok: ProxyException.provider_specific_fields is a dict
    if not isinstance(carried, dict):
        return None
    redacted: Final = _ERROR_BODY.validate_python(
        redact_internal_details_from_client_fields(_ERROR_BODY.validate_python(carried))
    )
    return redacted if _is_json_compliant(redacted) else None


def _error_body_provider_specific_fields(exc: object) -> Mapping[str, object]:
    body: Final[object] = getattr(exc, "body", None)
    carried: Final[object] = body if isinstance(body, Mapping) else getattr(exc, PROVIDER_ERROR_BODY_ATTRIBUTE, None)
    if not isinstance(carried, dict):
        return _NO_PROVIDER_SPECIFIC_FIELDS
    error_object: Final = _ERROR_BODY.validate_python(carried)
    declared: Final = error_object.get("provider_specific_fields")
    if isinstance(declared, dict):
        return _ERROR_BODY.validate_python(declared)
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
