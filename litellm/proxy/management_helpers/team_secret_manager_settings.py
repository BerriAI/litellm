"""Keep the credentials in a team's ``secret_manager_settings`` out of team API responses.

The proxy reads the stored settings from the team row when it writes or deletes a key's secret, so
the stored values stay intact and only what the team endpoints hand back is masked. Clients like the
dashboard send the masked settings back on save, so each masked value a request sends takes the stored
value at the same spot, and one with nothing stored there is refused.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Final, TypeVar

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy.common_utils.callback_config_validation import CALLBACK_VARS_REDACTED, object_sequence
from litellm.proxy.common_utils.callback_utils import is_sensitive_callback_key

SECRET_MANAGER_SETTINGS: Final = "secret_manager_settings"
_SETTINGS_KEY: Final = re.compile(rf"{SECRET_MANAGER_SETTINGS}\\*['\"]\s*:")

_RowT = TypeVar("_RowT", bound=BaseModel)
_NOTHING_STORED: Final = object()
MASKED_SECRET_WITHOUT_STORED_VALUE: Final = (
    f"secret_manager_settings holds {CALLBACK_VARS_REDACTED} where no stored credential can be put back, "
    "because this team has none there or the list entry holding it changed. Send the credential itself instead"
)


_SECRET_REFERENCE_PREFIXES: Final = ("os.environ/", "oidc/")
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_FIELDS_WITHOUT_CREDENTIALS: Final = frozenset({"aws_session_tags"})


def _holds_a_secret(value: object) -> bool:
    return value not in (None, "") and not (isinstance(value, str) and value.startswith(_SECRET_REFERENCE_PREFIXES))


def _shown_value(key: str, value: object, depth: int) -> object:
    if key in _FIELDS_WITHOUT_CREDENTIALS:
        return value
    if _holds_a_secret(value) and is_sensitive_callback_key(key):
        return CALLBACK_VARS_REDACTED
    return _with_secrets_masked(value, depth + 1)


def _with_secrets_masked(settings: object, depth: int = 0) -> object:
    fields: Final = as_str_mapping(settings)
    items: Final = object_sequence(settings)
    if fields is None and items is None:
        return settings
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return CALLBACK_VARS_REDACTED
    if fields is None:
        return [_with_secrets_masked(item, depth + 1) for item in items or ()]
    return {key: _shown_value(key, value, depth) for key, value in fields.items()}


def _shown_settings(settings: object) -> object:
    if isinstance(settings, str) and _holds_a_secret(settings):
        return CALLBACK_VARS_REDACTED
    return _with_secrets_masked(settings)


def team_without_secrets(team: _RowT) -> _RowT:
    metadata: Final = as_str_mapping(attribute_or_none(team, "metadata"))
    if metadata is None or SECRET_MANAGER_SETTINGS not in metadata:
        return team
    return team.model_copy(
        update={"metadata": {**metadata, SECRET_MANAGER_SETTINGS: _shown_settings(metadata[SECRET_MANAGER_SETTINGS])}}
    )


def _is_malformed_json(text: str) -> bool:
    try:
        json.loads(text, parse_int=str)
    except json.JSONDecodeError:
        return True
    except (RecursionError, ValueError):
        return False
    return False


def _json_text_without_secrets(text: str, depth: int) -> str:
    if SECRET_MANAGER_SETTINGS not in text:
        return text
    try:
        decoded: Final = _JSON_VALUE.validate_json(text)
    except ValidationError:
        return CALLBACK_VARS_REDACTED if _SETTINGS_KEY.search(text) and not _is_malformed_json(text) else text
    masked: Final = without_secret_manager_secrets(decoded, depth + 1)
    return text if masked == decoded else json.dumps(masked)


def without_secret_manager_secrets(value: object, depth: int = 0) -> object:
    if isinstance(value, str):
        return _json_text_without_secrets(value, depth)
    fields: Final = as_str_mapping(value)
    items: Final = object_sequence(value)
    if fields is None and items is None:
        return value
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return CALLBACK_VARS_REDACTED if _SETTINGS_KEY.search(str(value)) else value
    if fields is None:
        return [without_secret_manager_secrets(item, depth + 1) for item in items or ()]
    return {
        key: _shown_settings(nested)
        if key == SECRET_MANAGER_SETTINGS
        else without_secret_manager_secrets(nested, depth + 1)
        for key, nested in fields.items()
    }


def with_secret_manager_settings_from(source: object, masked: object, depth: int = 0) -> object:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return masked
    source_fields: Final = as_str_mapping(source)
    masked_fields: Final = as_str_mapping(masked)
    if source_fields is not None and masked_fields is not None:
        return {
            key: source_fields[key]
            if key == SECRET_MANAGER_SETTINGS and key in source_fields
            else with_secret_manager_settings_from(source_fields.get(key), nested, depth + 1)
            for key, nested in masked_fields.items()
        }
    source_items: Final = object_sequence(source)
    masked_items: Final = object_sequence(masked)
    if source_items is None or masked_items is None or len(source_items) != len(masked_items):
        return masked
    return [
        with_secret_manager_settings_from(source_item, masked_item, depth + 1)
        for source_item, masked_item in zip(source_items, masked_items, strict=True)
    ]


def organization_without_team_secrets(organization: _RowT) -> _RowT:
    teams: Final = object_sequence(attribute_or_none(organization, "teams"))
    if teams is None:
        return organization
    return organization.model_copy(
        update={"teams": [team_without_secrets(team) if isinstance(team, BaseModel) else team for team in teams]}
    )


def _restored_item(sent: object, stored_items: Sequence[object], depth: int) -> object:
    matches: Final = tuple(item for item in stored_items if _with_secrets_masked(item, depth) == sent)
    return matches[0] if matches and all(match == matches[0] for match in matches) else sent


def _restored(sent: object, stored: object, depth: int = 0) -> object:
    if sent == CALLBACK_VARS_REDACTED:
        return sent if stored is _NOTHING_STORED else stored
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return sent
    fields: Final = as_str_mapping(sent)
    items: Final = object_sequence(sent)
    if fields is None and items is None:
        return sent
    if fields is None:
        if sent == _with_secrets_masked(stored, depth):
            return stored
        return [_restored_item(item, object_sequence(stored) or (), depth + 1) for item in items or ()]
    stored_fields: Final = as_str_mapping(stored) or {}
    return {key: _restored(value, stored_fields.get(key, _NOTHING_STORED), depth + 1) for key, value in fields.items()}


def _nested_values(settings: object) -> Sequence[object]:
    fields: Final = as_str_mapping(settings)
    return tuple(fields.values()) if fields is not None else object_sequence(settings) or ()


def _has_masked_value(settings: object, depth: int = 0) -> bool:
    if settings == CALLBACK_VARS_REDACTED:
        return True
    return depth < DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER and any(
        _has_masked_value(value, depth + 1) for value in _nested_values(settings)
    )


def _adds_masked_value(settings: object, stored: object, depth: int = 0) -> bool:
    if settings == stored:
        return False
    if settings == CALLBACK_VARS_REDACTED:
        return True
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return False
    fields: Final = as_str_mapping(settings)
    if fields is None:
        stored_items: Final = object_sequence(stored) or ()
        return any(
            item not in stored_items and _has_masked_value(item, depth + 1) for item in object_sequence(settings) or ()
        )
    stored_fields: Final = as_str_mapping(stored) or {}
    return any(
        _adds_masked_value(value, stored_fields.get(key, _NOTHING_STORED), depth + 1) for key, value in fields.items()
    )


def _sent_settings(request: BaseModel) -> tuple[Mapping[str, object], object]:
    return as_str_mapping(attribute_or_none(request, "metadata")) or {}, attribute_or_none(
        request, SECRET_MANAGER_SETTINGS
    )


def _stored_settings(stored_team: BaseModel | None) -> object:
    return (as_str_mapping(attribute_or_none(stored_team, "metadata")) or {}).get(
        SECRET_MANAGER_SETTINGS, _NOTHING_STORED
    )


def team_request_with_stored_secrets(request: _RowT, stored_team: BaseModel) -> _RowT:
    stored: Final = _stored_settings(stored_team)
    metadata, top_level = _sent_settings(request)
    return request.model_copy(
        update={
            **(
                {
                    "metadata": {
                        **metadata,
                        SECRET_MANAGER_SETTINGS: _restored(metadata[SECRET_MANAGER_SETTINGS], stored),
                    }
                }
                if SECRET_MANAGER_SETTINGS in metadata
                else {}
            ),
            **({} if top_level is None else {SECRET_MANAGER_SETTINGS: _restored(top_level, stored)}),
        }
    )


def adds_masked_secrets(request: BaseModel, stored_team: BaseModel | None) -> bool:
    stored: Final = _stored_settings(stored_team)
    metadata, top_level = _sent_settings(request)
    return _adds_masked_value(metadata.get(SECRET_MANAGER_SETTINGS), stored) or _adds_masked_value(top_level, stored)
