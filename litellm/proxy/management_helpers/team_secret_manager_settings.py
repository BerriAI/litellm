"""Keep the credentials in a team's ``secret_manager_settings`` out of team API responses.

The proxy reads the stored settings from the team row when it writes or deletes a key's secret, so
the stored values stay intact and only what the team endpoints hand back is masked. Clients like the
dashboard send the masked settings back on save, so each masked value a request sends takes the stored
value at the same spot, and one with nothing stored there is refused.
"""

from collections.abc import Mapping, Sequence
from typing import Final, TypeVar

from pydantic import BaseModel

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy.common_utils.callback_config_validation import CALLBACK_VARS_REDACTED, object_sequence
from litellm.proxy.common_utils.callback_utils import is_sensitive_callback_key

SECRET_MANAGER_SETTINGS: Final = "secret_manager_settings"

_RowT = TypeVar("_RowT", bound=BaseModel)
_NOTHING_STORED: Final = object()
MASKED_SECRET_WITHOUT_STORED_VALUE: Final = (
    f"secret_manager_settings holds {CALLBACK_VARS_REDACTED} where no stored credential can be put back, "
    "because this team has none there or the list holding it changed. Send the credential itself instead"
)


def _with_secrets_masked(settings: object, depth: int = 0) -> object:
    fields: Final = as_str_mapping(settings)
    items: Final = object_sequence(settings)
    if fields is None and items is None:
        return settings
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return CALLBACK_VARS_REDACTED
    if fields is None:
        return [_with_secrets_masked(item, depth + 1) for item in items or ()]
    return {
        key: CALLBACK_VARS_REDACTED
        if value not in (None, "") and is_sensitive_callback_key(key)
        else _with_secrets_masked(value, depth + 1)
        for key, value in fields.items()
    }


def team_without_secrets(team: _RowT) -> _RowT:
    metadata: Final = as_str_mapping(attribute_or_none(team, "metadata"))
    if metadata is None or SECRET_MANAGER_SETTINGS not in metadata:
        return team
    return team.model_copy(
        update={
            "metadata": {**metadata, SECRET_MANAGER_SETTINGS: _with_secrets_masked(metadata[SECRET_MANAGER_SETTINGS])}
        }
    )


def organization_without_team_secrets(organization: _RowT) -> _RowT:
    teams: Final = object_sequence(attribute_or_none(organization, "teams"))
    if teams is None:
        return organization
    return organization.model_copy(
        update={"teams": [team_without_secrets(team) if isinstance(team, BaseModel) else team for team in teams]}
    )


def _restored(sent: object, stored: object, depth: int = 0) -> object:
    if sent == CALLBACK_VARS_REDACTED:
        return sent if stored is _NOTHING_STORED else stored
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return sent
    fields: Final = as_str_mapping(sent)
    if fields is None:
        return stored if object_sequence(sent) is not None and sent == _with_secrets_masked(stored, depth) else sent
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


def _sent_settings(request: BaseModel) -> tuple[Mapping[str, object], object]:
    return as_str_mapping(attribute_or_none(request, "metadata")) or {}, attribute_or_none(
        request, SECRET_MANAGER_SETTINGS
    )


def team_request_with_stored_secrets(request: _RowT, stored_team: BaseModel) -> _RowT:
    stored: Final = (as_str_mapping(attribute_or_none(stored_team, "metadata")) or {}).get(
        SECRET_MANAGER_SETTINGS, _NOTHING_STORED
    )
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


def holds_masked_secrets(request: BaseModel) -> bool:
    metadata, top_level = _sent_settings(request)
    return _has_masked_value(metadata.get(SECRET_MANAGER_SETTINGS)) or _has_masked_value(top_level)
