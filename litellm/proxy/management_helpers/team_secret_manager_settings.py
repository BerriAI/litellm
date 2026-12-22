"""Keep the credentials in a team's ``secret_manager_settings`` out of team API responses.

The proxy reads the stored settings from the team row when it writes or deletes a key's secret, so
the stored values stay intact and only what the team endpoints hand back is masked. Clients like the
dashboard send the masked settings back on save, so an update that sends them back unchanged keeps the
stored settings, and one that changes them while still holding a marker is refused.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, TypeVar

from pydantic import BaseModel

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy.common_utils.callback_config_validation import CALLBACK_VARS_REDACTED, object_sequence
from litellm.proxy.common_utils.callback_utils import is_sensitive_callback_key

SECRET_MANAGER_SETTINGS: Final = "secret_manager_settings"

_RowT = TypeVar("_RowT", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class MaskedSecretsInChangedSettings:
    detail: str = (
        f"secret_manager_settings can only keep {CALLBACK_VARS_REDACTED} credentials when it is sent back unchanged. "
        "Send every credential again to change these settings"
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
        if value is not None and is_sensitive_callback_key(key)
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


def _nested_values(settings: object) -> Sequence[object]:
    fields: Final = as_str_mapping(settings)
    return tuple(fields.values()) if fields is not None else object_sequence(settings) or ()


def _has_masked_value(settings: object, depth: int = 0) -> bool:
    if settings == CALLBACK_VARS_REDACTED:
        return True
    return depth < DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER and any(
        _has_masked_value(value, depth + 1) for value in _nested_values(settings)
    )


def _settings_to_store(sent: object, stored: object) -> object:
    if sent == _with_secrets_masked(stored):
        return stored
    if _has_masked_value(sent):
        return MaskedSecretsInChangedSettings()
    return sent


def team_update_with_stored_secrets(request: _RowT, stored_team: BaseModel) -> _RowT | MaskedSecretsInChangedSettings:
    stored: Final = (as_str_mapping(attribute_or_none(stored_team, "metadata")) or {}).get(SECRET_MANAGER_SETTINGS)
    metadata: Final = as_str_mapping(attribute_or_none(request, "metadata")) or {}
    top_level: Final = attribute_or_none(request, SECRET_MANAGER_SETTINGS)
    in_metadata: Final = _settings_to_store(metadata.get(SECRET_MANAGER_SETTINGS), stored)
    at_top_level: Final = _settings_to_store(top_level, stored)
    if isinstance(in_metadata, MaskedSecretsInChangedSettings):
        return in_metadata
    if isinstance(at_top_level, MaskedSecretsInChangedSettings):
        return at_top_level
    return request.model_copy(
        update={
            **(
                {"metadata": {**metadata, SECRET_MANAGER_SETTINGS: in_metadata}}
                if SECRET_MANAGER_SETTINGS in metadata
                else {}
            ),
            **({} if top_level is None else {SECRET_MANAGER_SETTINGS: at_top_level}),
        }
    )
