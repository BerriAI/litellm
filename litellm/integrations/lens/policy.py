from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

LENS_ENABLED_METADATA_KEY: Final = "lens_enabled"
LENS_LOGGING_POLICY_PARAM: Final = "_lens_logging_policy"
LENS_USER_EXCLUDED: Final = "lens_admin_excluded"
LENS_USER_OPTED_OUT: Final = "lens_self_opted_out"
LENS_USER_PRIVACY_FIELDS: Final = frozenset((LENS_USER_EXCLUDED, LENS_USER_OPTED_OUT))


def preserve_lens_privacy_fields(incoming: object, stored: object) -> Mapping[str, object]:
    fields: Final = as_str_mapping(incoming) or {}
    previous: Final = as_str_mapping(stored) or {}
    return {
        **{key: value for key, value in fields.items() if key not in LENS_USER_PRIVACY_FIELDS},
        **{flag: previous[flag] for flag in LENS_USER_PRIVACY_FIELDS if flag in previous},
    }


def lens_user_opted_out(metadata: object) -> bool:
    fields: Final = as_str_mapping(metadata)
    return fields is not None and any(fields.get(flag) is True for flag in LENS_USER_PRIVACY_FIELDS)


@dataclass(frozen=True, slots=True)
class LensLoggingPolicy:
    enabled: bool


class LensLoggingSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    lens_enabled: StrictBool | None = None


class _AuthMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, from_attributes=True)

    metadata: Mapping[str, object] | None = None
    team_metadata: Mapping[str, object] | None = None


def lens_logging_metadata_error(metadata: Mapping[str, object] | None) -> str | None:
    try:
        LensLoggingSettings.model_validate(metadata or {})
    except ValidationError:
        return "metadata.lens_enabled must be a boolean or null"
    return None


def _enabled_override(metadata: Mapping[str, object] | None) -> bool | None:
    try:
        return LensLoggingSettings.model_validate(metadata or {}).lens_enabled
    except ValidationError:
        return None


def lens_logging_enabled(auth: UserAPIKeyAuth) -> bool:
    if auth.user_id and auth.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS and not auth.lens_user_collection_allowed:
        return False
    authenticated: Final = _AuthMetadata.model_validate(auth)
    key_override: Final = _enabled_override(authenticated.metadata)
    if key_override is not None:
        return key_override
    team_default: Final = _enabled_override(authenticated.team_metadata)
    if team_default is not None:
        return team_default
    return True


def _authenticated_key(metadata: object) -> UserAPIKeyAuth | None:
    fields: Final = as_str_mapping(metadata)
    if fields is None:
        return None
    auth: Final = fields.get("user_api_key_auth")
    return auth if isinstance(auth, UserAPIKeyAuth) else None


def lens_logging_enabled_for_call(kwargs: Mapping[str, object]) -> bool:
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    auth: Final = _authenticated_key(params.get("metadata")) or _authenticated_key(params.get("litellm_metadata"))
    if auth is not None:
        return lens_logging_enabled(auth)
    policy: Final = params.get(LENS_LOGGING_POLICY_PARAM)
    if isinstance(policy, LensLoggingPolicy):
        return policy.enabled
    return True
