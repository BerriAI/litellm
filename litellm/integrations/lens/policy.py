import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS, PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

if TYPE_CHECKING:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.repositories.user_repository import UserRepository

LENS_ENABLED_METADATA_KEY: Final = "lens_enabled"
LENS_LOGGING_POLICY_PARAM: Final = "_lens_logging_policy"


@dataclass(frozen=True, slots=True)
class LensLoggingPolicy:
    enabled: bool
    owner_id: str | None = None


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


def lens_policy_for_auth(auth: UserAPIKeyAuth) -> LensLoggingPolicy:
    owner: Final = auth.user_id if auth.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS else None
    return LensLoggingPolicy(enabled=lens_logging_enabled(auth), owner_id=owner)


def lens_policy_for_call(kwargs: Mapping[str, object]) -> LensLoggingPolicy:
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    auth: Final = _authenticated_key(params.get("metadata")) or _authenticated_key(params.get("litellm_metadata"))
    if auth is not None:
        return lens_policy_for_auth(auth)
    policy: Final = params.get(LENS_LOGGING_POLICY_PARAM)
    return policy if isinstance(policy, LensLoggingPolicy) else LensLoggingPolicy(enabled=True)


async def _cached_blocked_owners(
    owners: frozenset[str], cache: "UserApiKeyCache", users: "UserRepository"
) -> frozenset[str]:
    from litellm.proxy.common_utils.user_api_key_cache import get_management_object_ttl
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.rust_bridge._rust import RedisStoreError

    keys: Final = {owner: AuthObject.lens_user_privacy(owner) for owner in owners}
    local: Final = {owner: cache.get_local(key) for owner, key in keys.items()}
    pending: Final = {owner: keys[owner] for owner, value in local.items() if not isinstance(value, bool)}
    local_blocked: Final = frozenset(owner for owner, value in local.items() if value is True)
    if not pending:
        return local_blocked

    try:
        shared: Final[Mapping[AuthObject, object]] = (
            await cache.store.read_missing(tuple(pending.values())) if cache.has_redis else {}
        )
    except RedisStoreError:
        return local_blocked | await users.blocked_lens_owners(frozenset(pending))
    shared_blocked: Final = frozenset(owner for owner, key in pending.items() if shared.get(key) is True)
    missing: Final = tuple(owner for owner, key in pending.items() if not isinstance(shared.get(key), bool))
    if not missing:
        return local_blocked | shared_blocked

    leases: Final = await asyncio.gather(*(cache.lease(keys[owner]) for owner in missing))
    blocked: Final = await users.blocked_lens_owners(frozenset(missing))
    ttl: Final = get_management_object_ttl(cache)
    stored: Final = await asyncio.gather(
        *(cache.async_set_leased(lease, owner in blocked, ttl) for owner, lease in zip(missing, leases, strict=True))
    )
    invalidated: Final = frozenset(owner for owner, written in zip(missing, stored, strict=True) if not written)
    return local_blocked | shared_blocked | blocked | invalidated


async def blocked_lens_owners(owners: frozenset[str]) -> frozenset[str] | None:
    if not owners:
        return owners
    from litellm.proxy.proxy_server import (
        database_url_configured,
        general_settings_view,
        prisma_client,
        user_api_key_cache,
    )
    from litellm.repositories.user_repository import UserRepository

    if prisma_client is None:
        return None if database_url_configured or general_settings_view().get("database_url") else frozenset()
    try:
        return await asyncio.wait_for(
            _cached_blocked_owners(owners, user_api_key_cache, UserRepository(prisma_client, use_writer=True)),
            timeout=PROXY_DB_LOOKUP_DEADLINE_SECONDS,
        )
    except Exception:  # noqa: BLE001  # Unreadable privacy state suppresses only the affected exports.
        return None


async def lens_export_allowed(policy: LensLoggingPolicy) -> bool:
    if not policy.enabled or not policy.owner_id:
        return policy.enabled
    blocked: Final = await blocked_lens_owners(frozenset((policy.owner_id,)))
    return blocked == frozenset()
