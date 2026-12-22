import asyncio
from collections.abc import Awaitable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeVar

from pydantic import ConfigDict, StrictBool, ValidationError

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS, PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.integrations.lens.collection import (
    UNMANAGED,
    Subject,
    capture_off_without_a_saved_default,
    collection_state,
    decide,
    message_capture,
    saved_collection,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

if TYPE_CHECKING:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.repositories.user_repository import UserRepository

LENS_ENABLED_METADATA_KEY: Final = "lens_enabled"
LENS_LOGGING_POLICY_PARAM: Final = "_lens_logging_policy"


@dataclass(frozen=True, slots=True)
class LensLoggingPolicy:
    """message_content is None while the deployment's own logging setting decides what a trace carries."""

    enabled: bool
    owner_id: str | None = None
    message_content: bool | None = None


class LensLoggingSettings(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    lens_enabled: StrictBool | None = None


class _AuthMetadata(LiteLLMBaseModel):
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


def lens_switch_changed(requested: Mapping[str, object] | None, stored: Mapping[str, object] | None) -> bool:
    """Whether a metadata write changes a key's Lens switch on a gateway that manages collection."""
    return saved_collection() is not None and _enabled_override(requested) != _enabled_override(stored)


def keeping_lens_switch(
    requested: Mapping[str, object] | None, stored: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    """The metadata a write stores when it leaves the Lens switch out, on a gateway that manages collection: the
    stored switch stays, so replacing the other metadata does not count as changing it."""
    kept: Final = _enabled_override(stored)
    if saved_collection() is None or kept is None or LENS_ENABLED_METADATA_KEY in (requested or {}):
        return requested
    return {**(requested or {}), LENS_ENABLED_METADATA_KEY: kept}


def lens_logging_enabled(auth: UserAPIKeyAuth) -> bool:
    state: Final = collection_state()
    if state is not None and state.settings is None:
        return False
    authenticated: Final = _AuthMetadata.model_validate(auth)
    subject: Final = Subject(
        key_rule=_enabled_override(authenticated.metadata),
        user=auth.user_id,
        team_rule=_enabled_override(authenticated.team_metadata),
        organization=auth.org_id,
    )
    return decide(saved_collection() or UNMANAGED, subject).enabled


def _authenticated_key(metadata: object) -> UserAPIKeyAuth | None:
    fields: Final = as_str_mapping(metadata)
    if fields is None:
        return None
    auth: Final = fields.get("user_api_key_auth")
    return auth if isinstance(auth, UserAPIKeyAuth) else None


def lens_policy_for_auth(auth: UserAPIKeyAuth) -> LensLoggingPolicy:
    owner: Final = auth.user_id if auth.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS else None
    saved: Final = saved_collection()
    return LensLoggingPolicy(
        enabled=lens_logging_enabled(auth),
        owner_id=owner,
        message_content=message_capture(saved)
        if saved is not None
        else (False if capture_off_without_a_saved_default() else None),
    )


def lens_policy_for_call(kwargs: Mapping[str, object]) -> LensLoggingPolicy:
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    auth: Final = _authenticated_key(params.get("metadata")) or _authenticated_key(params.get("litellm_metadata"))
    if auth is not None:
        return lens_policy_for_auth(auth)
    policy: Final = params.get(LENS_LOGGING_POLICY_PARAM)
    if isinstance(policy, LensLoggingPolicy):
        return policy
    caller: Final = _INTERNAL_CALL_OWNER.get()
    return lens_policy_for_auth(caller) if caller is not None else _unowned_policy()


_INTERNAL_CALL_OWNER: Final[ContextVar[UserAPIKeyAuth | None]] = ContextVar("lens_internal_call_owner", default=None)


@contextmanager
def lens_calls_owned_by(auth: UserAPIKeyAuth) -> Generator[None]:
    """Model calls the gateway makes on a caller's behalf inside this block follow that caller's Lens policy.
    The owner travels in the task context, which logging callbacks inherit, so no callback sees it in the request."""
    token: Final = _INTERNAL_CALL_OWNER.set(auth)
    try:
        yield
    finally:
        _INTERNAL_CALL_OWNER.reset(token)


def _unowned_policy() -> LensLoggingPolicy:
    """A call with no authenticated key, such as a health check, follows the gateway default once one is saved."""
    state: Final = collection_state()
    if state is not None and state.settings is None:
        return LensLoggingPolicy(enabled=False)
    saved: Final = saved_collection()
    if saved is None:
        return LensLoggingPolicy(enabled=True)
    return LensLoggingPolicy(enabled=saved.mode == "everyone", message_content=message_capture(saved))


_T = TypeVar("_T")


async def _read_privacy(read: Awaitable[_T]) -> _T | None:
    try:
        return await asyncio.wait_for(read, timeout=PROXY_DB_LOOKUP_DEADLINE_SECONDS)
    except Exception:  # noqa: BLE001  # Unavailable privacy reads suppress only owners without a decision.
        return None


async def _load_restrictions(
    missing: Mapping[str, "AuthObject"], cache: "UserApiKeyCache", users: "UserRepository", *, fill_cache: bool
) -> Mapping[str, bool]:
    from litellm.proxy.common_utils.user_api_key_cache import get_management_object_ttl

    leases: Final = await asyncio.gather(*(cache.lease(key) for key in missing.values())) if fill_cache else ()
    restricted: Final = await users.blocked_lens_owners(frozenset(missing))
    if not leases:
        return {owner: owner in restricted for owner in missing}
    ttl: Final = get_management_object_ttl(cache)
    written: Final = await asyncio.gather(
        *(cache.async_set_leased(lease, owner in restricted, ttl) for owner, lease in zip(missing, leases, strict=True))
    )
    return {owner: owner in restricted or not stored for owner, stored in zip(missing, written, strict=True)}


async def lens_owner_restrictions(owners: frozenset[str]) -> Mapping[str, bool]:
    if not owners:
        return {}
    from litellm.proxy.common_utils.user_api_key_cache import get_management_object_ttl
    from litellm.proxy.proxy_server import (
        database_url_configured,
        general_settings_view,
        prisma_client,
        user_api_key_cache,
    )
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.repositories.user_repository import UserRepository

    if prisma_client is None:
        if database_url_configured or general_settings_view().get("database_url"):
            return {}
        return dict.fromkeys(owners, False)
    keys: Final = {owner: AuthObject.lens_user_privacy(owner) for owner in owners}
    local: Final = {
        owner: value for owner, key in keys.items() if isinstance(value := user_api_key_cache.get_local(key), bool)
    }
    pending: Final = {owner: keys[owner] for owner in owners - local.keys()}
    if not pending:
        return local

    shared: Final[Mapping[AuthObject, object] | None] = (
        await _read_privacy(
            user_api_key_cache.store.read_missing(
                tuple(pending.values()), bool_ttl=get_management_object_ttl(user_api_key_cache)
            )
        )
        if user_api_key_cache.has_redis
        else {}
    )
    found: Final[Mapping[AuthObject, object]] = shared or {}
    cached: Final = {owner: decision for owner, key in pending.items() if isinstance(decision := found.get(key), bool)}
    known: Final = local | cached
    missing: Final = {owner: keys[owner] for owner in owners - known.keys()}
    if not missing:
        return known
    loaded: Final = await _read_privacy(
        _load_restrictions(
            missing, user_api_key_cache, UserRepository(prisma_client, use_writer=True), fill_cache=shared is not None
        )
    )
    return {**known, **(loaded or {})}


async def blocked_lens_owners(owners: frozenset[str]) -> frozenset[str] | None:
    decisions: Final = await lens_owner_restrictions(owners)
    if len(decisions) != len(owners):
        return None
    return frozenset(owner for owner, blocked in decisions.items() if blocked)


async def lens_export_allowed(policy: LensLoggingPolicy) -> bool:
    if not policy.enabled or not policy.owner_id:
        return policy.enabled
    blocked: Final = await blocked_lens_owners(frozenset((policy.owner_id,)))
    return blocked == frozenset()
