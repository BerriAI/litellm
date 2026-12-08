import asyncio
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, TypeVar

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from litellm.constants import (
    LITELLM_PROXY_MASTER_KEY_ALIAS,
    PROXY_DB_LOOKUP_DEADLINE_SECONDS,
    UI_SESSION_TOKEN_TEAM_ID,
)
from litellm.integrations.lens.collection import (
    CollectionDecision,
    CollectionSettings,
    LensSubject,
    Writer,
    collection_decisions,
    read_collection_settings,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token

if TYPE_CHECKING:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.repositories.user_repository import UserRepository

LENS_ENABLED_METADATA_KEY: Final = "lens_enabled"
LENS_LOGGING_POLICY_PARAM: Final = "_lens_logging_policy"
COLLECTION_REFRESH_SECONDS: Final = 5.0


@dataclass(frozen=True, slots=True)
class CollectionSnapshot:
    paused: bool
    message_content: bool | None


@dataclass(frozen=True, slots=True)
class LensLoggingPolicy:
    enabled: bool
    owner_id: str | None = None
    subject: LensSubject | None = field(default=None, compare=False)
    admission: CollectionSnapshot | None = field(default=None, compare=False)


class LensLoggingSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    lens_enabled: StrictBool | None = None


class _ManagedRule(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    lens_collection_enabled: StrictBool | None = None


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


def _managed_rule(metadata: Mapping[str, object] | None) -> bool | None:
    try:
        return _ManagedRule.model_validate(metadata or {}).lens_collection_enabled
    except ValidationError:
        return None


def lens_logging_enabled(auth: UserAPIKeyAuth) -> bool:
    authenticated: Final = _AuthMetadata.model_validate(auth)
    return _legacy_enabled(_enabled_override(authenticated.metadata), _enabled_override(authenticated.team_metadata))


def _legacy_enabled(key_override: bool | None, team_default: bool | None) -> bool:
    if key_override is not None:
        return key_override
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
    metadata: Final = _AuthMetadata.model_validate(auth)
    key: Final = auth.api_key if auth.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS else None
    billing_team: Final = auth.dashboard_session_billing_team_id
    subject: Final = LensSubject(
        key_id=(auth.token if auth.via_virtual_key is True else hash_token(key)) if isinstance(key, str) else None,
        user_id=owner,
        team_id=billing_team or auth.team_id,
        billing_team_id=billing_team if billing_team != UI_SESSION_TOKEN_TEAM_ID else None,
        org_id=auth.org_id,
        key_setting=_enabled_override(metadata.metadata),
        team_setting=_enabled_override(metadata.team_metadata),
        key_rule=_managed_rule(metadata.metadata),
        team_rule=_managed_rule(metadata.team_metadata),
    )
    return LensLoggingPolicy(
        enabled=_legacy_enabled(subject.key_setting, subject.team_setting),
        owner_id=owner,
        subject=subject,
        admission=auth.lens_admission,
    )


def lens_policy_for_call(kwargs: Mapping[str, object]) -> LensLoggingPolicy:
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    auth: Final = _authenticated_key(params.get("metadata")) or _authenticated_key(params.get("litellm_metadata"))
    if auth is not None:
        return lens_policy_for_auth(auth)
    policy: Final = params.get(LENS_LOGGING_POLICY_PARAM)
    return policy if isinstance(policy, LensLoggingPolicy) else LensLoggingPolicy(enabled=True)


_T = TypeVar("_T")


async def _read_privacy(read: Awaitable[_T], timeout: float = PROXY_DB_LOOKUP_DEADLINE_SECONDS) -> _T | None:
    try:
        return await asyncio.wait_for(read, timeout=timeout)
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


class CollectionState:
    """What this process last read of the gateway's collection settings, so requests never wait on the database."""

    def __init__(
        self,
        writer: Writer,
        on_configured: Callable[[], None],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.writer: Final = writer
        self.on_configured: Final = on_configured
        self.sleep: Final = sleep
        self.settings: CollectionSettings | None = None
        self.announced = False
        self.task: asyncio.Task[None] | None = None

    def apply(self, settings: CollectionSettings) -> None:
        if settings.mode is None and self.announced:
            return
        self.settings = settings
        if settings.mode is not None and not self.announced:
            self.announced = True
            self.on_configured()

    async def refresh(self) -> None:
        settings: Final = await _read_privacy(read_collection_settings(self.writer))
        if settings is not None:
            self.apply(settings)

    async def _run(self) -> None:
        while True:
            await self.sleep(COLLECTION_REFRESH_SECONDS)
            await self.refresh()

    def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._run())

    async def aclose(self) -> None:
        if self.task is not None:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task


def collection_state() -> CollectionState | None:
    proxy: Final = sys.modules.get("litellm.proxy.proxy_server")
    state: Final = getattr(getattr(getattr(proxy, "app", None), "state", None), "lens_collection", None)
    return state if isinstance(state, CollectionState) else None


def configured_collection() -> CollectionSettings | None:
    """The settings an administrator saved, or None while collection still follows each key's own preference."""
    state: Final = collection_state()
    settings: Final = state.settings if state is not None else None
    return settings if settings is not None and settings.mode is not None else None


def managed_collection_active() -> bool:
    """False only once this process knows no administrator has chosen a mode, so unread settings stay strict."""
    state: Final = collection_state()
    return state is not None and (state.settings is None or state.settings.mode is not None)


async def managed_decisions(
    subjects: tuple[LensSubject, ...],
    *,
    automatic: bool = False,
) -> Mapping[LensSubject, CollectionDecision]:
    state: Final = collection_state()
    if state is None:
        return {}
    decisions: Final = await _read_privacy(collection_decisions(state.writer, subjects, automatic=automatic))
    return decisions or {}


def admit_gateway_request(data: Mapping[str, object], auth: UserAPIKeyAuth) -> None:
    settings: Final = configured_collection()
    if settings is None:
        return
    snapshot: Final = CollectionSnapshot(paused=settings.mode == "paused", message_content=settings.message_content)
    carriers: Final = (auth, _authenticated_key(data.get("metadata")), _authenticated_key(data.get("litellm_metadata")))
    for carrier in carriers:
        if carrier is not None:
            carrier.record_lens_admission(snapshot)


def upload_paused() -> bool:
    settings: Final = configured_collection()
    return settings is not None and settings.mode == "paused"


async def lens_export_allowed(policy: LensLoggingPolicy, *, legacy_callback: bool = False) -> bool | None:
    """Whether Lens may receive this caller's data now. None means the collection policy could not be read."""
    if managed_collection_active():
        if legacy_callback and configured_collection() is not None:
            return False
        if policy.subject is None and not policy.enabled:
            return False
        if policy.admission is not None and policy.admission.paused:
            return False
        subject: Final = policy.subject or LensSubject(user_id=policy.owner_id)
        decision: Final = (await managed_decisions((subject,))).get(subject)
        return decision.allows_export(legacy_callback=legacy_callback) if decision is not None else None
    if not policy.enabled or not policy.owner_id:
        return policy.enabled
    blocked: Final = await blocked_lens_owners(frozenset((policy.owner_id,)))
    return blocked == frozenset()
