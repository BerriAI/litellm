import asyncio
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from litellm.constants import (
    LENS_ADMISSION_TIMEOUT_SECONDS,
    LITELLM_PROXY_MASTER_KEY_ALIAS,
    PROXY_DB_LOOKUP_DEADLINE_SECONDS,
    PROXY_DB_LOOKUP_MAX_CONCURRENCY,
    UI_SESSION_TOKEN_TEAM_ID,
)
from litellm.integrations.lens.collection import CollectionDecision, LensSubject, collection_decisions
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token

if TYPE_CHECKING:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.repositories.user_repository import UserRepository

LENS_ENABLED_METADATA_KEY: Final = "lens_enabled"
LENS_LOGGING_POLICY_PARAM: Final = "_lens_logging_policy"
_AdmissionRead: TypeAlias = asyncio.Task[Mapping[LensSubject, CollectionDecision]]


@dataclass(frozen=True, slots=True)
class LensLoggingPolicy:
    enabled: bool
    owner_id: str | None = None
    subject: LensSubject | None = field(default=None, compare=False)
    admission: CollectionDecision | None = field(default=None, compare=False)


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
        org_setting=_enabled_override(auth.organization_metadata),
    )
    return LensLoggingPolicy(
        enabled=lens_logging_enabled(auth), owner_id=owner, subject=subject, admission=auth.lens_admission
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


def managed_collection_active() -> bool:
    import sys

    proxy: Final = sys.modules.get("litellm.proxy.proxy_server")
    return getattr(getattr(getattr(proxy, "app", None), "state", None), "lens_collection_managed", False) is True


async def managed_decisions(
    subjects: tuple[LensSubject, ...],
    *,
    automatic: bool = False,
) -> Mapping[LensSubject, CollectionDecision]:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return {}
    decisions: Final = await _read_privacy(collection_decisions(prisma_client.writer_db, subjects, automatic=automatic))
    return decisions or {}


class _PolicyReads:
    def __init__(self) -> None:
        self.limit: Final = min(4, PROXY_DB_LOOKUP_MAX_CONCURRENCY)
        self.lock: Final = Lock()
        self.pending: Final[dict[_AdmissionRead, str | None]] = {}  # mutable-ok: retain each active read and its tenant

    def _finished(self, read: _AdmissionRead) -> None:
        with self.lock:
            self.pending.pop(read)
        if not read.cancelled():
            read.exception()

    async def lookup(self, subject: LensSubject, timeout: float) -> CollectionDecision | None:
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            return None
        tenant: Final = (
            subject.billing_team_id or subject.org_id or subject.team_id or subject.user_id or subject.key_id
        )
        with self.lock:
            if len(self.pending) >= self.limit:
                return None
            if sum(owner == tenant for owner in self.pending.values()) >= max(1, self.limit - 1):
                return None
            read: Final = asyncio.create_task(collection_decisions(prisma_client.writer_db, (subject,)))
            self.pending[read] = tenant
            read.add_done_callback(self._finished)
        decisions: Final = await _read_privacy(asyncio.shield(read), timeout)
        return (decisions or {}).get(subject)


_INFERENCE_READS: Final = _PolicyReads()
_UPLOAD_READS: Final = _PolicyReads()


async def record_lens_admission(auth: UserAPIKeyAuth) -> None:
    subject: Final = lens_policy_for_auth(auth).subject
    if subject is not None:
        decision: Final = await _INFERENCE_READS.lookup(subject, LENS_ADMISSION_TIMEOUT_SECONDS)
        auth.record_lens_admission(
            decision or CollectionDecision(enabled=False, source="unconfigured", lookup_failed=True)
        )


async def admit_gateway_request(data: Mapping[str, object], auth: UserAPIKeyAuth) -> None:
    if not managed_collection_active():
        return
    carrier: Final = _authenticated_key(data.get("metadata")) or _authenticated_key(data.get("litellm_metadata"))
    await record_lens_admission(auth)
    decision: Final = auth.lens_admission
    if carrier is not None and carrier is not auth and decision is not None:
        carrier.record_lens_admission(decision)


async def lens_export_allowed(policy: LensLoggingPolicy, *, legacy_callback: bool = False) -> bool | None:
    if policy.admission is not None and not policy.admission.allows_export(legacy_callback=legacy_callback):
        return False
    if managed_collection_active():
        if policy.subject is None and not policy.enabled:
            return False
        subject: Final = policy.subject or LensSubject(user_id=policy.owner_id)
        decision: Final = (
            (await managed_decisions((subject,))).get(subject)
            if legacy_callback
            else await _UPLOAD_READS.lookup(subject, PROXY_DB_LOOKUP_DEADLINE_SECONDS)
        )
        return decision.allows_export(legacy_callback=legacy_callback) if decision is not None else None
    if not policy.enabled or not policy.owner_id:
        return policy.enabled
    blocked: Final = await blocked_lens_owners(frozenset((policy.owner_id,)))
    return blocked == frozenset()
