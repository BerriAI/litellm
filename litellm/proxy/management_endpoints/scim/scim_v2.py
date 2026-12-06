"""
✨ SCIM v2 Endpoints for LiteLLM Proxy using Internal User/Team Management

This is an enterprise feature and requires a premium license.
"""

import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial, reduce
from http import HTTPStatus
from itertools import chain, groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, NamedTuple, NoReturn, Protocol, TypeAlias, overload

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
)
from pydantic import TypeAdapter, ValidationError
from pydantic.fields import FieldInfo
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import SCIM_GROUP_MEMBER_LOOKUP_BATCH_SIZE
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.models.user import SCIMPlaceholder
from litellm.proxy._types import (
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    Member,
    NewTeamRequest,
    NewUserRequest,
    NewUserResponse,
    ProxyErrorTypes,
    ProxyException,
    TeamMemberAddRequest,
    TeamMemberDeleteRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _delete_cache_key_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    delete_cache_key_object,
    delete_cache_team_object,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.cache_invalidation_pubsub import (
    broadcast_evictions,
    evict_and_broadcast,
    evict_local,
    evict_shared,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    safe_get_request_headers,
)
from litellm.proxy.litellm_pre_call_utils import sanitize_for_log
from litellm.proxy.management_endpoints.internal_user_endpoints import new_user
from litellm.proxy.management_endpoints.scim.scim_errors import ScimError, ScimRoute, scim_detail_of
from litellm.proxy.management_endpoints.scim.scim_transformations import (
    ScimTransformations,
)
from litellm.proxy.management_endpoints.team_endpoints import (
    delete_validated_team_rows,
    new_team,
    team_member_add,
    team_member_delete,
)
from litellm.proxy.management_helpers.access_group_team_sync import (
    DETACH_TEAM_FROM_USERS_SQL,
    TEAM_ADVISORY_LOCK_SQL,
    USER_ROWS_LOCK_SQL,
)
from litellm.proxy.management_helpers.bulk_user_creation import (
    BULK_NEW_USER_CONCURRENCY,
    _bounded,  # pyright: ignore[reportPrivateUsage]  # the bounded gather /user/bulk_new runs its row writes through
)
from litellm.proxy.management_helpers.bulk_user_deletion import delete_users_from_current_teams
from litellm.proxy.management_helpers.ptu_share_guard import raise_if_teams_hold_ptu_shares
from litellm.proxy.management_helpers.team_roster_sync import (
    ROSTER_TX_TIMEOUT,
    MembersMissing,
    RosterDelta,
    RosterPlan,
    RosterSync,
    RosterSyncOutcome,
    RosterTarget,
    TeamGone,
    new_team_request_with_defaults,
    sync_team_roster,
    team_tx_db,
    user_tx_db,
)
from litellm.proxy.utils import (  # noqa: F401  # legacy module exports
    PrismaClient,
    _premium_user_check,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    handle_exception_on_proxy,
    premium_user_check,
)
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.management_endpoints.scim_v2 import *

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma.models import LiteLLM_VerificationToken as PrismaVerificationToken


_SET_USER_ROLE_SQL: Final = (
    "UPDATE \"LiteLLM_UserTable\" SET user_role = $1, updated_at = (NOW() AT TIME ZONE 'UTC') "
    "WHERE user_id = ANY($2::text[])"
)


class _UserTableClient(Protocol):
    async def find_first(self, where: Mapping[str, object]) -> LiteLLM_UserTable | None: ...

    async def find_unique(self, where: Mapping[str, object]) -> LiteLLM_UserTable | None: ...

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        skip: int | None = None,
        take: int | None = None,
        order: Mapping[str, str] | None = None,
    ) -> Sequence[LiteLLM_UserTable]: ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> LiteLLM_UserTable: ...

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...

    async def count(self, where: Mapping[str, object] | None = None) -> int: ...


class _TeamTableClient(Protocol):
    async def find_unique(self, where: Mapping[str, object]) -> LiteLLM_TeamTable | None: ...

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        skip: int | None = None,
        take: int | None = None,
        order: Mapping[str, str] | None = None,
    ) -> Sequence[LiteLLM_TeamTable]: ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> LiteLLM_TeamTable: ...

    async def delete(self, where: Mapping[str, object]) -> LiteLLM_TeamTable | None: ...

    async def count(self, where: Mapping[str, object] | None = None) -> int: ...


class _VerificationTokenTableClient(Protocol):
    async def find_many(self, where: Mapping[str, object] | None = None) -> "Sequence[PrismaVerificationToken]": ...

    async def update(
        self, where: Mapping[str, object], data: Mapping[str, object]
    ) -> "PrismaVerificationToken | None": ...


@overload
def _table(repository: UserRepository) -> _UserTableClient: ...


@overload
def _table(repository: TeamRepository) -> _TeamTableClient: ...


@overload
def _table(repository: VerificationTokenRepository) -> _VerificationTokenTableClient: ...


def _table(
    repository: UserRepository | TeamRepository | VerificationTokenRepository,
) -> object:
    return repository.table


class UserProvisionerHelpers:
    """Helper methods for user provisioning operations."""

    @staticmethod
    async def handle_existing_user_by_email(
        prisma_client: PrismaClient,
        new_user_request: NewUserRequest,
        admin_group: str | None = None,
    ) -> SCIMUser | None:
        """
        Check if a user with the given email already exists and update them if found.

        The matched row keeps its existing user_id even when the SCIM userName differs.
        Virtual keys, team rosters, team/organization memberships and spend logs all
        reference that id, so re-keying the user row would strand every one of them and
        make removals against rosters holding the old id no-op. SCIM ids are opaque to
        the client, which reads the stable id back from the response.

        When admin_group is configured the resolved global role on new_user_request
        is persisted too, so re-upserting an existing email demotes a user who is no
        longer in the admin group instead of leaving the stale role.

        IdPs like Entra manage membership exclusively through /Groups and never send
        ``groups`` on POST /Users, so a request without teams means "unspecified",
        not "remove from every team": existing memberships are preserved then.

        Args:
            prisma_client: Database client
            new_user_request: New user request data
            admin_group: Configured SCIM admin group, or None to leave role untouched

        Returns:
            SCIMUser if user was updated, None if no existing user found
        """
        if not new_user_request.user_email:
            return None

        existing_user: Final = await _table(UserRepository(prisma_client)).find_first(
            where={"user_email": new_user_request.user_email}
        )

        if not existing_user:
            return None

        requested_teams: Final = list(dict.fromkeys(new_user_request.teams or []))
        new_teams: Final = (
            list(_keep_record_team_order(existing_user.teams or [], requested_teams))
            if requested_teams
            else list(existing_user.teams or [])
        )

        if new_user_request.user_id != existing_user.user_id:
            verbose_proxy_logger.info(
                "SCIM: email %s already provisioned as user_id=%s, keeping that id instead of re-keying to %s",
                new_user_request.user_email,
                existing_user.user_id,
                new_user_request.user_id,
            )

        await _handle_team_membership_changes(
            user_id=existing_user.user_id,
            existing_teams=existing_user.teams or [],
            new_teams=new_teams,
        )

        updated_user: Final = await _table(UserRepository(prisma_client)).update(
            where={"user_id": existing_user.user_id},
            data={
                "user_email": new_user_request.user_email,
                "user_alias": new_user_request.user_alias,
                **({"sso_user_id": new_user_request.sso_user_id} if new_user_request.sso_user_id is not None else {}),
                "metadata": safe_dumps(new_user_request.metadata),
                **({"user_role": new_user_request.user_role} if admin_group is not None else {}),
            },
        )

        return await ScimTransformations.transform_litellm_user_to_scim_user(updated_user)


class ScimUserData(TypedDict):
    """Typed structure for extracted SCIM user data."""

    user_email: str | None
    user_alias: str | None
    sso_user_id: str | None
    teams: list[str]
    given_name: str | None
    family_name: str | None
    active: bool | None
    enterprise: SCIMEnterpriseUser | None
    entitlements: list[SCIMMultiValuedAttribute] | None
    roles: list[SCIMMultiValuedAttribute] | None
    user_name: ReadOnly[str | None]
    display_name: ReadOnly[str | None]
    formatted_name: ReadOnly[str | None]
    middle_name: ReadOnly[str | None]
    honorific_prefix: ReadOnly[str | None]
    honorific_suffix: ReadOnly[str | None]
    title: ReadOnly[str | None]
    addresses: ReadOnly[Sequence[SCIMAddress] | None]


class GroupMemberExtractionResult(LiteLLMBaseModel):
    """Result of extracting and processing group members.

    ``all_member_ids`` is deduped order-preserving; ``existing_member_ids`` is not,
    so a repeated resolved id appears once in the former and twice in the latter.
    """

    existing_member_ids: list[str]
    created_users: list[NewUserResponse]
    all_member_ids: list[str]  # existing + newly created


scim_router: Final = APIRouter(
    prefix="/scim/v2",
    tags=["✨ SCIM v2 (Enterprise Only)"],
    dependencies=[Depends(premium_user_check)],
    route_class=ScimRoute,
)
placeholder_router: Final = APIRouter()

SCIM_MAX_PAGE_SIZE: Final = 100


# Helper functions for common operations
async def _get_prisma_client_or_raise_exception():
    """Check if database is connected and raise HTTPException if not."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No database connected"})
    return prisma_client


async def _check_user_exists(user_id: str) -> LiteLLM_UserTable:
    """Check if user exists and return user, raise 404 if not found."""
    prisma_client: Final = await _get_prisma_client_or_raise_exception()

    user: Final = await _table(UserRepository(prisma_client)).find_unique(where={"user_id": user_id})

    if not user:
        raise HTTPException(status_code=404, detail={"error": f"User not found with ID: {user_id}"})

    return user


async def _check_team_exists(team_id: str) -> LiteLLM_TeamTable:
    """Check if team exists and return team, raise 404 if not found."""
    prisma_client: Final = await _get_prisma_client_or_raise_exception()

    team: Final = await _table(TeamRepository(prisma_client)).find_unique(where={"team_id": team_id})

    if not team:
        raise _group_not_found(team_id)

    return team


def _group_not_found(team_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail={"error": f"Group not found with ID: {team_id}"})


def _extract_scim_user_data(user: SCIMUser) -> ScimUserData:
    """Extract common data from SCIMUser object."""
    user_email: Final = user.emails[0].value if user.emails and len(user.emails) > 0 else None
    user_alias: Final = (
        user.name.givenName if (not user.displayName and user.name and user.name.givenName) else user.displayName
    )
    teams: Final = [group.value for group in user.groups] if user.groups else []

    return {
        "user_email": user_email,
        "user_alias": user_alias,
        "sso_user_id": user.externalId,
        "teams": teams,
        "given_name": user.name.givenName if user.name else None,
        "family_name": user.name.familyName if user.name else None,
        "active": user.active,
        "enterprise": user.enterprise_user,
        "entitlements": user.entitlements,
        "roles": user.roles,
        "user_name": user.userName,
        "display_name": user.displayName,
        "formatted_name": user.name.formatted if user.name else None,
        "middle_name": user.name.middleName if user.name else None,
        "honorific_prefix": user.name.honorificPrefix if user.name else None,
        "honorific_suffix": user.name.honorificSuffix if user.name else None,
        "title": user.title,
        "addresses": user.addresses,
    }


def _build_scim_metadata(
    user_data: ScimUserData,
    active: bool | None = None,
) -> dict[str, object]:
    """Build metadata dictionary with SCIM data."""
    given_name: Final = user_data["given_name"]
    family_name: Final = user_data["family_name"]
    scim_meta_obj: Final = LiteLLM_UserScimMetadata(
        userName=user_data["user_name"],
        externalId=user_data["sso_user_id"],
        displayName=user_data["display_name"],
        givenName=given_name,
        familyName=family_name,
        formatted=user_data["formatted_name"],
        middleName=user_data["middle_name"],
        honorificPrefix=user_data["honorific_prefix"],
        honorificSuffix=user_data["honorific_suffix"],
        title=user_data["title"],
    )
    scim_meta_dict: Final = _JSON_OBJECT_ADAPTER.validate_python(
        {
            "givenName": given_name,
            "familyName": family_name,
            **scim_meta_obj.model_dump(exclude_none=True),
        }
    )
    metadata: Final[dict[str, object]] = {
        "scim_metadata": scim_meta_dict,
    }

    if active is not None:
        metadata["scim_active"] = active

    enterprise: Final = user_data["enterprise"]
    if enterprise is not None:
        metadata[SCIM_ENTERPRISE_METADATA_KEY] = enterprise.model_dump(by_alias=True, exclude_none=True)

    entitlements: Final = user_data["entitlements"]
    if entitlements is not None:
        metadata[SCIM_ENTITLEMENTS_METADATA_KEY] = [e.model_dump(exclude_none=True) for e in entitlements]

    roles: Final = user_data["roles"]
    if roles is not None:
        metadata[SCIM_ROLES_METADATA_KEY] = [r.model_dump(exclude_none=True) for r in roles]

    addresses: Final = user_data["addresses"]
    if addresses is not None:
        metadata[SCIM_ADDRESSES_METADATA_KEY] = [a.model_dump(exclude_none=True) for a in addresses]

    return metadata


async def _get_scim_upsert_user_setting() -> bool:
    """
    Get the scim_upsert_user setting from litellm_settings.

    Returns:
        True if scim_upsert_user is not set or is True (default behavior),
        False if scim_upsert_user is explicitly set to False (SCIM 2.0 strict mode)
    """
    try:
        from litellm.proxy.proxy_server import proxy_config

        config: Final = await proxy_config.get_config()
        litellm_settings: Final = config.get("litellm_settings", {}) or {}
        scim_upsert_user: Final = litellm_settings.get("scim_upsert_user", True)

        # Default to True if not set (backward compatibility)
        return bool(scim_upsert_user)
    except Exception as e:
        verbose_proxy_logger.warning("Error reading scim_upsert_user setting, defaulting to True: %s", e)
        # Default to True for backward compatibility
        return True


ScimUserRole = Literal[
    LitellmUserRoles.PROXY_ADMIN,
    LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    LitellmUserRoles.INTERNAL_USER,
    LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
]


def _default_scim_user_role() -> ScimUserRole:
    """Non-admin default role for SCIM-provisioned users."""
    if litellm.default_internal_user_params:
        configured_role: Final = litellm.default_internal_user_params.get("user_role")
        if configured_role is not None:
            return configured_role
    return LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


async def _get_scim_admin_group() -> str | None:
    """
    Get the scim_admin_group setting from litellm_settings.

    Returns the configured admin group identifier, or None when unset so callers
    leave a user's global role untouched (default-safe).
    """
    try:
        from litellm.proxy.proxy_server import proxy_config

        config: Final = await proxy_config.get_config()
        litellm_settings: Final = config.get("litellm_settings", {}) or {}
        return litellm_settings.get("scim_admin_group") or None
    except Exception as e:
        verbose_proxy_logger.warning("Error reading scim_admin_group setting, defaulting to None: %s", e)
        return None


def _resolve_scim_user_role(
    groups: list[SCIMUserGroup],
    admin_group: str | None,
    default_role: ScimUserRole,
) -> LitellmUserRoles | None:
    """
    Resolve a user's global proxy role from their SCIM groups.

    Returns None when no admin group is configured, signalling callers to leave
    the role unchanged. Otherwise grants PROXY_ADMIN when any group matches the
    admin group by value or display, and falls back to the non-admin default.
    """
    if admin_group is None:
        return None
    for group in groups:
        if group.value == admin_group or group.display == admin_group:
            return LitellmUserRoles.PROXY_ADMIN
    return default_role


async def _scim_groups_from_team_ids(prisma_client: PrismaClient, team_ids: list[str]) -> list[SCIMUserGroup]:
    """
    Build SCIMUserGroup objects from team ids, populating display from each
    team's alias so admin-group matching by display name works the same way it
    does on PUT (where SCIM groups carry display names natively).
    """
    teams: Final = [
        await _table(TeamRepository(prisma_client)).find_unique(where={"team_id": team_id}) for team_id in team_ids
    ]
    return [
        SCIMUserGroup(
            value=team_id,
            display=team.team_alias if team is not None else None,
        )
        for team_id, team in zip(team_ids, teams)
    ]


async def _recompute_scim_member_roles(prisma_client: PrismaClient, user_ids: Iterable[str]) -> None:
    """
    Recompute and persist each user's global proxy role from their resulting team
    membership. No-op unless scim_admin_group is configured, so a SCIM group write
    that drops a member from the admin group demotes them just like the user
    endpoints do, and the role is left untouched when the feature is off.
    """
    admin_group: Final = await _get_scim_admin_group()
    if admin_group is None:
        return

    ids: Final = tuple(dict.fromkeys(user_ids))
    if not ids:
        return
    async with prisma_client.tx(timeout=ROSTER_TX_TIMEOUT) as tx:
        await _write_scim_member_roles_tx(tx, ids, admin_group=admin_group)

    from litellm.proxy.proxy_server import user_api_key_cache

    evict_local(cache_keys=ids, user_api_key_cache=user_api_key_cache)
    await evict_shared(cache_keys=ids, cache=user_api_key_cache)
    await broadcast_evictions(cache_keys=ids)


async def _write_scim_member_roles_tx(tx: "Prisma", user_ids: Sequence[str], *, admin_group: str) -> None:
    """
    Write each user's role resolved from the teams they are in, on ``tx``. The users'
    rows are locked through ``USER_ROWS_LOCK_SQL`` before their teams are read, the
    same lock a roster write takes, so a concurrent group push cannot change a
    member's teams between the read and the role write.
    """
    if not user_ids:
        return
    default_role: Final = _default_scim_user_role()
    await tx.query_raw(USER_ROWS_LOCK_SQL, sorted(user_ids))
    rows: Final = await find_many_in(user_tx_db(tx), "user_id", user_ids)
    team_ids: Final = tuple(dict.fromkeys(chain.from_iterable(row.teams for row in rows)))
    teams: Final = await find_many_in(team_tx_db(tx), "team_id", team_ids)
    alias_of: Final = MappingProxyType({team.team_id: team.team_alias for team in teams})
    resolved: Final = tuple(
        (
            row.user_id,
            _resolve_scim_user_role(
                [SCIMUserGroup(value=team_id, display=alias_of.get(team_id)) for team_id in row.teams],
                admin_group,
                default_role,
            ),
        )
        for row in rows
    )
    for role in dict.fromkeys(role for _, role in resolved):
        await tx.execute_raw(
            _SET_USER_ROLE_SQL, role, sorted(user_id for user_id, user_role in resolved if user_role == role)
        )


class _ResolvedUserMember(NamedTuple):
    user_id: str


class _SkippedGroupMember(NamedTuple):
    value: str
    reason: Literal["nested_group", "non_user_type", "existing_team"]


class _UnknownMember(NamedTuple):
    value: str


class _AmbiguousMember(NamedTuple):
    value: str


_ClassifiedGroupMember = Union[_ResolvedUserMember, _SkippedGroupMember, _UnknownMember, _AmbiguousMember]


class _PartitionedMembers(NamedTuple):
    resolved_ids: tuple[str, ...]
    skipped: tuple[_SkippedGroupMember, ...]
    unknown_ids: tuple[str, ...]
    ambiguous_values: tuple[str, ...]


def _member_value(member: SCIMMember) -> str:
    """A member id is opaque to us but has to be there; an empty one is a client error."""
    if not member.value or not member.value.strip():
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid member: user ID cannot be empty."},
        )
    return member.value


def _normalized_member_type(member: SCIMMember) -> str | None:
    """The canonical ``type`` a member declares, lowercased; blank or absent means none."""
    normalized: Final = (member.type or "").strip().lower()
    return normalized or None


_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, object])


def _json_object_fields(raw: object) -> Mapping[str, object] | None:
    """A typed, read-only view of a JSON object, or None when it is not one."""
    try:
        return _JSON_OBJECT_ADAPTER.validate_python(raw)
    except ValidationError:
        return None


def _team_metadata_has_scim_provenance(team_metadata: object) -> bool:
    """Whether a group write from the identity provider left its mark on this team.

    ``SCIM_TEAM_DATA_METADATA_KEY`` counts because PUT has been writing it since
    long before the explicit marker, so a team the identity provider already
    syncs is recognized without waiting to be written again.
    """
    fields: Final = _json_object_fields(team_metadata)
    if fields is None:
        return False
    return bool(fields.get(SCIM_MANAGED_TEAM_METADATA_KEY)) or fields.get(SCIM_TEAM_DATA_METADATA_KEY) is not None


class _CaseInsensitiveMatch(TypedDict):
    equals: ReadOnly[str]
    mode: ReadOnly[str]


_InFilter: Final = TypedDict("_InFilter", {"in": ReadOnly[Sequence[str]]})
_CaseInsensitiveInFilter: Final = TypedDict(
    "_CaseInsensitiveInFilter", {"in": ReadOnly[Sequence[str]], "mode": ReadOnly[str]}
)


class _UserIdIn(TypedDict):
    user_id: ReadOnly[_InFilter]


class _SsoUserIdIn(TypedDict):
    sso_user_id: ReadOnly[_InFilter]


class _UserEmailIn(TypedDict):
    user_email: ReadOnly[_CaseInsensitiveInFilter]


_IdentityRowsClause: TypeAlias = _UserIdIn | _SsoUserIdIn | _UserEmailIn


class _IdentityRowsWhere(TypedDict):
    OR: ReadOnly[Sequence[_IdentityRowsClause]]


@dataclass(frozen=True, slots=True)
class _IdentityIndex:
    user_ids: frozenset[str]
    by_sso_user_id: Mapping[str, tuple[str, ...]]
    by_email: Mapping[str, tuple[str, ...]]


async def _identity_rows_for_chunk(chunk: Sequence[str], prisma_client: PrismaClient) -> tuple[LiteLLM_UserTable, ...]:
    subjects: Final = list(dict.fromkeys(value.strip() for value in chunk))
    where: Final[_IdentityRowsWhere] = {
        "OR": [
            {"user_id": {"in": list(chunk)}},  # bounded-ok: chunk cap is 10,000
            {"sso_user_id": {"in": subjects}},  # bounded-ok: subjects are chunk-bounded
            {"user_email": {"in": subjects, "mode": "insensitive"}},  # bounded-ok: subjects are chunk-bounded
        ]
    }
    return tuple(await _table(UserRepository(prisma_client)).find_many(where=where))


async def _identity_rows_for_values(
    values: Sequence[str], prisma_client: PrismaClient
) -> tuple[LiteLLM_UserTable, ...]:
    unique_values: Final = tuple(dict.fromkeys(values))
    if not unique_values:
        return ()

    batch_size: Final = SCIM_GROUP_MEMBER_LOOKUP_BATCH_SIZE
    chunks: Final = tuple(
        unique_values[start : start + batch_size] for start in range(0, len(unique_values), batch_size)
    )
    chunk_rows: Final = tuple([await _identity_rows_for_chunk(chunk, prisma_client) for chunk in chunks])
    rows: Final = tuple(chain.from_iterable(chunk_rows))
    return tuple({row.user_id: row for row in rows}.values())


def _identity_index(rows: Sequence[LiteLLM_UserTable]) -> _IdentityIndex:
    sso_entries: Final = tuple(sorted((row.sso_user_id, row.user_id) for row in rows if row.sso_user_id is not None))
    email_entries: Final = tuple(
        sorted((row.user_email.lower(), row.user_id) for row in rows if row.user_email is not None)
    )
    by_sso_user_id: Final = MappingProxyType(
        {
            subject: tuple(sorted({user_id for _, user_id in matches}))
            for subject, matches in groupby(sso_entries, key=lambda entry: entry[0])
        }
    )
    by_email: Final = MappingProxyType(
        {
            email: tuple(sorted({user_id for _, user_id in matches}))
            for email, matches in groupby(email_entries, key=lambda entry: entry[0])
        }
    )
    return _IdentityIndex(
        user_ids=frozenset(row.user_id for row in rows),
        by_sso_user_id=by_sso_user_id,
        by_email=by_email,
    )


def _users_named_by(value: str, index: _IdentityIndex) -> tuple[str, ...]:
    subject: Final = value.strip()
    named: Final = frozenset(
        chain(
            index.by_sso_user_id.get(subject, ()),
            index.by_email.get(subject.lower(), ()),
        )
    )
    return tuple(sorted(named))


def _accounts_named_by(value: str, index: _IdentityIndex) -> tuple[str, ...]:
    named: Final = frozenset(
        chain(
            _users_named_by(value, index),
            (value,) if value in index.user_ids else (),
        )
    )
    return tuple(sorted(named))


async def _users_named_by_member_value(
    value: str, prisma_client: PrismaClient, *, take: int | None = 2
) -> tuple[str, ...]:
    """Every user id this member value names, by SSO identity or by email.

    Both fields are searched in one pass, because searching either first would hide a
    value that names one account by its SSO identity and another by its email, and
    hand the group to whichever field was searched first.

    They are not compared alike. An email is matched the way ``new_user`` matches one
    before it accepts a new account, case-insensitively: matching more strictly than
    the layer that would reject the placeholder is what turned a member id whose
    casing differed from the stored email into a 500 on the whole push. An SSO
    identity is matched exactly, because OIDC defines ``sub`` as case-sensitive and
    nothing folds its case on the way in, so treating two subjects that differ in case
    as one would hand the group to an account the provider never named.

    ``take`` bounds the read for a caller that only needs to know whether the value
    names one account or several; ``user_email`` carries no index, so letting the scan
    stop early is worth the two rows. A caller that has to know *which* accounts, as a
    removal does, passes None. That set is the accounts sharing one identity, which is
    a handful at worst.
    """
    subject: Final = value.strip()
    email: Final[_CaseInsensitiveMatch] = {"equals": subject, "mode": "insensitive"}
    rows: Final = await _table(UserRepository(prisma_client)).find_many(
        where={"OR": [{"sso_user_id": subject}, {"user_email": email}]},
        take=take,
    )
    return tuple(dict.fromkeys(row.user_id for row in rows))


async def _scim_team_ids_among(values: Sequence[str], prisma_client: PrismaClient) -> frozenset[str]:
    unique_values: Final = tuple(dict.fromkeys(values))
    if not unique_values:
        return frozenset()

    teams: Final = await find_many_in(
        _table(TeamRepository(prisma_client)),
        "team_id",
        unique_values,
        chunk_size=SCIM_GROUP_MEMBER_LOOKUP_BATCH_SIZE,
    )
    return frozenset(team.team_id for team in teams if _team_metadata_has_scim_provenance(team.metadata))


def _classify_group_member(
    member: SCIMMember, named: tuple[str, ...], scim_team_ids: frozenset[str]
) -> _ClassifiedGroupMember:
    """
    Decide what a single SCIM group member refers to.

    A LiteLLM team only holds users, so a member is dropped when it declares a type
    other than ``User`` or when its id names an existing team. Both of those checks
    are placed around identity resolution rather than before it, because the id of a
    real user is the one thing that outranks them:

    - ``"type": "Group"`` (what Entra sends for a nested group) is dropped without
      identity resolution. This bug provisioned nested group GUIDs as users, so those rows
      exist in the wild and would otherwise resolve as members all over again.
    - any other unrecognized type is dropped only after identity resolution misses.
      Clients do send non-canonical types on real members (RFC 7643 defines
      ``direct`` for ``User.groups``), and dropping a live user over one would
      revoke that user's team access on the next full sync.
    - an id that names an existing team is dropped only when the member arrives
      untyped, which is how Okta sends nested groups, and only when that team is
      one the identity provider writes. An id the IdP called a User is a user
      even if some team happens to share the id, and a team created here rather
      than through SCIM is not evidence of anything about the member.

    When those checks miss on an otherwise user-shaped member, its value is matched
    against SSO identities or emails, and a match resolves to that user's
    ``user_id``. A value that names more than one account is ambiguous rather than
    unknown: it names a real person we cannot identify, so it is neither guessed at
    nor provisioned.

    An exact ``user_id`` hit is checked the same way rather than trusted outright. A
    value can be one account's id and another's SSO identity or email, and taking the
    id on sight would hand the group to whichever account happened to be keyed by it.
    The placeholders this bug provisioned are that shape exactly, since they are keyed
    by the very id the provider keeps pushing, so on a tenant that already has them
    the membership is refused and named rather than silently landing on the
    placeholder again.
    """
    value: Final = _member_value(member)
    member_type: Final = _normalized_member_type(member)

    if member_type == "group":
        return _SkippedGroupMember(value=value, reason="nested_group")

    if value in named:
        shared_with: Final = tuple(other for other in named if other != value)
        if shared_with:
            verbose_proxy_logger.warning(
                "SCIM: group member '%s' is one account's user id and is also account '%s' by SSO identity or email, "
                "so the membership cannot be attributed. A placeholder an earlier release provisioned under this id "
                "looks exactly like this and should be deleted so the real account can be matched",
                value,
                shared_with[0],
            )
            return _AmbiguousMember(value=value)
        return _ResolvedUserMember(user_id=value)

    if member_type is not None and member_type != "user":
        return _SkippedGroupMember(value=value, reason="non_user_type")

    if member_type is None and value in scim_team_ids:
        return _SkippedGroupMember(value=value, reason="existing_team")

    if len(named) == 1:
        verbose_proxy_logger.info(
            "SCIM: group member '%s' matched user_id '%s' by SSO identity or email",
            value,
            named[0],
        )
        return _ResolvedUserMember(user_id=named[0])
    if len(named) > 1:
        verbose_proxy_logger.warning(
            "SCIM: group member '%s' names more than one account by SSO identity or email and cannot be resolved "
            "unambiguously",
            value,
        )
        return _AmbiguousMember(value=value)

    return _UnknownMember(value=value)


def _bucketed_member(entry: _ClassifiedGroupMember) -> _PartitionedMembers:
    """The single-member partition one classified entry contributes."""
    match entry:
        case _ResolvedUserMember(user_id=user_id):
            return _PartitionedMembers(resolved_ids=(user_id,), skipped=(), unknown_ids=(), ambiguous_values=())
        case _SkippedGroupMember():
            return _PartitionedMembers(resolved_ids=(), skipped=(entry,), unknown_ids=(), ambiguous_values=())
        case _UnknownMember(value=value):
            return _PartitionedMembers(resolved_ids=(), skipped=(), unknown_ids=(value,), ambiguous_values=())
        case _AmbiguousMember(value=value):
            return _PartitionedMembers(resolved_ids=(), skipped=(), unknown_ids=(), ambiguous_values=(value,))
        case _:
            assert_never(entry)


def _partition_classified_members(classified: Iterable[_ClassifiedGroupMember]) -> _PartitionedMembers:
    """Split classified members into the buckets the resolver acts on, keeping request order."""
    bucketed: Final = tuple(_bucketed_member(entry) for entry in classified)
    return _PartitionedMembers(
        resolved_ids=tuple(chain.from_iterable(bucket.resolved_ids for bucket in bucketed)),
        skipped=tuple(chain.from_iterable(bucket.skipped for bucket in bucketed)),
        unknown_ids=tuple(chain.from_iterable(bucket.unknown_ids for bucket in bucketed)),
        ambiguous_values=tuple(chain.from_iterable(bucket.ambiguous_values for bucket in bucketed)),
    )


def _admitted_member_id(entry: _ClassifiedGroupMember, created_ids: frozenset[str]) -> str | None:
    match entry:
        case _ResolvedUserMember(user_id=user_id):
            return user_id
        case _UnknownMember(value=value):
            return value if value in created_ids else None
        case _SkippedGroupMember() | _AmbiguousMember():
            return None
        case _:
            assert_never(entry)


def _admitted_member_ids(classified: Iterable[_ClassifiedGroupMember], created_ids: frozenset[str]) -> tuple[str, ...]:
    """Member ids that survive resolution, in the order the request listed them.

    An id the request repeats is one member: the roster these ids are written to
    holds one row per member, and a second creation attempt for the same id fails
    against the real unique constraint even though the first one succeeded.
    """
    return tuple(
        dict.fromkeys(
            member_id for entry in classified if (member_id := _admitted_member_id(entry, created_ids)) is not None
        )
    )


class _UserIdWhere(TypedDict):
    user_id: ReadOnly[str]


async def _ensure_group_member_user(
    user_id: str,
    created_via: str,
    prisma_client: PrismaClient,
) -> NewUserResponse | None:
    """The created user, or None when the id already resolves to a user row (a
    concurrent provisioning request won the creation race after our lookup missed).

    Raises:
        HTTPException: 500 when the user can neither be created nor found. The
        request has to fail so the identity provider retries, instead of recording
        success for a member the roster silently dropped.
    """
    created: Final = await _create_user_if_not_exists(user_id=user_id, created_via=created_via)
    if created is not None:
        return created
    where: Final[_UserIdWhere] = {"user_id": user_id}
    existing: Final = await _table(UserRepository(prisma_client)).find_unique(where=where)
    if existing is not None:
        return None
    detail: Final[ScimErrorDetail] = {
        "error": f"Failed to create user '{user_id}' while provisioning group membership."
    }
    raise HTTPException(status_code=500, detail=detail)


async def _raise_if_batch_over_license_limit(new_user_count: int, prisma_client: PrismaClient) -> None:
    from litellm.proxy.proxy_server import (
        _license_check,  # pyright: ignore[reportPrivateUsage]  # same proxy license singleton /user/new reads
    )

    if _license_check.user_seat_limit() is None:
        return
    billable_users: Final = await UserRepository(prisma_client).count_billable_users()
    if _license_check.is_over_limit(total_users=billable_users + new_user_count):
        detail: Final[ScimErrorDetail] = {
            "error": "License is over limit. Please contact support@berri.ai to upgrade your license."
        }
        raise HTTPException(status_code=403, detail=detail)


def _member_not_provisioned_error(user_id: str) -> HTTPException:
    detail: Final[ScimErrorDetail] = {
        "error": f"User with ID '{user_id}' does not exist. "
        "Please create the user first via POST /Users before adding to group."
    }
    return HTTPException(status_code=400, detail=detail)


async def _create_group_member_users(
    user_ids: Sequence[str], created_via: str, prisma_client: PrismaClient
) -> tuple[NewUserResponse, ...]:
    """Create the group members' user rows, ``BULK_NEW_USER_CONCURRENCY`` at a time, after
    checking the license seat limit once for the whole batch, as bulk user creation does.

    Raises:
        HTTPException: 403 when the batch would push the deployment over its license seat
        limit, 500 when a user can neither be created nor found.
    """
    if user_ids:
        await _raise_if_batch_over_license_limit(len(user_ids), prisma_client)
    creations: Final = await _bounded(
        BULK_NEW_USER_CONCURRENCY,
        tuple(
            _ensure_group_member_user(user_id=user_id, created_via=created_via, prisma_client=prisma_client)
            for user_id in user_ids
        ),
    )
    failure: Final = next((outcome for outcome in creations if isinstance(outcome, BaseException)), None)
    if failure is not None:
        raise failure
    return tuple(created for created in creations if isinstance(created, NewUserResponse))


def _roster_entries_named_by(value: str, roster: frozenset[str], resolved: tuple[str, ...]) -> tuple[str, ...]:
    """The members of this group a removal value names.

    Both ways of naming one count together. The id as written counts when the roster
    holds it verbatim, which is how an earlier release recorded a member it could not
    match, and the accounts it resolves to count when they are on the roster. Counting
    only the resolved ones would let a value that is one member's canonical id and
    another member's email revoke both, since each looks singular on its own.
    """
    return tuple(
        dict.fromkeys(
            chain(
                (value,) if value in roster else (),
                (user_id for user_id in resolved if user_id in roster),
            )
        )
    )


async def _member_ids_to_drop(
    members: Sequence[SCIMMember], roster: frozenset[str], prisma_client: PrismaClient
) -> frozenset[str]:
    """The members a ``remove`` clears, one per id the request names.

    The roster holds canonical user ids, so a directory that added someone by their
    email or SSO identity has to be able to remove them by that same value, and a
    member an earlier release recorded under the raw id has to stay removable by it.

    Ambiguity is a property of the table as it stands, not of the value, so a value
    that named one person when they were admitted can name two later. Resolving a
    removal against the whole table would then drop nobody while answering 200, and
    the person the directory just took out of the group would keep the team. So a
    removal keeps only the accounts already on the roster: one is unambiguous however
    many strangers share the address, none means there is nothing to revoke, and only
    a value naming two of this group's own members is genuinely undecidable. That last
    case fails rather than reporting a removal it did not perform, or revoking both.

    Raises:
        HTTPException: 400 when a member id names more than one current member.
    """
    written: Final = frozenset(_member_value(member) for member in members)
    rows: Final = await _identity_rows_for_values(sorted(written), prisma_client)
    index: Final = _identity_index(rows)
    matched: Final = tuple(
        (value, _roster_entries_named_by(value, roster, _users_named_by(value, index))) for value in sorted(written)
    )
    undecidable: Final = tuple(value for value, entries in matched if len(entries) > 1)
    if undecidable:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Member ID '{undecidable[0]}' names more than one member of this group, so the removal "
                "cannot be attributed. Send the LiteLLM user ID as the member value, or resolve the duplicate."
            },
        )
    return frozenset(chain.from_iterable(entries for _, entries in matched))


async def _resolve_group_member_ids(
    members: Sequence[SCIMMember],
    created_via: str,
    prisma_client: PrismaClient,
) -> GroupMemberExtractionResult:
    """
    Resolve SCIM group members to LiteLLM user ids, dropping members that are not users.

    Member ids are matched by ``user_id`` first, then by SSO identity or email. An
    id that resolves to nothing is created when litellm_settings.scim_upsert_user is
    True (default) and rejected per SCIM 2.0 otherwise. Removals do not come through
    here: they resolve through ``_member_ids_to_drop`` instead, which neither creates
    a user nor fails on an id it cannot place.

    Raises:
        HTTPException: 400 when a member id is empty, when a member id names more
        than one user, or when scim_upsert_user is False and a member id is neither
        an existing user, an existing team, nor a member declared to be something
        other than a user. 500 when a member's user row can neither be created nor
        found.
    """
    values: Final = tuple(_member_value(member) for member in members)
    identity_values: Final = tuple(
        value for member, value in zip(members, values) if _normalized_member_type(member) != "group"
    )
    rows: Final = await _identity_rows_for_values(identity_values, prisma_client)
    index: Final = _identity_index(rows)
    named_by: Final = MappingProxyType({value: _accounts_named_by(value, index) for value in dict.fromkeys(values)})
    team_candidates: Final = tuple(
        value
        for member, value in zip(members, values)
        if _normalized_member_type(member) is None and value not in named_by[value]
    )
    scim_teams: Final = await _scim_team_ids_among(team_candidates, prisma_client)
    classified: Final = tuple(
        _classify_group_member(member, named_by[value], scim_teams) for member, value in zip(members, values)
    )
    partition: Final = _partition_classified_members(classified)

    for skipped in partition.skipped:
        verbose_proxy_logger.info(
            "SCIM: ignoring non-user group member '%s' (%s); LiteLLM teams contain users only",
            skipped.value,
            skipped.reason,
        )

    if partition.ambiguous_values:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Member ID '{partition.ambiguous_values[0]}' names more than one LiteLLM user, so the "
                "group membership cannot be attributed. Resolve the duplicate, which for an id that also matches a "
                "SCIM-provisioned placeholder means deleting that placeholder."
            },
        )

    if partition.unknown_ids and not await _get_scim_upsert_user_setting():
        raise _member_not_provisioned_error(partition.unknown_ids[0])

    unique_unknown_ids: Final = tuple(dict.fromkeys(partition.unknown_ids))
    for user_id in unique_unknown_ids:
        verbose_proxy_logger.warning(
            "SCIM: creating placeholder user for group member '%s'; matched no user by user_id, sso_user_id or "
            "user_email. An SSO-provisioned user's real account stays teamless if this is a mismatch",
            user_id,
        )

    created_users: Final = await _create_group_member_users(unique_unknown_ids, created_via, prisma_client)

    return GroupMemberExtractionResult(
        existing_member_ids=list(partition.resolved_ids),
        created_users=list(created_users),
        all_member_ids=list(_admitted_member_ids(classified, frozenset(unique_unknown_ids))),
    )


async def _extract_group_member_ids(group: SCIMGroup) -> GroupMemberExtractionResult:
    """
    Extract member IDs from SCIMGroup, validating that all users exist.

    Behavior depends on litellm_settings.scim_upsert_user:
    - If True (default): Creates users that don't exist (backward compatible)
    - If False: Rejects non-existent users per SCIM 2.0 protocol

    Returns:
        GroupMemberExtractionResult with existing members, created users, and all member IDs

    Raises:
        HTTPException: If scim_upsert_user is False and any member user does not exist (400 Bad Request)
    """
    prisma_client: Final = await _get_prisma_client_or_raise_exception()
    return await _resolve_group_member_ids(
        members=group.members or [],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )


async def _get_team_members_display(member_ids: list[str]) -> list[SCIMMember]:
    """Get SCIMMember objects with display names for a list of member IDs."""
    prisma_client: Final = await _get_prisma_client_or_raise_exception()
    if not member_ids:
        return []
    rows: Final = await find_many_in(_table(UserRepository(prisma_client)), "user_id", member_ids)
    user_of: Final = MappingProxyType({row.user_id: row for row in rows})
    return [
        SCIMMember(value=user.user_id, display=user.user_email or user.user_id, type="User")
        for user in (user_of.get(member_id) for member_id in member_ids)
        if user is not None
    ]


async def _handle_team_membership_changes(
    user_id: str,
    existing_teams: list[str],
    new_teams: list[str],
) -> None:
    """Handle adding/removing user from teams based on changes.

    Roster write failures propagate so the SCIM endpoint returns an error the IdP
    retries, instead of persisting a ``teams`` array the roster never received.
    """
    existing_teams_set: Final = set(existing_teams)
    new_teams_set: Final = set(new_teams)

    teams_to_add: Final = tuple(team for team in dict.fromkeys(new_teams) if team not in existing_teams_set)
    teams_to_remove: Final = existing_teams_set - new_teams_set

    if teams_to_add or teams_to_remove:
        await patch_team_membership(
            user_id=user_id,
            teams_ids_to_add_user_to=list(teams_to_add),
            teams_ids_to_remove_user_from=list(teams_to_remove),
            raise_on_error=True,
        )


async def _sync_requested_teams(
    prisma_client: PrismaClient,
    user_id: str,
    record_teams: Sequence[str],
    requested_teams: Sequence[str],
) -> tuple[str, ...]:
    """Write the roster change, drop deleted teams from the user's teams, and return the requested teams that exist.

    A group the IdP pushed before LiteLLM has a team for it must not hold back the rest of the
    request, since that same request may be the one that deactivates the user.
    """
    changed: Final = frozenset(record_teams) ^ frozenset(requested_teams)
    rows: Final = await find_many_in(
        _table(TeamRepository(prisma_client, use_writer=True)),
        "team_id",
        changed,
        chunk_size=SCIM_GROUP_MEMBER_LOOKUP_BATCH_SIZE,
    )
    teamless: Final = changed - frozenset(team.team_id for team in rows)
    if teamless:
        verbose_proxy_logger.warning(
            "SCIM: ignoring groups with no LiteLLM team for user %s: %s",
            sanitize_for_log(user_id),
            sanitize_for_log(sorted(teamless)),
        )

    for deleted_team in sorted(teamless.intersection(record_teams)):
        await _detach_deleted_team(prisma_client, user_id, deleted_team)

    teams_to_keep: Final = tuple(team for team in requested_teams if team not in teamless)
    await _handle_team_membership_changes(
        user_id=user_id,
        existing_teams=[team for team in record_teams if team not in teamless],
        new_teams=list(teams_to_keep),
    )
    return teams_to_keep


async def _detach_deleted_team(prisma_client: PrismaClient, user_id: str, team_id: str) -> None:
    async with prisma_client.tx() as tx:
        await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
        if await TeamRepository(prisma_client).get_members_with_roles_locked(tx, team_id) is not None:
            return
        await tx.execute_raw(DETACH_TEAM_FROM_USERS_SQL, team_id, [user_id])


SCIM_BLOCKED_METADATA_KEY: Final = "scim_blocked"


def _key_was_scim_blocked(metadata: object) -> bool:
    """True if a verification token carries the SCIM-block marker in metadata."""
    return isinstance(metadata, dict) and metadata.get(SCIM_BLOCKED_METADATA_KEY) is True


async def _set_user_keys_blocked(user_id: str, blocked: bool) -> int:
    """
    Block or unblock virtual keys owned by a user and invalidate them in the
    in-memory/redis caches so the change takes effect immediately.

    Each key SCIM blocks is tagged with ``metadata.scim_blocked = True``. On
    reactivation we only unblock keys carrying that marker, so a key an admin
    blocked manually for unrelated reasons is left alone.

    Returns the number of keys whose state was flipped.
    """
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    prisma_client: Final = await _get_prisma_client_or_raise_exception()

    if blocked:
        # `blocked` is a nullable column with no default, so existing rows
        # typically hold NULL; treat NULL as "not blocked" since SQL equality
        # on NULL would otherwise silently skip them.
        candidates = await _table(VerificationTokenRepository(prisma_client)).find_many(
            where={
                "user_id": user_id,
                "OR": [{"blocked": False}, {"blocked": None}],
            },
        )
        affected_keys = candidates
    else:
        candidates = await _table(VerificationTokenRepository(prisma_client)).find_many(
            where={"user_id": user_id, "blocked": True},
        )
        affected_keys = [k for k in candidates if _key_was_scim_blocked(k.metadata)]

    if not affected_keys:
        return 0

    for key_row in affected_keys:
        current_metadata: dict[str, object] = dict(key_row.metadata) if isinstance(key_row.metadata, dict) else {}
        if blocked:
            new_metadata = {**current_metadata, SCIM_BLOCKED_METADATA_KEY: True}
        else:
            new_metadata = {k: v for k, v in current_metadata.items() if k != SCIM_BLOCKED_METADATA_KEY}
        await _table(VerificationTokenRepository(prisma_client)).update(
            where={"token": key_row.token},
            data={"blocked": blocked, "metadata": safe_dumps(new_metadata)},
        )

    for key_row in affected_keys:
        await delete_cache_key_object(
            hashed_token=key_row.token,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

    verbose_proxy_logger.info(
        "SCIM: %s %d virtual key(s) for user_id=%s",
        "blocked" if blocked else "unblocked",
        len(affected_keys),
        user_id,
    )
    return len(affected_keys)


def _scim_active_value(metadata: Mapping[str, object] | None) -> bool | None:
    """Read the SCIM active flag from a user's metadata dict, if present."""
    if not metadata:
        return None
    value: Final = metadata.get("scim_active")
    if value is None:
        return None
    return bool(value)


def _user_scim_active(user: LiteLLM_UserTable) -> bool | None:
    """Read the SCIM active flag off a user row's metadata, if present."""
    metadata: Final[dict[str, object] | None] = user.metadata
    return _scim_active_value(metadata)


async def _create_user_if_not_exists(user_id: str, created_via: str = "scim_group") -> NewUserResponse | None:
    """
    Helper function to create a user if they don't exist.

    Args:
        user_id: The user ID to create
        created_via: Context for where the user was created from

    Returns:
        LiteLLM_UserTable if user was created, None if creation failed
    """
    from litellm.proxy.management_endpoints.internal_user_endpoints import new_user

    try:
        # Get default role for new internal users
        default_role: (
            Literal[
                LitellmUserRoles.PROXY_ADMIN,
                LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
                LitellmUserRoles.INTERNAL_USER,
                LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
            ]
            | None
        ) = LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
        if litellm.default_internal_user_params:
            default_role = litellm.default_internal_user_params.get("user_role")

        new_user_request: Final = SCIMNewUserRequest(
            user_id=user_id,
            user_email=user_id,  # We don't have email from group membership
            user_alias=None,
            metadata={"created_via": created_via},
            auto_create_key=False,
            user_role=default_role,
        )

        created_user: Final = await new_user(
            data=new_user_request,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
        verbose_proxy_logger.info("Created user %s via %s", user_id, created_via)
        return created_user

    except Exception as e:
        verbose_proxy_logger.exception("Failed to create user %s: %s", user_id, e)
        return None


async def _get_team_member_user_ids_from_team(team: LiteLLM_TeamTable) -> list[str]:
    """
    Get the IDs of the members from a team.

    Use one source of truth for the member IDs: team.members_with_roles

    """
    member_user_ids: Final[list[str]] = []
    for member in team.members_with_roles or []:
        if hasattr(member, "user_id") and member.user_id is not None:
            member_user_ids.append(member.user_id)
        elif isinstance(member, dict) and "user_id" in member:
            user_id = member.get("user_id")
            if user_id is not None:
                member_user_ids.append(user_id)
    return member_user_ids


# Dependency to set the correct SCIM Content-Type
async def set_scim_content_type(response: Response):
    """Sets the Content-Type header to application/scim+json"""
    # Check if content type is already application/json, only override in that case
    # Avoids overriding for non-JSON responses or already correct types if they were set manually
    response.headers["Content-Type"] = "application/scim+json"


def _get_resource_types(base_url: str = "/scim/v2") -> Sequence[SCIMResourceType]:
    """Return the list of SCIM ResourceType definitions per RFC 7643 Section 6."""
    return [
        SCIMResourceType(
            id="User",
            name="User",
            description="User Account",
            endpoint="/Users",
            schema_="urn:ietf:params:scim:schemas:core:2.0:User",
            meta={
                "location": f"{base_url}/ResourceTypes/User",
                "resourceType": "ResourceType",
            },
        ),
        SCIMResourceType(
            id="Group",
            name="Group",
            description="Group",
            endpoint="/Groups",
            schema_="urn:ietf:params:scim:schemas:core:2.0:Group",
            meta={
                "location": f"{base_url}/ResourceTypes/Group",
                "resourceType": "ResourceType",
            },
        ),
    ]


def _get_schemas() -> Sequence[SCIMSchema]:
    """Return the list of SCIM Schema definitions per RFC 7643 Section 7."""
    return [
        SCIMSchema(
            id="urn:ietf:params:scim:schemas:core:2.0:User",
            name="User",
            description="User Account",
            attributes=[
                SCIMSchemaAttribute(
                    name="userName",
                    type="string",
                    multiValued=False,
                    description="Unique identifier for the User.",
                    required=True,
                    mutability="readWrite",
                    returned="default",
                    uniqueness="server",
                ),
                SCIMSchemaAttribute(
                    name="name",
                    type="complex",
                    multiValued=False,
                    description="The components of the user's real name.",
                    required=False,
                    subAttributes=[
                        SCIMSchemaAttribute(
                            name="givenName",
                            type="string",
                            description="The given name of the User.",
                        ),
                        SCIMSchemaAttribute(
                            name="familyName",
                            type="string",
                            description="The family name of the User.",
                        ),
                        SCIMSchemaAttribute(
                            name="formatted",
                            type="string",
                            description="The full name.",
                        ),
                    ],
                ),
                SCIMSchemaAttribute(
                    name="displayName",
                    type="string",
                    multiValued=False,
                    description="The name of the User, suitable for display.",
                ),
                SCIMSchemaAttribute(
                    name="title",
                    type="string",
                    multiValued=False,
                    description="The user's title, such as Vice President.",
                ),
                SCIMSchemaAttribute(
                    name="addresses",
                    type="complex",
                    multiValued=True,
                    description="Physical mailing addresses for this user.",
                    subAttributes=[
                        SCIMSchemaAttribute(name="formatted", type="string", description="Full mailing address."),
                        SCIMSchemaAttribute(name="streetAddress", type="string", description="Street address."),
                        SCIMSchemaAttribute(name="locality", type="string", description="City or locality."),
                        SCIMSchemaAttribute(name="region", type="string", description="State or region."),
                        SCIMSchemaAttribute(name="postalCode", type="string", description="Zip code or postal code."),
                        SCIMSchemaAttribute(name="country", type="string", description="Country name or code."),
                        SCIMSchemaAttribute(
                            name="type", type="string", description="Address type (work, home, other)."
                        ),
                        SCIMSchemaAttribute(
                            name="primary", type="boolean", description="Whether this is the primary address."
                        ),
                    ],
                ),
                SCIMSchemaAttribute(
                    name="emails",
                    type="complex",
                    multiValued=True,
                    description="Email addresses for the user.",
                    subAttributes=[
                        SCIMSchemaAttribute(
                            name="value",
                            type="string",
                            description="Email address value.",
                        ),
                        SCIMSchemaAttribute(
                            name="type",
                            type="string",
                            description="Type of email (work, home, etc.).",
                        ),
                        SCIMSchemaAttribute(
                            name="primary",
                            type="boolean",
                            description="Whether this is the primary email.",
                        ),
                    ],
                ),
                SCIMSchemaAttribute(
                    name="active",
                    type="boolean",
                    multiValued=False,
                    description="Whether the user account is active.",
                ),
                SCIMSchemaAttribute(
                    name="groups",
                    type="complex",
                    multiValued=True,
                    description="Groups to which the user belongs.",
                    mutability="readOnly",
                    subAttributes=[
                        SCIMSchemaAttribute(
                            name="value",
                            type="string",
                            description="Group identifier.",
                        ),
                        SCIMSchemaAttribute(
                            name="display",
                            type="string",
                            description="Group display name.",
                        ),
                    ],
                ),
                SCIMSchemaAttribute(
                    name="entitlements",
                    type="complex",
                    multiValued=True,
                    description="A list of entitlements for the user.",
                    subAttributes=[
                        SCIMSchemaAttribute(
                            name="value",
                            type="string",
                            description="The value of an entitlement.",
                        ),
                        SCIMSchemaAttribute(
                            name="display",
                            type="string",
                            description="A human-readable name for the entitlement.",
                        ),
                        SCIMSchemaAttribute(
                            name="type",
                            type="string",
                            description="A label indicating the entitlement's function.",
                        ),
                        SCIMSchemaAttribute(
                            name="primary",
                            type="boolean",
                            description="Whether this is the primary entitlement.",
                        ),
                    ],
                ),
                SCIMSchemaAttribute(
                    name="roles",
                    type="complex",
                    multiValued=True,
                    description="A list of roles for the user.",
                    subAttributes=[
                        SCIMSchemaAttribute(
                            name="value",
                            type="string",
                            description="The value of a role.",
                        ),
                        SCIMSchemaAttribute(
                            name="display",
                            type="string",
                            description="A human-readable name for the role.",
                        ),
                        SCIMSchemaAttribute(
                            name="type",
                            type="string",
                            description="A label indicating the role's function.",
                        ),
                        SCIMSchemaAttribute(
                            name="primary",
                            type="boolean",
                            description="Whether this is the primary role.",
                        ),
                    ],
                ),
            ],
            meta={
                "location": "/scim/v2/Schemas/urn:ietf:params:scim:schemas:core:2.0:User",
                "resourceType": "Schema",
            },
        ),
        SCIMSchema(
            id="urn:ietf:params:scim:schemas:core:2.0:Group",
            name="Group",
            description="Group",
            attributes=[
                SCIMSchemaAttribute(
                    name="displayName",
                    type="string",
                    multiValued=False,
                    description="A human-readable name for the Group.",
                    required=True,
                    mutability="readWrite",
                    returned="default",
                    uniqueness="none",
                ),
                SCIMSchemaAttribute(
                    name="members",
                    type="complex",
                    multiValued=True,
                    description="A list of members of the Group.",
                    subAttributes=[
                        SCIMSchemaAttribute(
                            name="value",
                            type="string",
                            description="Member identifier.",
                        ),
                        SCIMSchemaAttribute(
                            name="display",
                            type="string",
                            description="Member display name.",
                        ),
                        SCIMSchemaAttribute(
                            name="type",
                            type="string",
                            description=(
                                'The type of member; canonical values are "User" and "Group". '
                                "Only members of type User are honored, LiteLLM teams contain users only."
                            ),
                        ),
                    ],
                ),
            ],
            meta={
                "location": "/scim/v2/Schemas/urn:ietf:params:scim:schemas:core:2.0:Group",
                "resourceType": "Schema",
            },
        ),
    ]


@scim_router.get(
    "",
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
@scim_router.get(
    "/",
    status_code=200,
    include_in_schema=False,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_scim_base(request: Request):
    """
    Base SCIM v2 endpoint for resource discovery per RFC 7644 Section 4.

    Returns a ListResponse of ResourceTypes supported by this SCIM service provider.
    Identity providers (Okta, Azure AD, etc.) use this endpoint for resource discovery.
    """
    verbose_proxy_logger.debug(
        "SCIM base resource discovery request: method=%s url=%s",
        request.method,
        request.url,
    )
    base_url: Final = str(request.base_url).rstrip("/") + "/scim/v2"
    resource_types: Final = _get_resource_types(base_url)
    return {
        "schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"],
        "totalResults": len(resource_types),
        "Resources": [rt.model_dump() for rt in resource_types],
    }


@scim_router.get(
    "/ResourceTypes",
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_resource_types(request: Request):
    """
    SCIM ResourceTypes endpoint per RFC 7644 Section 4.

    Returns a ListResponse of all resource types supported by this service provider.
    """
    verbose_proxy_logger.debug(
        "SCIM ResourceTypes request: method=%s url=%s",
        request.method,
        request.url,
    )
    base_url: Final = str(request.base_url).rstrip("/") + "/scim/v2"
    resource_types: Final = _get_resource_types(base_url)
    return {
        "schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"],
        "totalResults": len(resource_types),
        "Resources": [rt.model_dump() for rt in resource_types],
    }


@scim_router.get(
    "/ResourceTypes/{resource_type_id}",
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_resource_type(
    request: Request,
    resource_type_id: str = Path(..., title="ResourceType ID"),
):
    """
    Get a single ResourceType by ID per RFC 7644.
    """
    verbose_proxy_logger.debug("SCIM ResourceType request for id=%s", resource_type_id)
    base_url: Final = str(request.base_url).rstrip("/") + "/scim/v2"
    resource_types: Final = _get_resource_types(base_url)
    for rt in resource_types:
        if rt.id == resource_type_id:
            return rt.model_dump()
    raise HTTPException(
        status_code=404,
        detail={"error": f"ResourceType not found: {resource_type_id}"},
    )


@scim_router.get(
    "/Schemas",
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_schemas(request: Request):
    """
    SCIM Schemas endpoint per RFC 7643 Section 7.

    Returns a ListResponse of all schemas supported by this service provider.
    """
    verbose_proxy_logger.debug(
        "SCIM Schemas request: method=%s url=%s",
        request.method,
        request.url,
    )
    schemas: Final = _get_schemas()
    return {
        "schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"],
        "totalResults": len(schemas),
        "Resources": [s.model_dump() for s in schemas],
    }


@scim_router.get(
    "/Schemas/{schema_id:path}",
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_schema(
    request: Request,
    schema_id: str = Path(..., title="Schema URI"),
):
    """
    Get a single Schema by its URI per RFC 7643 Section 7.
    """
    verbose_proxy_logger.debug("SCIM Schema request for id=%s", schema_id)
    schemas: Final = _get_schemas()
    for s in schemas:
        if s.id == schema_id:
            return s.model_dump()
    raise HTTPException(
        status_code=404,
        detail={"error": f"Schema not found: {schema_id}"},
    )


@scim_router.get(
    "/ServiceProviderConfig",
    response_model=SCIMServiceProviderConfig,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_service_provider_config(request: Request):
    """Return SCIM Service Provider Configuration."""
    verbose_proxy_logger.debug(
        "SCIM ServiceProviderConfig request: method=%s url=%s headers=%s",
        request.method,
        request.url,
        safe_get_request_headers(request),
    )
    return SCIMServiceProviderConfig(
        meta={
            "resourceType": "ServiceProviderConfig",
            "location": str(request.url),
        }
    )


def _parse_scim_eq_filter(scim_filter: str) -> tuple[str, str] | None:
    match: Final = re.fullmatch(
        r"""\s*([\w.]+)\s+eq\s+(?:"([^"]*)"|'([^']*)'|([^\s"']+))\s*""",
        scim_filter,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return match.group(1).lower(), next(value for value in match.group(2, 3, 4) if value is not None)


_SCIM_USERNAME_METADATA_SQL: Final = (
    'SELECT user_id FROM "LiteLLM_UserTable" '
    "WHERE metadata::jsonb #>> '{scim_metadata,userName}' = $1"
)


def _scim_user_log_payload(user: SCIMUser) -> dict[str, object]:
    dumped: Final = user.model_dump()
    if dumped.get("addresses") is not None:
        dumped["addresses"] = "[redacted]"
    return dumped


def _scim_patch_op_log_payload(patch_ops: SCIMPatchOp) -> dict[str, object]:
    dumped: Final = patch_ops.model_dump()
    raw_ops: Final = dumped.get("Operations")
    if not isinstance(raw_ops, list):
        return dumped
    redacted_ops: list[object] = []
    for op in raw_ops:
        if not isinstance(op, dict):
            redacted_ops.append(op)
            continue
        op_copy = dict(op)
        path = str(op_copy.get("path") or "").strip().lower()
        if path.startswith("addresses") and "value" in op_copy:
            op_copy["value"] = "[redacted]"
        elif not path and isinstance(op_copy.get("value"), dict) and "addresses" in op_copy["value"]:
            op_copy["value"] = {**op_copy["value"], "addresses": "[redacted]"}
        redacted_ops.append(op_copy)
    dumped["Operations"] = redacted_ops
    return dumped


async def _scim_metadata_username_user_ids(prisma_client: PrismaClient, user_name: str) -> tuple[str, ...]:
    raw_db: Final = getattr(prisma_client, "db", None)
    query_raw: Final = getattr(raw_db, "query_raw", None)
    if not inspect.iscoroutinefunction(query_raw):
        return ()
    rows: Final = await query_raw(_SCIM_USERNAME_METADATA_SQL, user_name)
    if not isinstance(rows, Sequence):
        return ()
    return tuple(
        dict.fromkeys(
            uid
            for row in rows
            if isinstance(row, Mapping) and isinstance((uid := row.get("user_id")), str) and uid
        )
    )


def _user_filter_conditions(scim_filter: str | None) -> tuple[Mapping[str, object], str | None]:
    if scim_filter is None or not scim_filter.strip():
        return {}, None
    match _parse_scim_eq_filter(scim_filter):
        case ("username", value):
            return {"OR": [{"user_email": value}, {"user_id": value}]}, value
        case ("emails.value", value):
            return {"user_email": value}, None
        case _:
            raise ScimError(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="Expected a single equality filter on userName or emails.value.",
                scim_type="invalidFilter",
            )


# User Endpoints
@scim_router.get(
    "/Users",
    response_model=SCIMListResponse,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_users(
    startIndex: int = Query(1, ge=1),
    count: int = Query(10, ge=0),
    filter: str | None = Query(None),
):
    """
    Get a list of users according to SCIM v2 protocol
    """
    page_size: Final = min(count, SCIM_MAX_PAGE_SIZE)
    verbose_proxy_logger.debug(
        "SCIM GET USERS request: startIndex=%s count=%s filter=%s",
        startIndex,
        count,
        filter,
    )
    where_conditions, matched_user_name = _user_filter_conditions(filter)
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        effective_where: Final[dict[str, object]] = dict(where_conditions)
        if matched_user_name is not None:
            metadata_user_ids: Final = await _scim_metadata_username_user_ids(prisma_client, matched_user_name)
            if metadata_user_ids:
                existing_or: Final = effective_where.get("OR")
                or_clauses: Final[list[object]] = list(existing_or) if isinstance(existing_or, Sequence) else []
                or_clauses.append({"user_id": {"in": list(metadata_user_ids)}})
                effective_where["OR"] = or_clauses

        # Get users from database
        users: Final[Sequence[LiteLLM_UserTable]] = await _table(UserRepository(prisma_client)).find_many(
            where=effective_where,
            skip=(startIndex - 1),
            take=page_size,
            order={"created_at": "desc"},
        )

        # Get total count for pagination
        total_count: Final = await _table(UserRepository(prisma_client)).count(where=effective_where)
        rewrite_user_name: Final = matched_user_name if total_count == 1 and len(users) == 1 else None

        # Convert to SCIM format
        scim_users: Final[list[SCIMUser]] = []
        for user in users:
            scim_user = await ScimTransformations.transform_litellm_user_to_scim_user(user=user)
            scim_users.append(
                scim_user if rewrite_user_name is None else scim_user.model_copy(update={"userName": rewrite_user_name})
            )

        return SCIMListResponse(
            totalResults=total_count,
            startIndex=startIndex,
            itemsPerPage=len(scim_users),
            Resources=scim_users,
        )

    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.get(
    "/Users/{user_id}",
    response_model=SCIMUser,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_user(
    user_id: str = Path(..., title="User ID"),
):
    """
    Get a single user by ID according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug("SCIM GET USER request for user_id=%s", user_id)
    try:
        user: Final = await _check_user_exists(user_id)

        # Convert to SCIM format
        scim_user: Final = await ScimTransformations.transform_litellm_user_to_scim_user(user)
        return scim_user

    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.post(
    "/Users",
    response_model=SCIMUser,
    status_code=201,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def create_user(
    user: SCIMUser = Body(...),
):
    """
    Create a user according to SCIM v2 protocol
    """
    try:
        verbose_proxy_logger.debug("SCIM CREATE USER request: %s", _scim_user_log_payload(user))
        prisma_client: Final = await _get_prisma_client_or_raise_exception()

        # Extract data from SCIM user
        user_data: Final = _extract_scim_user_data(user)

        # Check if user already exists
        if user.userName:
            existing_user = await _table(UserRepository(prisma_client)).find_unique(where={"user_id": user.userName})
            if existing_user:
                raise HTTPException(
                    status_code=409,
                    detail={"error": f"User already exists with username: {user.userName}"},
                )

        # Create user in database
        user_id: Final = user.userName or str(uuid.uuid4())
        metadata: Final = _build_scim_metadata(user_data)

        default_role: Final = _default_scim_user_role()
        admin_group: Final = await _get_scim_admin_group()
        resolved_role: Final = _resolve_scim_user_role(user.groups or [], admin_group, default_role)

        new_user_request: Final = SCIMNewUserRequest(
            user_id=user_id,
            user_email=user_data["user_email"],
            user_alias=user_data["user_alias"],
            sso_user_id=user_data["sso_user_id"],
            teams=user_data["teams"] or None,
            metadata=metadata,
            auto_create_key=False,
            user_role=resolved_role if admin_group is not None else default_role,
        )

        # Check if user with email already exists and update if found
        existing_user_scim: Final = await UserProvisionerHelpers.handle_existing_user_by_email(
            prisma_client=prisma_client,
            new_user_request=new_user_request,
            admin_group=admin_group,
        )

        if existing_user_scim:
            return existing_user_scim

        created_user: Final = await new_user(
            data=new_user_request,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

        scim_user: Final = await ScimTransformations.transform_litellm_user_to_scim_user(user=created_user)
        return scim_user
    except HTTPException as e:  # allow exceptions like SCIMUserAlreadyExists to be raised
        raise e
    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.put(
    "/Users/{user_id}",
    response_model=SCIMUser,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def update_user(
    user_id: str = Path(..., title="User ID"),
    user: SCIMUser = Body(...),
):
    """
    Update a user according to SCIM v2 protocol (full replacement)
    """
    verbose_proxy_logger.debug(
        "SCIM PUT USER request for user_id=%s: %s",
        user_id,
        _scim_user_log_payload(user),
    )

    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        existing_user: Final = await _check_user_exists(user_id)

        prev_active: Final = _user_scim_active(existing_user)

        user_data: Final = _extract_scim_user_data(user)

        # SCIM PUT may legally omit `active` (full-replace with the field absent).
        # Pydantic fills the model default, so distinguish "client sent active"
        # from "client omitted it" via model_fields_set, and preserve the prior
        # SCIM active state when omitted — otherwise a vanilla PUT to a
        # deactivated user would silently re-enable them and unblock their keys.
        client_set_active: Final = "active" in user.model_fields_set
        scim_active_for_metadata: Final = user_data["active"] if client_set_active else prev_active

        metadata: Final = _build_scim_metadata(user_data, active=scim_active_for_metadata)

        # SCIM User.groups is readOnly (RFC 7643 4.1.2): IdPs sync membership via /Groups and send
        # no groups or `groups: []` on profile PUTs, so empty means unspecified, not "remove from every team"
        target_teams: Final = (
            list(_keep_record_team_order(existing_user.teams, user_data["teams"]))
            if user_data["teams"]
            else existing_user.teams
        )
        await _sync_requested_teams(
            prisma_client=prisma_client,
            user_id=user_id,
            record_teams=existing_user.teams,
            requested_teams=target_teams,
        )

        update_data: Final = {
            "user_email": user_data["user_email"],
            "user_alias": user_data["user_alias"],
            "sso_user_id": user_data["sso_user_id"],
            "metadata": safe_dumps(metadata),
        }

        admin_group: Final = await _get_scim_admin_group()
        if admin_group is not None and user_data["teams"]:
            update_data["user_role"] = _resolve_scim_user_role(
                user.groups or [], admin_group, _default_scim_user_role()
            )

        updated_user: Final = await _table(UserRepository(prisma_client)).update(
            where={"user_id": user_id},
            data=update_data,
        )
        from litellm.proxy.proxy_server import user_api_key_cache

        await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=user_api_key_cache)

        if client_set_active:
            new_active: Final = _scim_active_value(metadata)
            if new_active is not None and new_active != (True if prev_active is None else prev_active):
                await _set_user_keys_blocked(user_id=user_id, blocked=not new_active)

        # Convert back to SCIM format
        scim_user: Final = await ScimTransformations.transform_litellm_user_to_scim_user(updated_user)

        return scim_user

    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.delete(
    "/Users/{user_id}",
    status_code=204,
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_user(
    user_id: str = Path(..., title="User ID"),
):
    """
    Delete a user according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug("SCIM DELETE USER request for user_id=%s", user_id)
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        existing_user: Final = await _check_user_exists(user_id)

        # Get teams user belongs to
        found_teams: Final = tuple(
            [
                await _table(TeamRepository(prisma_client)).find_unique(where={"team_id": team_id})
                for team_id in existing_user.teams or []
            ]
        )
        teams: Final = tuple(team for team in found_teams if team)

        # Remove user from all teams
        for team in teams:
            current_members: Sequence[str] = team.members or []
            if user_id in current_members:
                new_members = [m for m in current_members if m != user_id]
                await _table(TeamRepository(prisma_client)).update(
                    where={"team_id": team.team_id}, data={"members": new_members}
                )

            team_row = LiteLLM_TeamTable.model_validate(team.model_dump())
            if any(member.user_id == user_id for member in team_row.members_with_roles or []):
                await team_member_delete(
                    data=TeamMemberDeleteRequest(team_id=team_row.team_id, user_id=user_id),
                    user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
                )

        await _set_user_keys_blocked(user_id=user_id, blocked=True)

        from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

        deleted: Final = await delete_users_from_current_teams(
            prisma_client=prisma_client,
            user_ids=(user_id,),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            litellm_changed_by=None,
        )
        if isinstance(deleted, str):
            raise HTTPException(status_code=500, detail={"error": deleted})

        return Response(status_code=204)
    except Exception as e:
        raise handle_exception_on_proxy(e)


@placeholder_router.get(
    "/placeholders",
    response_model=tuple[SCIMPlaceholder, ...],
    dependencies=(Depends(user_api_key_auth),),
)
async def list_placeholders() -> tuple[SCIMPlaceholder, ...]:
    """
    List user rows whose id is another account's SSO identity or email.

    An earlier release provisioned a group member it could not match as a user keyed
    by the raw member value, and that row now shadows the account the value really
    names, so every push of that member is refused. This lists those rows so an
    operator can fold each one into the account it shadows with
    ``POST /scim/v2/placeholders/{user_id}/merge``. A row that has an SSO identity of
    its own or owns virtual keys is left out: someone uses that account.
    """
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        async with prisma_client.tx() as tx:
            return await UserRepository(prisma_client).find_shadowing_placeholders(tx)
    except Exception as e:
        raise handle_exception_on_proxy(e)


def _placeholder_rejection(placeholder: LiteLLM_UserTable, resolved: tuple[str, ...], key_count: int) -> str | None:
    if placeholder.sso_user_id is not None:
        return f"User '{placeholder.user_id}' has an SSO identity of its own, so it is an account someone signs in to"
    if key_count:
        return f"User '{placeholder.user_id}' owns {key_count} virtual keys. Move or delete them before merging it"
    if not resolved:
        return f"User '{placeholder.user_id}' shadows no account: no other user has that id as SSO identity or email"
    if len(resolved) > 1:
        return (
            f"User '{placeholder.user_id}' names {len(resolved)} accounts ({', '.join(resolved)}). Resolve that first"
        )
    return None


@placeholder_router.post(
    "/placeholders/{user_id}/merge",
    response_model=SCIMPlaceholderMergeResult,
    dependencies=(Depends(user_api_key_auth),),
)
async def merge_placeholder(
    user_id: str = Path(..., title="User ID"),
) -> SCIMPlaceholderMergeResult:
    """
    Fold a placeholder user into the one account its id names by SSO identity or email.

    The account is added to every team the placeholder is on, then the placeholder is
    deleted the way ``DELETE /scim/v2/Users/{id}`` deletes a user, so the next group
    push resolves the member value to the real account. Refused with 409 when the row
    has an SSO identity of its own, owns virtual keys, or names no account or several.
    """
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        placeholder: Final = await _check_user_exists(user_id)
        resolved: Final = tuple(
            other for other in await _users_named_by_member_value(user_id, prisma_client, take=None) if other != user_id
        )
        owned_keys: Final[_UserIdWhere] = {"user_id": user_id}
        keys: Final = await _table(VerificationTokenRepository(prisma_client)).find_many(where=owned_keys)
        rejection: Final = _placeholder_rejection(placeholder, resolved, len(keys))
        if rejection is not None:
            detail: Final[ScimErrorDetail] = {"error": rejection}
            raise HTTPException(status_code=409, detail=detail)

        target_user_id: Final = resolved[0]
        team_ids: Final = tuple(placeholder.teams)
        for team_id in team_ids:
            await _add_user_to_team(user_id=target_user_id, team_id=team_id)
        await delete_user(user_id=user_id)
        await _recompute_scim_member_roles(prisma_client, (target_user_id,))
        verbose_proxy_logger.info(
            "SCIM: merged placeholder user '%s' into '%s', moving teams %s", user_id, target_user_id, team_ids
        )
        return SCIMPlaceholderMergeResult(
            placeholder_user_id=user_id, merged_into_user_id=target_user_id, team_ids=team_ids
        )
    except Exception as e:
        raise handle_exception_on_proxy(e)


scim_router.include_router(placeholder_router)


def _parse_member_entry(entry: object) -> SCIMMember | None:
    """Parse one entry of a SCIM patch value, or None when it carries no id."""
    if isinstance(entry, str):
        return SCIMMember(value=entry)

    fields: Final = _json_object_fields(entry)
    if fields is None:
        return None

    entry_value: Final = fields.get("value")
    if not entry_value:
        return None

    entry_display: Final = fields.get("display")
    entry_type: Final = fields.get("type")
    return SCIMMember(
        value=str(entry_value),
        display=str(entry_display) if entry_display is not None else None,
        type=entry_type if isinstance(entry_type, str) else None,
    )


def _parse_member_entries(value: object) -> tuple[SCIMMember, ...]:
    """Parse a SCIM patch value into members, keeping each entry's ``type``.

    PATCH bodies bypass SCIMGroup parsing (SCIMPatchOperation.value is untyped),
    so member objects arrive as raw dicts and the ``type`` that marks a nested
    group would otherwise be lost.
    """
    entries: Final[tuple[object, ...]] = tuple(value) if isinstance(value, list) else (value,)
    return tuple(member for member in (_parse_member_entry(entry) for entry in entries) if member is not None)


def _extract_group_values(value: object) -> list[str]:
    """Return group ids from a SCIM patch value."""
    return [member.value for member in _parse_member_entries(value)]


def _extract_ids_from_path_filter(path: str | None, attribute: str) -> list[str]:
    """Return ids from a SCIM filtered path like ``members[value eq "id"]``.

    Okta commonly sends membership removals as a filtered path and omits the
    request body ``value``, so the id lives only inside the ``[value eq "..."]``
    filter. The ``eq`` operator is matched case-insensitively per the SCIM
    spec; the id keeps its original case. Per the SCIM filter grammar the
    compared value must be quoted (single or double), so malformed unquoted
    filters yield no id. A quoted id may contain escaped quotes and
    backslashes (``\\"`` and ``\\\\``), which are unescaped before use.
    ``path`` must be the raw, case-preserving path from the patch op.
    """
    if not path:
        return []
    match: Final = re.match(
        rf"""\s*{re.escape(attribute)}\s*\[\s*value\s+eq\s+(['"])((?:\\.|[^\\])*?)\1\s*\]\s*$""",
        path,
        flags=re.IGNORECASE,
    )
    if not match:
        return []
    extracted: Final = _unescape_scim_filter_literal(match.group(2))
    return [extracted] if extracted else []


def _unescape_scim_filter_literal(raw: str) -> str:
    return re.sub(r"\\(.)", r"\1", raw)


_NAME_SUBATTR_MAP: Final[Mapping[str, str]] = MappingProxyType(
    {
        "givenname": "givenName",
        "familyname": "familyName",
        "formatted": "formatted",
        "middlename": "middleName",
        "honorificprefix": "honorificPrefix",
        "honorificsuffix": "honorificSuffix",
    }
)

_ADDRESSES_FILTER_RE: Final = re.compile(
    r"""^\s*addresses\s*\[\s*type\s+eq\s+(['"])((?:\\.|[^\\])*?)\1\s*\](?:\.([\w]+))?\s*$""",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class _ScimUserPatchState:
    update_data: Mapping[str, object]
    metadata: Mapping[str, object]
    scim_metadata: Mapping[str, object]


def _without_mapping_keys(mapping: Mapping[str, object], *keys: str) -> Mapping[str, object]:
    excluded: Final = frozenset(keys)
    return {k: v for k, v in mapping.items() if k not in excluded}


def _set_or_pop_scim_metadata_str(
    scim_metadata: Mapping[str, object],
    key: str,
    op_type: str,
    value: object,
) -> Mapping[str, object]:
    if op_type == "remove" or value is None:
        return _without_mapping_keys(scim_metadata, key)
    return {**scim_metadata, key: str(value)}


def _handle_displayname_update(
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle displayname updates."""
    next_alias: Final = None if (op_type == "remove" or value is None) else str(value)
    return replace(
        state,
        update_data={**state.update_data, "user_alias": next_alias},
        scim_metadata=_set_or_pop_scim_metadata_str(state.scim_metadata, "displayName", op_type, value),
    )


def _handle_externalid_update(
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle externalid updates."""
    next_sso_id: Final = None if (op_type == "remove" or value is None) else str(value)
    return replace(
        state,
        update_data={**state.update_data, "sso_user_id": next_sso_id},
        scim_metadata=_set_or_pop_scim_metadata_str(state.scim_metadata, "externalId", op_type, value),
    )


def _handle_username_update(
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle userName updates."""
    return replace(
        state,
        scim_metadata=_set_or_pop_scim_metadata_str(state.scim_metadata, "userName", op_type, value),
    )


def _handle_title_update(
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle title updates."""
    return replace(
        state,
        metadata=_without_mapping_keys(state.metadata, "title"),
        scim_metadata=_set_or_pop_scim_metadata_str(state.scim_metadata, "title", op_type, value),
    )


def _handle_active_update(op_type: str, value: object, metadata: dict[str, object]) -> None:
    """Handle active status updates."""
    if op_type == "remove":
        metadata.pop("scim_active", None)
    else:
        bool_val = value
        if isinstance(value, str):
            bool_val = value.lower() == "true"
        else:
            bool_val = bool(value)
        metadata["scim_active"] = bool_val


def _handle_name_update(
    path: str,
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle name and name.* field updates."""
    if path == "name":
        if op_type == "remove" or value is None:
            return replace(
                state,
                metadata=_without_mapping_keys(state.metadata, "name.formatted"),
                scim_metadata=_without_mapping_keys(state.scim_metadata, *_NAME_SUBATTR_MAP.values()),
            )
        if not isinstance(value, dict):
            raise HTTPException(status_code=400, detail={"error": "The name attribute value must be an object"})
        name_items: Final = tuple(
            (sub_attr, name_val)
            for name_key, name_val in _JSON_OBJECT_ADAPTER.validate_python(value).items()
            if (sub_attr := _NAME_SUBATTR_MAP.get(name_key.lower())) is not None
        )
        next_scim_metadata: Final = reduce(
            lambda cur, item: _set_or_pop_scim_metadata_str(cur, item[0], op_type, item[1]),
            name_items,
            state.scim_metadata,
        )
        next_metadata: Final = (
            _without_mapping_keys(state.metadata, "name.formatted")
            if any(sub_attr == "formatted" for sub_attr, _ in name_items)
            else state.metadata
        )
        return replace(state, metadata=next_metadata, scim_metadata=next_scim_metadata)

    sub_key: Final = path.split(".", 1)[1] if "." in path else ""
    canonical_key: Final = _NAME_SUBATTR_MAP.get(sub_key)
    if canonical_key is None:
        return state
    return replace(
        state,
        metadata=(
            _without_mapping_keys(state.metadata, "name.formatted") if canonical_key == "formatted" else state.metadata
        ),
        scim_metadata=_set_or_pop_scim_metadata_str(state.scim_metadata, canonical_key, op_type, value),
    )


def _validate_scim_address_dict(entry: Mapping[str, object]) -> Mapping[str, object]:
    canonical: Final = _canonicalize_scim_model_data(entry, SCIMAddress.model_fields)
    try:
        validated: Final = SCIMAddress.model_validate(canonical)
    except ValidationError:
        raise HTTPException(status_code=400, detail={"error": "Invalid value for addresses attribute"}) from None
    return _JSON_OBJECT_ADAPTER.validate_python(validated.model_dump(exclude_none=True))


def _load_existing_addresses(metadata: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw: Final = metadata.get(SCIM_ADDRESSES_METADATA_KEY)
    if not isinstance(raw, list):
        return ()
    return tuple(_JSON_OBJECT_ADAPTER.validate_python(item) for item in raw if isinstance(item, dict))


def _with_addresses_metadata(
    metadata: Mapping[str, object],
    entries: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    if entries:
        return {**metadata, SCIM_ADDRESSES_METADATA_KEY: [dict(entry) for entry in entries]}
    return _without_mapping_keys(metadata, SCIM_ADDRESSES_METADATA_KEY)


def _address_matches_type(entry: Mapping[str, object], target_type: str) -> bool:
    entry_type: Final = entry.get("type")
    return isinstance(entry_type, str) and entry_type.casefold() == target_type.casefold()


def _parse_scim_address_item(item: object) -> Mapping[str, object]:
    if not isinstance(item, dict):
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid value for addresses: expected a list of objects"},
        )
    return _validate_scim_address_dict(_JSON_OBJECT_ADAPTER.validate_python(item))


def _handle_addresses_update(
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle whole-attribute add/replace/remove operations on addresses."""
    if op_type == "remove":
        return replace(state, metadata=_without_mapping_keys(state.metadata, SCIM_ADDRESSES_METADATA_KEY))
    if value is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"The {op_type} operation on addresses requires a 'value' member (RFC 7644 Section 3.5.2)"
            },
        )
    normalized: Final = tuple(value) if isinstance(value, list) else (value,)
    dumped: Final = tuple(_parse_scim_address_item(item) for item in normalized)
    if op_type == "add":
        existing: Final = _load_existing_addresses(state.metadata)
        return replace(state, metadata=_with_addresses_metadata(state.metadata, (*existing, *dumped)))
    return replace(state, metadata=_with_addresses_metadata(state.metadata, dumped))


def _apply_address_entry_patch(
    entries: Sequence[Mapping[str, object]],
    target_type: str,
    op_type: str,
    value: object,
) -> tuple[Mapping[str, object], ...]:
    if op_type == "remove":
        return tuple(entry for entry in entries if not _address_matches_type(entry, target_type))
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail={"error": "Filtered addresses value must be an object"})
    incoming_raw: Final = _JSON_OBJECT_ADAPTER.validate_python(value)
    incoming_canonical: Final = dict(_canonicalize_scim_model_data(incoming_raw, SCIMAddress.model_fields))
    incoming_canonical.setdefault("type", target_type)
    validated_entry: Final = _validate_scim_address_dict(incoming_canonical)
    matched_exists: Final = any(_address_matches_type(entry, target_type) for entry in entries)
    updated_entries: Final = tuple(
        (_validate_scim_address_dict({**entry, **validated_entry}) if op_type == "add" else validated_entry)
        if _address_matches_type(entry, target_type)
        else entry
        for entry in entries
    )
    return updated_entries if matched_exists else (*updated_entries, validated_entry)


def _patch_one_address_subattr(
    entry: Mapping[str, object],
    canonical_subattr: str,
    clearing: bool,
    value: object,
) -> Mapping[str, object] | None:
    if not clearing:
        return _validate_scim_address_dict({**entry, canonical_subattr: value})
    updated: Final = _without_mapping_keys(entry, canonical_subattr)
    if any(k != "type" and updated.get(k) is not None for k in updated):
        return _validate_scim_address_dict(updated)
    return None


def _apply_address_subattr_patch(
    entries: Sequence[Mapping[str, object]],
    target_type: str,
    canonical_subattr: str,
    op_type: str,
    value: object,
) -> tuple[Mapping[str, object], ...]:
    clearing: Final = op_type == "remove" or value is None
    matched_exists: Final = any(_address_matches_type(entry, target_type) for entry in entries)
    mapped: Final = tuple(
        _patch_one_address_subattr(entry, canonical_subattr, clearing, value)
        if _address_matches_type(entry, target_type)
        else entry
        for entry in entries
    )
    kept: Final = tuple(entry for entry in mapped if entry is not None)
    if not matched_exists and not clearing:
        return (*kept, _validate_scim_address_dict({"type": target_type, canonical_subattr: value}))
    return kept


def _handle_addresses_filtered_update(
    raw_path: str,
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState:
    """Handle filtered paths such as addresses[type eq "work"].country."""
    match: Final = _ADDRESSES_FILTER_RE.match(raw_path)
    if not match:
        raise HTTPException(status_code=400, detail={"error": f"Unsupported addresses path: {raw_path}"})
    target_type: Final = _unescape_scim_filter_literal(match.group(2))
    raw_subattr: Final = match.group(3)
    cleaned_metadata: Final = _without_mapping_keys(state.metadata, raw_path.lower())
    entries: Final = _load_existing_addresses(cleaned_metadata)

    if raw_subattr is None:
        return replace(
            state,
            metadata=_with_addresses_metadata(
                cleaned_metadata,
                _apply_address_entry_patch(entries, target_type, op_type, value),
            ),
        )

    canonical_subattr: Final = _scim_model_field_names(SCIMAddress.model_fields).get(raw_subattr.casefold())
    if canonical_subattr is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Unsupported addresses sub-attribute: {raw_subattr}"},
        )
    return replace(
        state,
        metadata=_with_addresses_metadata(
            cleaned_metadata,
            _apply_address_subattr_patch(entries, target_type, canonical_subattr, op_type, value),
        ),
    )


def _is_group_path(path: str | None) -> bool:
    return isinstance(path, str) and path.lower().startswith("groups")


def _removes_every_value(op: SCIMPatchOperation, attribute: str) -> bool:
    return op.op == "remove" and op.value is None and (op.path or "").lower() == attribute


def _apply_group_operation(teams: tuple[str, ...], op: SCIMPatchOperation) -> tuple[str, ...]:
    if _removes_every_value(op, "groups"):
        return ()
    listed: Final = _extract_group_values(op.value)
    group_values: Final = listed if listed or op.value is not None else _extract_ids_from_path_filter(op.path, "groups")
    if op.op == "replace":
        return tuple(dict.fromkeys(group_values))
    if op.op == "add":
        return tuple(dict.fromkeys((*teams, *group_values)))
    removed: Final = frozenset(group_values)
    return tuple(team for team in teams if team not in removed)


def _keep_record_team_order(record_teams: Sequence[str], target_teams: Sequence[str]) -> tuple[str, ...]:
    target: Final = frozenset(target_teams)
    record: Final = tuple(dict.fromkeys(record_teams))
    known: Final = frozenset(record)
    return (
        *(team for team in record if team in target),
        *(team for team in dict.fromkeys(target_teams) if team not in known),
    )


def _multi_valued_attribute_base(path: str) -> str:
    """The attribute name a SCIM path targets, stripped of any value filter or sub-attribute."""
    return path.split("[", 1)[0].split(".", 1)[0]


def _handle_multi_valued_attribute_update(path: str, op_type: str, value: object, metadata: dict[str, object]) -> None:
    """Handle add/replace/remove for the entitlements and roles multi-valued attributes."""
    base: Final = _multi_valued_attribute_base(path)
    metadata_key: Final = SCIM_MULTI_VALUED_ATTRIBUTE_METADATA_KEYS[base]
    if path != base:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Filtered or sub-attribute paths are not supported for {base}; PATCH the full attribute"},
        )

    if op_type == "remove":
        metadata.pop(metadata_key, None)
        return

    if value is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"The {op_type} operation on {base} requires a 'value' member (RFC 7644 Section 3.5.2)"},
        )

    normalized: Final = value if isinstance(value, list) else [value]
    try:
        attrs: Final = SCIM_MULTI_VALUED_LIST_ADAPTER.validate_python(normalized)
    except ValidationError:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Invalid value for {base}: expected a list of objects or strings"},
        )

    dumped: Final = [attr.model_dump(exclude_none=True) for attr in attrs]
    existing: Final = metadata.get(metadata_key)
    if op_type == "add" and isinstance(existing, list):
        metadata[metadata_key] = existing + dumped
        return
    metadata[metadata_key] = dumped


def _enterprise_extension_sub_path(path: str) -> str | None:
    schema: Final = SCIM_ENTERPRISE_USER_SCHEMA
    if path.casefold() == schema.casefold():
        return ""
    prefix: Final = f"{schema}:"
    if path.casefold().startswith(prefix.casefold()):
        return path[len(prefix) :]
    return None


def _scim_model_field_names(model_fields: Mapping[str, FieldInfo]) -> Mapping[str, str]:
    return {
        **{field_name.casefold(): field_name for field_name in model_fields},
        **{
            field.alias.casefold(): field_name
            for field_name, field in model_fields.items()
            if isinstance(field.alias, str)
        },
    }


def _canonicalize_scim_model_data(
    value: Mapping[str, object],
    model_fields: Mapping[str, FieldInfo],
) -> Mapping[str, object]:
    field_names: Final = _scim_model_field_names(model_fields)
    return {field_names.get(key.casefold(), key): field_value for key, field_value in value.items()}


def _canonicalize_enterprise_data(value: Mapping[str, object]) -> Mapping[str, object]:
    enterprise_data: Final = _canonicalize_scim_model_data(value, SCIMEnterpriseUser.model_fields)
    manager: Final = enterprise_data.get("manager")
    if isinstance(manager, str):
        return {**enterprise_data, "manager": {"value": manager}}
    if not isinstance(manager, dict):
        return enterprise_data
    return {
        **enterprise_data,
        "manager": _canonicalize_scim_model_data(
            _JSON_OBJECT_ADAPTER.validate_python(manager),
            SCIMUserManager.model_fields,
        ),
    }


@dataclass(frozen=True, slots=True)
class _InvalidEnterpriseValue:
    detail: str


def _merge_enterprise_data(
    existing: Mapping[str, object],
    incoming: Mapping[str, object],
    incoming_manager_is_object: bool,
) -> Mapping[str, object]:
    merged: Final[Mapping[str, object]] = {**existing, **incoming}
    existing_manager: Final = existing.get("manager")
    incoming_manager: Final = incoming.get("manager")
    if incoming_manager_is_object and isinstance(existing_manager, dict) and isinstance(incoming_manager, dict):
        existing_manager_data: Final = _canonicalize_scim_model_data(
            _JSON_OBJECT_ADAPTER.validate_python(existing_manager),
            SCIMUserManager.model_fields,
        )
        incoming_manager_data: Final = _JSON_OBJECT_ADAPTER.validate_python(incoming_manager)
        return {**merged, "manager": {**existing_manager_data, **incoming_manager_data}}
    return merged


def _validate_enterprise_update(
    value: Mapping[str, object],
) -> Mapping[str, object] | None | _InvalidEnterpriseValue:
    try:
        enterprise: Final = SCIMEnterpriseUser.model_validate(value)
    except ValidationError:
        return _InvalidEnterpriseValue(detail="Invalid value for the enterprise extension")
    dumped: Final = enterprise.model_dump(by_alias=True, exclude_none=True)
    return dumped if dumped else None


def _raise_invalid_enterprise_value(error: _InvalidEnterpriseValue) -> NoReturn:
    raise HTTPException(status_code=400, detail={"error": error.detail})


def _handle_enterprise_update(
    sub_path: str,
    op_type: str,
    value: object,
    existing_enterprise: Mapping[str, object],
) -> Mapping[str, object] | None | _InvalidEnterpriseValue:
    if op_type == "remove" and not sub_path:
        return None

    if not sub_path:
        if not isinstance(value, dict):
            return _InvalidEnterpriseValue(detail="The enterprise extension value must be an object")
        incoming_value: Final = _JSON_OBJECT_ADAPTER.validate_python(value)
        incoming: Final = _canonicalize_enterprise_data(incoming_value)
        incoming_manager_is_object: Final = isinstance(
            _canonicalize_scim_model_data(incoming_value, SCIMEnterpriseUser.model_fields).get("manager"),
            dict,
        )
        return _validate_enterprise_update(
            _merge_enterprise_data(existing_enterprise, incoming, incoming_manager_is_object)
        )

    path_parts: Final = sub_path.split(".")
    if len(path_parts) == 1:
        field_name: Final = _scim_model_field_names(SCIMEnterpriseUser.model_fields).get(sub_path.casefold())
        if field_name is None:
            return _validate_enterprise_update(existing_enterprise)
        if op_type == "remove":
            return _validate_enterprise_update(
                {key: attr for key, attr in existing_enterprise.items() if key != field_name}
            )
        if value is None:
            return _InvalidEnterpriseValue(detail=f"The {op_type} operation requires a 'value' member")
        field_incoming: Final = _canonicalize_enterprise_data({field_name: value})
        field_incoming_manager_is_object: Final = field_name == "manager" and isinstance(value, dict)
        return _validate_enterprise_update(
            _merge_enterprise_data(
                existing_enterprise,
                field_incoming,
                field_incoming_manager_is_object,
            )
        )

    if len(path_parts) == 2 and path_parts[0].casefold() == "manager":
        manager_field: Final = _scim_model_field_names(SCIMUserManager.model_fields).get(path_parts[1].casefold())
        if manager_field is None:
            return _validate_enterprise_update(existing_enterprise)
        existing_manager: Final = existing_enterprise.get("manager")
        manager_data: Final[Mapping[str, object]] = (
            _canonicalize_scim_model_data(
                _JSON_OBJECT_ADAPTER.validate_python(existing_manager),
                SCIMUserManager.model_fields,
            )
            if isinstance(existing_manager, dict)
            else {}
        )
        if op_type == "remove":
            removed_manager: Final[Mapping[str, object]] = {
                key: attr for key, attr in manager_data.items() if key != manager_field
            }
            updated_enterprise: Final[Mapping[str, object]] = (
                {**existing_enterprise, "manager": removed_manager}
                if removed_manager
                else {key: attr for key, attr in existing_enterprise.items() if key != "manager"}
            )
            return _validate_enterprise_update(updated_enterprise)
        if value is None:
            return _InvalidEnterpriseValue(detail=f"The {op_type} operation requires a 'value' member")
        updated_manager: Final[Mapping[str, object]] = {**manager_data, manager_field: value}
        return _validate_enterprise_update({**existing_enterprise, "manager": updated_manager})

    return _validate_enterprise_update(existing_enterprise)


def _enterprise_update_for_pathless_key(
    key_and_value: tuple[str, object],
    *,
    op_type: str,
) -> Iterator[tuple[str, str, object]]:
    key, value = key_and_value
    sub_path: Final = _enterprise_extension_sub_path(key)
    if sub_path is not None:
        yield sub_path, op_type, value


def _enterprise_updates_for_operation(
    op: SCIMPatchOperation,
) -> Iterator[tuple[str, str, object]]:
    path: Final = op.path.lower() if isinstance(op.path, str) else ""
    value: Final[object] = TypeAdapter(object).validate_python(op.value)
    if not path and isinstance(value, dict):
        pathless_values: Final[Mapping[str, object]] = _JSON_OBJECT_ADAPTER.validate_python(value)
        yield from chain.from_iterable(
            map(partial(_enterprise_update_for_pathless_key, op_type=op.op), pathless_values.items())
        )
        return
    sub_path: Final = _enterprise_extension_sub_path(path)
    if sub_path is not None:
        yield sub_path, op.op, value


def _enterprise_updates(operations: Sequence[SCIMPatchOperation]) -> Iterator[tuple[str, str, object]]:
    yield from chain.from_iterable(map(_enterprise_updates_for_operation, operations))


def _apply_enterprise_update(
    state: Mapping[str, object] | None | _InvalidEnterpriseValue,
    update: tuple[str, str, object],
) -> Mapping[str, object] | None | _InvalidEnterpriseValue:
    if isinstance(state, _InvalidEnterpriseValue):
        return state
    sub_path, op_type, value = update
    existing_enterprise: Final[Mapping[str, object]] = {} if state is None else state
    return _handle_enterprise_update(sub_path, op_type, value, existing_enterprise)


def _apply_enterprise_updates(
    updates: Sequence[tuple[str, str, object]],
    stored_enterprise: object,
) -> Mapping[str, object] | None | _InvalidEnterpriseValue:
    initial_enterprise: Final[Mapping[str, object] | None] = (
        _canonicalize_enterprise_data(_JSON_OBJECT_ADAPTER.validate_python(stored_enterprise))
        if isinstance(stored_enterprise, dict)
        else None
    )
    return reduce(_apply_enterprise_update, updates, initial_enterprise)


def _handle_generic_metadata(path: str, op_type: str, value: object, metadata: dict[str, object]) -> None:
    """Handle generic metadata operations for unknown paths."""
    if op_type == "remove":
        metadata.pop(path, None)
    else:
        metadata[path] = value


def _apply_user_patch_field(
    raw_path: str,
    op_type: str,
    value: object,
    state: _ScimUserPatchState,
) -> _ScimUserPatchState | None:
    """Apply one user attribute PATCH update; returns None for unknown paths."""
    path: Final = raw_path.lower()
    if path == "username":
        return _handle_username_update(op_type, value, state)
    if path == "displayname":
        return _handle_displayname_update(op_type, value, state)
    if path == "externalid":
        return _handle_externalid_update(op_type, value, state)
    if path == "title":
        return _handle_title_update(op_type, value, state)
    if path == "active":
        next_metadata: Final = dict(state.metadata)
        _handle_active_update(op_type, value, next_metadata)
        return replace(state, metadata=next_metadata)
    if path == "name" or (path.startswith("name.") and path.split(".", 1)[1] in _NAME_SUBATTR_MAP):
        return _handle_name_update(path, op_type, value, state)
    if path == "addresses":
        return _handle_addresses_update(op_type, value, state)
    if path.startswith(("addresses[", "addresses.")):
        return _handle_addresses_filtered_update(raw_path, op_type, value, state)
    if _multi_valued_attribute_base(path) in SCIM_MULTI_VALUED_ATTRIBUTE_METADATA_KEYS:
        next_metadata_mv: Final = dict(state.metadata)
        _handle_multi_valued_attribute_update(path, op_type, value, next_metadata_mv)
        return replace(state, metadata=next_metadata_mv)
    return None


def _apply_patch_op(state: _ScimUserPatchState, op: SCIMPatchOperation) -> _ScimUserPatchState:
    raw_path: Final = op.path.strip() if isinstance(op.path, str) else ""
    path: Final = raw_path.lower()
    value: Final = op.value
    op_type: Final = op.op

    # Handle SCIM operations without path where value contains the fields
    if not path and isinstance(value, dict):
        return reduce(
            lambda cur, item: (
                cur
                if _enterprise_extension_sub_path(item[0]) is not None
                else (_apply_user_patch_field(item[0], op_type, item[1], cur) or cur)
            ),
            _JSON_OBJECT_ADAPTER.validate_python(value).items(),
            state,
        )

    next_state: Final = _apply_user_patch_field(raw_path, op_type, value, state)
    if next_state is not None:
        return next_state
    if _is_group_path(path) or _enterprise_extension_sub_path(path) is not None:
        return state
    next_metadata: Final = dict(state.metadata)
    _handle_generic_metadata(path, op_type, value, next_metadata)
    return replace(state, metadata=next_metadata)


def _apply_patch_ops(
    existing_user: LiteLLM_UserTable,
    patch_ops: SCIMPatchOp,
) -> tuple[dict[str, object], tuple[str, ...]]:
    """Apply patch operations and return update data and the final teams in order."""
    stored_metadata: Final[object] = TypeAdapter(object).validate_python(existing_user.model_dump().get("metadata"))
    metadata: Final = _JSON_OBJECT_ADAPTER.validate_python(stored_metadata) if isinstance(stored_metadata, dict) else {}
    stored_scim_metadata: Final = metadata.get("scim_metadata")
    scim_metadata: Final = (
        _JSON_OBJECT_ADAPTER.validate_python(stored_scim_metadata) if isinstance(stored_scim_metadata, dict) else {}
    )
    enterprise_updates: Final = tuple(_enterprise_updates(patch_ops.Operations))
    enterprise: Final[Mapping[str, object] | None | _InvalidEnterpriseValue] = (
        _apply_enterprise_updates(
            enterprise_updates,
            metadata.get(SCIM_ENTERPRISE_METADATA_KEY),
        )
        if enterprise_updates
        else None
    )
    if isinstance(enterprise, _InvalidEnterpriseValue):
        _raise_invalid_enterprise_value(enterprise)

    final_state: Final = reduce(
        _apply_patch_op,
        patch_ops.Operations,
        _ScimUserPatchState(
            update_data=MappingProxyType({}),
            metadata=metadata,
            scim_metadata=scim_metadata,
        ),
    )

    record_teams: Final = tuple(existing_user.teams or [])
    group_ops: Final = tuple(op for op in patch_ops.Operations if _is_group_path(op.path))
    final_teams: Final = _keep_record_team_order(
        record_teams,
        reduce(_apply_group_operation, group_ops, record_teams),
    )
    final_metadata: Final = (
        {
            **{
                key: metadata_value
                for key, metadata_value in final_state.metadata.items()
                if key != SCIM_ENTERPRISE_METADATA_KEY
            },
            "scim_metadata": dict(final_state.scim_metadata),
            **({SCIM_ENTERPRISE_METADATA_KEY: enterprise} if enterprise is not None else {}),
        }
        if enterprise_updates
        else {**final_state.metadata, "scim_metadata": dict(final_state.scim_metadata)}
    )
    return {**final_state.update_data, "metadata": final_metadata}, final_teams


def _is_user_not_in_team_error(exc: HTTPException) -> bool:
    """True when team_member_delete reports the user was already absent from the
    team, which is the idempotent no-op case for a removal."""
    detail: Final = exc.detail
    return isinstance(detail, dict) and detail.get("error") == "User not found in team"


@dataclass(frozen=True, slots=True)
class RosterWriteFailure:
    description: str
    status_code: int


def _roster_write_status(exc: Exception) -> int:
    if isinstance(exc, HTTPException):
        return exc.status_code
    if isinstance(exc, ProxyException):
        return int(exc.code) if exc.code.isdigit() else 500
    return 500


class SCIMRosterSyncError(Exception):
    """Every roster write in the batch was attempted; these are the ones that did not land.

    Rolling the successful ones back is not safe, since the compensating write can fail
    too and can strip a membership that pre-dated the push. Naming the exact failures
    instead lets the IdP's next push, which is idempotent, close the gap. handle_exception_on_proxy
    reads ``status_code`` off this, so a unanimous failure keeps its own status and a mixed
    batch reports 500.
    """

    def __init__(self, failures: tuple[RosterWriteFailure, ...], attempted: int) -> None:
        statuses: Final = frozenset(failure.status_code for failure in failures)
        self.failures: Final[tuple[RosterWriteFailure, ...]] = failures
        self.status_code: Final[int] = next(iter(statuses)) if len(statuses) == 1 else 500
        super().__init__(
            f"SCIM roster sync failed on {len(failures)} of {attempted} team membership writes, "
            f"leaving the roster partially updated. Retry the push to reconcile it. "
            f"Failed writes: {'; '.join(failure.description for failure in failures)}"
        )


async def _attempt_roster_write(label: str, write: Callable[[], Awaitable[object]]) -> tuple[RosterWriteFailure, ...]:
    """Run one roster write and return what failed, so the caller can keep going."""
    try:
        await write()
    except SCIMRosterSyncError as e:
        return e.failures
    except Exception as e:  # noqa: BLE001  # this boundary turns any write failure into a value so the batch continues
        verbose_proxy_logger.exception("SCIM roster write failed (%s): %s", label, e)
        return (RosterWriteFailure(description=f"{label}: {scim_detail_of(e)}", status_code=_roster_write_status(e)),)
    return ()


async def _collect_roster_write_failures(
    writes: Sequence[tuple[str, Callable[[], Awaitable[object]]]],
) -> tuple[RosterWriteFailure, ...]:
    per_write: Final = tuple([await _attempt_roster_write(label, write) for label, write in writes])
    return tuple(chain.from_iterable(per_write))


async def _add_user_to_team(user_id: str, team_id: str) -> None:
    try:
        await team_member_add(
            data=TeamMemberAddRequest(
                team_id=team_id,
                member=Member(user_id=user_id, role="user"),
            ),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    except ProxyException as e:
        if e.type != ProxyErrorTypes.team_member_already_in_team:
            raise
        await _restore_team_on_roster_member(user_id, team_id)


async def _restore_team_on_roster_member(user_id: str, team_id: str) -> None:
    prisma_client: Final = await _get_prisma_client_or_raise_exception()
    async with prisma_client.tx() as tx:
        await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
        roster: Final = await TeamRepository(prisma_client).get_members_with_roles_locked(tx, team_id)
        if roster is None or all(member.user_id != user_id for member in roster):
            return
        restored: Final = await user_tx_db(tx).update_many(
            where={"user_id": user_id, "NOT": {"teams": {"has": team_id}}},
            data={"teams": {"push": [team_id]}},
        )
    if restored:
        from litellm.proxy.proxy_server import user_api_key_cache

        await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=user_api_key_cache)


async def _remove_user_from_team(user_id: str, team_id: str) -> None:
    try:
        await team_member_delete(
            data=TeamMemberDeleteRequest(team_id=team_id, user_id=user_id),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    except HTTPException as e:
        if not _is_user_not_in_team_error(e):
            raise
        verbose_proxy_logger.debug("User %s is not in team %s, skipping remove", user_id, team_id)


async def patch_team_membership(
    user_id: str,
    teams_ids_to_add_user_to: list[str],
    teams_ids_to_remove_user_from: list[str],
    raise_on_error: bool = False,
) -> bool:
    """
    Add or remove user from teams

    Handles duplicate membership gracefully (idempotent operation).
    A user already being in a team (on add) or already absent from it (on
    remove) is treated as a no-op, not an error.

    Every team is attempted before anything is reported, so one failing team cannot
    strand the others unattempted. When ``raise_on_error`` is True the writes that did
    not land are reported together, instead of a teams array the roster never received
    being persisted as a success.
    """
    writes: Final = tuple(
        chain(
            (
                (f"add {user_id} to {team_id}", partial(_add_user_to_team, user_id, team_id))
                for team_id in teams_ids_to_add_user_to
            ),
            (
                (f"remove {user_id} from {team_id}", partial(_remove_user_from_team, user_id, team_id))
                for team_id in teams_ids_to_remove_user_from
            ),
        )
    )
    failures: Final = await _collect_roster_write_failures(writes)
    if failures and raise_on_error:
        raise SCIMRosterSyncError(failures, attempted=len(writes))

    return True


@scim_router.patch(
    "/Users/{user_id}",
    response_model=SCIMUser,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def patch_user(
    user_id: str = Path(..., title="User ID"),
    patch_ops: SCIMPatchOp = Body(...),
):
    """
    Patch a user according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug(
        "SCIM PATCH USER request for user_id=%s: %s",
        user_id,
        _scim_patch_op_log_payload(patch_ops),
    )

    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        existing_user: Final = await _check_user_exists(user_id)

        prev_active: Final = _user_scim_active(existing_user)

        update_data, final_teams = _apply_patch_ops(
            existing_user=existing_user,
            patch_ops=patch_ops,
        )

        patched_metadata: Final = update_data.get("metadata")
        new_active: Final = _scim_active_value(patched_metadata if isinstance(patched_metadata, Mapping) else None)

        synced_teams: Final = await _sync_requested_teams(
            prisma_client=prisma_client,
            user_id=user_id,
            record_teams=existing_user.teams or [],
            requested_teams=final_teams,
        )

        admin_group: Final = await _get_scim_admin_group()
        if admin_group is not None:
            update_data["user_role"] = _resolve_scim_user_role(
                await _scim_groups_from_team_ids(prisma_client, list(synced_teams)),
                admin_group,
                _default_scim_user_role(),
            )

        # Serialize metadata to JSON string for Prisma to avoid GraphQL parsing issues
        if "metadata" in update_data and isinstance(update_data["metadata"], dict):
            from litellm.litellm_core_utils.safe_json_dumps import safe_dumps

            update_data["metadata"] = safe_dumps(update_data["metadata"])

        updated_user: Final = await _table(UserRepository(prisma_client)).update(
            where={"user_id": user_id},
            data=update_data,
        )
        from litellm.proxy.proxy_server import user_api_key_cache

        await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=user_api_key_cache)

        if new_active is not None and new_active != (True if prev_active is None else prev_active):
            await _set_user_keys_blocked(user_id=user_id, blocked=not new_active)

        scim_user: Final = await ScimTransformations.transform_litellm_user_to_scim_user(updated_user)

        return scim_user

    except Exception as e:
        raise handle_exception_on_proxy(e)


class _TeamWhereConditions(TypedDict, total=False):
    """The team columns SCIM GET /Groups can filter on, as Prisma where-conditions."""

    team_alias: str


# Group Endpoints
@scim_router.get(
    "/Groups",
    response_model=SCIMListResponse,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_groups(
    startIndex: int = Query(1, ge=1),
    count: int = Query(10, ge=0),
    filter: str | None = Query(None),
):
    """
    Get a list of groups according to SCIM v2 protocol
    """
    page_size: Final = min(count, SCIM_MAX_PAGE_SIZE)
    verbose_proxy_logger.debug(
        "SCIM GET GROUPS request: startIndex=%s count=%s filter=%s",
        startIndex,
        count,
        filter,
    )
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        # Parse filter if provided (basic support)
        where_conditions: Final[_TeamWhereConditions] = {}
        if filter:
            # Very basic filter support - only handling displayName eq
            if "displayName eq" in filter:
                team_alias = filter.split("displayName eq ")[1].strip("\"'")
                where_conditions["team_alias"] = team_alias

        # Get teams from database
        teams: Final = await _table(TeamRepository(prisma_client)).find_many(
            where=where_conditions,
            skip=(startIndex - 1),
            take=page_size,
            order={"created_at": "desc"},
        )

        # Get total count for pagination
        total_count: Final = await _table(TeamRepository(prisma_client)).count(where=where_conditions)

        # Convert to SCIM format
        scim_groups: Final[list[SCIMGroup]] = []
        for team in teams:
            # Get team members with display names. members_with_roles is the
            # source of truth; the legacy `members` column is not populated by
            # team creation, so reading it here would report an empty member
            # list to the IdP and trigger repeated re-provisioning.
            members = await _get_team_members_display(await _get_team_member_user_ids_from_team(team))
            verbose_proxy_logger.debug("SCIM GET GROUPS members: %s", members)
            team_alias = getattr(team, "team_alias", team.team_id)
            team_created_at = team.created_at.isoformat() if team.created_at else None
            team_updated_at = team.updated_at.isoformat() if team.updated_at else None

            scim_group = SCIMGroup(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
                id=team.team_id,
                displayName=team_alias,
                members=members,
                meta={
                    "resourceType": "Group",
                    "created": team_created_at,
                    "lastModified": team_updated_at,
                },
            )
            scim_groups.append(scim_group)

        verbose_proxy_logger.debug("SCIM GET GROUPS response: %s", scim_groups)
        return SCIMListResponse(
            totalResults=total_count,
            startIndex=startIndex,
            itemsPerPage=len(scim_groups),
            Resources=scim_groups,
        )

    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.get(
    "/Groups/{group_id}",
    response_model=SCIMGroup,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def get_group(
    group_id: str = Path(..., title="Group ID"),
):
    """
    Get a single group by ID according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug("SCIM GET GROUP request for group_id=%s", group_id)
    try:
        team: Final = await _check_team_exists(group_id)

        scim_group: Final = await ScimTransformations.transform_litellm_team_to_scim_group(team)
        verbose_proxy_logger.debug("SCIM GET GROUP response: %s", scim_group)
        return scim_group

    except Exception as e:
        raise handle_exception_on_proxy(e)


def _new_team_request_with_defaults(
    team_id: str,
    team_alias: str | None,
    members_with_roles: Sequence[Member],
) -> NewTeamRequest:
    """Build the SCIM group's team request, applying litellm.default_team_params
    (including models) the same way SSO auto-created teams do."""
    return new_team_request_with_defaults(
        team_id, team_alias, members_with_roles, metadata={SCIM_MANAGED_TEAM_METADATA_KEY: True}
    )


@scim_router.post(
    "/Groups",
    response_model=SCIMGroup,
    status_code=201,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def create_group(
    group: SCIMGroup = Body(...),
):
    """
    Create a group according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug(
        "SCIM CREATE GROUP request: %s",
        group.model_dump(),
    )
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()

        # Generate ID if not provided
        team_id: Final = group.id or group.externalId or str(uuid.uuid4())

        # Check if team already exists
        existing_team: Final = await _table(TeamRepository(prisma_client)).find_unique(where={"team_id": team_id})

        if existing_team:
            raise HTTPException(
                status_code=409,
                detail={"error": f"Group already exists with ID: {team_id}"},
            )

        # Extract and validate group members (all users must exist)
        member_result: Final = await _extract_group_member_ids(group)

        created_team: Final = await new_team(
            data=_new_team_request_with_defaults(
                team_id=team_id,
                team_alias=group.displayName,
                members_with_roles=(),
            ),
            http_request=Request(scope={"type": "http", "path": "/scim/v2/Groups"}),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
        team: Final = (
            (await _fill_new_group(team_id, frozenset(member_result.all_member_ids), prisma_client)).team
            if member_result.all_member_ids
            else LiteLLM_TeamTable.model_validate(created_team)
        )
        await _recompute_scim_member_roles(prisma_client, member_result.all_member_ids)
        return await ScimTransformations.transform_litellm_team_to_scim_group(team)
    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.put(
    "/Groups/{group_id}",
    response_model=SCIMGroup,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def update_group(
    group_id: str = Path(..., title="Group ID"),
    group: SCIMGroup = Body(...),
):
    """
    Update a group according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug(
        "SCIM PUT GROUP request for group_id=%s: %s",
        group_id,
        group.model_dump(),
    )
    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        existing_team: Final = await _check_team_exists(group_id)

        # Extract and validate group members (all users must exist)
        member_result: Final = await _extract_group_member_ids(group)
        verbose_proxy_logger.debug("SCIM PUT GROUP all_member_ids: %s", member_result.all_member_ids)
        verbose_proxy_logger.debug("SCIM PUT GROUP created_users: %s", len(member_result.created_users))

        # Prepare update data
        existing_metadata: Final = existing_team.metadata if existing_team.metadata else {}
        updated_metadata: Final = {
            **existing_metadata,
            SCIM_TEAM_DATA_METADATA_KEY: group.model_dump(),
            SCIM_MANAGED_TEAM_METADATA_KEY: True,
        }

        update_data: Final = {
            "team_alias": group.displayName,
            "metadata": safe_dumps(updated_metadata),
        }

        # Update team in database
        await _table(TeamRepository(prisma_client)).update(
            where={"team_id": group_id},
            data=update_data,
        )
        await _evict_group_cache(group_id, existing_team.team_alias)

        sync: Final = await _sync_group_roster(
            group_id,
            RosterTarget(member_ids=frozenset(member_result.all_member_ids)),
            "scim_group_membership",
            prisma_client,
        )

        # A rename can flip whether this group matches scim_admin_group by display
        # name, so retained members must be re-resolved too, not just the ones whose
        # membership changed.
        alias_changed: Final = existing_team.team_alias != group.displayName
        await _recompute_scim_member_roles(prisma_client, _roles_to_recompute(sync, alias_changed))

        # Convert to SCIM format and return
        return await ScimTransformations.transform_litellm_team_to_scim_group(sync.team)

    except Exception as e:
        raise handle_exception_on_proxy(e)


@scim_router.delete(
    "/Groups/{group_id}",
    status_code=204,
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_group(
    group_id: Annotated[str, Path(title="Group ID")],
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Delete a group according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug("SCIM DELETE GROUP request for group_id=%s", group_id)
    try:
        from litellm.proxy.proxy_server import llm_router

        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        existing_team: Final = await _check_team_exists(group_id)
        raise_if_teams_hold_ptu_shares((group_id,), llm_router)

        admin_group: Final = await _get_scim_admin_group()
        deleted: Final = await delete_validated_team_rows(
            teams=(LiteLLM_TeamTable.model_validate(existing_team.model_dump()),),
            prisma_client=prisma_client,
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN,
                api_key=user_api_key_dict.api_key,
                user_id=user_api_key_dict.user_id,
            ),
            litellm_changed_by=None,
            before_commit=(
                None if admin_group is None else partial(_write_scim_member_roles_tx, admin_group=admin_group)
            ),
        )
        if group_id not in deleted.team_ids:
            raise _group_not_found(group_id)

        return Response(status_code=204)

    except Exception as e:
        raise handle_exception_on_proxy(e)


GROUP_PATCH_READ_ONLY_ATTRIBUTES: Final = frozenset({"id", "schemas", "meta"})
_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _pathless_group_resource(op: SCIMPatchOperation) -> Mapping[str, object] | None:
    """The partial Group resource a path-less op carries, or None when the op names a path.

    RFC 7644 Section 3.5.2 lets ``add`` and ``replace`` omit ``path`` and send the
    attributes to apply as an object (what Okta Push Groups does on a rename);
    ``remove`` always needs a path (Section 3.5.2.2).
    """
    if op.path:
        return None
    resource: Final = _json_object_fields(op.value)
    if op.op != "remove" and resource is not None:
        return resource
    detail: Final[ScimErrorDetail] = {
        "error": (
            "A remove operation requires a 'path' (RFC 7644 Section 3.5.2.2)"
            if op.op == "remove"
            else f"A {op.op} operation without a 'path' requires an object 'value' (RFC 7644 Section 3.5.2)"
        )
    }
    raise HTTPException(status_code=400, detail=detail)


def _group_patch_attribute_values(op: SCIMPatchOperation) -> tuple[tuple[str, object], ...]:
    """The (attribute, value) pairs an operation applies, one per key of a path-less value."""
    resource: Final = _pathless_group_resource(op)
    if resource is None:
        return (((op.path or "").lower(), op.value),)
    return tuple(
        (key.lower(), value)
        for key, value in resource.items()
        if key and key.lower() not in GROUP_PATCH_READ_ONLY_ATTRIBUTES
    )


def _sets_member_roster(op: SCIMPatchOperation) -> bool:
    if _removes_every_value(op, "members"):
        return True
    if op.op != "replace":
        return False
    return any(attribute.startswith("members") for attribute, _ in _group_patch_attribute_values(op))


def _patched_group_snapshot(
    existing_snapshot: Mapping[str, object],
    pathless_resources: Sequence[Mapping[str, object]],
    mirrored_values: Sequence[tuple[str, object | None]],
) -> dict[str, object]:
    """The ``scim_data`` snapshot after a PATCH: the path-less resources merged over the
    existing snapshot in operation order (``members`` live in members_with_roles), then
    each attribute in ``mirrored_values`` set to what the whole operation list left on
    the team, so a later path op wins over an earlier path-less value; ``None`` drops it.
    """
    pathless_items: Final = (
        (key, value)
        for key, value in chain.from_iterable(resource.items() for resource in pathless_resources)
        if key.lower() != "members"
    )
    mirrored_keys: Final = frozenset(key.lower() for key, _ in mirrored_values)
    kept: Final = (
        (key, value)
        for key, value in chain(existing_snapshot.items(), pathless_items)
        if key.lower() not in mirrored_keys
    )
    refreshed: Final = ((key, value) for key, value in mirrored_values if value is not None)
    return dict(chain(kept, refreshed))


async def _process_group_patch_operations(
    patch_ops: SCIMPatchOp, existing_team: LiteLLM_TeamTable, prisma_client: PrismaClient
) -> tuple[dict[str, object], set[str], set[str] | None]:
    """Process patch operations for a group and return update data, final members
    and, when the request contained a member ``replace`` op or a ``remove`` of every
    member, the absolute target roster it declared (``None`` otherwise).

    ``add``/``remove`` are deltas relative to the current roster, but ``replace``
    and a ``remove`` on ``members`` with no value or filter are absolute: they
    declare the roster is exactly this set, so the caller must reconcile against it
    as a set-to-target rather than rebasing it onto a concurrently-mutated roster.

    A ``remove`` drops the ids it names without resolving them first. Removal is
    idempotent and cannot put anything on a roster, while resolving would make it
    conditional on what the id turns out to be and leave members we should never
    have admitted - the phantom users this endpoint used to create for nested
    groups - impossible to clean up.

    A path-less op carries a partial Group resource: each attribute applies as if
    sent with that path, and its attributes other than ``members`` (the roster
    lives in members_with_roles) are merged in operation order into the
    ``scim_data`` snapshot the PUT path writes, whose displayName and externalId
    then mirror what the whole operation list left on the team. An empty metadata
    key left behind by an earlier path-less op (stored whole under ``""``) is
    dropped.
    """
    update_data: Final[dict[str, object]] = {}
    stored_metadata: Final[dict[str, object] | None] = existing_team.metadata
    existing_metadata: Final = _json_object_fields(stored_metadata) or _NO_FIELDS
    pathless_resources: Final = tuple(
        resource for resource in map(_pathless_group_resource, patch_ops.Operations) if resource is not None
    )

    kept_metadata_items: Final = ((key, value) for key, value in existing_metadata.items() if key)
    metadata: Final = dict(chain(kept_metadata_items, ((SCIM_MANAGED_TEAM_METADATA_KEY, True),)))

    # Track member changes. members_with_roles is the source of truth for team
    # membership; the legacy `members` column is not populated by team creation
    # or the real team endpoints, so seeding from it would make an `add`/`remove`
    # operation recompute the member set from an empty base and silently drop
    # everyone already in the team.
    current_members: Final = set(await _get_team_member_user_ids_from_team(existing_team))
    final_members = current_members.copy()

    for op in patch_ops.Operations:
        for attribute, value in _group_patch_attribute_values(op):
            op_type = op.op

            if attribute == "displayname":
                if op_type == "remove":
                    update_data["team_alias"] = None
                else:
                    update_data["team_alias"] = str(value)
            elif attribute == "externalid":
                if op_type == "remove":
                    metadata.pop("externalId", None)
                else:
                    metadata["externalId"] = str(value)
            elif attribute.startswith("members"):
                patched_members = (
                    _parse_member_entries(value)
                    if value is not None
                    else tuple(
                        SCIMMember(value=member_id) for member_id in _extract_ids_from_path_filter(op.path, "members")
                    )
                )

                if op_type == "remove":
                    final_members = (
                        set[str]()
                        if _removes_every_value(op, "members")
                        else final_members
                        - await _member_ids_to_drop(patched_members, frozenset(final_members), prisma_client)
                    )
                else:
                    member_result = await _resolve_group_member_ids(
                        members=patched_members,
                        created_via="scim_group_patch",
                        prisma_client=prisma_client,
                    )
                    if op_type == "replace":
                        final_members = set(member_result.all_member_ids)
                    elif op_type == "add":
                        final_members = final_members | set(member_result.all_member_ids)
            elif op_type == "remove":
                metadata.pop(attribute, None)
            else:
                metadata[attribute] = value

    if pathless_resources:
        applied_attributes: Final = frozenset(
            attribute for attribute, _ in chain.from_iterable(map(_group_patch_attribute_values, patch_ops.Operations))
        )
        mirrored_values: Final = tuple(
            (snapshot_key, final_value)
            for attribute, snapshot_key, final_value in (
                ("displayname", "displayName", update_data.get("team_alias")),
                ("externalid", "externalId", metadata.get("externalId")),
            )
            if attribute in applied_attributes
        )
        metadata[SCIM_TEAM_DATA_METADATA_KEY] = _patched_group_snapshot(
            existing_snapshot=_json_object_fields(existing_metadata.get(SCIM_TEAM_DATA_METADATA_KEY)) or _NO_FIELDS,
            pathless_resources=pathless_resources,
            mirrored_values=mirrored_values,
        )

    update_data["metadata"] = metadata

    roster_set_present: Final = any(map(_sets_member_roster, patch_ops.Operations))
    replace_target: Final = set(final_members) if roster_set_present else None

    return update_data, final_members, replace_target


async def _evict_group_cache(group_id: str, team_alias: str | None) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    await delete_cache_team_object(
        team_id=group_id,
        team_alias=team_alias,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


async def _apply_group_patch_updates(
    group_id: str, update_data: dict[str, object], prisma_client: PrismaClient, team_alias: str | None
):
    """Apply the group's metadata/displayName patch updates to the database.

    Membership itself is not written here; it is reconciled onto the source of
    truth (members_with_roles, each member's user.teams and the membership table)
    by ``_sync_group_roster`` in one bulk transaction. Writing the legacy `members`
    column here too would create a second, unread copy of membership that could
    drift from the source of truth. A write evicts the team cached under its id and
    its old alias, so a rename-only PATCH is not served from the stale copy until
    its TTL expires.
    """
    if "metadata" in update_data and isinstance(update_data["metadata"], dict):
        update_data["metadata"] = safe_dumps(update_data["metadata"])

    if not update_data:
        return await TeamRepository(prisma_client).table.find_unique(where={"team_id": group_id})
    updated: Final = await TeamRepository(prisma_client).table.update(where={"team_id": group_id}, data=update_data)
    await _evict_group_cache(group_id, team_alias)
    return updated


def _roster_ids(team: LiteLLM_TeamTable) -> frozenset[str]:
    return frozenset(member.user_id for member in team.members_with_roles if member.user_id is not None)


def _roles_to_recompute(sync: RosterSync, alias_changed: bool) -> frozenset[str]:
    """Whose global role a group write can have changed: the members it added or removed,
    the ones whose ``teams`` it restored, and every retained member too when a rename can
    flip the admin-group match."""
    return (_roster_ids(sync.team) | sync.removed) if alias_changed else (sync.added | sync.removed | sync.restored)


async def _write_group_roster(group_id: str, plan: RosterPlan, prisma_client: PrismaClient) -> RosterSyncOutcome:
    from litellm.proxy.proxy_server import litellm_proxy_admin_name, proxy_logging_obj, user_api_key_cache

    return await sync_team_roster(
        prisma_client=prisma_client,
        team_id=group_id,
        plan=plan,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        litellm_proxy_admin_name=litellm_proxy_admin_name,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


def _synced_roster_or_raise(group_id: str, outcome: RosterSyncOutcome) -> RosterSync:
    match outcome:
        case RosterSync():
            return outcome
        case TeamGone():
            raise HTTPException(status_code=404, detail={"error": f"Group not found with ID: {group_id}"})
        case MembersMissing(user_ids=user_ids):
            raise HTTPException(
                status_code=500,
                detail={
                    "error": f"Users {', '.join(user_ids)} were not found while writing the roster of group "
                    f"'{group_id}'. Retry the request."
                },
            )
        case _:
            assert_never(outcome)


async def _sync_group_roster(
    group_id: str,
    plan: RosterPlan,
    created_via: str,
    prisma_client: PrismaClient,
    created_again: frozenset[str] = frozenset(),
) -> RosterSync:
    """Bring the group's team roster to the plan in one locked bulk transaction.

    A member whose user row was deleted after the members were resolved is created
    again and the write retried, as the per-member write did. Deletes that land
    between retries name new members each time, so the write retries until it lands
    or a member it already created again goes missing a second time. With
    scim_upsert_user False it is refused like any member that is not a user yet.

    Raises:
        HTTPException: 400 when scim_upsert_user is False and a member's user row is gone,
        404 when the team is gone, 500 when a member created again is deleted again before
        the write lands, so the identity provider retries the whole request.
    """
    outcome: Final = await _write_group_roster(group_id, plan, prisma_client)
    if not isinstance(outcome, MembersMissing) or created_again.intersection(outcome.user_ids):
        return _synced_roster_or_raise(group_id, outcome)
    if not await _get_scim_upsert_user_setting():
        raise _member_not_provisioned_error(outcome.user_ids[0])
    verbose_proxy_logger.warning(
        "SCIM: users %s were deleted while the roster of group %s was being written; creating them again",
        sanitize_for_log(", ".join(outcome.user_ids)),
        sanitize_for_log(group_id),
    )
    _ = await _create_group_member_users(outcome.user_ids, created_via, prisma_client)
    return await _sync_group_roster(group_id, plan, created_via, prisma_client, created_again.union(outcome.user_ids))


async def _fill_new_group(group_id: str, member_ids: frozenset[str], prisma_client: PrismaClient) -> RosterSync:
    """Write a just-created group's roster, deleting the empty team when the write fails so the
    identity provider's retry creates the group again instead of getting a 409, or a second team
    of the same name when the POST carried neither ``id`` nor ``externalId``."""
    try:
        return await _sync_group_roster(
            group_id, RosterDelta(add=member_ids, remove=frozenset()), "scim_group_membership", prisma_client
        )
    except Exception:
        _ = await _table(TeamRepository(prisma_client)).delete(where={"team_id": group_id})
        raise


@scim_router.patch(
    "/Groups/{group_id}",
    response_model=SCIMGroup,
    status_code=200,
    dependencies=[Depends(user_api_key_auth), Depends(set_scim_content_type)],
)
async def patch_group(
    group_id: str = Path(..., title="Group ID"),
    patch_ops: SCIMPatchOp = Body(...),
):
    """
    Patch a group according to SCIM v2 protocol
    """
    verbose_proxy_logger.debug(
        "SCIM PATCH GROUP request for group_id=%s: %s",
        group_id,
        patch_ops.model_dump(),
    )

    try:
        prisma_client: Final = await _get_prisma_client_or_raise_exception()
        existing_team: Final = await _check_team_exists(group_id)

        # Process patch operations
        update_data, final_members, replace_target = await _process_group_patch_operations(
            patch_ops, existing_team, prisma_client
        )

        snapshot_members: Final = frozenset(await _get_team_member_user_ids_from_team(existing_team))
        plan: Final[RosterPlan] = (
            RosterTarget(member_ids=frozenset(replace_target))
            if replace_target is not None
            else RosterDelta(
                add=frozenset(final_members) - snapshot_members, remove=snapshot_members - frozenset(final_members)
            )
        )

        # Apply the metadata/displayName updates to the database
        await _apply_group_patch_updates(group_id, update_data, prisma_client, existing_team.team_alias)

        sync: Final = await _sync_group_roster(group_id, plan, "scim_group_patch", prisma_client)

        # A rename can flip whether this group matches scim_admin_group by display
        # name, so retained members must be re-resolved too, not just the ones whose
        # membership changed.
        new_alias: Final = update_data.get("team_alias", existing_team.team_alias)
        alias_changed: Final = new_alias != existing_team.team_alias
        await _recompute_scim_member_roles(prisma_client, _roles_to_recompute(sync, alias_changed))

        # Convert to SCIM format and return
        return await ScimTransformations.transform_litellm_team_to_scim_group(sync.team)

    except Exception as e:
        raise handle_exception_on_proxy(e)
