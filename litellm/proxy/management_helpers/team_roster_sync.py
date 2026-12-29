import asyncio
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm._uuid import uuid
from litellm.proxy._types import LiteLLM_TeamTable, Member, NewTeamRequest, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    await_inflight_team_membership_load,
    delete_cache_team_object,
    get_jwt_key_mapping_cache_keys_for_tokens,
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import (
    broadcast_evictions,
    evict_local,
    evict_shared,
)
from litellm.proxy.common_utils.user_api_key_cache import (
    UserApiKeyCache,
)
from litellm.proxy.hooks.key_management_event_hooks import KeyManagementEventHooks
from litellm.proxy.management_endpoints.common_utils import (
    add_missing_organization_memberships,
    strict_org_membership_enabled,
)
from litellm.proxy.management_endpoints.key_management_endpoints import (
    _persist_deleted_verification_tokens,  # pyright: ignore[reportPrivateUsage]  # same audit path /key/delete uses
)
from litellm.proxy.management_endpoints.team_endpoints import (
    _emit_team_members_metric,  # pyright: ignore[reportPrivateUsage]  # same gauge /team/member_add moves
    _schedule_team_membership_audit_log,  # pyright: ignore[reportPrivateUsage]  # same audit row /team/member_add writes
    member_cache_keys,
)
from litellm.proxy.management_helpers.access_group_team_sync import (
    DETACH_TEAM_FROM_USERS_SQL,
    TEAM_ADVISORY_LOCK_SQL,
    USER_ROWS_LOCK_ALLOWING_REFERENCES_SQL,
    USER_ROWS_LOCK_SQL,
)
from litellm.proxy.management_helpers.utils import reject_budget_windows
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.chunked_in import delete_many_in, find_many_in, update_many_in
from litellm.repositories.team_repository import TeamRepository
from litellm.types.proxy.management_endpoints.ui_sso import DefaultTeamSSOParams

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_models

    from litellm.repositories.prisma_protocols import TableActions

ROSTER_TX_TIMEOUT: Final = timedelta(seconds=60)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_TEAM_DEFAULTS: Final[TypeAdapter[DefaultTeamSSOParams | Mapping[str, object] | None]] = TypeAdapter(
    DefaultTeamSSOParams | dict[str, object] | None
)


def new_team_request_with_defaults(
    team_id: str,
    team_alias: str | None,
    members_with_roles: Sequence[Member],
    metadata: Mapping[str, object] | None = None,
) -> NewTeamRequest:
    configured: Final = litellm.default_team_params
    default_params: Final = (
        _JSON_OBJECT.validate_python(configured)
        if isinstance(configured, dict)
        else _TEAM_DEFAULTS.validate_python(configured)
    )
    defaults: Final = _JSON_OBJECT.validate_python(
        default_params.model_dump(exclude_none=True)
        if isinstance(default_params, DefaultTeamSSOParams)
        else deepcopy(default_params)
        if default_params is not None
        else {}
    )
    default_metadata: Final = defaults.get("metadata")
    return NewTeamRequest.model_validate(
        {
            **defaults,
            "team_id": team_id,
            "team_alias": team_alias,
            "members_with_roles": members_with_roles,
            "metadata": {
                **(_JSON_OBJECT.validate_python(default_metadata) if isinstance(default_metadata, dict) else {}),
                **(metadata or {}),
            },
        }
    )


@dataclass(frozen=True, slots=True)
class RosterTarget:
    member_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class RosterDelta:
    add: frozenset[str]
    remove: frozenset[str]


RosterPlan = RosterTarget | RosterDelta


@dataclass(frozen=True, slots=True)
class RosterSync:
    team: LiteLLM_TeamTable
    added: frozenset[str]
    removed: frozenset[str]
    restored: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class TeamGone:
    team_id: str


@dataclass(frozen=True, slots=True)
class MembersMissing:
    team_id: str
    user_ids: tuple[str, ...]


RosterSyncOutcome = RosterSync | TeamGone | MembersMissing


class _TeamDeletedBeforeRosterWrite(Exception):
    pass


class _MembershipData(TypedDict):
    team_id: ReadOnly[str]
    user_id: ReadOnly[str]
    budget_id: ReadOnly[str | None]


class _BudgetData(TypedDict):
    budget_id: ReadOnly[str]
    allowed_models: ReadOnly[tuple[str, ...]]
    created_by: ReadOnly[str]
    updated_by: ReadOnly[str]


class _RosterData(TypedDict):
    members_with_roles: ReadOnly[str]


@dataclass(frozen=True, slots=True)
class _Removal:
    deleted_keys: tuple["prisma_models.LiteLLM_VerificationToken", ...]
    jwt_mapping_cache_keys: tuple[str, ...]


def team_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_TeamTable]":
    return tx.litellm_teamtable  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


def user_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_UserTable]":
    return tx.litellm_usertable  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


def _membership_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_TeamMembership]":
    return tx.litellm_teammembership  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


def _budget_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_BudgetTable]":
    return tx.litellm_budgettable  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


def _token_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_VerificationToken]":
    return tx.litellm_verificationtoken  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


def _changes_nothing(plan: RosterPlan) -> bool:
    match plan:
        case RosterDelta(add=add, remove=remove):
            return not add and not remove
        case RosterTarget():
            return False
        case _:
            assert_never(plan)


async def _unchanged_roster(prisma_client: PrismaClient, team_id: str) -> RosterSync | TeamGone:
    team_row: Final = await TeamRepository(prisma_client, use_writer=True).table.find_unique(where={"team_id": team_id})
    if team_row is None:
        return TeamGone(team_id=team_id)
    team: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())
    return RosterSync(team=team, added=frozenset(), removed=frozenset())


def _planned_changes(plan: RosterPlan, roster_ids: frozenset[str]) -> tuple[frozenset[str], frozenset[str]]:
    match plan:
        case RosterTarget(member_ids=target):
            return target - roster_ids, roster_ids - target
        case RosterDelta(add=add, remove=remove):
            return add - roster_ids, remove & roster_ids
        case _:
            assert_never(plan)


def _confirmed_members(plan: RosterPlan, roster_ids: frozenset[str]) -> frozenset[str]:
    match plan:
        case RosterTarget(member_ids=target):
            return target & roster_ids
        case RosterDelta(add=add):
            return add & roster_ids
        case _:
            assert_never(plan)


async def _members_missing_team(tx: "Prisma", team_id: str, user_ids: Sequence[str]) -> frozenset[str]:
    rows: Final = await find_many_in(user_tx_db(tx), "user_id", user_ids, where={"NOT": {"teams": {"has": team_id}}})
    return frozenset(row.user_id for row in rows)


async def _restore_team_on_members(tx: "Prisma", team_id: str, user_ids: Sequence[str]) -> None:
    if not user_ids:
        return
    await update_many_in(
        user_tx_db(tx),
        "user_id",
        user_ids,
        data={"teams": {"push": [team_id]}},
        atomicity="caller_transaction",
        where={"NOT": {"teams": {"has": team_id}}},
    )


def _default_member_budget_id(team: LiteLLM_TeamTable) -> str | None:
    metadata: Final = (
        _JSON_OBJECT.validate_python(
            team.metadata  # pyright: ignore[reportUnknownMemberType]  # LiteLLM_TeamTable.metadata is a bare dict; validated by the adapter
        )
        if team.metadata  # pyright: ignore[reportUnknownMemberType]  # same bare dict
        else None
    )
    budget_id: Final = metadata.get("team_member_budget_id") if metadata is not None else None
    return budget_id if isinstance(budget_id, str) else None


async def _member_budget_ids(
    tx: "Prisma",
    team: LiteLLM_TeamTable,
    user_ids: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> Mapping[str, str | None]:
    allowed_models: Final = tuple(team.default_team_member_models or ())
    if allowed_models:
        author: Final = user_api_key_dict.user_id or litellm_proxy_admin_name
        budgets: Final = tuple(
            _BudgetData(
                budget_id=str(uuid.uuid4()), allowed_models=allowed_models, created_by=author, updated_by=author
            )
            for _ in user_ids
        )
        await _budget_tx_db(tx).create_many(data=budgets)
        return MappingProxyType(dict(zip(user_ids, (budget["budget_id"] for budget in budgets), strict=True)))
    default_budget_id: Final = _default_member_budget_id(team)
    if default_budget_id is None:
        return MappingProxyType({})
    default_budget: Final = await _budget_tx_db(tx).find_unique(where={"budget_id": default_budget_id})
    if default_budget is not None:
        reject_budget_windows(default_budget.model_dump())
    return MappingProxyType(dict.fromkeys(user_ids, default_budget_id if default_budget is not None else None))


async def _add_members(
    tx: "Prisma",
    team: LiteLLM_TeamTable,
    user_ids: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> tuple[Member, ...] | MembersMissing:
    if not user_ids:
        return ()
    rows: Final = await find_many_in(user_tx_db(tx), "user_id", user_ids)
    email_of: Final = MappingProxyType({row.user_id: row.user_email for row in rows})
    missing: Final = tuple(user_id for user_id in user_ids if user_id not in email_of)
    if missing:
        return MembersMissing(team_id=team.team_id, user_ids=missing)
    budget_ids: Final = await _member_budget_ids(tx, team, user_ids, user_api_key_dict, litellm_proxy_admin_name)
    await _membership_tx_db(tx).create_many(
        data=tuple(
            _MembershipData(team_id=team.team_id, user_id=user_id, budget_id=budget_ids.get(user_id))
            for user_id in user_ids
        ),
        skip_duplicates=True,
    )
    await update_many_in(
        user_tx_db(tx),
        "user_id",
        user_ids,
        data={"teams": {"push": [team.team_id]}},
        atomicity="caller_transaction",
        where={"NOT": {"teams": {"has": team.team_id}}},
    )
    return tuple(Member(user_id=user_id, user_email=email_of[user_id], role="user") for user_id in user_ids)


async def _remove_members(
    tx: "Prisma",
    prisma_client: PrismaClient,
    team_id: str,
    user_ids: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth,
) -> _Removal:
    if not user_ids:
        return _Removal(deleted_keys=(), jwt_mapping_cache_keys=())
    keys: Final = await find_many_in(_token_tx_db(tx), "user_id", user_ids, where={"team_id": team_id})
    jwt_mapping_cache_keys: Final = await get_jwt_key_mapping_cache_keys_for_tokens(
        hashed_tokens=tuple(key.token for key in keys), prisma_client=prisma_client
    )
    await tx.execute_raw(DETACH_TEAM_FROM_USERS_SQL, team_id, list(user_ids))
    await delete_many_in(
        _membership_tx_db(tx), "user_id", user_ids, atomicity="caller_transaction", where={"team_id": team_id}
    )
    if keys:
        await _persist_deleted_verification_tokens(
            keys=keys,  # pyright: ignore[reportArgumentType]  # generated row model carries the same columns as LiteLLM_VerificationToken
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=None,
            tx=tx,
        )
        await delete_many_in(
            _token_tx_db(tx), "user_id", user_ids, atomicity="caller_transaction", where={"team_id": team_id}
        )
    return _Removal(deleted_keys=keys, jwt_mapping_cache_keys=jwt_mapping_cache_keys)


async def _settle_caches(
    team: LiteLLM_TeamTable,
    changed_user_ids: Sequence[str],
    removal: _Removal,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> None:
    _ = await asyncio.gather(
        *(await_inflight_team_membership_load(user_id=user_id, team_id=team.team_id) for user_id in changed_user_ids)
    )
    deleted_tokens: Final = tuple(key.token for key in removal.deleted_keys)
    evicted: Final = (
        *deleted_tokens,
        *removal.jwt_mapping_cache_keys,
        *member_cache_keys(team.team_id, changed_user_ids),
    )
    evict_local(cache_keys=evicted, user_api_key_cache=user_api_key_cache)
    await evict_shared(cache_keys=evicted, cache=user_api_key_cache)
    if proxy_logging_obj is not None:
        await evict_shared(cache_keys=deleted_tokens, cache=proxy_logging_obj.internal_usage_cache.dual_cache)
    await delete_cache_team_object(
        team_id=team.team_id,
        team_alias=team.team_alias,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await broadcast_evictions(cache_keys=evicted)


async def _lock_user_rows(tx: "Prisma", user_ids: Sequence[str]) -> None:
    _ = await tx.query_raw(
        USER_ROWS_LOCK_ALLOWING_REFERENCES_SQL if strict_org_membership_enabled() else USER_ROWS_LOCK_SQL, user_ids
    )


async def sync_team_roster(
    prisma_client: PrismaClient,
    team_id: str,
    plan: RosterPlan,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> RosterSyncOutcome:
    """Reconcile the team's roster under its advisory lock in one transaction.

    The roster, every member's ``teams`` array, the membership rows and the removed
    members' team keys change together or not at all, so a failure leaves nothing
    half-applied for the caller's retry to trip over. ``TeamGone`` means the team row
    went away before the lock was taken or before the roster write, and ``MembersMissing``
    means a user the plan adds has no row. Neither writes anything. A delta naming nobody
    changes nothing, so it reads the team from the writer without the lock or a transaction,
    and a plan already matching the roster writes nothing and leaves every cache entry in
    place. Every user row the plan touches is locked, in ``USER_ROWS_LOCK_SQL`` order, before
    the first write. A member the plan names who is already on the roster while their
    ``teams`` array lacks the team gets the team pushed back onto it. With strict
    organization membership on, both are also made members of the team's organization.
    """
    if _changes_nothing(plan):
        return await _unchanged_roster(prisma_client, team_id)
    try:
        async with prisma_client.tx(timeout=ROSTER_TX_TIMEOUT) as tx:
            await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
            team_row: Final = await team_tx_db(tx).find_unique(where={"team_id": team_id})
            if team_row is None:
                return TeamGone(team_id=team_id)
            team: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())
            roster: Final = tuple(team.members_with_roles)
            roster_ids: Final = frozenset(member.user_id for member in roster if member.user_id is not None)
            to_add, to_remove = _planned_changes(plan, roster_ids)
            to_restore: Final = await _members_missing_team(tx, team_id, sorted(_confirmed_members(plan, roster_ids)))
            if not to_add and not to_remove and not to_restore:
                return RosterSync(team=team, added=frozenset(), removed=frozenset())
            await _lock_user_rows(tx, sorted(to_add | to_remove | to_restore))
            added: Final = await _add_members(tx, team, sorted(to_add), user_api_key_dict, litellm_proxy_admin_name)
            if isinstance(added, MembersMissing):
                return added
            _ = await add_missing_organization_memberships(tx, team_id, sorted(to_add | to_restore))
            await _restore_team_on_members(tx, team_id, sorted(to_restore))
            removal: Final = await _remove_members(tx, prisma_client, team_id, sorted(to_remove), user_api_key_dict)
            after: Final = (*(member for member in roster if member.user_id not in to_remove), *added)
            written: Final = (
                await team_tx_db(tx).update(
                    where={"team_id": team_id},
                    data=_RosterData(members_with_roles=json.dumps(tuple(member.model_dump() for member in after))),
                )
                if to_add or to_remove
                else team_row
            )
            if written is None:
                raise _TeamDeletedBeforeRosterWrite
    except _TeamDeletedBeforeRosterWrite:
        return TeamGone(team_id=team_id)

    synced: Final = LiteLLM_TeamTable.model_validate(written.model_dump())
    if removal.deleted_keys:
        KeyManagementEventHooks.create_key_deleted_audit_logs(
            keys_being_deleted=removal.deleted_keys,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=None,
        )
    await _settle_caches(
        synced, sorted(to_add | to_remove | to_restore), removal, user_api_key_cache, proxy_logging_obj
    )
    if not to_add and not to_remove:
        return RosterSync(team=synced, added=frozenset(), removed=frozenset(), restored=to_restore)
    _emit_team_members_metric(synced)
    _schedule_team_membership_audit_log(
        team_id=team_id,
        team_alias=team.team_alias,
        before_members=roster,
        after_members=after,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )
    return RosterSync(team=synced, added=to_add, removed=to_remove, restored=to_restore)
