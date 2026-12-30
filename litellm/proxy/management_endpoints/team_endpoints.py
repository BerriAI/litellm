"""
TEAM MANAGEMENT

All /team management endpoints

/team/new
/team/info
/team/update
/team/delete
"""

import asyncio
import copy
import functools
import itertools
import json
import math
import re
import traceback
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    NamedTuple,
    NoReturn,
    Protocol,
    TypeVar,
    cast,
)

import fastapi
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.caching.redis_batch import active_request_redis_batches
from litellm.constants import TEAM_DELETE_TRANSACTION_TIMEOUT_SECONDS
from litellm.integrations.lens.policy import keeping_lens_switch
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, subscript
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.models.budget import active_rollover_credit
from litellm.models.team import BudgetLimitEntry
from litellm.proxy._types import (
    UI_TEAM_ID,
    BlockTeamRequest,
    BudgetNewRequest,
    CommonProxyErrors,
    DeleteTeamRequest,
    LiteLLM_AuditLogs,
    LiteLLM_BudgetTable,
    LiteLLM_DeletedTeamTable,
    Litellm_EntityType,
    LiteLLM_ManagementEndpoint_MetadataFields,
    LiteLLM_ManagementEndpoint_MetadataFields_Premium,
    LiteLLM_ModelTable,
    LiteLLM_OrganizationTable,
    LiteLLM_OrganizationTableWithMembers,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    LitellmTableNames,
    LitellmUserRoles,
    Member,
    NewTeamRequest,
    OrgMember,
    PatchTeamRequest,
    ProxyErrorTypes,
    ProxyException,
    ResetSpendRequest,
    SpecialManagementEndpointEnums,
    SpecialModelNames,
    SpecialProxyStrings,
    TeamAccessGroupModelGrant,
    TeamAddMemberResponse,
    TeamEditAccess,
    TeamEditAsTeamAdmin,
    TeamEditAsTeamAdminDisabled,
    TeamEditNone,
    TeamEditUnrestricted,
    TeamInfoMember,
    TeamInfoMembership,
    TeamInfoResponseObject,
    TeamInfoResponseObjectTeamTable,
    TeamListResponseObject,
    TeamMemberAddRequest,
    TeamMemberBudgetSource,
    TeamMemberBudgetWrite,
    TeamMemberDeleteRequest,
    TeamMemberResetBudgetResponse,
    TeamMemberUpdateRequest,
    TeamMemberUpdateResponse,
    TeamModelAddRequest,
    TeamModelDeleteRequest,
    UpdateTeamRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    TEAM_MAX_BUDGET_ALERT_EMAILS_KEY,
    OrganizationNotFoundError,
    _cache_team_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    allowed_route_check_inside_route,
    await_inflight_team_membership_load,
    cache_team_object,
    can_org_access_model,
    check_model_access_helper,
    delete_cache_key_objects,
    delete_cache_team_object,
    escape_ilike,
    evict_budget_windows_absent_marker,
    get_jwt_key_mapping_cache_keys_for_tokens,
    get_org_object,
    get_team_membership,
    get_team_object,
    get_user_object,
    invalidate_team_member_spend_state,
    resolve_effective_team_member_budget,
    team_max_budget_alert_emails_error,
)
from litellm.proxy.auth.auth_utils import (
    enforce_batch_limits_are_admin_only,
    enforce_output_token_estimates_are_admin_only,
    enforce_vector_store_index_grants_are_admin_only,
)
from litellm.proxy.auth.customer_hierarchy_auth import validate_required_customer_headers_metadata
from litellm.proxy.auth.litellm_license import LicenseCheck
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.cache_invalidation_pubsub import (
    broadcast_evictions,
    evict_and_broadcast,
    evict_local,
    evict_shared,
    publish_cache_invalidation,
)
from litellm.proxy.common_utils.callback_config_validation import (
    InvalidLoggingMetadata,
    mixpanel_logging_metadata_error,
    normalize_logging_entries,
    string_keyed,
)
from litellm.proxy.common_utils.callback_utils import encrypt_callback_vars
from litellm.proxy.common_utils.json_merge_patch import apply_json_merge_patch
from litellm.proxy.common_utils.openai_error_payload import proxy_exception_for
from litellm.proxy.common_utils.timezone_utils import (
    get_budget_reset_time,
    get_budget_window_reset_fields,
    keeps_budget_reset,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_span import db_span
from litellm.proxy.guardrails.guardrail_helpers import validate_guardrail_names
from litellm.proxy.hooks.key_management_event_hooks import KeyManagementEventHooks
from litellm.proxy.hooks.model_max_budget_limiter import (
    RoutedModels,
    build_model_max_budget_usage,
    entries_outranked_by,
    entry_names_model,
    is_enforced_budget_entry,
    model_entries_displaced_by,
    proxy_routed_models,
    resolve_model_budget,
)
from litellm.proxy.management.teams.authz import TEAM_OR_ORG_ADMIN, TeamRole, is_team_admin, team_access_denied
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.proxy.management_endpoints.common_daily_activity import (
    InvalidDateRange,
    parse_canonical_date_range,
    unless_database_fails,
)
from litellm.proxy.management_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    _check_disable_global_guardrails_caller_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _check_passthrough_routes_caller_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _set_object_metadata_field,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _team_member_has_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _update_metadata_fields,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _upsert_budget_and_membership,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _user_has_admin_view,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    add_missing_organization_memberships,
    caller_org_admin_scope,
    check_disable_global_guardrails_caller_permission,
    check_passthrough_routes_caller_permission,
    check_require_trace_id_caller_permission,
    member_budget_patch,
    refuse_add_to_a_moved_team,
    semantic_cache_metadata_changed,
    set_object_metadata_field,
    strict_org_membership_enabled,
    team_member_has_permission,
    update_metadata_fields,
    upsert_budget_and_membership,
    user_api_key_has_admin_view,
    validate_budget_duration,
    validate_rollover_budget_patch,
    validate_semantic_cache_metadata,
    validate_team_model_max_budget,
)
from litellm.proxy.management_endpoints.organization_endpoints import (
    add_member_to_organization,
    existing_user_id_for_email,
    refuse_members_of_unadministered_organizations,
)
from litellm.proxy.management_endpoints.ptu_consumption import single_team_id, with_ptu_consumption
from litellm.proxy.management_endpoints.router_weights import validate_router_settings_weights
from litellm.proxy.management_endpoints.tag_management_endpoints import (
    get_daily_activity,
)
from litellm.proxy.management_endpoints.team_admin_field_permissions import (
    PROXY_CONTROLLED_TEAM_METADATA_KEYS,
    SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS,
    TEAM_MEMBER_DEFAULT_FIELDS,
    TeamMemberDefaults,
    resolve_team_admin_editable_fields,
    stored_team_member_budget_id,
    team_admin_edit_verdict,
    team_admin_may_raise_max_budget,
    team_admin_request_or_raise,
    team_member_defaults,
)
from litellm.proxy.management_helpers.access_group_team_sync import (
    TEAM_ADVISORY_LOCK_SQL,
    USER_IDS_ADVISORY_LOCK_SQL,
    USER_ROWS_LOCK_ALLOWING_REFERENCES_SQL,
    USER_ROWS_LOCK_SQL,
    AccessGroupSyncTx,
    invalidate_access_group_caches,
    reconcile_team_access_group_membership,
    sync_team_access_group_membership,
)
from litellm.proxy.management_helpers.audit_logs import with_audit_actor
from litellm.proxy.management_helpers.batch_allocation_guard import reject_batch_allocations_over_proxy_pools
from litellm.proxy.management_helpers.budget_limits_usage import build_budget_limits_usage
from litellm.proxy.management_helpers.object_permission_utils import (  # noqa: F401  # legacy module exports
    _set_object_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    enforce_all_proxy_mcp_servers_grant_is_admin_only,
    handle_update_object_permission_common,
    invalidate_cached_object_permissions,
    set_object_permission,
)
from litellm.proxy.management_helpers.ptu_share_guard import raise_if_teams_hold_ptu_shares
from litellm.proxy.management_helpers.team_member_permission_checks import (
    TeamMemberPermissionChecks,
)
from litellm.proxy.management_helpers.team_metadata_validation import (
    TEAM_METADATA_SCHEMA_REGISTRY,
    validate_team_metadata_if_configured,
)
from litellm.proxy.management_helpers.team_secret_manager_settings import (
    MASKED_SECRET_WITHOUT_STORED_VALUE,
    adds_masked_secrets,
    team_request_with_stored_secrets,
    team_without_secrets,
)
from litellm.proxy.management_helpers.utils import (
    MemberWriteTx,
    add_new_member,
    budget_windows_json,
    get_new_internal_user_defaults,
    management_endpoint_wrapper,
)
from litellm.proxy.spend_tracking.committed_spend import drop_committed_spend
from litellm.proxy.spend_tracking.spend_log_api_key_scope import spend_log_api_keys_for_teams
from litellm.proxy.utils import (
    PrismaClient,
    ProxyLogging,
    handle_exception_on_proxy,
    query_raw_within_statement_timeout,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import team_counter, team_window_counter
from litellm.repositories.access_group_repository import AccessGroupRepository
from litellm.repositories.base_repository import SupportsDict, SupportsModelDump
from litellm.repositories.budget_limits_repository import BudgetLimitsTransaction, rebase_budget_limits_update
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.chunked_in import delete_many_in, find_many_in, update_many_in
from litellm.repositories.daily_activity_buckets import api_key_from_bucket
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.prisma_protocols import DatabaseClient, TableActions, TransactionDatabase
from litellm.repositories.table_repositories import (
    DeletedTeamRepository,
    ModelTableRepository,
    OrganizationMembershipRepository,
)
from litellm.repositories.team_membership_repository import TeamMembershipRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)
from litellm.router import Router
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from litellm.types.proxy.management_endpoints.common_daily_activity import (
    SpendAnalyticsPaginatedResponse,
)
from litellm.types.proxy.management_endpoints.team_endpoints import (
    BulkTeamMemberAddRequest,
    BulkTeamMemberAddResponse,
    BulkUpdateTeamMemberPermissionsRequest,
    BulkUpdateTeamMemberPermissionsResponse,
    GetTeamMemberPermissionsResponse,
    TeamIdSearchMatch,
    TeamListCallerMembership,
    TeamListItem,
    TeamListResponse,
    TeamMemberAddResult,
    TeamMemberInfoResponse,
    TeamMetadataSchemaResponse,
    TeamUserSpendResponse,
    TeamUserSpendRow,
    UpdateTeamMemberPermissionsRequest,
)
from litellm.types.utils import BudgetConfig, GenericBudgetConfigType
from litellm.utils import get_utc_datetime

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_models
    from prisma import types as prisma_types
    from prisma.client import TransactionManager

router: Final = APIRouter()

_DbRecordT = TypeVar("_DbRecordT")


class _TeamIdKeyCount(TypedDict):
    team_id: int


class _TeamIdGroupRow(TypedDict):
    team_id: str
    _count: _TeamIdKeyCount


def raise_on_invalid_team_logging_shape(metadata: object) -> None:
    entries: Final = normalize_logging_entries(string_keyed(metadata).get("logging"))
    if isinstance(entries, InvalidLoggingMetadata):
        raise HTTPException(status_code=400, detail={"error": entries.message})


def _as_object(value: object) -> object:
    return value


_TEAM_METADATA_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _team_metadata_value(metadata: object, key: str) -> object:
    try:
        return _TEAM_METADATA_ADAPTER.validate_python(metadata).get(key)
    except ValidationError:
        return None


def _reject_invalid_team_budget_alert_emails(
    metadata: object,
    stored_metadata: object,
    max_budget: float | None,
    stored_max_budget: float | None,
) -> None:
    alert_emails: Final = _team_metadata_value(metadata, TEAM_MAX_BUDGET_ALERT_EMAILS_KEY)
    if alert_emails == _team_metadata_value(stored_metadata, TEAM_MAX_BUDGET_ALERT_EMAILS_KEY) and (
        max_budget == stored_max_budget
    ):
        return
    error: Final = team_max_budget_alert_emails_error(alert_emails, max_budget)
    if error is not None:
        raise HTTPException(status_code=400, detail={"error": error})


def _as_list(rows: Sequence[_DbRecordT]) -> list[_DbRecordT]:  # mutable-ok: pydantic list[...] fields reject Sequence
    return cast(  # cast-ok: prisma-client-py find_many returns a list; TableActions only widens it to Sequence
        "list[_DbRecordT]", rows
    )


class _UserIdRow(Protocol):
    @property
    def user_id(self) -> str | None: ...


def _user_id_rows_db(repo: UserRepository) -> "TableActions[_UserIdRow]":
    return repo.table


class _ModelDumpRow(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


class _TeamIdRow(Protocol):
    @property
    def team_id(self) -> str: ...


class _TeamListBudgetRow(Protocol):
    @property
    def budget_id(self) -> str: ...

    @property
    def budget_reset_at(self) -> datetime | None: ...

    @property
    def max_budget(self) -> float | None: ...

    @property
    def temp_budget_expiry(self) -> datetime | None: ...

    @property
    def rollover_max_budget(self) -> float | None: ...

    @property
    def budget_duration(self) -> str | None: ...

    @property
    def temp_budget_increase(self) -> float | None: ...


class _TeamListMembershipRow(Protocol):
    @property
    def team_id(self) -> str: ...

    @property
    def spend(self) -> float | None: ...

    @property
    def litellm_budget_table(self) -> _TeamListBudgetRow | None: ...

    @property
    def rollover_credit(self) -> float | None: ...


class _CacheableTeamRow(_TeamIdRow, _ModelDumpRow, Protocol): ...


class _DumpableKeyRow(SupportsModelDump, SupportsDict, Protocol): ...


class _ObjectPermissionRow(Protocol):
    @property
    def object_permission_id(self) -> str | None: ...


class _MetadataOf(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    metadata: object = None


class _TeamAliasBudgetRow(Protocol):
    @property
    def team_alias(self) -> str | None: ...

    @property
    def budget_duration(self) -> str | None: ...


class _TeamBudgetRow(_TeamAliasBudgetRow, Protocol):
    metadata: Mapping[str, JsonValue] | None


class _AuditableTeamRow(Protocol):
    def json(self, *, exclude_none: bool = False) -> str: ...


class _RawTeamRow(_TeamIdRow, _ModelDumpRow, _ObjectPermissionRow, _TeamBudgetRow, _AuditableTeamRow, Protocol):
    @property
    def members_with_roles(
        self,
    ) -> Sequence[dict[str, object]] | None: ...  # mutable-ok: prisma deserializes this JSON column into plain dicts

    @property
    def organization_id(self) -> str | None: ...

    @property
    def max_budget(self) -> float | None: ...

    @property
    def soft_budget(self) -> float | None: ...

    @property
    def model_id(self) -> int | None: ...


def _raw_team_db(repo: TeamRepository) -> "TableActions[_RawTeamRow]":
    return cast(  # cast-ok: prisma types Json columns as str; the client hands back the deserialized value
        "TableActions[_RawTeamRow]", repo.table
    )


class _BudgetIdRow(Protocol):
    @property
    def budget_id(self) -> str: ...


class _BudgetWriteCall(Protocol):
    async def __call__(
        self, budget_obj: BudgetNewRequest, user_api_key_dict: UserAPIKeyAuth
    ) -> _BudgetIdRow | None: ...


def _as_budget_write(fn: "_BudgetWriteCall") -> "_BudgetWriteCall":
    return fn


class _TeamFindManyArgs(TypedDict, total=False):
    take: int
    skip: int
    order: Mapping[str, str]
    cursor: Mapping[str, object]


class _TeamUiViewFilters(TypedDict, total=False):
    team_id: Mapping[str, str]
    team_alias: Mapping[str, str]


class _TeamIdInFilter(TypedDict, total=False):
    team_id: Mapping[str, Sequence[str]]


class _DeletedTeamsResult(TypedDict):
    deleted_teams: ReadOnly[Sequence[str]]


class _ErrorDetail(TypedDict):
    error: ReadOnly[str]


class _TeamIdWhere(TypedDict):
    team_id: ReadOnly[str]


class _TeamBudgetGuardWhere(_TeamIdWhere):
    max_budget: ReadOnly[float | None]
    organization_id: ReadOnly[str | None]


class _TeamUpdateTx(BudgetLimitsTransaction, Protocol):
    @property
    def litellm_teamtable(self) -> "TableActions[prisma_models.LiteLLM_TeamTable]": ...


class _MemberDeleteTx(Protocol):
    """The tables `/team/member_delete` reads while it holds the team's advisory lock.

    Reading them off the transaction keeps the whole endpoint on the one pooled connection
    it already checked out: a request that has the lock but still needs another connection
    can be starved by the lock waiters, which is a deadlock rather than a wait when enough
    of them hold the rest of the pool."""

    @property
    def litellm_usertable(self) -> "TableActions[prisma_models.LiteLLM_UserTable]": ...

    @property
    def litellm_verificationtoken(self) -> "TableActions[prisma_models.LiteLLM_VerificationToken]": ...


class _TeamDeleteTx(AccessGroupSyncTx, Protocol):
    async def execute_raw(self, query: str, *args: object) -> int: ...

    @property
    def litellm_teamtable(self) -> "TableActions[prisma_models.LiteLLM_TeamTable]": ...

    @property
    def litellm_teammembership(self) -> "TableActions[prisma_models.LiteLLM_TeamMembership]": ...

    @property
    def litellm_deletedteamtable(self) -> "TableActions[prisma_models.LiteLLM_DeletedTeamTable]": ...

    @property
    def litellm_verificationtoken(self) -> "TableActions[prisma_models.LiteLLM_VerificationToken]": ...

    @property
    def litellm_jwtkeymapping(self) -> "TableActions[prisma_models.LiteLLM_JWTKeyMapping]": ...


def _team_delete_tx(tx: "Prisma") -> _TeamDeleteTx:
    return tx  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


_LOCK_DELETED_TEAM_MEMBERS_SQL: Final = """
SELECT user_id, teams FROM "LiteLLM_UserTable" WHERE teams && $1::text[] ORDER BY user_id COLLATE "C" FOR UPDATE
"""

_STRIP_DELETED_TEAMS_FROM_USERS_SQL: Final = """
UPDATE "LiteLLM_UserTable"
SET teams = ARRAY(
    SELECT kept.team_id FROM unnest(teams) WITH ORDINALITY AS kept(team_id, position)
    WHERE kept.team_id <> ALL($1::text[])
    ORDER BY kept.position
)
WHERE user_id IN (
    SELECT user_id FROM "LiteLLM_UserTable" WHERE teams && $1::text[] ORDER BY user_id COLLATE "C" FOR UPDATE
)
"""


class _DetachedMember(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    teams: tuple[str, ...]


_DetachedMembers: Final = TypeAdapter(tuple[_DetachedMember, ...])


@dataclass(frozen=True, slots=True)
class DeletedTeams:
    team_ids: tuple[str, ...]


_INCLUDE_MODEL_TABLE: Final = MappingProxyType({"litellm_model_table": True})


def _team_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_TeamTable]":
    return TeamRepository(prisma_client).table


class _ExecuteRaw(Protocol):
    async def __call__(self, query: str, *args: object) -> int: ...


def _execute_raw(prisma_client: PrismaClient) -> _ExecuteRaw:
    return prisma_client.db.execute_raw


def _team_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_TeamTable]":
    return cast(  # cast-ok: generated actions type Json columns as str; TableActions widens inputs to Mapping
        "TableActions[prisma_models.LiteLLM_TeamTable]", tx.litellm_teamtable
    )


def _team_membership_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_TeamMembership]":
    return TeamMembershipRepository(prisma_client).table


def _user_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_UserTable]":
    return UserRepository(prisma_client).table


def _model_db(prisma_client: DatabaseClient | None) -> "TableActions[prisma_models.LiteLLM_ModelTable]":
    return ModelTableRepository(prisma_client).table


def _org_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_OrganizationTable]":
    return OrganizationRepository(prisma_client).table


def _org_membership_db(
    prisma_client: PrismaClient | None,
) -> "TableActions[prisma_models.LiteLLM_OrganizationMembership]":
    return OrganizationMembershipRepository(prisma_client).table


def _budget_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_BudgetTable]":
    return BudgetRepository(prisma_client).table


def _deleted_team_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_DeletedTeamTable]":
    return DeletedTeamRepository(prisma_client).table


def _access_group_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_AccessGroupTable]":
    return AccessGroupRepository(prisma_client).table


def _tokens_db(prisma_client: PrismaClient | None) -> "TableActions[prisma_models.LiteLLM_VerificationToken]":
    return VerificationTokenRepository(prisma_client).table


def _sanitize_for_log(value: object) -> str:
    """Strip CR/LF from user-controlled values to prevent log injection."""
    try:
        text = str(value)
    except Exception:
        text = repr(value)
    return text.replace("\r", "").replace("\n", "")


async def refresh_cached_team(
    team_row: _CacheableTeamRow,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """
    Refresh the cached team object after a DB write and broadcast invalidations to other instances.

    Every endpoint that mutates `litellm_teamtable` must call this so the
    cached `LiteLLM_TeamTableCachedObj` used by `common_checks` stays in
    sync. Without this, subsequent auth checks read a stale team and can
    403 on permissions the DB has already granted (or, symmetrically,
    keep granting permissions the DB has already revoked).

    `team_row` is the Prisma row returned by `update`/`find_unique` on
    `litellm_teamtable`. It is converted to `LiteLLM_TeamTableCachedObj`
    via `model_dump()` to match the cache shape `_cache_team_object`
    expects.
    """
    team_table: Final = LiteLLM_TeamTableCachedObj.model_validate(team_row.model_dump())
    await cache_team_object(
        team_id=team_row.team_id,
        team_table=team_table,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    batches: Final = active_request_redis_batches()
    if batches is not None:
        await batches.flush_pre_call()
    await publish_cache_invalidation(cache_key=f"team_id:{team_row.team_id}")
    if team_table.team_alias is not None:
        await publish_cache_invalidation(cache_key=f"team_alias:{team_table.team_alias}")
    await evict_budget_windows_absent_marker(entity_type=Litellm_EntityType.TEAM, entity_id=team_row.team_id)


_refresh_cached_team: Final = refresh_cached_team


_GENERAL_SETTINGS: Final = TypeAdapter(dict[str, object])


def _general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return _GENERAL_SETTINGS.validate_python(general_settings)


def _caller_edit_access(role: TeamRole | None, general_settings: Mapping[str, object]) -> TeamEditAccess:
    """What the caller may change on /team/update, reported on /team/info so the dashboard never re-derives it."""
    match role:
        case "proxy_admin" | "org_admin":
            return TeamEditUnrestricted()
        case "team_admin":
            permitted: Final = resolve_team_admin_editable_fields(
                general_settings, SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS
            )
            if not permitted:
                return TeamEditAsTeamAdminDisabled()
            return TeamEditAsTeamAdmin(
                editable_fields=tuple(sorted(permitted)),
                may_raise_max_budget=team_admin_may_raise_max_budget(general_settings),
                proxy_controlled_metadata_keys=(
                    tuple(sorted(PROXY_CONTROLLED_TEAM_METADATA_KEYS)) if "metadata" in permitted else ()
                ),
            )
        case None:
            return TeamEditNone()
        case _:
            assert_never(role)


class TeamMemberBudgetHandler:
    """Helper class to handle team member budget, RPM, and TPM limit operations"""

    # Metadata keys that are owned and set by the server. Callers must not be
    # able to inject or overwrite these via request payloads.
    SYSTEM_MANAGED_METADATA_KEYS = ("team_member_budget_id",)

    @staticmethod
    def strip_system_managed_metadata_keys(metadata: dict[str, object] | None) -> None:
        """Remove server-owned metadata keys from a caller-supplied dict."""
        if not isinstance(metadata, dict):
            return
        for key in TeamMemberBudgetHandler.SYSTEM_MANAGED_METADATA_KEYS:
            metadata.pop(key, None)

    @staticmethod
    def should_create_budget(
        team_member_budget: float | None = None,
        team_member_rpm_limit: int | None = None,
        team_member_tpm_limit: int | None = None,
        team_member_budget_duration: str | None = None,
        team_member_rollover_max_budget: float | None = None,
        team_member_model_max_budget: GenericBudgetConfigType | None = None,
    ) -> bool:
        """Check if any team member limits are provided"""
        return any(
            [
                team_member_budget is not None,
                team_member_rpm_limit is not None,
                team_member_tpm_limit is not None,
                team_member_budget_duration is not None,
                team_member_rollover_max_budget is not None,
                team_member_model_max_budget is not None,
            ]
        )

    @staticmethod
    @with_service_target("team_member_budgets")
    async def evict_default_budget_cache(
        budget_id: str,
        user_api_key_cache: UserApiKeyCache | None,
    ) -> None:
        if user_api_key_cache is not None:
            try:
                await user_api_key_cache.async_delete_cache(key=f"team_member_default_budget:{budget_id}")
            except Exception:  # noqa: BLE001  # Cache failure must not fail a committed budget update.
                verbose_proxy_logger.warning("Failed to evict the team member default budget cache", exc_info=True)

    _evict_default_budget_cache: Final = evict_default_budget_cache

    @staticmethod
    async def create_team_member_budget_table(
        data: NewTeamRequest | _TeamAliasBudgetRow,
        new_team_data_json: dict,
        user_api_key_dict: UserAPIKeyAuth,
        team_member_budget: float | None = None,
        team_member_rpm_limit: int | None = None,
        team_member_tpm_limit: int | None = None,
        team_member_budget_duration: str | None = None,
        team_member_rollover_max_budget: float | None = None,
        team_member_model_max_budget: GenericBudgetConfigType | None = None,
        user_api_key_cache: UserApiKeyCache | None = None,
        explicitly_set_fields: AbstractSet[str] = frozenset(),
        transaction: TransactionDatabase | None = None,
    ) -> dict[str, object]:
        """Create team member budget table with provided limits.

        The team's own reset period is only inherited when the caller left the
        member duration out, so an explicit null means "never resets".
        """
        from litellm.proxy.management_endpoints.budget_management_endpoints import (
            new_budget,
        )

        if data.team_alias is not None:
            budget_id = f"team-{data.team_alias.replace(' ', '-')}-budget-{uuid.uuid4().hex}"
        else:
            budget_id = f"team-budget-{uuid.uuid4().hex}"

        member_duration: Final = (
            team_member_budget_duration
            if "team_member_budget_duration" in explicitly_set_fields or team_member_budget_duration is not None
            else data.budget_duration
        )
        budget_request: Final = TeamMemberBudgetWrite.model_validate(
            MappingProxyType(
                {
                    "budget_id": budget_id,
                    "budget_duration": member_duration,
                    "rollover_max_budget": team_member_rollover_max_budget,
                    **{
                        key: value
                        for key, value in (
                            ("max_budget", team_member_budget),
                            ("rpm_limit", team_member_rpm_limit),
                            ("tpm_limit", team_member_tpm_limit),
                            ("model_max_budget", team_member_model_max_budget),
                        )
                        if value is not None
                    },
                }
            )
        )

        team_member_budget_table: Final = await new_budget(
            budget_obj=budget_request,
            user_api_key_dict=user_api_key_dict,
            transaction=transaction,
        )
        if transaction is None:
            await TeamMemberBudgetHandler._evict_default_budget_cache(
                budget_id=team_member_budget_table.budget_id,
                user_api_key_cache=user_api_key_cache,
            )

        # Add team_member_budget_id as metadata field to team table
        if new_team_data_json.get("metadata") is None:
            new_team_data_json["metadata"] = {}
        new_team_data_json["metadata"]["team_member_budget_id"] = team_member_budget_table.budget_id

        # Remove team member fields from new_team_data_json
        TeamMemberBudgetHandler.clean_team_member_fields(new_team_data_json)

        return new_team_data_json

    @staticmethod
    def _member_budget_patch(
        budget_id: str,
        fields: AbstractSet[str],
        *,
        max_budget: float | None = None,
        rollover_max_budget: float | None = None,
        rpm_limit: int | None = None,
        tpm_limit: int | None = None,
        budget_duration: str | None = None,
        model_max_budget: GenericBudgetConfigType | None = None,
    ) -> TeamMemberBudgetWrite:
        empty_model_budget: Final[Mapping[str, BudgetConfig]] = MappingProxyType({})
        candidates: Final[tuple[tuple[str, object, bool], ...]] = (
            ("budget_id", budget_id, True),
            ("max_budget", max_budget, max_budget is not None or "team_member_budget" in fields),
            ("rollover_max_budget", rollover_max_budget, "team_member_rollover_max_budget" in fields),
            ("rpm_limit", rpm_limit, rpm_limit is not None or "team_member_rpm_limit" in fields),
            ("tpm_limit", tpm_limit, tpm_limit is not None or "team_member_tpm_limit" in fields),
            (
                "budget_duration",
                budget_duration,
                budget_duration is not None or "team_member_budget_duration" in fields,
            ),
            ("budget_reset_at", None, budget_duration is None and "team_member_budget_duration" in fields),
            (
                "model_max_budget",
                empty_model_budget if model_max_budget is None else model_max_budget,
                model_max_budget is not None or "team_member_model_max_budget" in fields,
            ),
        )
        return TeamMemberBudgetWrite.model_validate({name: value for name, value, include in candidates if include})

    @staticmethod
    async def upsert_team_member_budget_table(
        team_table: _TeamBudgetRow,
        user_api_key_dict: UserAPIKeyAuth,
        updated_kv: dict,
        team_member_budget: float | None = None,
        team_member_rpm_limit: int | None = None,
        team_member_tpm_limit: int | None = None,
        team_member_budget_duration: str | None = None,
        team_member_rollover_max_budget: float | None = None,
        team_member_model_max_budget: GenericBudgetConfigType | None = None,
        user_api_key_cache: UserApiKeyCache | None = None,
        explicitly_set_fields: AbstractSet[str] = frozenset(),
    ) -> dict:
        """Upsert team member budget table with provided limits.

        A field the caller explicitly sent as null is written as null, so a
        team can keep a member budget while dropping its reset period.
        """
        from litellm.proxy.management_endpoints.budget_management_endpoints import (
            update_budget,
        )

        if team_table.metadata is None:
            team_table.metadata = {}

        team_member_budget_id: Final = team_table.metadata.get("team_member_budget_id")
        budget_row: Final = (
            await _as_budget_write(update_budget)(
                budget_obj=TeamMemberBudgetHandler._member_budget_patch(
                    team_member_budget_id,
                    explicitly_set_fields,
                    max_budget=team_member_budget,
                    rollover_max_budget=team_member_rollover_max_budget,
                    rpm_limit=team_member_rpm_limit,
                    tpm_limit=team_member_tpm_limit,
                    budget_duration=team_member_budget_duration,
                    model_max_budget=team_member_model_max_budget,
                ),
                user_api_key_dict=user_api_key_dict,
            )
            if isinstance(team_member_budget_id, str)
            else None
        )
        if budget_row is not None and isinstance(team_member_budget_id, str):
            await TeamMemberBudgetHandler._evict_default_budget_cache(
                budget_id=team_member_budget_id,
                user_api_key_cache=user_api_key_cache,
            )
            verbose_proxy_logger.info(
                "Updated team member budget table: %s, with team_member_budget=%s, team_member_rpm_limit=%s, team_member_tpm_limit=%s",
                budget_row.budget_id,
                team_member_budget,
                team_member_rpm_limit,
                team_member_tpm_limit,
            )
            if updated_kv.get("metadata") is None:
                updated_kv["metadata"] = {}
            updated_kv["metadata"]["team_member_budget_id"] = budget_row.budget_id

        else:  # budget does not exist
            updated_kv = await TeamMemberBudgetHandler.create_team_member_budget_table(
                data=team_table,
                new_team_data_json=updated_kv,
                user_api_key_dict=user_api_key_dict,
                team_member_budget=team_member_budget,
                team_member_rpm_limit=team_member_rpm_limit,
                team_member_tpm_limit=team_member_tpm_limit,
                team_member_budget_duration=team_member_budget_duration,
                team_member_rollover_max_budget=team_member_rollover_max_budget,
                team_member_model_max_budget=team_member_model_max_budget,
                user_api_key_cache=user_api_key_cache,
                explicitly_set_fields=explicitly_set_fields,
            )

        # Remove team member fields from updated_kv
        TeamMemberBudgetHandler.clean_team_member_fields(updated_kv)
        return updated_kv

    @staticmethod
    def clean_team_member_fields(data_dict: dict[str, object]) -> None:
        """Remove team member fields from data dictionary"""
        data_dict.pop("team_member_budget", None)
        data_dict.pop("team_member_budget_duration", None)
        data_dict.pop("team_member_rpm_limit", None)
        data_dict.pop("team_member_tpm_limit", None)
        for field in ("team_member_model_max_budget", "team_member_rollover_max_budget"):
            data_dict.pop(field, None)  # pyright: ignore[reportUnknownMemberType]  # legacy raw dict lacks key typing

    _clean_team_member_fields = clean_team_member_fields

    @staticmethod
    async def clear_team_member_budget_fields(
        team_table: _TeamBudgetRow,
        user_api_key_dict: "UserAPIKeyAuth",
        updated_kv: dict[str, object],
        explicitly_set_fields: AbstractSet[str],
        user_api_key_cache: UserApiKeyCache | None = None,
    ) -> dict[str, object]:
        """Clear explicitly-nulled fields on the team member budget row."""
        from litellm.proxy.management_endpoints.budget_management_endpoints import (
            update_budget,
        )

        if team_table.metadata is None:
            team_table.metadata = {}

        team_member_budget_id: Final = team_table.metadata.get("team_member_budget_id")
        if team_member_budget_id is not None and isinstance(team_member_budget_id, str):
            await update_budget(
                budget_obj=TeamMemberBudgetHandler._member_budget_patch(team_member_budget_id, explicitly_set_fields),
                user_api_key_dict=user_api_key_dict,
            )
            await TeamMemberBudgetHandler._evict_default_budget_cache(
                budget_id=team_member_budget_id,
                user_api_key_cache=user_api_key_cache,
            )

        TeamMemberBudgetHandler.clean_team_member_fields(updated_kv)
        return updated_kv

    @staticmethod
    async def member_budgets_on_team_reset_window(
        team_id: str, team_member_budget_id: str | None, prisma_client: PrismaClient
    ) -> tuple["prisma_models.LiteLLM_BudgetTable | None", tuple[str, ...]]:
        """The team default's reset window, and the budgets of members who take their cap from it and reset on a copy."""
        team_default: Final = (
            await _budget_db(prisma_client).find_unique(where={"budget_id": team_member_budget_id})
            if team_member_budget_id is not None
            else None
        )
        team_window: Final = team_default.budget_duration if team_default is not None else None
        memberships: Final = await _team_membership_db(prisma_client).find_many(
            where={"team_id": team_id, "budget_id": {"not": team_member_budget_id}},
            include={"litellm_budget_table": True},
        )
        return team_default, tuple(
            m.litellm_budget_table.budget_id
            for m in memberships
            if m.litellm_budget_table is not None
            and m.litellm_budget_table.max_budget is None
            and m.litellm_budget_table.budget_duration == team_window
        )

    @staticmethod
    async def move_members_to_team_reset_window(
        team_id: str,
        team_member_budget_id: str | None,
        budget_duration: str | None,
        prisma_client: PrismaClient,
        *,
        rollover_patch: Mapping[str, object] = MappingProxyType({}),
    ) -> None:
        """Runs before the team default is written, so a retry after a failure still finds the members left behind."""
        team_default, budget_ids = await TeamMemberBudgetHandler.member_budgets_on_team_reset_window(
            team_id=team_id, team_member_budget_id=team_member_budget_id, prisma_client=prisma_client
        )
        team_window: Final = team_default.budget_duration if team_default is not None else None
        if team_window == budget_duration or not budget_ids:
            return
        validate_rollover_budget_patch(
            rollover_patch,
            {
                "max_budget": team_default.max_budget,
                "rollover_max_budget": team_default.rollover_max_budget,
                "budget_duration": team_window,
            }
            if team_default is not None and rollover_patch
            else MappingProxyType({}),
        )
        _ = await update_many_in(
            _budget_db(prisma_client),
            "budget_id",
            budget_ids,
            data={
                "budget_duration": budget_duration,
                "budget_reset_at": get_budget_reset_time(budget_duration) if budget_duration else None,
            },
            atomicity="per_chunk_ok",
        )

    @staticmethod
    async def backfill_team_member_budget_entries(
        team_id: str,
        members_with_roles: Sequence[Member | dict[str, object]],
        team_member_budget_id: str,
        prisma_client: PrismaClient,
    ) -> None:
        """
        Ensure every team member has a TeamMembership row linked to the
        team_member_budget.

        Called after team_member_budget is set/updated on a team. Creates
        rows for members who don't have one, and populates budget_id on
        existing rows where it is NULL. Rows with a non-NULL budget_id
        are left untouched, which preserves per-member overrides but also
        means rows pointing to a prior team-default budget_id are not
        migrated to the new one.
        """
        if not members_with_roles:
            return

        # Batch-fetch existing memberships for this team (avoids N+1 queries)
        existing_memberships: Final = await _team_membership_db(prisma_client).find_many(where={"team_id": team_id})
        existing_user_ids: Final = {m.user_id for m in existing_memberships}

        # Identify members with no existing membership row.
        # members_with_roles may contain Member instances or raw dicts depending
        # on how the team was fetched/deserialized.
        missing: Final[list[dict[str, object]]] = []
        for m in members_with_roles:
            user_id = m.get("user_id") if isinstance(m, dict) else m.user_id
            if user_id is not None and user_id not in existing_user_ids:
                missing.append(
                    {
                        "team_id": team_id,
                        "user_id": user_id,
                        "budget_id": team_member_budget_id,
                    }
                )

        if missing:
            await _team_membership_db(prisma_client).create_many(
                data=missing,
                skip_duplicates=True,  # safety net against concurrent races
            )
            verbose_proxy_logger.info(
                "Backfilled %d team_memberships for team %s with budget %s",
                len(missing),
                _sanitize_for_log(team_id),
                _sanitize_for_log(team_member_budget_id),
            )

        # Heal existing membership rows that predate the team_member_budget
        # configuration: populate budget_id where it is currently NULL.
        # Rows with an explicit budget_id (per-member override) are left alone.
        updated: Final = await _team_membership_db(prisma_client).update_many(
            where={"team_id": team_id, "budget_id": None},
            data={"budget_id": team_member_budget_id},
        )
        if updated:
            verbose_proxy_logger.info(
                "Populated budget_id on %d existing team_memberships for team %s with budget %s",
                updated,
                _sanitize_for_log(team_id),
                _sanitize_for_log(team_member_budget_id),
            )


def _get_default_team_param(field: str) -> object:
    """
    Returns a default value for the given field from litellm.default_team_params config.
    Returns None if no default is configured.

    For list fields containing enums (e.g. team_member_permissions), converts enum values to strings.
    """
    default_params: Final = litellm.default_team_params
    if default_params is None:
        return None
    if isinstance(default_params, dict):
        value = default_params.get(field)
    else:
        value = getattr(default_params, field, None)
    if value is None:
        return None
    # Convert enum values in lists to strings
    if isinstance(value, list):
        return [v.value if hasattr(v, "value") else v for v in value]
    return value


def _is_available_team(team_id: str, user_api_key_dict: UserAPIKeyAuth) -> bool:
    if litellm.default_internal_user_params is None:
        return False
    if "available_teams" in litellm.default_internal_user_params:
        return team_id in litellm.default_internal_user_params["available_teams"]
    return False


async def get_all_team_memberships(
    prisma_client: PrismaClient,
    team_ids: list[str],
    user_id: str | None = None,
    user_ids: Sequence[str] | None = None,
) -> list[LiteLLM_TeamMembership]:
    """Get all team memberships for a given user"""
    ## GET ALL MEMBERSHIPS ##
    where_obj: Final[dict[str, dict[str, list[str]]]] = {"team_id": {"in": team_ids}}
    if user_id is not None:
        where_obj["user_id"] = {"in": [user_id]}
    elif user_ids is not None:
        # bounded-ok: the only caller passes one members-list page, capped at 100 by TEAM_MEMBERS_LIST_SPEC
        where_obj["user_id"] = {"in": list(user_ids)}
    # if user_id is None:
    #     where_obj = {"team_id": {"in": team_id}}
    # else:
    #     where_obj = {"user_id": str(user_id), "team_id": {"in": team_id}}

    team_memberships: Final = await _team_membership_db(prisma_client).find_many(
        where=where_obj,
        include={"litellm_budget_table": True},
    )

    returned_tm: Final[list[LiteLLM_TeamMembership]] = []
    for tm in team_memberships:
        returned_tm.append(with_total_spend_floor(LiteLLM_TeamMembership.model_validate(tm.model_dump())))

    return returned_tm


def _check_team_model_specific_limits(
    teams: list[LiteLLM_TeamTable],
    data: NewTeamRequest | UpdateTeamRequest,
    entity_rpm_limit: int | None,
    entity_tpm_limit: int | None,
    entity_model_rpm_limit_dict: Mapping[str, int],
    entity_model_tpm_limit_dict: Mapping[str, int],
    entity_type: str,  # "organization"
) -> None:
    """
    Generic function to check if a team is allocating model specific limits.
    Raises an error if we're overallocating.
    """
    model_rpm_limit: Final = getattr(data, "model_rpm_limit", None) or (
        data.metadata.get("model_rpm_limit", None) if data.metadata else None
    )
    model_tpm_limit: Final = getattr(data, "model_tpm_limit", None) or (
        data.metadata.get("model_tpm_limit", None) if data.metadata else None
    )
    if model_rpm_limit is None and model_tpm_limit is None:
        return

    # get total model specific tpm/rpm limit
    model_specific_rpm_limit: Final[dict[str, int]] = {}
    model_specific_tpm_limit: Final[dict[str, int]] = {}

    for team in teams:
        if team.metadata and team.metadata.get("model_rpm_limit", None) is not None:
            for model, rpm_limit in team.metadata.get("model_rpm_limit", {}).items():
                model_specific_rpm_limit[model] = model_specific_rpm_limit.get(model, 0) + rpm_limit
        if team.metadata and team.metadata.get("model_tpm_limit", None) is not None:
            for model, tpm_limit in team.metadata.get("model_tpm_limit", {}).items():
                model_specific_tpm_limit[model] = model_specific_tpm_limit.get(model, 0) + tpm_limit

    if model_rpm_limit is not None:
        for model, rpm_limit in model_rpm_limit.items():
            if entity_rpm_limit is not None and model_specific_rpm_limit.get(model, 0) + rpm_limit > entity_rpm_limit:
                raise HTTPException(
                    status_code=400,
                    detail=f"Allocated RPM limit={model_specific_rpm_limit.get(model, 0)} + Team RPM limit={rpm_limit} is greater than {entity_type} RPM limit={entity_rpm_limit}",
                )
            elif entity_model_rpm_limit_dict:
                entity_model_specific_rpm_limit = entity_model_rpm_limit_dict.get(model)
                if (
                    entity_model_specific_rpm_limit
                    and model_specific_rpm_limit.get(model, 0) + rpm_limit > entity_model_specific_rpm_limit
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Allocated RPM limit={model_specific_rpm_limit.get(model, 0)} + Team RPM limit={rpm_limit} is greater than {entity_type} RPM limit={entity_model_specific_rpm_limit}",
                    )

    if model_tpm_limit is not None:
        for model, tpm_limit in model_tpm_limit.items():
            if entity_tpm_limit is not None and model_specific_tpm_limit.get(model, 0) + tpm_limit > entity_tpm_limit:
                raise HTTPException(
                    status_code=400,
                    detail=f"Allocated TPM limit={model_specific_tpm_limit.get(model, 0)} + Team TPM limit={tpm_limit} is greater than {entity_type} TPM limit={entity_tpm_limit}",
                )
            elif entity_model_tpm_limit_dict:
                entity_model_specific_tpm_limit = entity_model_tpm_limit_dict.get(model)
                if (
                    entity_model_specific_tpm_limit
                    and model_specific_tpm_limit.get(model, 0) + tpm_limit > entity_model_specific_tpm_limit
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Allocated TPM limit={model_specific_tpm_limit.get(model, 0)} + Team TPM limit={tpm_limit} is greater than {entity_type} TPM limit={entity_model_specific_tpm_limit}",
                    )


def _check_team_rpm_tpm_limits(
    teams: list[LiteLLM_TeamTable],
    data: NewTeamRequest | UpdateTeamRequest,
    entity_rpm_limit: int | None,
    entity_tpm_limit: int | None,
    entity_type: str,  # "organization"
) -> None:
    """
    Generic function to check if a team is allocating rpm/tpm limits.
    Raises an error if we're overallocating.
    """
    if teams is not None and len(teams) > 0:
        allocated_tpm = sum(team.tpm_limit for team in teams if team.tpm_limit is not None)
        allocated_rpm = sum(team.rpm_limit for team in teams if team.rpm_limit is not None)
    else:
        allocated_tpm = 0
        allocated_rpm = 0

    if (
        data.tpm_limit is not None
        and entity_tpm_limit is not None
        and data.tpm_limit + allocated_tpm > entity_tpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Allocated TPM limit={allocated_tpm} + Team TPM limit={data.tpm_limit} is greater than {entity_type} TPM limit={entity_tpm_limit}",
        )
    if (
        data.rpm_limit is not None
        and entity_rpm_limit is not None
        and data.rpm_limit + allocated_rpm > entity_rpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Allocated RPM limit={allocated_rpm} + Team RPM limit={data.rpm_limit} is greater than {entity_type} RPM limit={entity_rpm_limit}",
        )


def check_org_team_model_specific_limits(
    teams: list[LiteLLM_TeamTable],
    org_table: LiteLLM_OrganizationTable,
    data: NewTeamRequest | UpdateTeamRequest,
) -> None:
    """
    Check if the organization team is allocating model specific limits. If so, raise an error if we're overallocating.
    """

    # Get org limits from budget table if available
    entity_rpm_limit = None
    entity_tpm_limit = None
    entity_model_rpm_limit_dict = {}
    entity_model_tpm_limit_dict = {}

    if org_table.litellm_budget_table is not None:
        entity_rpm_limit = org_table.litellm_budget_table.rpm_limit
        entity_tpm_limit = org_table.litellm_budget_table.tpm_limit

    if org_table.metadata:
        entity_model_rpm_limit_dict = org_table.metadata.get("model_rpm_limit", {})
        entity_model_tpm_limit_dict = org_table.metadata.get("model_tpm_limit", {})

    _check_team_model_specific_limits(
        teams=teams,
        data=data,
        entity_rpm_limit=entity_rpm_limit,
        entity_tpm_limit=entity_tpm_limit,
        entity_model_rpm_limit_dict=entity_model_rpm_limit_dict,
        entity_model_tpm_limit_dict=entity_model_tpm_limit_dict,
        entity_type="organization",
    )


def check_org_team_rpm_tpm_limits(
    teams: list[LiteLLM_TeamTable],
    org_table: LiteLLM_OrganizationTable,
    data: NewTeamRequest | UpdateTeamRequest,
) -> None:
    """
    Check if the organization team is allocating rpm/tpm limits. If so, raise an error if we're overallocating.
    """
    # Get org limits from budget table if available
    entity_rpm_limit = None
    entity_tpm_limit = None

    if org_table.litellm_budget_table is not None:
        entity_rpm_limit = org_table.litellm_budget_table.rpm_limit
        entity_tpm_limit = org_table.litellm_budget_table.tpm_limit

    _check_team_rpm_tpm_limits(
        teams=teams,
        data=data,
        entity_rpm_limit=entity_rpm_limit,
        entity_tpm_limit=entity_tpm_limit,
        entity_type="organization",
    )


async def _check_org_team_limits(
    org_table: LiteLLM_OrganizationTable,
    data: NewTeamRequest | UpdateTeamRequest,
    prisma_client: PrismaClient,
    llm_router: Router | None = None,
) -> None:
    """
    Check organization team limits including:
    - Team budget vs organization's max_budget
    - Team models vs organization's allowed models
    - Guaranteed throughput limits (tpm/rpm) if applicable
    """

    # Validate team budget against organization's max_budget
    if (
        data.max_budget is not None
        and org_table.litellm_budget_table is not None
        and org_table.litellm_budget_table.max_budget is not None
        and data.max_budget > org_table.litellm_budget_table.max_budget
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Team max_budget ({data.max_budget}) exceeds organization's max_budget ({org_table.litellm_budget_table.max_budget}). Organization: {org_table.organization_id}"
            },
        )

    # Validate team models against organization's allowed models
    if data.models is not None and len(org_table.models) > 0:
        # If organization has 'all-proxy-models', skip validation as it allows all models
        if SpecialModelNames.all_proxy_models.value in org_table.models:
            pass
        else:
            for m in data.models:
                if m == SpecialModelNames.no_default_models.value:
                    continue
                if isinstance(m, str) and m in org_table.models:
                    continue
                is_allowed = False
                if isinstance(m, str) and "*" not in m:
                    try:
                        is_allowed = check_model_access_helper(
                            model=m,
                            llm_router=llm_router,
                            models=org_table.models,
                        )
                    except re.error:
                        is_allowed = False
                if not is_allowed:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": f"Model '{m}' not in organization's allowed models. Organization allowed models={org_table.models}. Organization: {org_table.organization_id}"
                        },
                    )

    # Validate team TPM/RPM against organization's TPM/RPM limits (direct comparison)
    if (
        data.tpm_limit is not None
        and org_table.litellm_budget_table is not None
        and org_table.litellm_budget_table.tpm_limit is not None
        and data.tpm_limit > org_table.litellm_budget_table.tpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Team tpm_limit ({data.tpm_limit}) exceeds organization's tpm_limit ({org_table.litellm_budget_table.tpm_limit}). Organization: {org_table.organization_id}"
            },
        )

    if (
        data.rpm_limit is not None
        and org_table.litellm_budget_table is not None
        and org_table.litellm_budget_table.rpm_limit is not None
        and data.rpm_limit > org_table.litellm_budget_table.rpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Team rpm_limit ({data.rpm_limit}) exceeds organization's rpm_limit ({org_table.litellm_budget_table.rpm_limit}). Organization: {org_table.organization_id}"
            },
        )

    if _requests_guaranteed_throughput(data):
        await _check_org_guaranteed_throughput(org_table, data, _team_db(prisma_client))


_ORG_TEAM_ALLOCATION_LOCK_SQL: Final = (
    "SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtext('org_team_allocation'), hashtext($1))"
)

_ORG_TEAM_ALLOCATIONS_SQL: Final = """
SELECT team_id, tpm_limit, rpm_limit,
       jsonb_strip_nulls(jsonb_build_object(
           'model_rpm_limit', metadata -> 'model_rpm_limit',
           'model_tpm_limit', metadata -> 'model_tpm_limit'
       )) AS metadata
FROM "LiteLLM_TeamTable"
WHERE organization_id = $1
"""
_TEAM_ALLOCATION_ROWS: Final = TypeAdapter(list[LiteLLM_TeamTable])


def _requests_guaranteed_throughput(data: NewTeamRequest | UpdateTeamRequest) -> bool:
    metadata: Final[Mapping[str, object]] = data.metadata or {}
    limit_types: Final = (
        _as_object(getattr(data, "rpm_limit_type", None)) or metadata.get("rpm_limit_type"),
        _as_object(getattr(data, "tpm_limit_type", None)) or metadata.get("tpm_limit_type"),
    )
    return "guaranteed_throughput" in limit_types


class _OrgAllocationTx(Protocol):
    @property
    def litellm_teamtable(self) -> "TableActions[prisma_models.LiteLLM_TeamTable]": ...

    async def query_raw(self, query: str, *args: object) -> object: ...


async def _recheck_org_guaranteed_throughput_locked(
    tx: _OrgAllocationTx,
    org_table: LiteLLM_OrganizationTable,
    data: NewTeamRequest | UpdateTeamRequest,
) -> None:
    """Holds the organization's allocation lock until `tx` ends, so the team write that follows on `tx` is
    checked against every allocation committed before it. Saves queue on that lock inside the transaction
    timeout, so the read under it fetches only the columns the check sums."""
    await tx.query_raw(_ORG_TEAM_ALLOCATION_LOCK_SQL, org_table.organization_id)
    rows: Final = await tx.query_raw(_ORG_TEAM_ALLOCATIONS_SQL, org_table.organization_id)
    _check_org_guaranteed_throughput_against(org_table, data, _TEAM_ALLOCATION_ROWS.validate_python(rows))


async def _check_org_guaranteed_throughput(
    org_table: LiteLLM_OrganizationTable,
    data: NewTeamRequest | UpdateTeamRequest,
    team_table: "TableActions[prisma_models.LiteLLM_TeamTable]",
) -> None:
    teams: Final = await team_table.find_many(
        where={"organization_id": org_table.organization_id},
    )
    _check_org_guaranteed_throughput_against(
        org_table, data, [LiteLLM_TeamTable.model_validate(team.model_dump()) for team in teams]
    )


def _check_org_guaranteed_throughput_against(
    org_table: LiteLLM_OrganizationTable,
    data: NewTeamRequest | UpdateTeamRequest,
    teams: Sequence[LiteLLM_TeamTable],
) -> None:
    updated_team_id: Final = data.team_id if isinstance(data, UpdateTeamRequest) else None
    team_objs: Final = [team for team in teams if team.team_id != updated_team_id]

    check_org_team_model_specific_limits(
        teams=team_objs,
        org_table=org_table,
        data=data,
    )
    check_org_team_rpm_tpm_limits(
        teams=team_objs,
        org_table=org_table,
        data=data,
    )


async def _check_user_team_limits(
    data: NewTeamRequest | UpdateTeamRequest,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """
    Enforce the caller's personal limits when CREATING a standalone team.

    This validates the requested team budget / models / tpm / rpm against the
    caller's own limits, so a non-admin user cannot mint a brand-new team that
    is richer than themselves.

    Only used by /team/new for standalone teams (organization_id is None).
    /team/update does NOT call this — an existing team's admin is already
    authorized via the team access check and is not gated by their personal
    wallet. Org-scoped teams use _check_org_team_limits() instead.
    """
    # Validate team budget against user's max_budget
    if data.max_budget is not None and user_api_key_dict.user_id is not None:
        user_obj: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
        )

        if user_obj is not None and user_obj.max_budget is not None and data.max_budget > user_obj.max_budget:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"max budget higher than user max. User max budget={user_obj.max_budget}. User role={user_api_key_dict.user_role}"
                },
            )

    # Validate team models against user's allowed models
    if data.models is not None and len(user_api_key_dict.models) > 0:
        for m in data.models:
            if m not in user_api_key_dict.models:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": f"Model not in allowed user models. User allowed models={user_api_key_dict.models}. User id={user_api_key_dict.user_id}"
                    },
                )

    # Validate team TPM/RPM against user's TPM/RPM limits
    if (
        data.tpm_limit is not None
        and user_api_key_dict.tpm_limit is not None
        and data.tpm_limit > user_api_key_dict.tpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"tpm limit higher than user max. User tpm limit={user_api_key_dict.tpm_limit}. User role={user_api_key_dict.user_role}"
            },
        )

    if (
        data.rpm_limit is not None
        and user_api_key_dict.rpm_limit is not None
        and data.rpm_limit > user_api_key_dict.rpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"rpm limit higher than user max. User rpm limit={user_api_key_dict.rpm_limit}. User role={user_api_key_dict.user_role}"
            },
        )


@dataclass(frozen=True, slots=True)
class _MaxBudgetGuard:
    """The team write only lands while the stored max_budget and organization_id still match what the check read."""

    max_budget: float | None
    organization_id: str | None


def _check_team_budget_update_authority(
    data: UpdateTeamRequest,
    user_api_key_dict: UserAPIKeyAuth,
    existing_team_max_budget: float | None,
    existing_team_organization_id: str | None,
    may_raise: bool,
) -> _MaxBudgetGuard | None:
    """
    Restrict who can grow a team's spend ceiling on /team/update.

    A team admin may keep or lower the team budget. Raising max_budget above the
    team's current value also needs `may_raise`, which a proxy admin grants via
    the `raise_max_budget` entry of team_admin_editable_team_fields; the org cap
    _check_org_team_limits() enforces before this still applies. Removing the cap
    (setting it to None) stays with the proxy admin. Setting a finite budget on a
    team that has no cap is a restriction and is allowed. Org admins editing
    org-scoped teams are governed by _check_org_team_limits() instead.

    The verdict holds only for the budget and organization it was checked against,
    so a restricted caller's budget write gets a guard; without it, a concurrent
    budget cut could be overwritten with a higher value, and a concurrent move into
    a budgeted organization could let the write exceed that organization's cap.
    """
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return None

    budget_explicitly_set: Final = "max_budget" in (getattr(data, "model_fields_set", None) or set())
    guard: Final = (
        _MaxBudgetGuard(max_budget=existing_team_max_budget, organization_id=existing_team_organization_id)
        if budget_explicitly_set
        else None
    )
    if existing_team_max_budget is None:
        return guard

    if budget_explicitly_set and data.max_budget is None:
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"Only a proxy admin can remove a team's max_budget. Team's current max_budget={existing_team_max_budget}."
            },
        )

    if data.max_budget is not None and data.max_budget > existing_team_max_budget and not may_raise:
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"Only a proxy admin can raise a team's max_budget. Team's current max_budget={existing_team_max_budget}, requested={data.max_budget}."
            },
        )
    return guard


_TEAM_UPDATE_INCLUDE: Final = MappingProxyType(
    {
        "litellm_model_table": True,
        # `object_permission` is included so `_refresh_cached_team`
        # doesn't write a cached team with the relation nulled out.
        # See team_model_add for the full rationale.
        "object_permission": True,
    }
)


@dataclass(frozen=True, slots=True)
class _OrgAllocation:
    org_table: LiteLLM_OrganizationTable
    data: UpdateTeamRequest


_TEAM_UPDATE_LOCK_TX_TIMEOUT: Final = timedelta(seconds=30)


def _team_update_tx(prisma_client: PrismaClient, waits_for_a_lock: bool) -> "TransactionManager":
    """Saves of one organization's teams queue on its allocation lock inside the transaction, and a strict save
    that names an organization queues on the team's lock, so that wait must fit in the transaction's timeout or
    the save fails with a 500."""
    return prisma_client.tx(timeout=_TEAM_UPDATE_LOCK_TX_TIMEOUT) if waits_for_a_lock else prisma_client.tx()


@dataclass(frozen=True, slots=True)
class _StrictOrganizationUpdate:
    """An update that names an organization under strict membership.

    ``checked_organization_id`` is the organization the team was in when the update was checked. A proxy admin's
    update adds whoever is missing to the organization. Anybody else's move needs the whole roster in it already,
    so ``checked_user_ids`` holds the users that was checked for.
    """

    checked_organization_id: str | None
    adds_missing_members: bool
    checked_user_ids: frozenset[str] | None


def _organization_member_ids(roster: Iterable[Member]) -> frozenset[str]:
    return frozenset(
        member.user_id
        for member in roster
        if member.user_id and member.user_id != SpecialProxyStrings.default_user_id.value
    )


def _strict_organization_update(
    data: UpdateTeamRequest, existing_team: LiteLLM_TeamTable, user_api_key_dict: UserAPIKeyAuth
) -> _StrictOrganizationUpdate | None:
    if data.organization_id is None or not strict_org_membership_enabled():
        return None
    is_proxy_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    moves: Final = data.organization_id != existing_team.organization_id
    return _StrictOrganizationUpdate(
        checked_organization_id=existing_team.organization_id,
        adds_missing_members=is_proxy_admin,
        checked_user_ids=_organization_member_ids(existing_team.members_with_roles)
        if moves and not is_proxy_admin
        else None,
    )


async def _roster_locked_for_its_organization(
    tx: "Prisma", prisma_client: PrismaClient, team_id: str, update: _StrictOrganizationUpdate
) -> frozenset[str]:
    """The team's users, read under its advisory lock, which is held until ``tx`` ends so a member add waits for
    the update and then sees it. Refuses when the team changed organization, or when somebody the caller may not
    add to the new one joined, after the update was checked. The rows of users about to join an organization are
    locked in the order every other writer takes them, so none can wait on another in a cycle."""
    await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
    teams: Final = TeamRepository(prisma_client)
    if await teams.get_organization_id_locked(tx, team_id) != update.checked_organization_id:
        moved: Final[_ErrorDetail] = {
            "error": "The team's organization changed during this update. Reload the team and try again."
        }
        raise HTTPException(status_code=409, detail=moved)
    user_ids: Final = _organization_member_ids(await teams.get_members_with_roles_locked(tx, team_id) or ())
    if update.checked_user_ids is not None and not user_ids <= update.checked_user_ids:
        joined: Final[_ErrorDetail] = {
            "error": f"Somebody joined team={team_id} while it was moving to another organization. Try again."
        }
        raise HTTPException(status_code=409, detail=joined)
    if update.adds_missing_members and user_ids:
        await tx.query_raw(USER_ROWS_LOCK_ALLOWING_REFERENCES_SQL, sorted(user_ids))
    return user_ids


async def _write_team_update(
    prisma_client: PrismaClient | None,
    team_id: str,
    team_update_data: Mapping[str, object],
    max_budget_guard: _MaxBudgetGuard | None,
    original_windows: Sequence[BudgetLimitEntry] | None,
    org_allocation: "_OrgAllocation | None" = None,
    strict_update: _StrictOrganizationUpdate | None = None,
) -> "prisma_models.LiteLLM_TeamTable | None":
    rebases_windows: Final = "budget_limits" in team_update_data or "budget_duration" in team_update_data
    waits_for_a_lock: Final = org_allocation is not None or strict_update is not None
    if (rebases_windows or waits_for_a_lock) and prisma_client is not None:
        async with _team_update_tx(prisma_client, waits_for_a_lock) as tx_ctx:
            tx: Final = cast("_TeamUpdateTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
            # Before the organization's allocation lock, so a wait for one team never holds up the others
            roster: Final[frozenset[str]] = (
                await _roster_locked_for_its_organization(tx_ctx, prisma_client, team_id, strict_update)
                if strict_update is not None
                else frozenset()
            )
            if org_allocation is not None:
                await _recheck_org_guaranteed_throughput_locked(
                    cast("_OrgAllocationTx", tx_ctx),  # cast-ok: transaction exposes the same table actions
                    org_allocation.org_table,
                    org_allocation.data,
                )
            rebased: Final = (
                await rebase_budget_limits_update(tx, "LiteLLM_TeamTable", team_id, original_windows, team_update_data)
                if rebases_windows
                else team_update_data
            )
            written: Final = await _write_team_update_on_table(tx.litellm_teamtable, team_id, rebased, max_budget_guard)
            if strict_update is not None and strict_update.adds_missing_members:
                await add_missing_organization_memberships(tx_ctx, team_id, sorted(roster))
            return written
    return await _write_team_update_on_table(_team_db(prisma_client), team_id, team_update_data, max_budget_guard)


async def _write_team_update_on_table(
    table: "TableActions[prisma_models.LiteLLM_TeamTable]",
    team_id: str,
    team_update_data: Mapping[str, object],
    max_budget_guard: _MaxBudgetGuard | None,
) -> "prisma_models.LiteLLM_TeamTable | None":
    by_id: Final[_TeamIdWhere] = {"team_id": team_id}
    if max_budget_guard is None:
        return await table.update(where=by_id, data=team_update_data, include=_TEAM_UPDATE_INCLUDE)
    as_checked: Final[_TeamBudgetGuardWhere] = {
        "team_id": team_id,
        "max_budget": max_budget_guard.max_budget,
        "organization_id": max_budget_guard.organization_id,
    }
    written: Final = await table.update_many(where=as_checked, data=team_update_data)
    if written == 0:
        conflict: Final[_ErrorDetail] = {
            "error": "The team's organization or max_budget changed during this update. Reload the team and try again."
        }
        raise HTTPException(status_code=409, detail=conflict)
    return await table.find_unique(where=by_id, include=_TEAM_UPDATE_INCLUDE)


def _existing_model_cap(raw_budget_config: object) -> BudgetConfig | None:
    try:
        return BudgetConfig.model_validate(raw_budget_config)
    except ValidationError:
        return None


def _check_team_model_budget_update_authority(
    data: UpdateTeamRequest,
    user_api_key_dict: UserAPIKeyAuth,
    existing_model_max_budget: Mapping[str, object] | None,
    routed_models_source: Callable[[str | None], RoutedModels] = proxy_routed_models,
) -> None:
    """Like `_check_team_budget_update_authority`: only a proxy admin may raise, re-window or drop a per-model cap, or
    add an entry that takes precedence over one."""
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    if "model_max_budget" not in data.model_fields_set or not existing_model_max_budget:
        return
    requested: Final[Mapping[str, BudgetConfig]] = data.model_max_budget or {}
    for model_name, raw_existing in existing_model_max_budget.items():
        existing = _existing_model_cap(raw_existing)
        if existing is None or existing.max_budget is None or model_name in requested:
            continue
        raise HTTPException(
            status_code=403,
            detail={
                "error": (
                    f"Only a proxy admin can remove a team's model_max_budget for {model_name!r}. "
                    f"Current max_budget={existing.max_budget}."
                )
            },
        )
    routed_models: Final = routed_models_source(data.team_id)
    for entry, proposed in requested.items():
        existing = _existing_model_cap(existing_model_max_budget.get(entry))
        if existing is not None:
            _check_existing_model_cap_kept(entry=entry, cap_entry=entry, proposed=proposed, existing=existing)
            if is_enforced_budget_entry(existing) or not is_enforced_budget_entry(proposed):
                continue
        _check_displaced_model_caps_kept(
            entry=entry,
            proposed=proposed,
            existing_model_max_budget=existing_model_max_budget,
            routed_models=routed_models,
        )
        _check_new_entry_outranks_no_cap(
            entry=entry,
            existing_model_max_budget=existing_model_max_budget,
            routed_models=routed_models,
            team_id=data.team_id,
        )


def _check_existing_model_cap_kept(entry: str, cap_entry: str, proposed: BudgetConfig, existing: BudgetConfig) -> None:
    if existing.max_budget is None or not _looser_model_cap(proposed=proposed, cap=existing):
        return
    raise HTTPException(
        status_code=403,
        detail={
            "error": (
                f"Only a proxy admin can raise a team's model_max_budget for {entry!r} or change its "
                f"budget_duration. Current max_budget={existing.max_budget} per {existing.budget_duration} "
                f"(entry {cap_entry!r}), requested={proposed.max_budget} per {proposed.budget_duration}."
            )
        },
    )


def _check_displaced_model_caps_kept(
    entry: str,
    proposed: BudgetConfig,
    existing_model_max_budget: Mapping[str, object],
    routed_models: RoutedModels,
) -> None:
    """A new entry takes over the requests of each model entry it is resolved ahead of, so it must not be looser."""
    displaced_caps: Final = (
        (displaced, _existing_model_cap(existing_model_max_budget[displaced]))
        for displaced in model_entries_displaced_by(
            entry=entry, model_max_budget=existing_model_max_budget, routed_models=routed_models
        )
    )
    for displaced, cap in displaced_caps:
        if cap is not None:
            _check_existing_model_cap_kept(entry=entry, cap_entry=displaced, proposed=proposed, existing=cap)


def _check_new_entry_outranks_no_cap(
    entry: str,
    existing_model_max_budget: Mapping[str, object],
    routed_models: RoutedModels,
    team_id: str | None,
) -> None:
    """A new entry gets its own counter, so the models it takes from a capped entry stop drawing from that cap."""
    outranked: Final = next(
        _capped_entries_outranked_by(
            entry=entry,
            existing_model_max_budget=existing_model_max_budget,
            routed_models=routed_models,
            team_id=team_id,
        ),
        None,
    )
    if outranked is None:
        return
    outranked_name, cap = outranked
    raise HTTPException(
        status_code=403,
        detail={
            "error": (
                f"Only a proxy admin can add a team model_max_budget entry {entry!r} that takes precedence over "
                f"{outranked_name!r}, since the models they share would stop drawing from its max_budget="
                f"{cap.max_budget} per {cap.budget_duration}."
            )
        },
    )


def _capped_entries_outranked_by(
    entry: str,
    existing_model_max_budget: Mapping[str, object],
    routed_models: RoutedModels,
    team_id: str | None,
) -> Iterator[tuple[str, BudgetConfig]]:
    governing: Final = resolve_model_budget(model=entry, model_max_budget=existing_model_max_budget, team_id=team_id)
    outranked_names: Final = itertools.chain(
        ()
        if governing is None or entry_names_model(entry=governing.budget_model, model=entry)
        else (governing.budget_model,),
        entries_outranked_by(entry=entry, model_max_budget=existing_model_max_budget, routed_models=routed_models),
    )
    outranked_caps: Final = ((name, _existing_model_cap(existing_model_max_budget[name])) for name in outranked_names)
    yield from (
        (name, cap) for name, cap in outranked_caps if name != entry and cap is not None and cap.max_budget is not None
    )


def _looser_model_cap(proposed: BudgetConfig, cap: BudgetConfig) -> bool:
    return (
        proposed.max_budget is None
        or (cap.max_budget is not None and proposed.max_budget > cap.max_budget)
        or (is_enforced_budget_entry(cap) and proposed.budget_duration != cap.budget_duration)
    )


def _should_auto_add_team_creator(
    user_api_key_dict: UserAPIKeyAuth,
    general_settings: Mapping[str, object],
) -> bool:
    if user_api_key_dict.user_id is None:
        return False
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        return True
    return general_settings.get("disable_auto_add_proxy_admin_to_teams") is not True


#### TEAM MANAGEMENT ####
async def _license_blocks_new_team(license_check: LicenseCheck, prisma_client: PrismaClient) -> bool:
    if license_check.team_limit() is None:
        return False
    total_teams: Final = await _team_db(prisma_client).count()
    return total_teams > 0 and license_check.is_team_count_over_limit(team_count=total_teams)


@router.post(
    "/team/new",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=LiteLLM_TeamTable,
)
@management_endpoint_wrapper
async def new_team(
    data: NewTeamRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Allow users to create a new team. Apply user permissions to their team.

    👉 [Detailed Doc on setting team budgets](https://docs.litellm.ai/docs/proxy/team_budgets)


    Parameters:
    - team_alias: Optional[str] - User defined team alias
    - team_id: Optional[str] - The team id of the user. If none passed, we'll generate it.
    - members_with_roles: List[{"role": "admin" or "user", "user_id": "<user-id>"}] - A list of users and their roles in the team. Get user_id when making a new user via `/user/new`.
    - team_member_permissions: Optional[List[str]] - A list of routes that non-admin team members can access. example: ["/key/generate", "/key/update", "/key/delete"]
    - metadata: Optional[dict] - Metadata for team, store information for team. Example metadata = {"extra_info": "some info"}
    - model_rpm_limit: Optional[Dict[str, int]] - The RPM (Requests Per Minute) limit for this team - applied across all keys for this team.
    - model_tpm_limit: Optional[Dict[str, int]] - The TPM (Tokens Per Minute) limit for this team - applied across all keys for this team.
    - model_tpm_limit_counts_cached_tokens: Optional[Dict[str, bool]] - Models whose cached input tokens count against this team's `model_tpm_limit`. Cached input tokens are left out by default. Set a model to true when the provider counts them against its own quota, as OpenAI does. Example: {"gpt-4": true}
    - default_estimated_output_tokens: Optional[int] - Expected output tokens reserved for TPM limiting when a request omits max_tokens, for keys on this team that do not set their own. Positive integer.
    - default_estimated_output_tokens_per_model: Optional[Dict[str, int]] - Per-model override of the above. Example: {"gpt-4": 4096, "gpt-3.5-turbo": 1024}
    - mcp_rpm_limit: Optional[Dict[str, int]] - Per-MCP-server RPM limit for this team, keyed by MCP server name (alias if set, else the configured name). Example: {"github": 100, "slack": 200}. Applied across all keys for this team.
    - tpm_limit: Optional[int] - The TPM (Tokens Per Minute) limit for this team - all keys with this team_id will have at max this TPM limit
    - rpm_limit: Optional[int] - The RPM (Requests Per Minute) limit for this team - all keys associated with this team_id will have at max this RPM limit
    - tpd_limit: Optional[int] - The TPD (Tokens Per Day) limit for this team. Batch submissions are charged against it instead of tpm_limit/rpm_limit
    - rpm_limit_type: Optional[Literal["guaranteed_throughput", "best_effort_throughput"]] - The type of RPM limit enforcement. Use "guaranteed_throughput" to raise an error if overallocating RPM, or "best_effort_throughput" for best effort enforcement.
    - tpm_limit_type: Optional[Literal["guaranteed_throughput", "best_effort_throughput"]] - The type of TPM limit enforcement. Use "guaranteed_throughput" to raise an error if overallocating TPM, or "best_effort_throughput" for best effort enforcement.
    - max_budget: Optional[float] - The maximum budget allocated to the team - all keys for this team_id will have at max this max_budget
    - soft_budget: Optional[float] - The soft budget threshold for the team. If max_budget is set, soft_budget must be strictly lower than max_budget. Can be set independently if max_budget is not set.
    - budget_duration: Optional[str] - The duration of the budget for the team. Doc [here](https://docs.litellm.ai/docs/proxy/team_budgets)
    - models: Optional[list] - A list of models associated with the team - all keys for this team_id will have at most, these models. If empty, assumes all models are allowed.
    - blocked: bool - Flag indicating if the team is blocked or not - will stop all calls from keys with this team_id.
    - members: Optional[List] - Control team members via `/team/member/add` and `/team/member/delete`.
    - tags: Optional[List[str]] - Tags for [tracking spend](https://litellm.vercel.app/docs/proxy/enterprise#tracking-spend-for-custom-tags) and/or doing [tag-based routing](https://litellm.vercel.app/docs/proxy/tag_routing).
    - prompts: Optional[List[str]] - List of prompts that the team is allowed to use.
    - organization_id: Optional[str] - The organization id of the team. Default is None. Create via `/organization/new`.
    - model_aliases: Optional[dict] - Model aliases for the team. [Docs](https://docs.litellm.ai/docs/proxy/team_based_routing#create-team-with-model-alias)
    - model_max_budget: Optional[dict] - Per-model max budget every key on the team inherits unless the key sets its own for that model, keyed by model name, `*` pattern, or model access group. Example: {"gpt-4o": {"max_budget": 10, "budget_duration": "1d"}}
    - guardrails: Optional[List[str]] - Guardrails for the team. [Docs](https://docs.litellm.ai/docs/proxy/guardrails)
    - policies: Optional[List[str]] - Policies for the team. [Docs](https://docs.litellm.ai/docs/proxy/guardrails/guardrail_policies)
    - disable_global_guardrails: Optional[bool] - Whether to disable global guardrails for the team. Proxy admin only.
    - require_trace_id: Optional[bool] - Reject LLM, MCP and agent requests from this team that carry no trace ID.
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - team-specific object permission. Example - {"vector_stores": ["vector_store_1", "vector_store_2"], "agents": ["agent_1", "agent_2"], "agent_access_groups": ["dev_group"]}. IF null or {} then no object permission.
    - team_member_budget: Optional[float] - The maximum budget allocated to an individual team member.
    - team_member_budget_duration: Optional[str] - The duration of the budget for the team member. Doc [here](https://docs.litellm.ai/docs/proxy/team_budgets)
    - team_member_rollover_max_budget: Optional[float] - Cap in USD for each member's base budget plus carried allowance. Requires a member reset period and must exceed the base member budget.
    - team_member_model_max_budget: Optional[dict] - Per-model budgets shared by team members without an override.
    - team_member_rpm_limit: Optional[int] - The RPM (Requests Per Minute) limit for individual team members.
    - team_member_tpm_limit: Optional[int] - The TPM (Tokens Per Minute) limit for individual team members.
    - team_member_key_duration: Optional[str] - The duration for a team member's key. e.g. "1d", "1w", "1mo"
    - allowed_passthrough_routes: Optional[List[str]] - List of allowed pass through routes for the team.
    - denied_passthrough_routes: Optional[List[str]] - List of pass through routes the team's keys may not call, even if allowed. Applies together with each key's `denied_passthrough_routes`.
    - allowed_vector_store_indexes: Optional[List[dict]] - List of allowed vector store indexes for the key. Example - [{"index_name": "my-index", "index_permissions": ["write", "read"]}]. If specified, the key will only be able to use these specific vector store indexes. Only a proxy admin can set or change it. Create index, using `/v1/indexes` endpoint.
    - secret_manager_settings: Optional[dict] - Secret manager settings for the team. [Docs](https://docs.litellm.ai/docs/secret_managers/overview)
    - router_settings: Optional[UpdateRouterConfig] - team-specific router settings. Example - {"model_group_retry_policy": {"gpt-4": {"RateLimitErrorRetries": 5}}}. IF null or {} then no router settings.
    - access_group_ids: Optional[List[str]] - List of access group IDs to associate with the team. Access groups define which models the team can access. Example - ["access_group_1", "access_group_2"].
    - enforced_file_expires_after: Optional[dict] - Enforced file expiration policy for the team. Keys created under this team will inherit this policy for file uploads. Example - {"anchor": "created_at", "days": 30}.
    - enforced_batch_output_expires_after: Optional[dict] - Enforced batch output file expiration policy for the team. Keys created under this team will inherit this policy for batch output files. Example - {"anchor": "created_at", "days": 30}.
    - budget_limits: Optional[list] - List of concurrent budget windows for the team. Each window specifies a budget_limit, time_period, and optional budget_duration. Example - [{"budget_limit": 10.0, "time_period": "1d"}, {"budget_limit": 50.0, "time_period": "7d"}].
    - default_team_member_models: Optional[List[str]] - Default models assigned to new team members when they join this team. Must be a subset of the team's models.

    Returns:
    - team_id: (str) Unique team id - used for tracking spend across multiple keys for same team id.

    _deprecated_params:
    - admins: list - A list of user_id's for the admin role
    - users: list - A list of user_id's for the user role

    Example Request:
    ```
    curl --location 'http://0.0.0.0:4000/team/new' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
      "team_alias": "my-new-team_2",
      "members_with_roles": [{"role": "admin", "user_id": "user-1234"},
        {"role": "user", "user_id": "user-2434"}]
    }'

    ```

     ```
    curl --location 'http://0.0.0.0:4000/team/new' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
                "team_alias": "QA Prod Bot",
                "max_budget": 0.000000001,
                "budget_duration": "1d"
            }'
    ```
    """
    try:
        if adds_masked_secrets(data, None):
            raise HTTPException(status_code=400, detail={"error": MASKED_SECRET_WITHOUT_STORED_VALUE})
        _raise_on_unsendable_mixpanel_callback(
            data.metadata  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
        )
        from litellm.proxy.management_helpers.audit_logs import (
            get_audit_log_changed_by,
            is_audit_logging_enabled,
        )
        from litellm.proxy.proxy_server import (
            _license_check,
            create_audit_log_for_update,
            general_settings,
            litellm_proxy_admin_name,
            llm_router,
            premium_user,
            prisma_client,
            user_api_key_cache,
        )

        if prisma_client is None:
            raise HTTPException(status_code=500, detail={"error": "No db connected"})

        validate_semantic_cache_metadata(attribute_or_none(data, "metadata"))
        validate_required_customer_headers_metadata(
            _TEAM_METADATA_ADAPTER.validate_python(getattr(data, "metadata", None) or {})
        )

        # Validate budget values are not negative
        if data.max_budget is not None and (not math.isfinite(data.max_budget) or data.max_budget < 0):
            raise HTTPException(
                status_code=400,
                detail={"error": f"max_budget must be a non-negative finite number. Received: {data.max_budget}"},
            )
        if data.team_member_budget is not None and (
            not math.isfinite(data.team_member_budget) or data.team_member_budget < 0
        ):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"team_member_budget must be a non-negative finite number. Received: {data.team_member_budget}"
                },
            )
        if data.soft_budget is not None and (not math.isfinite(data.soft_budget) or data.soft_budget < 0):
            raise HTTPException(
                status_code=400,
                detail={"error": f"soft_budget must be a non-negative finite number. Received: {data.soft_budget}"},
            )

        validate_budget_duration(data.budget_duration)
        validate_budget_duration(data.team_member_budget_duration)
        validate_team_model_max_budget(model_max_budget=data.model_max_budget, premium_user=premium_user)
        validate_team_model_max_budget(
            model_max_budget=data.team_member_model_max_budget,
            premium_user=premium_user,
        )

        if data.soft_budget is not None:
            if data.max_budget is not None:
                # If max_budget is set, soft_budget must be strictly lower than max_budget
                if data.soft_budget >= data.max_budget:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": f"soft_budget ({data.soft_budget}) must be strictly lower than max_budget ({data.max_budget})"
                        },
                    )

        enforce_output_token_estimates_are_admin_only(
            data=data,
            existing_metadata=None,
            user_api_key_dict=user_api_key_dict,
            entity="team",
        )
        enforce_batch_limits_are_admin_only(
            data=data,
            existing_metadata=None,
            user_api_key_dict=user_api_key_dict,
            entity="team",
        )
        await reject_batch_allocations_over_proxy_pools(
            requested_metadata=_TEAM_METADATA_ADAPTER.validate_python(getattr(data, "metadata", None) or {}),
            stored_metadata=None,
            owner="team",
            owner_id=data.team_id,
            db=prisma_client.writer_db,
        )
        enforce_vector_store_index_grants_are_admin_only(
            data=data,
            top_level_grants=data.allowed_vector_store_indexes,
            existing_metadata=None,
            user_api_key_dict=user_api_key_dict,
            entity="team",
        )

        # Check if license is over limit
        if await _license_blocks_new_team(_license_check, prisma_client):
            raise HTTPException(
                status_code=403,
                detail="License is over limit. Please contact support@berri.ai to upgrade your license.",
            )

        if data.team_id is None:
            data.team_id = str(uuid.uuid4())
        else:
            if data.team_id == UI_TEAM_ID:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": f"team_id '{UI_TEAM_ID}' is reserved for LiteLLM UI dashboard sessions and cannot be used for a real team. Please use a different team id."
                    },
                )
            # Check if team_id exists already
            _existing_team_id: Final = await prisma_client.get_data(
                team_id=data.team_id, table_name="team", query_type="find_unique"
            )
            if _existing_team_id is not None:
                raise HTTPException(
                    status_code=400,
                    detail={"error": f"Team id = {data.team_id} already exists. Please use a different team id."},
                )

        if data.organization_id is None:
            default_organization_id: Final = _get_default_team_param("organization_id")
            if isinstance(default_organization_id, str):
                data.organization_id = default_organization_id

        # Apply defaults from litellm.default_team_params to null fields.
        # budget_duration alone distinguishes explicit null (a deliberate
        # never-resetting budget, which the default must not override) from omitted.
        for field in (
            "max_budget",
            "budget_duration",
            "tpm_limit",
            "rpm_limit",
            "team_member_permissions",
            "access_group_ids",
        ):
            if getattr(data, field, None) is None and (
                field != "budget_duration" or field not in data.model_fields_set
            ):
                default_value = _get_default_team_param(field)
                if default_value is not None:
                    setattr(data, field, default_value)

        # Legacy fallback: apply max_budget from default_team_settings (YAML config)
        # if still not set after checking default_team_params.
        if data.max_budget is None:
            if (
                isinstance(litellm.default_team_settings, list)
                and len(litellm.default_team_settings) > 0
                and isinstance(litellm.default_team_settings[0], dict)
            ):
                default_budget: Final = litellm.default_team_settings[0].get("max_budget")
                if default_budget is not None:
                    data.max_budget = default_budget

        _reject_invalid_team_budget_alert_emails(
            metadata=_as_object(getattr(data, "metadata", None)),
            stored_metadata=None,
            max_budget=data.max_budget,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # legacy default_team_settings is a bare dict
            stored_max_budget=None,
        )

        guaranteed_org: LiteLLM_OrganizationTable | None = None  # rebind-ok: set once the org check ran
        # check org key limits - done here to handle inheriting org id from team
        if data.organization_id is not None and prisma_client is not None:
            try:
                org_table = await get_org_object(
                    org_id=data.organization_id,
                    user_api_key_cache=user_api_key_cache,
                    prisma_client=prisma_client,
                    include_budget_table=True,
                )
            except OrganizationNotFoundError:
                org_table = None
            if org_table is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Organization not found for organization_id={data.organization_id}",
                )

            await _check_org_team_limits(
                org_table=org_table,
                data=data,
                prisma_client=prisma_client,
                llm_router=llm_router,
            )
            if _requests_guaranteed_throughput(data):
                guaranteed_org = org_table  # rebind-ok: set once the org check ran

        if (
            user_api_key_dict.user_role is None or user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN
        ):  # don't restrict proxy admin
            # Only validate user budget/models/tpm/rpm for standalone teams (not org-scoped)
            # For org-scoped teams, validation is done by _check_org_team_limits()
            if data.organization_id is None:
                await _check_user_team_limits(
                    data=data,
                    user_api_key_dict=user_api_key_dict,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                )

        if _should_auto_add_team_creator(user_api_key_dict, general_settings):
            creating_user_in_list: Final = any(
                member.user_id == user_api_key_dict.user_id for member in data.members_with_roles
            )
            if not creating_user_in_list:
                data.members_with_roles.append(Member(role="admin", user_id=user_api_key_dict.user_id))

        check_passthrough_routes_caller_permission(data, user_api_key_dict, entity="team")
        check_disable_global_guardrails_caller_permission(
            data.disable_global_guardrails,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            user_api_key_dict,
            entity="team",
        )
        check_require_trace_id_caller_permission(
            data.require_trace_id,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            user_api_key_dict,
            metadata_sent="metadata" in data.model_fields_set,
        )
        await validate_guardrail_names(
            data.guardrails,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            None,
            prisma_client,
            license_first=True,
        )

        if isinstance(data.metadata, dict):
            TeamMemberBudgetHandler.strip_system_managed_metadata_keys(data.metadata)

        raise_on_invalid_team_logging_shape(data.metadata)
        await validate_team_metadata_if_configured(
            operation="create",
            metadata=data.metadata,
            existing_metadata=None,
            team_id=data.team_id,
            team_alias=data.team_alias,
            user_api_key_dict=user_api_key_dict,
        )

        await validate_router_settings_weights(
            data.router_settings,
            team_id=data.team_id,
            prisma_client=prisma_client,
            llm_router=llm_router,
        )

        await enforce_all_proxy_mcp_servers_grant_is_admin_only(
            requested_mcp_servers=(data.object_permission.mcp_servers if data.object_permission is not None else None),
            existing_object_permission_id=None,
            is_proxy_admin=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
            prisma_client=prisma_client,
        )

        team_request: Final = (
            await _strict_new_team_request(data, user_api_key_dict, prisma_client)
            if data.organization_id is not None and strict_org_membership_enabled()
            else data
        )

        async with prisma_client.db.tx() as tx:
            edit: Final = TransactionDatabase(tx)

            ## ADD TO MODEL TABLE
            _model_id = None
            if data.model_aliases is not None and isinstance(data.model_aliases, dict):
                litellm_modeltable: Final = LiteLLM_ModelTable(
                    model_aliases=json.dumps(data.model_aliases),
                    created_by=user_api_key_dict.user_id or litellm_proxy_admin_name,
                    updated_by=user_api_key_dict.user_id or litellm_proxy_admin_name,
                )
                model_dict: Final = await _model_db(edit).create({**litellm_modeltable.json(exclude_none=True)})

                _model_id = model_dict.id

            data_json = team_request.json()

            ## Handle Object Permission - MCP, Vector Stores etc.
            data_json = await set_object_permission(  # rebind-ok: pre-existing rebinding on a rename-only line
                data_json=data_json,
                prisma_client=edit,
                can_grant_apps=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
            )

            created_member_budget: Final = TeamMemberBudgetHandler.should_create_budget(
                team_member_budget=data.team_member_budget,
                team_member_rpm_limit=data.team_member_rpm_limit,
                team_member_tpm_limit=data.team_member_tpm_limit,
                team_member_budget_duration=data.team_member_budget_duration,
                team_member_rollover_max_budget=data.team_member_rollover_max_budget,
                team_member_model_max_budget=data.team_member_model_max_budget,
            )
            if created_member_budget:
                data_json = await TeamMemberBudgetHandler.create_team_member_budget_table(
                    data=data,
                    new_team_data_json=data_json,
                    user_api_key_dict=user_api_key_dict,
                    team_member_budget=data.team_member_budget,
                    team_member_rpm_limit=data.team_member_rpm_limit,
                    team_member_tpm_limit=data.team_member_tpm_limit,
                    team_member_budget_duration=data.team_member_budget_duration,
                    team_member_rollover_max_budget=data.team_member_rollover_max_budget,
                    team_member_model_max_budget=data.team_member_model_max_budget,
                    user_api_key_cache=user_api_key_cache,
                    explicitly_set_fields=data.model_fields_set,
                    transaction=edit,
                )

            ## ADD TO TEAM TABLE
            complete_team_data: Final = LiteLLM_TeamTable(
                **data_json,
                model_id=_model_id,
            )

            # Set Management Endpoint Metadata Fields
            for field in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
                if getattr(data, field, None) is not None:
                    set_object_metadata_field(
                        object_data=complete_team_data,
                        field_name=field,
                        value=attribute_or_none(data, field),
                    )

            for field in LiteLLM_ManagementEndpoint_MetadataFields:
                if getattr(data, field, None) is not None:
                    set_object_metadata_field(
                        object_data=complete_team_data,
                        field_name=field,
                        value=attribute_or_none(data, field),
                    )

            # If budget_duration is set, set `budget_reset_at`
            if complete_team_data.budget_duration is not None:
                from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time

                complete_team_data.budget_reset_at = get_budget_reset_time(
                    budget_duration=complete_team_data.budget_duration,
                )

            # If budget_limits is set, initialize reset_at for each window
            if complete_team_data.budget_limits:
                from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time

                initialized_windows: Final = []
                for window in complete_team_data.budget_limits:
                    w = window if isinstance(window, dict) else window.model_dump()
                    initialized_windows.append({**w, **get_budget_window_reset_fields(str(w["budget_duration"]))})
                complete_team_data.budget_limits = initialized_windows

            ## Add Team Member Budget Table
            members_with_roles: list[Member] = []
            if complete_team_data.members_with_roles is not None:
                members_with_roles = complete_team_data.members_with_roles
                complete_team_data.members_with_roles = []

            complete_team_data_dict: dict[str, object] = complete_team_data.model_dump(exclude_none=True)

            # Serialize router_settings to JSON (matching key creation pattern)
            router_settings_value: Final = data.router_settings
            router_settings_json: Final = (
                safe_dumps(router_settings_value) if router_settings_value is not None else safe_dumps({})
            )
            complete_team_data_dict["router_settings"] = router_settings_json

            if complete_team_data_dict.get("metadata") is not None:
                complete_team_data_dict["metadata"] = encrypt_callback_vars(complete_team_data_dict["metadata"])

            complete_team_data_dict = prisma_client.jsonify_team_object(db_data=complete_team_data_dict)
            team_creation_data: Final[Mapping[str, object]] = complete_team_data_dict

            if guaranteed_org is not None:
                await _recheck_org_guaranteed_throughput_locked(tx, guaranteed_org, data)
            team_row: Final = await tx.litellm_teamtable.create(
                data=team_creation_data,
                include=_INCLUDE_MODEL_TABLE,
            )
            affected_access_groups: Final = await reconcile_team_access_group_membership(tx, team_row.team_id)

        await invalidate_access_group_caches(affected_access_groups)
        created_member_budget_id: Final = (
            _team_metadata_value(data_json.get("metadata"), "team_member_budget_id") if created_member_budget else None
        )
        if isinstance(created_member_budget_id, str):
            await TeamMemberBudgetHandler.evict_default_budget_cache(
                budget_id=created_member_budget_id,
                user_api_key_cache=user_api_key_cache,
            )

        ## ADD TEAM ID TO USER TABLE ##
        team_member_add_request: Final = TeamMemberAddRequest(
            team_id=data.team_id,
            member=members_with_roles,
        )
        await _add_team_members_to_team(
            data=team_member_add_request,
            complete_team_data=team_row,
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
        )

        if is_audit_logging_enabled():
            created_team_snapshot: Final = complete_team_data.model_copy(
                update={"members_with_roles": list(team_row.members_with_roles)}
            )
            _updated_values = created_team_snapshot.json(exclude_none=True)

            _updated_values = json.dumps(_updated_values, default=str)

            asyncio.create_task(
                create_audit_log_for_update(
                    request_data=with_audit_actor(
                        LiteLLM_AuditLogs(
                            id=str(uuid.uuid4()),
                            updated_at=datetime.now(timezone.utc),
                            changed_by=get_audit_log_changed_by(
                                litellm_changed_by=litellm_changed_by,
                                user_api_key_dict=user_api_key_dict,
                                litellm_proxy_admin_name=litellm_proxy_admin_name,
                            ),
                            changed_by_api_key=user_api_key_dict.api_key,
                            table_name=LitellmTableNames.TEAM_TABLE_NAME,
                            object_id=data.team_id,
                            action="created",
                            updated_values=_updated_values,
                            before_value=None,
                        ),
                        user_api_key_dict,
                    )
                )
            )

        return team_without_secrets(team_row).model_dump()
    except Exception as e:
        raise handle_exception_on_proxy(e)


async def _create_team_update_audit_log(
    existing_team_row: _AuditableTeamRow,
    updated_kv: Mapping[str, object],
    team_id: str,
    litellm_changed_by: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> None:
    """
    Create an audit log entry for team update operations.

    Args:
        existing_team_row: The team row before the update
        updated_kv: Dictionary of updated key-value pairs
        team_id: The ID of the team being updated
        litellm_changed_by: Optional header indicating who made the change
        user_api_key_dict: User API key authentication details
        litellm_proxy_admin_name: Name of the proxy admin
    """
    from litellm.proxy.management_helpers.audit_logs import (
        create_audit_log_for_update,
        get_audit_log_changed_by,
    )

    _before_value = existing_team_row.json(exclude_none=True)
    _before_value = json.dumps(_before_value, default=str)
    _after_value: Final[str] = json.dumps(updated_kv, default=str)

    asyncio.create_task(
        create_audit_log_for_update(
            request_data=with_audit_actor(
                LiteLLM_AuditLogs(
                    id=str(uuid.uuid4()),
                    updated_at=datetime.now(timezone.utc),
                    changed_by=get_audit_log_changed_by(
                        litellm_changed_by=litellm_changed_by,
                        user_api_key_dict=user_api_key_dict,
                        litellm_proxy_admin_name=litellm_proxy_admin_name,
                    ),
                    changed_by_api_key=user_api_key_dict.api_key,
                    table_name=LitellmTableNames.TEAM_TABLE_NAME,
                    object_id=team_id,
                    action="updated",
                    updated_values=_after_value,
                    before_value=_before_value,
                ),
                user_api_key_dict,
            )
        )
    )


def _raise_on_unsendable_mixpanel_callback(metadata: Mapping[str, object] | None) -> None:
    error: Final = mixpanel_logging_metadata_error(metadata)
    if error is not None:
        raise HTTPException(status_code=400, detail={"error": error})


async def _update_model_table(
    data: UpdateTeamRequest,
    model_id: int | None,
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> int | None:
    """
    Upsert model table and return the model id
    """
    ## UPSERT MODEL TABLE
    _model_id = model_id
    if data.model_aliases is not None and isinstance(data.model_aliases, dict):
        litellm_modeltable: Final = LiteLLM_ModelTable(
            model_aliases=json.dumps(data.model_aliases),
            created_by=user_api_key_dict.user_id or litellm_proxy_admin_name,
            updated_by=user_api_key_dict.user_id or litellm_proxy_admin_name,
        )
        if model_id is None:
            model_dict = await _model_db(prisma_client).create(data={**litellm_modeltable.json(exclude_none=True)})
        else:
            model_dict = await _model_db(prisma_client).upsert(
                where={"id": model_id},
                data={
                    "update": {**litellm_modeltable.json(exclude_none=True)},
                    "create": {**litellm_modeltable.json(exclude_none=True)},
                },
            )

        _model_id = model_dict.id

    return _model_id


async def _auto_add_team_members_to_organization(
    team: LiteLLM_TeamTable,
    organization: LiteLLM_OrganizationTableWithMembers,
    prisma_client: PrismaClient,
) -> None:
    """
    When moving a team to an org, ensure all team members are also org members.

    For SSO/Entra setups without SCIM, users join teams automatically on login but
    are never explicitly added to organizations. This silently upserts missing members
    rather than blocking the team move.
    """
    org_member_ids: Final = {m.user_id for m in organization.members} if organization.members else set()
    for member in team.members_with_roles:
        if member.user_id is None:
            continue
        if member.user_id == SpecialProxyStrings.default_user_id.value:
            continue
        if member.user_id in org_member_ids:
            continue
        if organization.organization_id is None:
            continue
        try:
            await add_member_to_organization(
                member=OrgMember(
                    user_id=member.user_id,
                    role=LitellmUserRoles.INTERNAL_USER,
                ),
                organization_id=organization.organization_id,
                prisma_client=prisma_client,
            )
        except Exception as e:
            verbose_proxy_logger.debug(
                "_auto_add_team_members_to_organization: skipping user_id=%s - %s",
                member.user_id,
                e,
            )


class _OrganizationMemberIdentity(NamedTuple):
    user_id: str | None
    created_user: LiteLLM_UserTable | None = None


async def _ensure_organization_membership(
    member: Member,
    organization_id: str,
    scope: frozenset[str] | None,
    prisma_client: PrismaClient,
    attempts_left: int = 2,
) -> _OrganizationMemberIdentity:
    if member.user_id is None and member.user_email is not None:
        email: Final = member.user_email.strip()
        async with prisma_client.tx() as tx:
            await tx.query_raw(
                "SELECT 1 FROM pg_advisory_xact_lock(hashtext('org_team_email'), hashtext(lower($1)))", email
            )
            existing_id: Final = await existing_user_id_for_email(email, prisma_client, table=_user_tx_db(tx))
            if existing_id is None:
                defaults: Final = get_new_internal_user_defaults(user_id=str(uuid.uuid4()), user_email=email)
                user: Final = await _user_tx_db(tx).create(
                    data={
                        **prisma_client.jsonify_object(defaults),
                        "organization_memberships": {
                            "create": [
                                {
                                    "organization": {"connect": {"organization_id": organization_id}},
                                    "user_role": LitellmUserRoles.INTERNAL_USER.value,
                                }
                            ]
                        },
                    }
                )
                return _OrganizationMemberIdentity(user.user_id, LiteLLM_UserTable.model_validate(user.model_dump()))
        return await _ensure_organization_membership(
            member.model_copy(update={"user_id": existing_id}), organization_id, scope, prisma_client
        )

    try:
        await add_member_to_organization(
            member=OrgMember(user_id=member.user_id, role=LitellmUserRoles.INTERNAL_USER),
            organization_id=organization_id,
            prisma_client=prisma_client,
            caller_org_admin_scope=scope,
        )
    except ValueError:
        if member.user_id is None or attempts_left <= 1:
            raise
        return await _ensure_organization_membership(member, organization_id, scope, prisma_client, attempts_left - 1)
    return _OrganizationMemberIdentity(member.user_id)


def _names_nobody(member: Member) -> bool:
    identity: Final = member.user_email if member.user_id is None else member.user_id
    return not (identity or "").strip()


def _refuse_members_naming_nobody(members: Sequence[Member]) -> None:
    """Refuse a member with a blank user id, or with no user id and a blank email, before any lookup or write.

    Neither names a user, and the team write would still add one.
    """
    if any(_names_nobody(member) for member in members):
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    "A member's user_id cannot be blank, and a member with no user_id needs a user_email "
                    "that is not blank."
                )
            },
        )


async def _member_resolved_by_email(member: Member, prisma_client: PrismaClient) -> Member:
    if member.user_id is not None or member.user_email is None:
        return member.model_copy()
    email: Final = member.user_email.strip()
    return member.model_copy(
        update={"user_email": email, "user_id": await existing_user_id_for_email(email, prisma_client)}
    )


async def _members_resolved_by_email(members: Sequence[Member], prisma_client: PrismaClient) -> tuple[Member, ...]:
    """Copies of the members, where a member still named only by email gets that email trimmed and the user id the
    organization step matches.

    The earlier lookup matches the email as sent, so it misses a padded email of an existing user that the
    organization step would match, and that user would skip the checks made by user id. A member sent with a user
    id keeps its email as sent, since the trimmed one could belong to another user.
    """
    return tuple([await _member_resolved_by_email(member, prisma_client) for member in members])


async def _strict_new_team_request(
    data: NewTeamRequest, user_api_key_dict: UserAPIKeyAuth, prisma_client: PrismaClient
) -> NewTeamRequest:
    """The request with its listed members made members of the team's organization and resolved to user ids"""
    deprecated_list_members: Final = (
        *(Member(user_id=user_id, role="admin") for user_id in data.admins),
        *(Member(user_id=user_id, role="user") for user_id in data.members),
    )
    _refuse_members_naming_nobody((*data.members_with_roles, *deprecated_list_members))
    listed_members: Final = tuple(member.model_copy() for member in data.members_with_roles)
    for member in listed_members:
        await _validate_and_populate_member_user_info(member=member, prisma_client=prisma_client, literal_email=True)
    members: Final = await _members_resolved_by_email(listed_members, prisma_client)
    resolved, _ = await _enforce_strict_org_membership_for_team_add(
        organization_id=data.organization_id,
        members=(*members, *deprecated_list_members),
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
    )
    return data.model_copy(update={"members_with_roles": list(resolved[: len(members)])})


async def _enforce_strict_org_membership_for_team_add(
    organization_id: str | None,
    members: Sequence[Member],
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    current_member_ids: frozenset[str] = frozenset(),
) -> tuple[tuple[Member, ...], tuple[LiteLLM_UserTable, ...]]:
    """Create each member's missing organization membership before the team write, when strict membership is on.

    The organization membership goes first, so a later failure leaves an organization member with no team and
    never a team member outside the organization.
    """
    if organization_id is None or not strict_org_membership_enabled():
        return tuple(members), ()

    addable: Final = tuple(
        {
            (member.user_id, member.user_email): member
            for member in members
            if member.user_id != SpecialProxyStrings.default_user_id.value and member.user_id not in current_member_ids
        }.values()
    )
    if not addable:
        return tuple(members), ()

    scope: Final = await caller_org_admin_scope(user_api_key_dict, prisma_client)
    may_create: Final = scope is None or organization_id in scope

    member_user_ids: Final = frozenset(member.user_id for member in addable if member.user_id is not None)
    already_members: Final = frozenset(
        row.user_id
        for row in await find_many_in(
            OrganizationMembershipRepository(prisma_client, use_writer=True).table,
            "user_id",
            sorted(member_user_ids),
            where={"organization_id": organization_id},
        )
    )
    missing: Final = tuple(
        member for member in addable if member.user_id is None or member.user_id not in already_members
    )
    if not missing:
        return tuple(members), ()
    if not may_create:
        raise HTTPException(
            status_code=403,
            detail={
                "error": (
                    f"Cannot add user_id {missing[0].user_id or missing[0].user_email} to a team in organization "
                    f"{organization_id}. User is not a member of the organization."
                )
            },
        )
    if scope is not None:
        await refuse_members_of_unadministered_organizations(
            user_ids=tuple(member.user_id for member in missing if member.user_id is not None),
            organization_id=organization_id,
            caller_org_admin_scope=scope,
            prisma_client=prisma_client,
        )

    listed_emails: Final = tuple((member.user_email or "").strip().lower() for member in missing if member.user_email)
    if any(
        listed_emails.count((member.user_email or "").strip().lower()) > 1
        for member in missing
        if member.user_id is None
    ):
        raise HTTPException(
            status_code=400,
            detail={"error": "A new member is listed more than once by email. List each member once."},
        )

    identities: Final = {
        (member.user_id, member.user_email): await _ensure_organization_membership(
            member, organization_id, scope, prisma_client
        )
        for member in missing
    }
    resolved: Final = tuple(
        member.model_copy(update={"user_id": identities[(None, member.user_email)].user_id})
        if member.user_id is None and (None, member.user_email) in identities
        else member
        for member in members
    )
    created: Final = tuple(
        identity.created_user for identity in identities.values() if identity.created_user is not None
    )
    return resolved, created


async def fetch_and_validate_organization(
    organization_id: str,
    existing_team_row: _ModelDumpRow,
    llm_router: Router | None,
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth | None = None,
) -> "prisma_models.LiteLLM_OrganizationTable":
    """
    Fetch and validate an organization for team update operations.

    Args:
        organization_id: The organization ID to fetch
        existing_team_row: The existing team row being updated
        llm_router: The LLM router instance
        prisma_client: The Prisma database client

    Returns:
        The organization row from the database

    Raises:
        HTTPException: If llm_router is None, organization not found, or validation fails
    """
    if llm_router is None:
        raise HTTPException(status_code=500, detail={"error": CommonProxyErrors.no_llm_router.value})

    organization_row: Final = await _org_db(prisma_client).find_unique(
        where={"organization_id": organization_id},
        include={"litellm_budget_table": True, "members": True, "teams": True},
    )

    if organization_row is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Organization not found, passed organization_id={organization_id}"},
        )

    is_proxy_admin = user_api_key_dict is not None and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    organization: Final = LiteLLM_OrganizationTableWithMembers.model_validate(organization_row.model_dump())
    validate_team_org_change(
        team=LiteLLM_TeamTable.model_validate(existing_team_row.model_dump()),
        organization=organization,
        llm_router=llm_router,
        is_proxy_admin=is_proxy_admin,
    )

    # Under strict membership the team write adds them in its own transaction
    if is_proxy_admin and not strict_org_membership_enabled():
        await _auto_add_team_members_to_organization(
            team=LiteLLM_TeamTable.model_validate(existing_team_row.model_dump()),
            organization=organization,
            prisma_client=prisma_client,
        )

    return organization_row


def validate_team_org_change(
    team: LiteLLM_TeamTable,
    organization: LiteLLM_OrganizationTableWithMembers,
    llm_router: Router,
    is_proxy_admin: bool = False,
) -> bool:
    """
    Validate that a team can be moved to an organization.

    - The org must have access to the team's models
    - The team budget cannot be greater than the org max_budget
    - For non-proxy-admins: all team members must already be org members
    - The team's tpm/rpm limit must be less than the org's tpm/rpm limit

    Proxy admins bypass the membership check and instead trigger auto-add of
    missing members (handled by the caller). This supports SSO/Entra setups
    where org membership tables are empty but proxy admins still need to group
    teams under orgs for budget/model governance.
    """

    # If the team's organization is the same as the new organization, return True
    # Since no changes are being made
    if team.organization_id == organization.organization_id:
        return True

    # Check if the org has access to the team's models
    if len(organization.models) > 0:
        if SpecialModelNames.all_proxy_models.value in organization.models:
            pass
        elif team.models is None or len(team.models) == 0:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Cannot move team to organization. Team has access to all proxy models, but the organization does not."
                },
            )
        else:
            for model in team.models:
                can_org_access_model(
                    model=model,
                    org_object=organization,
                    llm_router=llm_router,
                )

    # Check if the team's budget is less than the org's max_budget
    if (
        team.max_budget is not None
        and organization.litellm_budget_table is not None
        and organization.litellm_budget_table.max_budget is not None
        and team.max_budget > organization.litellm_budget_table.max_budget
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"Cannot move team to organization. Team has max_budget {team.max_budget} that is greater than the organization's max_budget {organization.litellm_budget_table.max_budget}."
            },
        )

    # For non-proxy-admins, require all team members to already be org members.
    # This prevents a team admin from moving their team into an arbitrary org and
    # thereby injecting members into that org without org admin approval.
    if not is_proxy_admin:
        team_members: Final = [m.user_id for m in team.members_with_roles]
        org_members: Final = [m.user_id for m in organization.members] if organization.members else []
        not_in_org: Final = [
            m for m in team_members if m not in org_members and m != SpecialProxyStrings.default_user_id.value
        ]
        if len(not_in_org) > 0:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Cannot move team to organization. Team has user_id {not_in_org} that is not a member of the organization."
                },
            )

    # Check if the team's tpm/rpm limit is less than the org's tpm/rpm limit
    if (
        team.tpm_limit
        and organization.litellm_budget_table
        and organization.litellm_budget_table.tpm_limit
        and team.tpm_limit > organization.litellm_budget_table.tpm_limit
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"Cannot move team to organization. Team has tpm_limit {team.tpm_limit} that is greater than the organization's tpm_limit {organization.litellm_budget_table.tpm_limit}."
            },
        )
    if (
        team.rpm_limit
        and organization.litellm_budget_table
        and organization.litellm_budget_table.rpm_limit
        and team.rpm_limit > organization.litellm_budget_table.rpm_limit
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"Cannot move team to organization. Team has rpm_limit {team.rpm_limit} that is greater than the organization's rpm_limit {organization.litellm_budget_table.rpm_limit}."
            },
        )
    return True


def _member_user_ids(members_with_roles: Sequence[dict[str, object]]) -> tuple[str, ...]:
    """Extract the string ``user_id`` of each team member, dropping rows without one.

    ``members_with_roles`` is a Prisma-deserialized JSON column, so its ``user_id`` is typed
    ``object``; the ``isinstance`` narrows it to the ``str`` ``invalidate_team_member_spend_state`` needs.
    """
    return tuple(user_id for member in members_with_roles if isinstance((user_id := member.get("user_id")), str))


async def evict_created_membership_caches(
    user_ids: Iterable[str],
    team_id: str,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """Evict the ``get_team_membership`` negative-cache sentinel for members whose row was just created.

    A session-token request caches ``NO_TEAM_MEMBERSHIP_SENTINEL`` for a member with no
    ``LiteLLM_TeamMembership`` row. When a create path (``/team/member_add`` or the ``/team/update``
    budget backfill) later writes that row with a per-member budget, the stale sentinel keeps the
    member's budget unenforced until the membership cache TTL expires, so it must be evicted here.
    """
    await asyncio.gather(
        *(
            invalidate_team_member_spend_state(
                user_id=user_id,
                team_id=team_id,
                user_api_key_cache=user_api_key_cache,
            )
            for user_id in user_ids
        )
    )


_evict_created_membership_caches: Final = evict_created_membership_caches


@router.post("/team/update", tags=["team management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def update_team(
    data: UpdateTeamRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Use `/team/member_add` AND `/team/member/delete` to add/remove new team members

    You can now update team budget / rate limits via /team/update

    Parameters:
    - team_id: str - The team id of the user. Required param.
    - team_alias: Optional[str] - User defined team alias
    - team_member_permissions: Optional[List[str]] - A list of routes that non-admin team members can access. example: ["/key/generate", "/key/update", "/key/delete"]
    - metadata: Optional[dict] - Metadata for team, store information for team. Example metadata = {"team": "core-infra", "app": "app2", "email": "bob@example.com" }
    - tpm_limit: Optional[int] - The TPM (Tokens Per Minute) limit for this team - all keys with this team_id will have at max this TPM limit
    - rpm_limit: Optional[int] - The RPM (Requests Per Minute) limit for this team - all keys associated with this team_id will have at max this RPM limit
    - tpd_limit: Optional[int] - The TPD (Tokens Per Day) limit for this team. Batch submissions are charged against it instead of tpm_limit/rpm_limit
    - max_budget: Optional[float] - The maximum budget allocated to the team - all keys for this team_id will have at max this max_budget
    - soft_budget: Optional[float] - The soft budget threshold for the team. If max_budget is set (either in the request or existing), soft_budget must be strictly lower than max_budget. Can be set independently if max_budget is not set.
    - budget_duration: Optional[str] - The duration of the budget for the team. Doc [here](https://docs.litellm.ai/docs/proxy/team_budgets)
    - models: Optional[list] - A list of models associated with the team - all keys for this team_id will have at most, these models. If empty, assumes all models are allowed.
    - prompts: Optional[List[str]] - List of prompts that the team is allowed to use.
    - blocked: bool - Flag indicating if the team is blocked or not - will stop all calls from keys with this team_id.
    - tags: Optional[List[str]] - Tags for [tracking spend](https://litellm.vercel.app/docs/proxy/enterprise#tracking-spend-for-custom-tags) and/or doing [tag-based routing](https://litellm.vercel.app/docs/proxy/tag_routing).
    - organization_id: Optional[str] - The organization id of the team. Default is None. Create via `/organization/new`.
    - model_aliases: Optional[dict] - Model aliases for the team. [Docs](https://docs.litellm.ai/docs/proxy/team_based_routing#create-team-with-model-alias)
    - model_max_budget: Optional[dict] - Per-model max budget every key on the team inherits unless the key sets its own for that model, keyed by model name, `*` pattern, or model access group. Example: {"gpt-4o": {"max_budget": 10, "budget_duration": "1d"}}
    - guardrails: Optional[List[str]] - Guardrails for the team. [Docs](https://docs.litellm.ai/docs/proxy/guardrails)
    - policies: Optional[List[str]] - Policies for the team. [Docs](https://docs.litellm.ai/docs/proxy/guardrails/guardrail_policies)
    - disable_global_guardrails: Optional[bool] - Whether to disable global guardrails for the team. Proxy admin only.
    - require_trace_id: Optional[bool] - Reject LLM, MCP and agent requests from this team that carry no trace ID.
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - team-specific object permission. Example - {"vector_stores": ["vector_store_1", "vector_store_2"], "agents": ["agent_1", "agent_2"], "agent_access_groups": ["dev_group"]}. IF null or {} then no object permission.
    - team_member_budget: Optional[float] - The maximum budget allocated to an individual team member.
    - team_member_budget_duration: Optional[str] - The duration of the budget for the team member. Doc [here](https://docs.litellm.ai/docs/proxy/team_budgets)
    - team_member_rollover_max_budget: Optional[float] - Cap in USD for each member's base budget plus carried allowance. Requires a member reset period and must exceed the base member budget. Set to null to disable rollover on the team default.
    - team_member_model_max_budget: Optional[dict] - Per-model budgets shared by team members without an override.
    - team_member_rpm_limit: Optional[int] - The RPM (Requests Per Minute) limit for individual team members.
    - team_member_tpm_limit: Optional[int] - The TPM (Tokens Per Minute) limit for individual team members.
    - team_member_key_duration: Optional[str] - The duration for a team member's key. e.g. "1d", "1w", "1mo"
    - allowed_passthrough_routes: Optional[List[str]] - List of allowed pass through routes for the team.
    - denied_passthrough_routes: Optional[List[str]] - List of pass through routes the team's keys may not call, even if allowed. Applies together with each key's `denied_passthrough_routes`.
    - model_rpm_limit: Optional[Dict[str, int]] - The RPM (Requests Per Minute) limit per model for this team. Example: {"gpt-4": 100, "gpt-3.5-turbo": 200}
    - model_tpm_limit: Optional[Dict[str, int]] - The TPM (Tokens Per Minute) limit per model for this team. Example: {"gpt-4": 10000, "gpt-3.5-turbo": 20000}
    - model_tpm_limit_counts_cached_tokens: Optional[Dict[str, bool]] - Models whose cached input tokens count against this team's `model_tpm_limit`. Cached input tokens are left out by default. Set a model to true when the provider counts them against its own quota, as OpenAI does. Example: {"gpt-4": true}
    - default_estimated_output_tokens: Optional[int] - Expected output tokens reserved for TPM limiting when a request omits max_tokens, for keys on this team that do not set their own. Positive integer.
    - default_estimated_output_tokens_per_model: Optional[Dict[str, int]] - Per-model override of the above. Example: {"gpt-4": 4096, "gpt-3.5-turbo": 1024}
    - mcp_rpm_limit: Optional[Dict[str, int]] - Per-MCP-server RPM limit for this team, keyed by MCP server name (alias if set, else the configured name). Example: {"github": 100, "slack": 200}. Applied across all keys for this team.
    Example - update team TPM Limit
    - allowed_vector_store_indexes: Optional[List[dict]] - List of allowed vector store indexes for the key. Example - [{"index_name": "my-index", "index_permissions": ["write", "read"]}]. If specified, the key will only be able to use these specific vector store indexes. Only a proxy admin can set or change it. Create index, using `/v1/indexes` endpoint.
    - secret_manager_settings: Optional[dict] - Secret manager settings for the team. [Docs](https://docs.litellm.ai/docs/secret_managers/overview)
    - router_settings: Optional[UpdateRouterConfig] - team-specific router settings. Example - {"model_group_retry_policy": {"gpt-4": {"RateLimitErrorRetries": 5}}}. IF null or {} then no router settings.
    - access_group_ids: Optional[List[str]] - List of access group IDs to associate with the team. Access groups define which models the team can access. Example - ["access_group_1", "access_group_2"].
    - enforced_file_expires_after: Optional[dict] - Enforced file expiration policy for the team. Keys created under this team will inherit this policy for file uploads. Example - {"anchor": "created_at", "days": 30}.
    - enforced_batch_output_expires_after: Optional[dict] - Enforced batch output file expiration policy for the team. Keys created under this team will inherit this policy for batch output files. Example - {"anchor": "created_at", "days": 30}.
    - budget_limits: Optional[list] - List of concurrent budget windows for the team. Each window specifies a budget_limit, time_period, and optional budget_duration. Example - [{"budget_limit": 10.0, "time_period": "1d"}, {"budget_limit": 50.0, "time_period": "7d"}].
    - default_team_member_models: Optional[List[str]] - Default models assigned to new team members when they join this team. Must be a subset of the team's models.

    ```
    curl --location 'http://0.0.0.0:4000/team/update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data-raw '{
        "team_id": "8d916b1c-510d-4894-a334-1c16a93344f5",
        "tpm_limit": 100
    }'
    ```

    Example - Update Team `max_budget` budget
    ```
    curl --location 'http://0.0.0.0:4000/team/update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data-raw '{
        "team_id": "8d916b1c-510d-4894-a334-1c16a93344f5",
        "max_budget": 10
    }'
    ```
    """
    try:
        _raise_on_unsendable_mixpanel_callback(
            data.metadata  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
        )
        from litellm.proxy.management_helpers.audit_logs import is_audit_logging_enabled
        from litellm.proxy.proxy_server import (
            litellm_proxy_admin_name,
            llm_router,
            premium_user,
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        if data.team_id is None:
            raise HTTPException(status_code=400, detail={"error": "No team id passed in"})
        verbose_proxy_logger.debug("/team/update - %s", data)

        # Validate budget values are not negative
        if data.max_budget is not None and (not math.isfinite(data.max_budget) or data.max_budget < 0):
            raise HTTPException(
                status_code=400,
                detail={"error": f"max_budget must be a non-negative finite number. Received: {data.max_budget}"},
            )
        if data.team_member_budget is not None and (
            not math.isfinite(data.team_member_budget) or data.team_member_budget < 0
        ):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"team_member_budget must be a non-negative finite number. Received: {data.team_member_budget}"
                },
            )
        if data.soft_budget is not None and (not math.isfinite(data.soft_budget) or data.soft_budget < 0):
            raise HTTPException(
                status_code=400,
                detail={"error": f"soft_budget must be a non-negative finite number. Received: {data.soft_budget}"},
            )

        validate_budget_duration(data.budget_duration)
        validate_budget_duration(data.team_member_budget_duration)
        validate_team_model_max_budget(model_max_budget=data.model_max_budget, premium_user=premium_user)
        validate_team_model_max_budget(
            model_max_budget=data.team_member_model_max_budget,
            premium_user=premium_user,
        )

        existing_team_row = await _raw_team_db(
            TeamRepository(prisma_client, use_writer=strict_org_membership_enabled())
        ).find_unique(where={"team_id": data.team_id})

        if existing_team_row is None:
            # Non-proxy-admins get the same 403 as an access denial so /team/update
            # cannot be used to probe which team ids exist
            if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
                team_access_denied()
            raise HTTPException(
                status_code=404,
                detail={"error": f"Team not found, passed team_id={data.team_id}"},
            )

        existing_team: Final = LiteLLM_TeamTable.model_validate(existing_team_row.model_dump())
        access_role: Final = await get_team_access().strongest_role(user_api_key_dict, existing_team)
        if access_role is None:
            team_access_denied()
        data = team_request_with_stored_secrets(data, existing_team)  # rebind-ok: echoed masks read as stored values
        if access_role == "team_admin":
            permitted: Final = resolve_team_admin_editable_fields(
                _general_settings(), SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS
            )
            reads_member_defaults: Final = bool(permitted) and bool(data.model_fields_set & TEAM_MEMBER_DEFAULT_FIELDS)
            data = team_admin_request_or_raise(  # rebind-ok: resent values must not reach the derived writes below
                team_admin_edit_verdict(
                    data=data.model_copy(
                        update={
                            "metadata": keeping_lens_switch(
                                as_str_mapping(_MetadataOf.model_validate(data).metadata),
                                as_str_mapping(_MetadataOf.model_validate(existing_team).metadata),
                            )
                        }
                    )
                    if "metadata" in data.model_fields_set
                    else data,
                    existing=existing_team,
                    permitted=permitted,
                    member_defaults=(
                        await _stored_team_member_defaults(prisma_client, existing_team)
                        if reads_member_defaults
                        else None
                    ),
                    proxy_controlled_metadata_keys=PROXY_CONTROLLED_TEAM_METADATA_KEYS,
                    declared_metadata_keys=frozenset(field.key for field in TEAM_METADATA_SCHEMA_REGISTRY.get()),
                )
            )
        if adds_masked_secrets(data, existing_team):
            raise HTTPException(status_code=400, detail={"error": MASKED_SECRET_WITHOUT_STORED_VALUE})

        await validate_router_settings_weights(
            data.router_settings,
            team_id=data.team_id,
            prisma_client=prisma_client,
            llm_router=llm_router,
        )

        _existing_team_metadata: Final[object] = getattr(existing_team_row, "metadata", None)
        requested_metadata: Final = attribute_or_none(data, "metadata")
        if "metadata" in data.model_fields_set and semantic_cache_metadata_changed(
            requested_metadata, _existing_team_metadata
        ):
            validate_semantic_cache_metadata(requested_metadata, _existing_team_metadata)
        validate_required_customer_headers_metadata(
            _TEAM_METADATA_ADAPTER.validate_python(getattr(data, "metadata", None) or {})
        )
        enforce_output_token_estimates_are_admin_only(
            data=data,
            existing_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,
            user_api_key_dict=user_api_key_dict,
            entity="team",
        )
        enforce_batch_limits_are_admin_only(
            data=data,
            existing_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,
            user_api_key_dict=user_api_key_dict,
            entity="team",
        )
        stored_team_metadata: Final = (
            _TEAM_METADATA_ADAPTER.validate_python(_existing_team_metadata)
            if isinstance(_existing_team_metadata, dict)
            else None
        )
        await reject_batch_allocations_over_proxy_pools(
            requested_metadata=_TEAM_METADATA_ADAPTER.validate_python(requested_metadata or {})
            if "metadata" in data.model_fields_set
            else stored_team_metadata,
            stored_metadata=stored_team_metadata,
            owner="team",
            owner_id=data.team_id,
            db=prisma_client.writer_db,
        )
        enforce_vector_store_index_grants_are_admin_only(
            data=data,
            top_level_grants=data.allowed_vector_store_indexes,
            existing_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # stored metadata is a bare dict
            user_api_key_dict=user_api_key_dict,
            entity="team",
        )

        check_passthrough_routes_caller_permission(
            data,
            user_api_key_dict,
            entity="team",
            existing_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,
        )
        check_disable_global_guardrails_caller_permission(
            data.disable_global_guardrails,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            user_api_key_dict,
            entity="team",
            existing_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # existing_team_row.metadata is a bare dict
        )
        check_require_trace_id_caller_permission(
            data.require_trace_id,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            user_api_key_dict,
            metadata_sent="metadata" in data.model_fields_set,
            existing_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # existing_team_row.metadata is a bare dict
        )
        await validate_guardrail_names(
            data.guardrails,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            _existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # existing_team_row.metadata is a bare dict
            prisma_client,
            license_first=True,
        )

        _reject_invalid_team_budget_alert_emails(
            metadata=_as_object(getattr(data, "metadata", None))  # pyright: ignore[reportUnknownArgumentType]  # stored Prisma metadata is a bare dict
            if "metadata" in data.model_fields_set
            else _existing_team_metadata,
            stored_metadata=_existing_team_metadata if isinstance(_existing_team_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # existing_team_row.metadata is a bare dict
            max_budget=data.max_budget if "max_budget" in data.model_fields_set else existing_team_row.max_budget,
            stored_max_budget=existing_team_row.max_budget,
        )

        if data.soft_budget is not None:
            max_budget_to_check = data.max_budget if data.max_budget is not None else existing_team_row.max_budget
            if max_budget_to_check is not None:
                if data.soft_budget >= max_budget_to_check:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": f"soft_budget ({data.soft_budget}) must be strictly lower than max_budget ({max_budget_to_check})"
                        },
                    )

        if data.max_budget is not None:
            existing_soft_budget: Final[object] = _as_object(getattr(existing_team_row, "soft_budget", None))
            soft_budget_to_check: Final = data.soft_budget if data.soft_budget is not None else existing_soft_budget
            if soft_budget_to_check is not None and isinstance(soft_budget_to_check, (int, float)):
                if data.max_budget <= soft_budget_to_check:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": f"max_budget ({data.max_budget}) must be strictly greater than soft_budget ({soft_budget_to_check})"
                        },
                    )

        if data.organization_id is not None and len(data.organization_id) > 0:  # allow unsetting the organization_id
            # If the caller is relocating the team to a different org, they
            # must also be PROXY_ADMIN or an org-admin of the DESTINATION org.
            # the team access check above only covered the team's CURRENT org,
            # so without this gate an org-admin could hand their team to any
            # other org (or capture a team from another org they once
            # administered into a new destination).
            current_org_id: Final = getattr(existing_team_row, "organization_id", None)
            if (
                data.organization_id != current_org_id
                and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value
            ):
                # Is the caller org_admin of the destination org?
                caller_memberships: Final = (
                    await _org_membership_db(prisma_client).find_many(
                        where={
                            "user_id": user_api_key_dict.user_id,
                            "organization_id": data.organization_id,
                            "user_role": LitellmUserRoles.ORG_ADMIN.value,
                        }
                    )
                    if user_api_key_dict.user_id
                    else []
                )
                if not caller_memberships:
                    raise HTTPException(
                        status_code=403,
                        detail={
                            "error": (
                                "Relocating a team to a different organization "
                                "requires PROXY_ADMIN or org-admin of the "
                                "destination org."
                            )
                        },
                    )

            await fetch_and_validate_organization(
                organization_id=data.organization_id,
                existing_team_row=existing_team_row,
                llm_router=llm_router,
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
            )
        elif data.organization_id is not None and len(data.organization_id) == 0:
            # unsetting the organization_id
            data.organization_id = None

        # check org team limits - if updating team that belongs to an org
        org_id_to_check: Final[object] = _as_object(
            data.organization_id if data.organization_id is not None else existing_team_row.organization_id
        )
        org_table: Final = (
            await get_org_object(
                org_id=org_id_to_check,
                user_api_key_cache=user_api_key_cache,
                prisma_client=prisma_client,
                include_budget_table=True,
            )
            if isinstance(org_id_to_check, str) and prisma_client is not None
            else None
        )
        if org_table is not None:
            await _check_org_team_limits(
                org_table=org_table,
                data=data,
                prisma_client=prisma_client,
                llm_router=llm_router,
            )
        org_allocation: Final = (
            _OrgAllocation(org_table=org_table, data=data)
            if org_table is not None and _requests_guaranteed_throughput(data)
            else None
        )

        # A team admin grows its own team's spend ceiling only when granted raise_max_budget, and then
        # within the org limits _check_org_team_limits() enforced above. Org admins are governed by those alone.
        max_budget_guard: Final = (
            _check_team_budget_update_authority(
                data=data,
                user_api_key_dict=user_api_key_dict,
                existing_team_max_budget=existing_team_row.max_budget,
                existing_team_organization_id=existing_team_row.organization_id,
                may_raise=access_role == "team_admin" and team_admin_may_raise_max_budget(_general_settings()),
            )
            if org_id_to_check is None or access_role == "team_admin"
            else None
        )
        _check_team_model_budget_update_authority(
            data=data,
            user_api_key_dict=user_api_key_dict,
            existing_model_max_budget=existing_team_row.model_max_budget,
        )

        updated_kv = data.json(exclude_unset=True)
        if updated_kv.get("require_trace_id") is None:
            updated_kv.pop("require_trace_id", None)
        if "model_max_budget" in updated_kv and updated_kv["model_max_budget"] is None:
            updated_kv["model_max_budget"] = {}

        # Drop server-owned metadata keys from caller input so they can only
        # be written by the same code path that creates the underlying rows.
        if isinstance(metadata_update := updated_kv.get("metadata"), dict):
            TeamMemberBudgetHandler.strip_system_managed_metadata_keys(metadata_update)

        if "metadata" in updated_kv:
            raise_on_invalid_team_logging_shape(updated_kv.get("metadata"))
            stored_metadata: Final[Mapping[str, JsonValue] | None] = (
                {
                    key: value
                    for key, value in existing_team_row.metadata.items()
                    if key not in TeamMemberBudgetHandler.SYSTEM_MANAGED_METADATA_KEYS
                }
                if isinstance(existing_team_row.metadata, dict)
                else None
            )
            if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
                kept_metadata: Final = keeping_lens_switch(as_str_mapping(updated_kv.get("metadata")), stored_metadata)
                updated_kv.update(metadata=None if kept_metadata is None else dict(kept_metadata))
            await validate_team_metadata_if_configured(
                operation="update",
                metadata=updated_kv.get("metadata"),
                existing_metadata=stored_metadata,
                team_id=data.team_id,
                team_alias=data.team_alias if data.team_alias is not None else existing_team_row.team_alias,
                user_api_key_dict=user_api_key_dict,
            )

        # Check budget_duration and budget_reset_at
        _set_budget_reset_at(data, updated_kv, existing_team)

        _team_member_fields_in_request: Final = {
            field
            for field in [
                "team_member_budget",
                "team_member_rpm_limit",
                "team_member_tpm_limit",
                "team_member_budget_duration",
                "team_member_rollover_max_budget",
                "team_member_model_max_budget",
            ]
            if field in updated_kv
        }

        _writes_metadata_backed_field: Final = any(
            field in updated_kv
            for field in (
                *LiteLLM_ManagementEndpoint_MetadataFields,
                *LiteLLM_ManagementEndpoint_MetadataFields_Premium,
            )
        )
        if isinstance(existing_team_row.metadata, dict):
            if "metadata" not in updated_kv and (_team_member_fields_in_request or _writes_metadata_backed_field):
                updated_kv["metadata"] = copy.deepcopy(existing_team_row.metadata)
            elif isinstance(updated_kv.get("metadata"), dict):
                updated_kv["metadata"] = {
                    **updated_kv["metadata"],
                    **{
                        key: existing_team_row.metadata[key]
                        for key in TeamMemberBudgetHandler.SYSTEM_MANAGED_METADATA_KEYS
                        if key in existing_team_row.metadata
                    },
                }

        _current_member_budget_id: Final = (existing_team_row.metadata or {}).get("team_member_budget_id")
        if "team_member_budget_duration" in _team_member_fields_in_request:
            await TeamMemberBudgetHandler.move_members_to_team_reset_window(
                team_id=data.team_id,
                team_member_budget_id=_current_member_budget_id if isinstance(_current_member_budget_id, str) else None,
                budget_duration=data.team_member_budget_duration,
                prisma_client=prisma_client,
                rollover_patch={
                    "budget_duration": data.team_member_budget_duration,
                    **(
                        {"max_budget": data.team_member_budget}
                        if "team_member_budget" in _team_member_fields_in_request
                        else {}
                    ),
                    **(
                        {"rollover_max_budget": data.team_member_rollover_max_budget}
                        if "team_member_rollover_max_budget" in _team_member_fields_in_request
                        else {}
                    ),
                },
            )

        if _team_member_fields_in_request and TeamMemberBudgetHandler.should_create_budget(
            team_member_budget=data.team_member_budget,
            team_member_rpm_limit=data.team_member_rpm_limit,
            team_member_tpm_limit=data.team_member_tpm_limit,
            team_member_budget_duration=data.team_member_budget_duration,
            team_member_rollover_max_budget=data.team_member_rollover_max_budget,
            team_member_model_max_budget=data.team_member_model_max_budget,
        ):
            updated_kv = await TeamMemberBudgetHandler.upsert_team_member_budget_table(
                team_table=existing_team_row,
                user_api_key_dict=user_api_key_dict,
                updated_kv=updated_kv,
                team_member_budget=data.team_member_budget,
                team_member_rpm_limit=data.team_member_rpm_limit,
                team_member_tpm_limit=data.team_member_tpm_limit,
                team_member_budget_duration=data.team_member_budget_duration,
                team_member_rollover_max_budget=data.team_member_rollover_max_budget,
                team_member_model_max_budget=data.team_member_model_max_budget,
                user_api_key_cache=user_api_key_cache,
                explicitly_set_fields=_team_member_fields_in_request,
            )
            # Backfill team_memberships for members who joined before the
            # budget was configured — they won't have a membership row yet.
            _backfill_budget_id: Final = (updated_kv.get("metadata") or {}).get("team_member_budget_id")
            if _backfill_budget_id and existing_team_row.members_with_roles:
                await TeamMemberBudgetHandler.backfill_team_member_budget_entries(
                    team_id=data.team_id,
                    members_with_roles=existing_team_row.members_with_roles,
                    team_member_budget_id=_backfill_budget_id,
                    prisma_client=prisma_client,
                )
                await _evict_created_membership_caches(
                    user_ids=_member_user_ids(existing_team_row.members_with_roles),
                    team_id=data.team_id,
                    user_api_key_cache=user_api_key_cache,
                )
        elif _team_member_fields_in_request:
            updated_kv = await TeamMemberBudgetHandler.clear_team_member_budget_fields(
                team_table=existing_team_row,
                user_api_key_dict=user_api_key_dict,
                updated_kv=updated_kv,
                explicitly_set_fields=_team_member_fields_in_request,
                user_api_key_cache=user_api_key_cache,
            )
        else:
            TeamMemberBudgetHandler.clean_team_member_fields(updated_kv)

        if (
            _team_member_fields_in_request
            & {
                "team_member_rollover_max_budget",
                "team_member_budget",
                "team_member_budget_duration",
            }
            and existing_team_row.members_with_roles
        ):
            await _evict_created_membership_caches(
                user_ids=_member_user_ids(existing_team_row.members_with_roles),
                team_id=data.team_id,
                user_api_key_cache=user_api_key_cache,
            )

        # Check object permission
        if data.object_permission is not None:
            await enforce_all_proxy_mcp_servers_grant_is_admin_only(
                requested_mcp_servers=data.object_permission.mcp_servers,
                existing_object_permission_id=existing_team_row.object_permission_id,
                is_proxy_admin=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
                prisma_client=prisma_client,
            )
            updated_kv = await handle_update_object_permission(
                data_json=updated_kv,
                existing_team_row=existing_team_row,
                can_grant_apps=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
            )

        # update team metadata fields
        update_metadata_fields(updated_kv=updated_kv)

        if updated_kv.get("metadata") is not None:
            updated_kv["metadata"] = encrypt_callback_vars(updated_kv["metadata"])

        if "model_aliases" in updated_kv:
            updated_kv.pop("model_aliases")
            _model_id: Final = await _update_model_table(
                data=data,
                model_id=existing_team_row.model_id,
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
                litellm_proxy_admin_name=litellm_proxy_admin_name,
            )
            if _model_id is not None:
                updated_kv["model_id"] = _model_id

        # Serialize router_settings to JSON if present (matching key update pattern)
        if "router_settings" in updated_kv and updated_kv["router_settings"] is not None:
            updated_kv["router_settings"] = safe_dumps(updated_kv["router_settings"])

        updated_kv = prisma_client.jsonify_team_object(db_data=updated_kv)
        team_update_data: Final[Mapping[str, object]] = updated_kv
        team_row: Final = await _write_team_update(
            prisma_client,
            data.team_id,
            team_update_data,
            max_budget_guard,
            existing_team.budget_limits,
            org_allocation,
            _strict_organization_update(data, existing_team, user_api_key_dict),
        )

        if team_row is None or team_row.team_id is None:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Team doesn't exist. Got={team_row}"},
            )

        verbose_proxy_logger.info("Successfully updated team - %s, info", team_row.team_id)
        await sync_team_access_group_membership(prisma_client=prisma_client, team_id=team_row.team_id)
        await invalidate_cached_object_permissions(
            object_permission_ids=(existing_team.object_permission_id, team_row.object_permission_id),
            user_api_key_cache=user_api_key_cache,
        )
        await refresh_cached_team(
            team_row=team_row,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if existing_team.team_alias and existing_team.team_alias != team_row.team_alias:
            await evict_and_broadcast(
                cache_keys=(AuthObject.team_alias(existing_team.team_alias).key,),
                user_api_key_cache=user_api_key_cache,
            )

        if is_audit_logging_enabled():
            await _create_team_update_audit_log(
                existing_team_row=existing_team_row,
                updated_kv=updated_kv,
                team_id=data.team_id,
                litellm_changed_by=litellm_changed_by,
                user_api_key_dict=user_api_key_dict,
                litellm_proxy_admin_name=litellm_proxy_admin_name,
            )

        return {"team_id": team_row.team_id, "data": team_without_secrets(team_row)}
    except Exception as e:
        raise handle_exception_on_proxy(e)


@router.patch(
    "/team/{team_id}",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=LiteLLM_TeamTable,
)
async def patch_team(
    team_id: str,
    data: PatchTeamRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    litellm_changed_by: Annotated[
        str | None,
        Header(
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
        ),
    ] = None,
):
    """
    Partially update a team using RFC 7386 JSON Merge Patch semantics.

    `team_id` is taken from the path; a `team_id` in the body is accepted only when it
    matches. `metadata` is merged with the team's stored metadata rather than replacing
    it: an omitted key is preserved, `key: null` deletes it, and any other value
    overwrites (recursing into nested objects). Every other field behaves exactly like
    `POST /team/update` (omitted preserves, a value overwrites). Returns the full
    updated team.

    ```
    curl --location --request PATCH 'http://0.0.0.0:4000/team/8d916b1c-510d-4894-a334-1c16a93344f5' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data-raw '{
        "metadata": {"cost_center": "1234", "deprecated_key": null}
    }'
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        if data.team_id is not None and data.team_id != team_id:
            raise HTTPException(
                status_code=400,
                detail={"error": f"team_id in body ({data.team_id}) does not match team_id in path ({team_id})"},
            )

        patch_fields: Final = data.model_dump(exclude_unset=True, exclude={"team_id"})

        if "metadata" in patch_fields:
            existing_team_row: Final = await _team_db(prisma_client).find_unique(where={"team_id": team_id})
            if existing_team_row is None:
                raise HTTPException(
                    status_code=404,
                    detail={"error": f"Team not found, passed team_id={team_id}"},
                )
            existing_metadata = existing_team_row.metadata if isinstance(existing_team_row.metadata, dict) else {}
            patch_fields["metadata"] = apply_json_merge_patch(existing_metadata, subscript(patch_fields, "metadata"))

        update_request: Final = UpdateTeamRequest.model_validate({"team_id": team_id, **patch_fields})

        result: Final = await update_team(
            data=update_request,
            http_request=http_request,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )
        return result["data"]
    except Exception as e:  # noqa: BLE001  # normalize every failure to the proxy exception contract
        raise handle_exception_on_proxy(e)


def _set_budget_reset_at(
    data: UpdateTeamRequest, updated_kv: dict[str, object], existing_team: LiteLLM_TeamTable
) -> None:
    """Set budget_reset_at in updated_kv if budget_duration is provided."""
    if data.budget_duration is not None and not keeps_budget_reset(
        data.budget_duration, existing_team.budget_duration, existing_team.budget_reset_at
    ):
        updated_kv["budget_reset_at"] = get_budget_reset_time(budget_duration=data.budget_duration)
    elif "budget_duration" in updated_kv and updated_kv["budget_duration"] is None:
        updated_kv["budget_reset_at"] = None

    if data.budget_limits is not None and len(data.budget_limits) > 0:
        updated_kv["budget_limits"] = budget_windows_json(data.budget_limits, existing_team.budget_limits)


async def handle_update_object_permission(
    data_json: dict[str, object], existing_team_row: _ObjectPermissionRow, can_grant_apps: bool = False
) -> dict[str, object]:
    """
    Handle the update of object permission for a team.

    - IF there's no object_permission_id, then create a new entry in LiteLLM_ObjectPermissionTable
    - IF there's an object_permission_id, then update the entry in LiteLLM_ObjectPermissionTable
    """
    from litellm.proxy.proxy_server import prisma_client

    # Use the common helper to handle the object permission update
    object_permission_id: Final = await handle_update_object_permission_common(
        data_json=data_json,
        existing_object_permission_id=existing_team_row.object_permission_id,
        prisma_client=prisma_client,
        can_grant_apps=can_grant_apps,
    )

    # Add the object_permission_id to data_json if one was created/updated
    if object_permission_id is not None:
        data_json["object_permission_id"] = object_permission_id
        verbose_proxy_logger.debug("updated object_permission_id: %s", object_permission_id)

    return data_json


def _check_team_member_admin_add(
    member: Member | list[Member],
    premium_user: bool,
):
    if isinstance(member, Member) and member.role == "admin":
        if premium_user is not True:
            raise ValueError(f"Assigning team admins is a premium feature. {CommonProxyErrors.not_premium_user.value}")
    elif isinstance(member, list):
        for m in member:
            if m.role == "admin":
                if premium_user is not True:
                    raise ValueError(
                        f"Assigning team admins is a premium feature. Got={m}. {CommonProxyErrors.not_premium_user.value}. "
                    )


def team_call_validation_checks(
    prisma_client: PrismaClient | None,
    data: TeamMemberAddRequest,
    premium_user: bool,
):
    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if data.team_id is None:
        raise HTTPException(status_code=400, detail={"error": "No team id passed in"})

    if data.member is None:
        raise HTTPException(status_code=400, detail={"error": "No member/members passed in"})

    try:
        _check_team_member_admin_add(
            member=data.member,
            premium_user=premium_user,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


def team_member_add_duplication_check(
    data: TeamMemberAddRequest,
    existing_team_row: LiteLLM_TeamTable,
):
    """
    Check if a member already exists in the team.
    This check is done BEFORE we create/fetch the user, so it only prevents
    obvious duplicates where both user_id and user_email match exactly.
    """

    invalid_team_members: Final[list[Member]] = []

    def _check_member_duplication(member: Member):
        if member.user_id is not None:
            for existing_member in existing_team_row.members_with_roles:
                if existing_member.user_id == member.user_id:
                    invalid_team_members.append(member)

        # Check by user_email if provided
        if member.user_email is not None:
            for existing_member in existing_team_row.members_with_roles:
                if existing_member.user_email == member.user_email:
                    invalid_team_members.append(member)

    # First, populate the invalid_team_members list by checking for duplicates
    if isinstance(data.member, Member):
        _check_member_duplication(data.member)
    elif isinstance(data.member, list):
        for m in data.member:
            _check_member_duplication(m)

    # Then check the populated list and raise exceptions if needed
    if isinstance(data.member, list) and len(invalid_team_members) == len(data.member):
        raise ProxyException(
            message=f"All users are already in team. Existing members={existing_team_row.members_with_roles}",
            type=ProxyErrorTypes.team_member_already_in_team,
            param="member",
            code="400",
        )
    elif isinstance(data.member, Member) and len(invalid_team_members) == 1:
        raise ProxyException(
            message=f"User already in team. Member: user_id={data.member.user_id}, user_email={data.member.user_email}. Existing members={existing_team_row.members_with_roles}",
            type=ProxyErrorTypes.team_member_already_in_team,
            param="member",
            code="400",
        )
    elif len(invalid_team_members) > 0:
        verbose_proxy_logger.info(
            "Some users are already in team. Existing members=%s. Duplicate members=%s",
            existing_team_row.members_with_roles,
            invalid_team_members,
        )


async def _validate_team_member_add_permissions(
    user_api_key_dict: UserAPIKeyAuth,
    complete_team_data: LiteLLM_TeamTable,
    data: TeamMemberAddRequest,
) -> None:
    """Validate if user has permission to add members to the team.

    Standard users can self-join an *available team*, but the bypass
    must not be allowed to escalate them to ``role=admin`` or to add
    other users into the team.  When access is granted via the
    available-team bypass we therefore enforce that every member in
    the request matches the caller's own ``user_id`` and is being
    added with ``role="user"``.
    """
    if await get_team_access().allows(user_api_key_dict, complete_team_data, TEAM_OR_ORG_ADMIN):
        return

    if not _is_available_team(
        team_id=complete_team_data.team_id,
        user_api_key_dict=user_api_key_dict,
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Call not allowed. User not proxy admin OR team admin. route={}, team_id={}".format(
                    "/team/member_add",
                    complete_team_data.team_id,
                )
            },
        )

    # Available-team self-join grants only the ability to join; per-member
    # budget and model controls stay admin-only.  Reject them here so a
    # self-joining non-admin cannot set their own cap, reset window, or model
    # scope via the bypass.
    if data.max_budget_in_team is not None or data.budget_duration is not None or data.allowed_models is not None:
        raise HTTPException(
            status_code=403,
            detail={
                "error": (
                    "Available-team self-join cannot set per-member budget or "
                    "model controls (max_budget_in_team, budget_duration, "
                    "allowed_models); these are admin-only."
                )
            },
        )

    # Available-team self-join: caller may add only themselves, only as a
    # standard user.  Enforce that here so the bypass cannot be used as a
    # privilege-escalation or cross-user-injection primitive.
    members: Final = data.member if isinstance(data.member, list) else [data.member]
    caller_user_id: Final = getattr(user_api_key_dict, "user_id", None)
    for member in members:
        if getattr(member, "role", "user") != "user":
            raise HTTPException(
                status_code=403,
                detail={
                    "error": (
                        "Available-team self-join cannot assign 'admin' role. "
                        "Only proxy/team/org admins can add admins to a team."
                    )
                },
            )
        member_user_id = getattr(member, "user_id", None)
        if not caller_user_id or not member_user_id or member_user_id != caller_user_id:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": (
                        "Available-team self-join can only add the caller "
                        "(user_id must match the authenticated user's user_id)."
                    )
                },
            )


async def _process_team_members(
    data: TeamMemberAddRequest,
    complete_team_data: LiteLLM_TeamTable,
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
    tx: MemberWriteTx | None = None,
) -> tuple[list[LiteLLM_UserTable], list[LiteLLM_TeamMembership]]:
    """Process and add new team members.

    ``tx`` is the caller's open transaction, when it has one, so the member writes run on the
    connection it already holds instead of checking out a second one.
    """
    updated_users: Final[list[LiteLLM_UserTable]] = []
    updated_team_memberships: Final[list[LiteLLM_TeamMembership]] = []

    default_team_budget_id: Final = (
        complete_team_data.metadata.get("team_member_budget_id") if complete_team_data.metadata is not None else None
    )

    # Resolve allowed_models: explicit request value, or fall back to team's default_team_member_models
    member_allowed_models = data.allowed_models
    team_default_member_models: Final = complete_team_data.default_team_member_models
    if member_allowed_models is None and team_default_member_models:
        member_allowed_models = team_default_member_models

    requested_members: Final[Sequence[Member]] = (
        (data.member,) if isinstance(data.member, Member) else tuple(data.member)
    )
    for m in requested_members:
        if _member_already_in_team(m, complete_team_data):
            continue
        try:
            updated_user, updated_tm = await add_new_member(
                new_member=m,
                max_budget_in_team=data.max_budget_in_team,
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
                litellm_proxy_admin_name=litellm_proxy_admin_name,
                team_id=data.team_id,
                default_team_budget_id=default_team_budget_id,
                allowed_models=member_allowed_models,
                budget_duration=data.budget_duration,
                tx=tx,
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail={"error": f"Unable to add user - {m}, to team - {data.team_id}, for reason - {e}"},
            )
        updated_users.append(updated_user)
        if updated_tm is not None:
            updated_team_memberships.append(updated_tm)

    return updated_users, updated_team_memberships


def _resolve_member_identity(member: Member, updated_users: Sequence[LiteLLM_UserTable]) -> Member:
    """Return ``member`` with whichever of ``user_id`` / ``user_email`` the caller left out filled in.

    The roster entry is a snapshot, so whatever is missing here is missing for good.
    Resolution runs both ways off the user rows the add just touched: added by email
    -> stamp the user_id, added by user_id -> stamp the email. A value the caller
    supplied is never overwritten.
    """
    resolved_user_id: Final = member.user_id or next(
        (
            user.user_id
            for user in updated_users
            if member.user_email is not None and user.user_email == member.user_email
        ),
        None,
    )
    resolved_user_email: Final = member.user_email or next(
        (
            user.user_email
            for user in updated_users
            if resolved_user_id is not None and user.user_id == resolved_user_id and user.user_email is not None
        ),
        None,
    )
    return member.model_copy(
        update={
            "user_id": resolved_user_id,
            "user_email": resolved_user_email,
        }
    )


def _member_already_in_team(member: Member, complete_team_data: LiteLLM_TeamTable) -> bool:
    return any(
        (member.user_id is not None and existing_member.user_id == member.user_id)
        or (member.user_email is not None and existing_member.user_email == member.user_email)
        for existing_member in complete_team_data.members_with_roles
    )


async def _update_team_members_list(
    data: TeamMemberAddRequest,
    complete_team_data: LiteLLM_TeamTable,
    updated_users: list[LiteLLM_UserTable],
) -> None:
    """Update the team's members_with_roles list."""
    requested_members: Final[Sequence[Member]] = (
        (data.member,) if isinstance(data.member, Member) else tuple(data.member)
    )
    resolved_members: Final = tuple(_resolve_member_identity(m, updated_users) for m in requested_members)

    # extend() consumes the generator as it appends, so a member already added by this
    # same call is seen by the next _member_already_in_team check - the batch dedupes
    # against itself exactly as the append-one-at-a-time loop this replaced did.
    complete_team_data.members_with_roles.extend(
        m for m in resolved_members if not _member_already_in_team(m, complete_team_data)
    )


def _user_tx_db(tx: "Prisma") -> "TableActions[prisma_models.LiteLLM_UserTable]":
    return tx.litellm_usertable  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


async def _lock_requested_member_rows(tx: "Prisma", members: Sequence[Member]) -> None:
    emails_only: Final = tuple(m.user_email for m in members if m.user_id is None and m.user_email is not None)
    matched: Final = await find_many_in(_user_tx_db(tx), "user_email", emails_only)
    named: Final = (m.user_id for m in members if m.user_id is not None)
    user_ids: Final = sorted({*named, *(row.user_id for row in matched)})
    await tx.query_raw(USER_IDS_ADVISORY_LOCK_SQL, user_ids)
    await tx.query_raw(USER_ROWS_LOCK_SQL, user_ids)


async def _add_team_members_to_team(
    data: TeamMemberAddRequest,
    complete_team_data: LiteLLM_TeamTable,
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> tuple["prisma_models.LiteLLM_TeamTable", list[LiteLLM_UserTable], list[LiteLLM_TeamMembership]]:
    """Add team members to the team, under the team's advisory lock.

    The lock (``TEAM_ADVISORY_LOCK_SQL``, keyed on the team id) is taken first, and the
    team is re-read under it before any write, so a delete that already committed is
    visible here before this call writes anything: the user and membership writes only
    happen once the re-read proves the team is still live. /team/delete takes the same
    lock around its own sweep-and-delete, so the two can never interleave; whichever
    acquires the lock first runs to completion before the other's re-read can proceed.

    Every existing user row the request names is locked through ``USER_ROWS_LOCK_SQL`` before
    the first member write, so a list of members never waits on a SCIM group push in a cycle.
    The user ids are locked through ``USER_IDS_ADVISORY_LOCK_SQL`` before that, so a row this
    call is about to create is covered too and two adds creating the same user cannot deadlock.

    The user and membership writes run on this transaction too, not on a second
    connection from the pool: a lock waiter that needs a connection it hasn't got yet is
    a waiter that can deadlock the pool, since enough concurrent adds for one team would
    hold every connection waiting on the lock while the holder waits for a free one.
    """
    gone_detail: Final[_ErrorDetail] = {"error": f"Team={data.team_id} was deleted while this member add was running"}
    async with prisma_client.tx() as tx:
        await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, data.team_id)

        locked_members: Final = await TeamRepository(prisma_client).get_members_with_roles_locked(tx, data.team_id)
        if locked_members is None:
            raise HTTPException(status_code=404, detail=gone_detail)
        await refuse_add_to_a_moved_team(tx, prisma_client, data.team_id, complete_team_data.organization_id)
        complete_team_data.members_with_roles = locked_members
        await _lock_requested_member_rows(tx, (data.member,) if isinstance(data.member, Member) else data.member)

        updated_users, updated_team_memberships = await _process_team_members(
            data=data,
            complete_team_data=complete_team_data,
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
            tx=tx,
        )

        await _update_team_members_list(
            data=data,
            complete_team_data=complete_team_data,
            updated_users=updated_users,
        )

        _db_team_members: Final = [m.model_dump() for m in complete_team_data.members_with_roles]
        updated_team: Final = await _team_tx_db(tx).update(
            where={"team_id": data.team_id},
            data={"members_with_roles": json.dumps(_db_team_members)},
        )
        if updated_team is None:
            raise HTTPException(status_code=404, detail=gone_detail)

    return updated_team, updated_users, updated_team_memberships


async def _update_team_member_role(
    tx: "Prisma",
    prisma_client: PrismaClient,
    team_id: str,
    user_id: str,
    role: Literal["admin", "user"],
    user_email: str | None,
) -> tuple[tuple[Member, ...], tuple[Member, ...]]:
    """Rewrite one member's role from the roster read under the team lock; returns (before, after)."""
    await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)

    locked_members: Final = await TeamRepository(prisma_client).get_members_with_roles_locked(tx, team_id)
    if locked_members is None:
        raise HTTPException(status_code=404, detail={"error": f"Team id={team_id} does not exist in db"})

    before: Final = tuple(locked_members)
    if all(member.user_id != user_id for member in before):
        raise HTTPException(status_code=404, detail={"error": f"User {user_id} is not a member of team {team_id}"})

    after: Final = tuple(
        Member(user_id=member.user_id, role=role, user_email=user_email or member.user_email)
        if member.user_id == user_id
        else member
        for member in before
    )
    await _team_tx_db(tx).update(
        where={"team_id": team_id},
        data={"members_with_roles": json.dumps([m.model_dump() for m in after])},
    )
    return before, after


def emit_team_members_metric(team: LiteLLM_TeamTable) -> None:
    """Update the Prometheus team members gauge after a membership change.

    No-ops when the Prometheus callback is not registered, and never lets a
    metric failure break the team add/delete request.
    """
    prometheus_logger: Final = PrometheusLogger.get_instance()
    if prometheus_logger is None:
        return
    try:
        prometheus_logger.set_team_members_metric(team)
    except Exception as e:
        verbose_proxy_logger.debug("Prometheus: failed to emit team members metric: %s", str(e))


_emit_team_members_metric: Final = emit_team_members_metric


async def _resolve_existing_member_user_ids(
    members: Sequence[Member],
    prisma_client: PrismaClient,
) -> frozenset[str]:
    """Return the caller-supplied user_ids that already have a user row.

    Resolved with a single query so the number of members in the request does
    not translate into that many concurrent connections.
    """
    requested_user_ids: Final = frozenset(member.user_id for member in members if member.user_id is not None)
    if not requested_user_ids:
        return frozenset()

    found: Final = await _user_id_rows_db(UserRepository(prisma_client)).find_many(
        where={"user_id": {"in": sorted(requested_user_ids)}}
    )
    return frozenset(user.user_id for user in found or () if user.user_id is not None)


def _pre_existing_user_ids(
    members: Sequence[Member],
    caller_supplied_user_ids: frozenset[str],
    existing_user_ids: frozenset[str],
) -> frozenset[str]:
    """Return the user_ids that already had a user row before this request.

    Combines the caller-supplied ids that resolved to a user with the ids
    ``_validate_and_populate_member_user_info`` filled in, which it only does
    from a matched user row. Deriving it that way keeps this in step with the
    email matching that resolution performs, rather than repeating it here.
    """
    populated_user_ids: Final = frozenset(
        member.user_id
        for member in members
        if member.user_id is not None and member.user_id not in caller_supplied_user_ids
    )
    return existing_user_ids | populated_user_ids


_MAX_REPORTED_UNKNOWN_USER_IDS: Final = 10


def _validate_member_user_id_provisioning(
    members: Sequence[Member],
    existing_user_ids: frozenset[str],
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """Restrict adding a caller-chosen user_id that has no user row yet to proxy admins.

    Team and org admins keep the ability to add users that already exist and to
    invite new ones by user_email, where the user_id is allocated server-side.
    """
    if user_api_key_dict.user_role in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN.value,
    ):
        return

    unknown_user_ids: Final = tuple(
        member.user_id for member in members if member.user_id is not None and member.user_id not in existing_user_ids
    )
    if not unknown_user_ids:
        return

    listed: Final = ", ".join(unknown_user_ids[:_MAX_REPORTED_UNKNOWN_USER_IDS])
    remaining: Final = len(unknown_user_ids) - _MAX_REPORTED_UNKNOWN_USER_IDS
    raise HTTPException(
        status_code=403,
        detail={
            "error": (
                "Only proxy admins can add a user_id that does not exist yet: {}{}. "
                "Add the member by user_email to invite a new user, or ask a proxy admin "
                "to create the user first.".format(listed, f" and {remaining} more" if remaining > 0 else "")
            )
        },
    )


def _members_audit_value(team_alias: str | None, members: Sequence[Member]) -> str:
    """Serialize a team's member list for an audit-log value.

    The audit-log columns hold a JSON object, so the member list is nested
    under a key rather than serialized as a top-level array.
    """
    return safe_dumps(
        {
            "team_alias": team_alias,
            "members_with_roles": tuple(member.model_dump() for member in members),
        }
    )


def _schedule_team_membership_audit_log(
    team_id: str,
    team_alias: str | None,
    before_members: Sequence[Member],
    after_members: Sequence[Member],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> None:
    from litellm.proxy.management_helpers.audit_logs import (
        create_object_audit_log,
        is_audit_logging_enabled,
    )

    if not is_audit_logging_enabled() or tuple(before_members) == tuple(after_members):
        return

    asyncio.create_task(
        create_object_audit_log(
            object_id=team_id,
            action="updated",
            litellm_changed_by=None,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
            table_name=LitellmTableNames.TEAM_TABLE_NAME,
            before_value=_members_audit_value(team_alias, before_members),
            after_value=_members_audit_value(team_alias, after_members),
        )
    )


def schedule_team_member_add_audit_logs(
    team_id: str,
    team_alias: str | None,
    updated_users: Sequence[LiteLLM_UserTable],
    existing_user_ids: frozenset[str],
    before_members: Sequence[Member],
    after_members: Sequence[Member],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
) -> None:
    """Record the membership change, and any user row it created, in the audit log."""
    from litellm.proxy.management_helpers.audit_logs import (
        create_object_audit_log,
        is_audit_logging_enabled,
    )

    if not is_audit_logging_enabled():
        return

    for user in updated_users:
        if user.user_id in existing_user_ids:
            continue
        asyncio.create_task(
            create_object_audit_log(
                object_id=user.user_id,
                action="created",
                litellm_changed_by=None,
                user_api_key_dict=user_api_key_dict,
                litellm_proxy_admin_name=litellm_proxy_admin_name,
                table_name=LitellmTableNames.USER_TABLE_NAME,
                before_value=None,
                after_value=safe_dumps(user.model_dump(exclude_none=True)),
            )
        )

    _schedule_team_membership_audit_log(
        team_id=team_id,
        team_alias=team_alias,
        before_members=before_members,
        after_members=after_members,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )


_schedule_team_member_add_audit_logs: Final = schedule_team_member_add_audit_logs


async def _validate_and_populate_member_user_info(
    member: Member,
    prisma_client: PrismaClient,
    *,
    literal_email: bool = False,
) -> Member:
    """
    Validate and populate user_email/user_id for a member.

    Logic:
    1. If both user_email and user_id are provided, verify they belong to the same user (use user_email as source of truth)
    2. If only user_email is provided, populate user_id from DB
    3. If only user_id is provided, populate user_email from DB (if user exists)
    4. If only user_id is provided and doesn't exist, allow it to pass with user_email as None (will be upserted later)
    5. If user_email and user_id mismatch, throw error

    Returns a Member with user_email and user_id populated (user_email may be None if only user_id provided and user doesn't exist).
    """
    if member.user_email is None and member.user_id is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "Either user_id or user_email must be provided"},
        )

    # Case 1: Both user_email and user_id provided - verify they match
    if member.user_email is not None and member.user_id is not None:
        # Use user_email as source of truth
        # Check for multiple users with same email first
        users_by_email = await prisma_client.get_data(
            key_val={"user_email": member.user_email},
            table_name="user",
            query_type="find_all",
        )

        if users_by_email is None or (isinstance(users_by_email, list) and len(users_by_email) == 0):
            # User doesn't exist yet - this is fine, will be created later
            return member

        if isinstance(users_by_email, list) and len(users_by_email) > 1:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Multiple users found with email '{member.user_email}'. Please use 'user_id' instead."
                },
            )

        # Get the single user
        user_by_email = users_by_email[0]

        # Verify the user_id matches
        if user_by_email.user_id != member.user_id:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"user_email '{member.user_email}' and user_id '{member.user_id}' do not belong to the same user."
                },
            )

        # Both match, return as is
        return member

    # Case 2: Only user_email provided - populate user_id from DB
    if member.user_email is not None and member.user_id is None:
        email: Final = escape_ilike(member.user_email) if literal_email else member.user_email
        user_by_email = await _user_db(prisma_client).find_first(
            where={"user_email": {"equals": email, "mode": "insensitive"}}
        )

        if user_by_email is None:
            # User doesn't exist yet - this is fine, will be created later
            return member

        # Check for multiple users with same email
        users_by_email = await prisma_client.get_data(
            key_val={"user_email": member.user_email},
            table_name="user",
            query_type="find_all",
        )

        if users_by_email and isinstance(users_by_email, list) and len(users_by_email) > 1:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Multiple users found with email '{member.user_email}'. Please use 'user_id' instead."
                },
            )

        # Populate user_id
        member.user_id = user_by_email.user_id
        return member

    # Case 3: Only user_id provided - populate user_email from DB if user exists
    if member.user_id is not None and member.user_email is None:
        user_by_id: Final = await _user_db(prisma_client).find_unique(where={"user_id": member.user_id})

        if user_by_id is None:
            # User doesn't exist yet - allow it to pass with user_email as None
            # Will be upserted later with just user_id and null email
            return member

        # Populate user_email
        member.user_email = user_by_id.user_email
        return member

    return member


@router.post(
    "/team/member_add",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=TeamAddMemberResponse,
)
@management_endpoint_wrapper
async def team_member_add(
    data: TeamMemberAddRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Add new members (either via user_email or user_id) to a team

    If user doesn't exist, new user row will also be added to User Table

    Only proxy_admin or admin of team, allowed to access this endpoint.
    ```

    curl -X POST 'http://0.0.0.0:4000/team/member_add' \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -H 'Content-Type: application/json' \
    -d '{"team_id": "45e3e396-ee08-4a61-a88e-16b3ce7e0849", "member": {"role": "user", "user_id": "alice@example.com"}}'

    ```
    """
    from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
    from litellm.proxy.proxy_server import (
        litellm_proxy_admin_name,
        premium_user,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    try:
        team_call_validation_checks(
            prisma_client=prisma_client,
            data=data,
            premium_user=premium_user,
        )
    except HTTPException as e:
        raise e

    validate_budget_duration(data.budget_duration)

    prisma_client = cast(PrismaClient, prisma_client)

    existing_team_row: Final = await get_team_object(
        team_id=data.team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=None,
        proxy_logging_obj=proxy_logging_obj,
        check_cache_only=False,
        check_db_only=True,
    )
    if existing_team_row is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found for team_id={getattr(data, 'team_id', None)}"},
        )

    complete_team_data: Final = LiteLLM_TeamTable.model_validate(existing_team_row.model_dump())

    team_member_add_duplication_check(
        data=data,
        existing_team_row=complete_team_data,
    )

    # Validate permissions
    await _validate_team_member_add_permissions(
        user_api_key_dict=user_api_key_dict,
        complete_team_data=complete_team_data,
        data=data,
    )

    requested_members: Final = tuple(data.member) if isinstance(data.member, list) else (data.member,)
    strict_org_membership: Final = complete_team_data.organization_id is not None and strict_org_membership_enabled()
    if strict_org_membership:
        _refuse_members_naming_nobody(requested_members)
    caller_supplied_user_ids = frozenset(member.user_id for member in requested_members if member.user_id is not None)
    existing_user_ids: Final = await _resolve_existing_member_user_ids(
        members=requested_members,
        prisma_client=prisma_client,
    )
    _validate_member_user_id_provisioning(
        members=requested_members,
        existing_user_ids=existing_user_ids,
        user_api_key_dict=user_api_key_dict,
    )
    members_before_add: Final = tuple(complete_team_data.members_with_roles)

    for member in requested_members:
        await _validate_and_populate_member_user_info(
            member=member, prisma_client=prisma_client, literal_email=strict_org_membership
        )

    members_to_add: Final = (
        await _members_resolved_by_email(requested_members, prisma_client)
        if strict_org_membership
        else requested_members
    )
    current_member_ids: Final = frozenset(member.user_id for member in members_before_add if member.user_id is not None)
    resolved, created_by_email = await _enforce_strict_org_membership_for_team_add(
        organization_id=complete_team_data.organization_id,
        members=members_to_add,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        current_member_ids=current_member_ids,
    )
    pre_existing_user_ids: Final = _pre_existing_user_ids(
        members=resolved,
        caller_supplied_user_ids=caller_supplied_user_ids,
        existing_user_ids=existing_user_ids,
    )
    add_request: Final = (
        data.model_copy(update={"member": list(resolved) if isinstance(data.member, list) else resolved[0]})
        if strict_org_membership
        else data
    )

    (
        updated_team,
        updated_users,
        updated_team_memberships,
    ) = await _add_team_members_to_team(
        data=add_request,
        complete_team_data=complete_team_data,
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )

    await delete_cache_team_object(
        team_id=data.team_id,
        team_alias=complete_team_data.team_alias,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await evict_and_broadcast(
        cache_keys=tuple(sorted(user.user_id for user in updated_users)),
        user_api_key_cache=user_api_key_cache,
    )
    await _evict_created_membership_caches(
        user_ids=(tm.user_id for tm in updated_team_memberships),
        team_id=data.team_id,
        user_api_key_cache=user_api_key_cache,
    )

    _emit_team_members_metric(complete_team_data)

    audit_users: Final = (
        tuple({user.user_id: user for user in (*created_by_email, *updated_users)}.values())
        if created_by_email
        else updated_users
    )
    _schedule_team_member_add_audit_logs(
        team_id=data.team_id,
        team_alias=complete_team_data.team_alias,
        updated_users=audit_users,
        existing_user_ids=pre_existing_user_ids.difference(user.user_id for user in created_by_email),
        before_members=members_before_add,
        after_members=tuple(complete_team_data.members_with_roles),
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )

    return TeamAddMemberResponse.model_validate(
        {
            **team_without_secrets(updated_team).model_dump(),
            "updated_users": updated_users,
            "updated_team_memberships": updated_team_memberships,
        }
    )


def _is_member_addressed_by(member: Member, data: TeamMemberDeleteRequest) -> bool:
    return (data.user_id is not None and member.user_id is not None and data.user_id == member.user_id) or (
        data.user_email is not None and member.user_email is not None and data.user_email == member.user_email
    )


def cleanup_members_with_roles(
    existing_team_row: LiteLLM_TeamTable,
    data: TeamMemberDeleteRequest,
) -> tuple[tuple[Member, ...], list[Member]]:
    """Split a team's members_with_roles into the entries the request addresses and the ones that stay.

    The addressed entries are returned rather than a bare found/not-found flag because they carry the
    user_id the request may not have supplied, and every cleanup that keys off the user rather than
    off the roster has to run against that id.
    """
    removed_team_members: Final = tuple(
        m for m in existing_team_row.members_with_roles if _is_member_addressed_by(m, data)
    )
    new_team_members: Final = [m for m in existing_team_row.members_with_roles if not _is_member_addressed_by(m, data)]
    return removed_team_members, new_team_members


_cleanup_members_with_roles: Final = cleanup_members_with_roles


class UserNotInTeamError(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=400, detail={"error": "User not found in team"})


@router.post(
    "/team/member_delete",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def team_member_delete(
    data: TeamMemberDeleteRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA]

    delete members (either via user_email or user_id) from a team

    If user doesn't exist, an exception will be raised
    ```
    curl -X POST 'http://0.0.0.0:8000/team/member_delete' \

    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \

    -H 'Content-Type: application/json' \

    -d '{
        "team_id": "45e3e396-ee08-4a61-a88e-16b3ce7e0849",
        "user_id": "alice@example.com"
    }'
    ```
    """
    from litellm.proxy.proxy_server import litellm_proxy_admin_name

    existing_team_row, before_members, after_members = await _team_member_delete(
        data=data, user_api_key_dict=user_api_key_dict
    )

    _schedule_team_membership_audit_log(
        team_id=existing_team_row.team_id,
        team_alias=existing_team_row.team_alias,
        before_members=before_members,
        after_members=after_members,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )

    return team_without_secrets(existing_team_row)


async def _team_member_delete(
    data: TeamMemberDeleteRequest,
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[LiteLLM_TeamTable, tuple[Member, ...], tuple[Member, ...]]:
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if data.team_id is None:
        raise HTTPException(status_code=400, detail={"error": "No team id passed in"})

    if data.user_id is None and data.user_email is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "Either user_id or user_email needs to be passed in"},
        )

    _existing_team_row: Final = await _team_db(prisma_client).find_unique(where={"team_id": data.team_id})

    if _existing_team_row is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Team id={data.team_id} does not exist in db"},
        )
    existing_team_row: Final = LiteLLM_TeamTable.model_validate(_existing_team_row.model_dump())

    ## CHECK IF USER IS PROXY ADMIN OR TEAM ADMIN OR ORG ADMIN

    if not await get_team_access().allows(user_api_key_dict, existing_team_row, TEAM_OR_ORG_ADMIN):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Call not allowed. User not proxy admin OR team admin. route={}, team_id={}".format(
                    "/team/member_delete", existing_team_row.team_id
                )
            },
        )

    ## DELETE MEMBER FROM TEAM
    # Everything from here on runs under the team's advisory lock, the same one
    # /team/member_add and /team/delete take: without it, this endpoint's own row-level
    # update lock used to be the only thing serializing it against a concurrent member_add,
    # and only by accident (their SELECT ... FOR UPDATE contended for the same row lock this
    # UPDATE takes). Now that member_add reads under the advisory lock instead, this has to
    # take it too, and re-read the roster under it rather than off the snapshot validated
    # above, or a member_add that commits in between can have its addition silently
    # overwritten by this delete computing from stale data.
    async with prisma_client.tx() as tx:
        await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, data.team_id)

        fresh_members: Final = await TeamRepository(prisma_client).get_members_with_roles_locked(tx, data.team_id)
        if fresh_members is None:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Team id={data.team_id} does not exist in db"},
            )

        removed_team_members, new_team_members = cleanup_members_with_roles(
            existing_team_row=LiteLLM_TeamTable(team_id=data.team_id, members_with_roles=fresh_members),
            data=data,
        )

        existing_team_row.members_with_roles = new_team_members

        _db_new_team_members: Final[list[dict[str, object]]] = [m.model_dump() for m in new_team_members]

        ## DELETE TEAM ID from USER ROW, IF EXISTS ##
        # get user row
        removed_user_ids: Final = frozenset(m.user_id for m in removed_team_members if m.user_id is not None)
        addressed_user_ids: Final = (
            removed_user_ids if removed_team_members else frozenset((data.user_id,) if data.user_id is not None else ())
        )
        key_val: Final[Mapping[str, object]] = (
            {"user_id": {"in": sorted(addressed_user_ids)}} if addressed_user_ids else {"user_email": data.user_email}
        )
        member_tx: Final[_MemberDeleteTx] = tx
        existing_user_rows: Final = await member_tx.litellm_usertable.find_many(where=key_val)

        # A user row can outlive its roster entry, and until the team is off user.teams the user
        # still sees it and still fails key creation against it, so removal has to clear it too
        stale_user_rows: Final = tuple(user for user in existing_user_rows if data.team_id in user.teams)

        # Also clean up any existing team membership rows for this user and team. An email can
        # match several user rows, so with no roster entry to name the member, only the rows
        # actually carrying the team are the ones this request is allowed to touch
        cleanup_user_rows: Final = existing_user_rows if removed_team_members else stale_user_rows
        user_ids_to_delete: Final = addressed_user_ids.union(user.user_id for user in cleanup_user_rows if user.user_id)

        if not removed_team_members and not stale_user_rows:
            raise UserNotInTeamError()

        ## DELETE KEYS CREATED BY USER FOR THIS TEAM
        # Fetch keys before deletion so their audit records can be persisted alongside the delete.
        # An empty user_ids_to_delete still resolves cleanly: prisma's "in": [] matches no rows.
        keys_to_delete: Final = await member_tx.litellm_verificationtoken.find_many(
            where={
                "user_id": {"in": sorted(user_ids_to_delete)},
                "team_id": data.team_id,
            }
        )
        jwt_mapping_cache_keys: Final = await get_jwt_key_mapping_cache_keys_for_tokens(
            hashed_tokens=tuple(key.token for key in keys_to_delete),
            prisma_client=prisma_client,
        )

        if removed_team_members:
            await _team_tx_db(tx).update(
                where={"team_id": data.team_id},
                data={"members_with_roles": json.dumps(_db_new_team_members)},
            )

        for existing_user in stale_user_rows:
            await tx.litellm_usertable.update(
                where={"user_id": existing_user.user_id},
                data={"teams": {"set": [team for team in existing_user.teams if team != data.team_id]}},
            )

        for _uid in sorted(user_ids_to_delete):
            await tx.litellm_teammembership.delete_many(where={"team_id": data.team_id, "user_id": _uid})

        if user_ids_to_delete:
            if keys_to_delete:
                from litellm.proxy.management_endpoints.key_management_endpoints import (
                    persist_deleted_verification_tokens,
                )

                await persist_deleted_verification_tokens(
                    keys=keys_to_delete,
                    prisma_client=prisma_client,
                    user_api_key_dict=user_api_key_dict,
                    litellm_changed_by=None,
                    tx=tx,
                )

            await tx.litellm_verificationtoken.delete_many(
                where={
                    "user_id": {"in": sorted(user_ids_to_delete)},
                    "team_id": data.team_id,
                }
            )

    if keys_to_delete:
        KeyManagementEventHooks.create_key_deleted_audit_logs(
            keys_being_deleted=keys_to_delete,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=None,
        )

    await delete_cache_team_object(
        team_id=data.team_id,
        team_alias=existing_team_row.team_alias,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await delete_cache_key_objects(
        hashed_tokens=tuple(key.token for key in keys_to_delete),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await evict_and_broadcast(cache_keys=jwt_mapping_cache_keys, user_api_key_cache=user_api_key_cache)
    await evict_and_broadcast(cache_keys=tuple(sorted(user_ids_to_delete)), user_api_key_cache=user_api_key_cache)
    for user_id in sorted(user_ids_to_delete):
        await invalidate_team_member_spend_state(
            user_id=user_id,
            team_id=data.team_id,
            user_api_key_cache=user_api_key_cache,
        )

    _emit_team_members_metric(existing_team_row)

    return existing_team_row, tuple(fresh_members), tuple(new_team_members)


async def _roster_user_ids_for_email(
    prisma_client: PrismaClient, roster: Sequence[Member], user_email: str | None
) -> tuple[str | None, ...]:
    """The roster entries `/team/info` shows with this email, in roster order: its roster email, else its user row's."""
    if not user_email:
        return ()
    no_roster_email_ids: Final = tuple(m.user_id for m in roster if not m.user_email and m.user_id is not None)
    users_with_email: Final = await find_many_in(
        UserRepository(prisma_client, use_writer=True).table,
        "user_id",
        no_roster_email_ids,
        where={"user_email": user_email},
    )
    user_ids_with_email: Final = frozenset(user.user_id for user in users_with_email)
    return tuple(
        m.user_id
        for m in roster
        if m.user_email == user_email or (not m.user_email and m.user_id in user_ids_with_email)
    )


async def _email_names_another_member(
    prisma_client: PrismaClient, roster: Sequence[Member], user_id: str, user_email: str | None
) -> bool:
    """Whether `/team/info` shows this email on other roster entries and not on this user_id's."""
    if not user_email:
        return False
    own_entries: Final = tuple(m for m in roster if m.user_id == user_id)
    if any(m.user_email == user_email for m in own_entries):
        return False
    if any(not m.user_email for m in own_entries):
        own_user: Final = await UserRepository(prisma_client, use_writer=True).table.find_unique(
            where={"user_id": user_id}
        )
        if own_user is not None and own_user.user_email == user_email:
            return False
    return bool(await _roster_user_ids_for_email(prisma_client, roster, user_email))


@router.post(
    "/team/member_update",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=TeamMemberUpdateResponse,
)
@management_endpoint_wrapper
async def team_member_update(
    data: TeamMemberUpdateRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA]

    Update team member budgets and team member role
    """
    from litellm.proxy.proxy_server import (
        litellm_proxy_admin_name,
        premium_user,
        prisma_client,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if data.team_id is None:
        raise HTTPException(status_code=400, detail={"error": "No team id passed in"})

    if data.role == "admin" and not premium_user:
        # exactly the same text your proxy throws for add:
        raise HTTPException(
            status_code=400,
            detail="Assigning team admins is a premium feature. You must be a LiteLLM Enterprise user to use this feature. If you have a license please set `LITELLM_LICENSE` in your env. Get a 7 day trial key here: https://www.litellm.ai/#trial. Pricing: https://www.litellm.ai/#pricing",
        )
    if data.user_id is None and data.user_email is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "Either user_id or user_email needs to be passed in"},
        )

    validate_budget_duration(data.budget_duration)
    validate_team_model_max_budget(data.model_max_budget, premium_user=premium_user)

    _existing_team_row: Final = await TeamRepository(prisma_client, use_writer=True).table.find_unique(
        where={"team_id": data.team_id}
    )

    if _existing_team_row is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Team id={data.team_id} does not exist in db"},
        )
    existing_team_row: Final = LiteLLM_TeamTable.model_validate(_existing_team_row.model_dump())

    ## CHECK IF USER IS PROXY ADMIN OR TEAM ADMIN OR ORG ADMIN

    if not await get_team_access().allows(user_api_key_dict, existing_team_row, TEAM_OR_ORG_ADMIN):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Call not allowed. User not proxy admin OR team admin. route={}, team_id={}".format(
                    "/team/member_delete", existing_team_row.team_id
                )
            },
        )

    roster: Final = existing_team_row.members_with_roles
    received_user_id: Final = (
        data.user_id
        if data.user_id is not None
        else next(iter(await _roster_user_ids_for_email(prisma_client, roster, data.user_email)), None)
    )
    if received_user_id is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"User id doesn't exist in team table. Data={data}"},
        )
    if all(member.user_id != received_user_id for member in roster):
        raise HTTPException(
            status_code=404, detail={"error": f"User {received_user_id} is not a member of team {data.team_id}"}
        )
    if data.user_id is not None and await _email_names_another_member(
        prisma_client, roster, data.user_id, data.user_email
    ):
        raise HTTPException(
            status_code=400,
            detail={"error": f"user_id={received_user_id} and user_email={data.user_email} are different team members"},
        )
    existing_membership: Final = await TeamMembershipRepository(prisma_client, use_writer=True).table.find_unique(
        where={"user_id_team_id": {"user_id": received_user_id, "team_id": data.team_id}}
    )
    identified_budget_id: Final = existing_membership.budget_id if existing_membership is not None else None

    # If this membership still points at the team's shared default member
    # budget, _upsert_budget_and_membership will clone-on-write so that the
    # update only touches this user (not every member sharing the default).
    team_default_budget_id: str | None = None
    if existing_team_row.metadata is not None:
        raw_default_budget_id: Final = existing_team_row.metadata.get("team_member_budget_id")
        if isinstance(raw_default_budget_id, str):
            team_default_budget_id = raw_default_budget_id

    ### upsert new budget
    budget_patch: Final = member_budget_patch(data)
    async with prisma_client.tx() as tx:
        role_change: Final = (
            await _update_team_member_role(
                tx=tx,
                prisma_client=prisma_client,
                team_id=data.team_id,
                user_id=received_user_id,
                role=data.role,
                user_email=data.user_email,
            )
            if data.role is not None
            else None
        )
        await upsert_budget_and_membership(
            tx=tx,
            team_id=data.team_id,
            user_id=received_user_id,
            existing_budget_id=identified_budget_id,
            user_api_key_dict=user_api_key_dict,
            budget_patch=budget_patch,
            team_default_budget_id=team_default_budget_id,
        )
    if budget_patch:
        await invalidate_team_member_spend_state(
            user_id=received_user_id,
            team_id=data.team_id,
            user_api_key_cache=user_api_key_cache,
        )

    if role_change is not None:
        members_before_role_update, team_members = role_change
        _schedule_team_membership_audit_log(
            team_id=data.team_id,
            team_alias=existing_team_row.team_alias,
            before_members=members_before_role_update,
            after_members=team_members,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
        )

    return TeamMemberUpdateResponse(
        team_id=data.team_id,
        user_id=received_user_id,
        user_email=data.user_email,
        max_budget_in_team=data.max_budget_in_team,
        tpm_limit=data.tpm_limit,
        rpm_limit=data.rpm_limit,
        budget_duration=data.budget_duration,
        allowed_models=data.allowed_models,
        temp_budget_increase=data.temp_budget_increase,
        temp_budget_expiry=data.temp_budget_expiry,
        model_max_budget=data.model_max_budget,
    )


def _check_not_resetting_own_spend(user_id: str, user_api_key_dict: UserAPIKeyAuth) -> None:
    """
    The team access check authorizes a team admin (or org admin) over their own
    team, with no check that the target user_id differs from the caller. Left
    unchecked, that admin could target their own LiteLLM_TeamMembership row and
    repeatedly reset it to 0 right before it crosses their per-member cap,
    consuming the shared team budget without the configured limit ever binding.
    Only a proxy admin may reset an admin's own spend.
    """
    if user_id == user_api_key_dict.user_id and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        _raise_reset_spend_error(status.HTTP_403_FORBIDDEN, "Cannot reset your own spend. Ask a proxy admin.")


# One statement so the validated spend cannot go stale between the read and the write: the WHERE re-checks
# reset_to <= spend, and total_spend is floored at spend before spend drops so the history survives the reset.
_RESET_TEAM_MEMBER_SPEND_SQL: Final = """
UPDATE "LiteLLM_TeamMembership"
SET total_spend = GREATEST(total_spend, spend), spend = $3::float8
WHERE user_id = $1 AND team_id = $2 AND spend >= $3::float8
"""


def with_total_spend_floor(membership: LiteLLM_TeamMembership) -> LiteLLM_TeamMembership:
    """Rows written before total_spend existed (migration 20260421135425) hold their history only in spend."""
    spend: Final = membership.spend or 0.0
    if (membership.total_spend or 0.0) >= spend:
        return membership
    return membership.model_copy(update={"total_spend": spend})


def _raise_reset_spend_error(status_code: int, message: str) -> NoReturn:
    detail: Final = {"error": message}
    raise HTTPException(status_code=status_code, detail=detail)


def _validate_team_member_reset_spend_value(
    reset_to: object,
    membership: LiteLLM_TeamMembership,
) -> float:
    if not isinstance(reset_to, (int, float)):
        _raise_reset_spend_error(status.HTTP_400_BAD_REQUEST, "reset_to must be a float")

    reset_to_float: Final = float(reset_to)
    if not math.isfinite(reset_to_float) or reset_to_float < 0:
        _raise_reset_spend_error(status.HTTP_400_BAD_REQUEST, "reset_to must be a finite number >= 0")

    current_spend: Final = membership.spend or 0.0
    if reset_to_float > current_spend:
        _raise_reset_spend_error(
            status.HTTP_400_BAD_REQUEST,
            f"reset_to ({reset_to_float}) must be <= current spend ({current_spend})",
        )

    max_budget: Final = membership.litellm_budget_table.max_budget if membership.litellm_budget_table else None
    if max_budget is not None and reset_to_float > max_budget:
        _raise_reset_spend_error(
            status.HTTP_400_BAD_REQUEST,
            f"reset_to ({reset_to_float}) must be <= budget ({max_budget})",
        )

    return reset_to_float


@router.post(
    "/team/{team_id}/member/{user_id}/reset_spend",
    tags=["team management"],
    dependencies=(Depends(user_api_key_auth),),
)
@management_endpoint_wrapper
async def reset_team_member_spend_fn(
    team_id: str,
    user_id: str,
    data: ResetSpendRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Reset a team member's tracked spend against their per-member budget.

    A member's spend is tracked separately from both their own personal
    budget and the team's own budget (LiteLLM_TeamMembership.spend), so
    neither /user/update nor /team/update can clear it: this is the only
    endpoint that does. The cross-pod spend counter and cached membership
    reads are invalidated so the reset takes effect on the member's next
    request rather than waiting on the membership cache's TTL.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if prisma_client is None:
        _raise_reset_spend_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "DB not connected. prisma_client is None")

    team_obj: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=None,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=True,
    )
    if not await get_team_access().allows(user_api_key_dict, team_obj, TEAM_OR_ORG_ADMIN):
        team_access_denied()
    _check_not_resetting_own_spend(user_id=user_id, user_api_key_dict=user_api_key_dict)

    membership_where: Final = {"user_id_team_id": {"user_id": user_id, "team_id": team_id}}
    _membership_row: Final = await _team_membership_db(prisma_client).find_unique(
        where=membership_where,
        include={"litellm_budget_table": True},
    )
    if _membership_row is None:
        _raise_reset_spend_error(status.HTTP_404_NOT_FOUND, f"User {user_id} is not a member of team {team_id}.")
    membership: Final = LiteLLM_TeamMembership.model_validate(_membership_row.model_dump())

    current_spend: Final = membership.spend or 0.0
    reset_to: Final = _validate_team_member_reset_spend_value(data.reset_to, membership)

    reset_rows: Final = await _execute_raw(prisma_client)(_RESET_TEAM_MEMBER_SPEND_SQL, user_id, team_id, reset_to)
    if reset_rows == 0:
        _raise_reset_spend_error(
            status.HTTP_409_CONFLICT,
            f"Member spend changed since it was read; reset_to ({reset_to}) must be <= current spend. Retry.",
        )

    await invalidate_team_member_spend_state(
        user_id=user_id,
        team_id=team_id,
        user_api_key_cache=user_api_key_cache,
        new_spend=reset_to,
    )

    return {
        "team_id": team_id,
        "user_id": user_id,
        "spend": reset_to,
        "previous_spend": current_spend,
        "max_budget": membership.litellm_budget_table.max_budget if membership.litellm_budget_table else None,
    }


class _TeamMetadataView(LiteLLMBaseModel):
    metadata: Mapping[str, object] | None = None


def _team_default_budget_id(team: LiteLLM_TeamTable) -> str | None:
    view: Final = _TeamMetadataView.model_validate(team, from_attributes=True)
    raw: Final = view.metadata.get("team_member_budget_id") if view.metadata is not None else None
    return raw if isinstance(raw, str) else None


async def existing_team_default_budget_id(team: LiteLLM_TeamTable, prisma_client: PrismaClient) -> str | None:
    budget_id: Final = _team_default_budget_id(team)
    if budget_id is None:
        return None
    row: Final = await _budget_db(prisma_client).find_unique(
        where={"budget_id": budget_id},
    )
    return budget_id if row is not None else None


def member_budget_source(budget_id: str | None, team_default_budget_id: str | None) -> TeamMemberBudgetSource:
    if budget_id is not None and budget_id != team_default_budget_id:
        return "custom"
    return "team_default" if team_default_budget_id is not None else "none"


@router.post(
    "/team/{team_id}/member/{user_id}/reset_budget",
    tags=["team management"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=TeamMemberResetBudgetResponse,
)
@management_endpoint_wrapper
async def reset_team_member_budget_fn(
    team_id: str,
    user_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> TeamMemberResetBudgetResponse:
    """
    Put a team member back on the team's shared default member budget (`team_member_budget`).

    Drops the member's own budget row link so team-wide changes made through /team/update
    reach them again. Leaves the member with no budget when the team has no default. Spend is untouched.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if prisma_client is None:
        _raise_reset_spend_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "DB not connected. prisma_client is None")

    team_obj: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=None,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=True,
    )
    if not await get_team_access().allows(user_api_key_dict, team_obj, TEAM_OR_ORG_ADMIN):
        team_access_denied()

    membership_where: Final = {"user_id_team_id": {"user_id": user_id, "team_id": team_id}}
    membership_row: Final = await _team_membership_db(prisma_client).find_unique(where=membership_where)
    if membership_row is None:
        _raise_reset_spend_error(status.HTTP_404_NOT_FOUND, f"User {user_id} is not a member of team {team_id}.")

    team_default_budget_id: Final = await existing_team_default_budget_id(team_obj, prisma_client)
    budget_link: Final = (
        {"connect": {"budget_id": team_default_budget_id}}
        if team_default_budget_id is not None
        else {"disconnect": True}
    )
    await _team_membership_db(prisma_client).update(
        where=membership_where,
        data={
            "litellm_budget_table": budget_link,
            **({"rollover_credit": None} if membership_row.budget_id != team_default_budget_id else {}),
        },
    )
    await invalidate_team_member_spend_state(
        user_id=user_id,
        team_id=team_id,
        user_api_key_cache=user_api_key_cache,
    )

    return TeamMemberResetBudgetResponse(
        team_id=team_id,
        user_id=user_id,
        budget_id=team_default_budget_id,
        previous_budget_id=membership_row.budget_id,
        budget_source=member_budget_source(team_default_budget_id, team_default_budget_id),
    )


def _updated_user_named_by(
    member: Member, updated_users: Sequence[LiteLLM_UserTable], match_trimmed_email: bool
) -> LiteLLM_UserTable | None:
    """The updated user this member names.

    On an organization's team, strict organization membership matches a member named by an email sent with spaces
    around it to the user stored under the trimmed email, so there that email is tried when nothing matches the
    member as sent.
    """
    as_sent: Final = next(
        (
            user
            for user in updated_users
            if (member.user_id and user.user_id == member.user_id)
            or (member.user_email and user.user_email == member.user_email)
        ),
        None,
    )
    if as_sent is not None or not match_trimmed_email or member.user_id is not None or member.user_email is None:
        return as_sent
    trimmed_email: Final = member.user_email.strip()
    return next((user for user in updated_users if user.user_email == trimmed_email), None)


async def _updated_user_matched_in_another_letter_case(
    member: Member,
    updated_users: Sequence[LiteLLM_UserTable],
    user_id_for_email: Callable[[str], Awaitable[str | None]],
) -> LiteLLM_UserTable | None:
    """The updated user the add matched a member named by email alone to, when it is stored in another letter case.

    The add matches the trimmed email to the user stored in the letter case sent, and only without one to a user
    stored in another. The user stored in the letter case sent can be on the team already and so missing from the
    updated users, so the add's own lookup decides which user the member names.
    """
    if member.user_id is not None or member.user_email is None:
        return None
    email: Final = member.user_email.strip()
    stored_in_another_letter_case: Final = tuple(
        user for user in updated_users if user.user_email is not None and user.user_email.lower() == email.lower()
    )
    if not stored_in_another_letter_case:
        return None
    try:
        matched_user_id: Final = await user_id_for_email(email)
    except Exception:  # noqa: BLE001  # The add is committed: a failed lookup must not report it as failed.
        verbose_proxy_logger.exception("Could not look up the user named by a bulk member add row")
        return None
    return next((user for user in stored_in_another_letter_case if user.user_id == matched_user_id), None)


async def _updated_users_named_by(
    members: Sequence[Member],
    updated_users: Sequence[LiteLLM_UserTable],
    match_trimmed_emails: bool,
    user_id_for_email: Callable[[str], Awaitable[str | None]],
) -> tuple[LiteLLM_UserTable | None, ...]:
    """The updated user each member names, in the order of the members"""
    named_users: Final = tuple(
        _updated_user_named_by(member, updated_users, match_trimmed_emails) for member in members
    )
    if not match_trimmed_emails:
        return named_users
    return tuple(
        [
            named_user
            if named_user is not None
            else await _updated_user_matched_in_another_letter_case(member, updated_users, user_id_for_email)
            for member, named_user in zip(members, named_users, strict=True)
        ]
    )


def _create_results_from_response(
    members: Sequence[Member],
    response: TeamAddMemberResponse,
    named_users: Sequence[LiteLLM_UserTable | None],
) -> list[TeamMemberAddResult]:
    """
    Convert TeamAddMemberResponse into individual TeamMemberAddResult objects
    """
    results: Final[list[TeamMemberAddResult]] = []

    resolve_memberships: Final = response.organization_id is not None and strict_org_membership_enabled()
    for member, named_user in zip(members, named_users, strict=True):
        updated_user = named_user.model_dump() if named_user is not None else None

        membership_user_id = (
            named_user.user_id
            if resolve_memberships and member.user_id is None and named_user is not None
            else member.user_id
        )
        updated_team_membership = next(
            (tm.model_dump() for tm in response.updated_team_memberships if tm.user_id == membership_user_id), None
        )

        results.append(
            TeamMemberAddResult(
                user_id=member.user_id,
                user_email=member.user_email,
                success=True,
                updated_user=updated_user,
                updated_team_membership=updated_team_membership,
            )
        )

    return results


@router.post(
    "/team/bulk_member_add",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BulkTeamMemberAddResponse,
)
@management_endpoint_wrapper
async def bulk_team_member_add(
    data: BulkTeamMemberAddRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Bulk add multiple members to a team at once.
    
    This endpoint reuses the same logic as /team/member_add but provides a bulk-friendly response format.
    
    Parameters:
    - team_id: str - The ID of the team to add members to
    - members: List[Member] - List of members to add to the team
    - all_users: Optional[bool] - Flag to add all users on Proxy to the team
    - max_budget_in_team: Optional[float] - Maximum budget allocated to each user within the team
    
    Returns:
    - results: List of individual member addition results
    - total_requested: Total number of members requested for addition
    - successful_additions: Number of successful additions  
    - failed_additions: Number of failed additions
    - updated_team: The updated team object
    
    Example request:
    ```bash
    curl --location 'http://0.0.0.0:4000/team/bulk_member_add' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "team_id": "team-1234",
        "members": [
            {
                "user_id": "user1",
                "role": "user"
            },
            {
                "user_email": "user2@example.com",
                "role": "admin"
            }
        ],
        "max_budget_in_team": 100.0
    }'
    ```
    """
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    if data.all_users:
        # `all_users=True` pulls every user in the database into this team,
        # regardless of org. Any team admin could use it to capture every
        # user across every org into a team they control. Restrict to
        # PROXY_ADMIN.
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": (
                        "`all_users=true` is restricted to PROXY_ADMIN. "
                        "Org/team admins must specify explicit member lists."
                    )
                },
            )
        # get all users from the database
        all_users_in_db: Final = await _user_db(prisma_client).find_many(order={"created_at": "desc"})
        data.members = [
            Member(
                user_id=user.user_id,
                user_email=user.user_email,
                role="user",
            )
            for user in all_users_in_db
        ]

    if not data.members:
        raise HTTPException(
            status_code=400,
            detail={"error": "At least one member is required"},
        )

    # Limit batch size to prevent overwhelming the system
    MAX_BATCH_SIZE: Final = 500
    if len(data.members) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Maximum {MAX_BATCH_SIZE} members can be added at once"},
        )

    try:
        # Reuse the existing team_member_add logic directly
        response: Final = await team_member_add(
            data=TeamMemberAddRequest(
                team_id=data.team_id,
                member=data.members,  # Pass the entire list
                max_budget_in_team=data.max_budget_in_team,
            ),
            user_api_key_dict=user_api_key_dict,
        )

        # Convert to bulk response format
        results = _create_results_from_response(
            data.members,
            response,
            await _updated_users_named_by(
                data.members,
                response.updated_users,
                match_trimmed_emails=response.organization_id is not None and strict_org_membership_enabled(),
                user_id_for_email=functools.partial(existing_user_id_for_email, prisma_client=prisma_client),
            ),
        )

        return BulkTeamMemberAddResponse(
            team_id=data.team_id,
            results=results,
            total_requested=len(data.members),
            successful_additions=len(results),  # All succeeded if we got here
            failed_additions=0,
            updated_team=response.model_dump(),
        )

    except Exception as e:
        # If the entire operation fails, mark all members as failed
        verbose_proxy_logger.exception(e)
        error_message: Final = str(e)
        results = [
            TeamMemberAddResult(
                user_id=member.user_id,
                user_email=member.user_email,
                success=False,
                error=error_message,
            )
            for member in data.members
        ]

        return BulkTeamMemberAddResponse(
            team_id=data.team_id,
            results=results,
            total_requested=len(data.members),
            successful_additions=0,
            failed_additions=len(data.members),
            updated_team=None,
        )


@router.post("/team/delete", tags=["team management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def delete_team(
    data: DeleteTeamRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    delete team and associated team keys

    Parameters:
    - team_ids: List[str] - Required. List of team IDs to delete. Example: ["team-1234", "team-5678"]

    ```
    curl --location 'http://0.0.0.0:4000/team/delete' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data-raw '{
        "team_ids": ["8d916b1c-510d-4894-a334-1c16a93344f5"]
    }'
    ```
    """
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if data.team_ids is None:
        raise HTTPException(status_code=400, detail={"error": "No team id passed in"})

    # check that all teams passed exist
    team_rows: Final[list[LiteLLM_TeamTable]] = []
    for team_id in data.team_ids:
        try:
            team_row_base: BaseModel | None = await _team_db(prisma_client).find_unique(where={"team_id": team_id})
            if team_row_base is None:
                raise Exception
        except Exception:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Team not found, passed team_id={team_id}"},
            )
        team_row_pydantic = LiteLLM_TeamTable.model_validate(team_row_base.model_dump())

        # Verify caller has access to manage this team
        if not await get_team_access().allows(user_api_key_dict, team_row_pydantic, TEAM_OR_ORG_ADMIN):
            team_access_denied()

        team_rows.append(team_row_pydantic)

    raise_if_teams_hold_ptu_shares(data.team_ids, llm_router)

    await delete_validated_teams(
        teams=team_rows,
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    deleted_teams: Final[_DeletedTeamsResult] = {"deleted_teams": data.team_ids}
    return deleted_teams


async def delete_validated_teams(
    teams: Sequence[LiteLLM_TeamTable],
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
) -> DeletedTeams:
    """
    What ``/team/delete`` does once the teams exist and the caller may delete them: every key
    and BYOK model of the teams, then ``delete_validated_team_rows``.
    """
    from litellm.proxy.proxy_server import (
        proxy_logging_obj,
        user_api_key_cache,
    )

    team_ids: Final = [team.team_id for team in teams]

    ## DELETE ASSOCIATED KEYS
    # Fetch keys before deletion to persist them
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        persist_deleted_verification_tokens,
    )

    keys_to_delete: Final = await _tokens_db(prisma_client).find_many(where={"team_id": {"in": team_ids}})
    jwt_mapping_cache_keys: Final = await get_jwt_key_mapping_cache_keys_for_tokens(
        hashed_tokens=tuple(key.token for key in keys_to_delete),
        prisma_client=prisma_client,
    )

    if keys_to_delete:
        await persist_deleted_verification_tokens(
            keys=keys_to_delete,
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )

    await prisma_client.delete_data(team_id_list=team_ids, table_name="key")

    if keys_to_delete:
        KeyManagementEventHooks.create_key_deleted_audit_logs(
            keys_being_deleted=keys_to_delete,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )

    await _invalidate_deleted_key_cache(
        keys=keys_to_delete,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await evict_and_broadcast(cache_keys=jwt_mapping_cache_keys, user_api_key_cache=user_api_key_cache)

    ## DELETE ASSOCIATED BYOK MODELS
    # Runs before the team rows are deleted so a mid-flight failure never leaves
    # the team gone with its models orphaned.
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        delete_team_models,
    )
    from litellm.proxy.proxy_server import llm_router

    await delete_team_models(
        team_ids=team_ids,
        prisma_client=prisma_client,
        llm_router=llm_router,
    )

    return await delete_validated_team_rows(
        teams=teams,
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )


async def delete_validated_team_rows(
    teams: Sequence[LiteLLM_TeamTable],
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
    before_commit: Callable[["Prisma", tuple[str, ...]], Awaitable[None]] | None = None,
) -> DeletedTeams:
    """
    Under every team's advisory lock, delete the teams still there with the keys their rostered
    members hold on them, their membership rows and user references, and write their deleted-team
    records; then evict caches and write audit rows. Keys of users off the roster and the teams'
    models stay. ``team_ids`` names only the teams this call deleted. ``before_commit`` runs on the
    delete's transaction with the members of the rosters read under the lock, so its writes commit
    or roll back with the delete.
    """
    from litellm.proxy.proxy_server import (
        proxy_logging_obj,
        spend_counter_store,
        user_api_key_cache,
    )

    team_ids: Final = [team.team_id for team in teams]

    ## DELETE TEAMS
    # Both the delete and the reconcile sweep run under every team's advisory lock
    # (TEAM_ADVISORY_LOCK_SQL, the same one /team/member_add takes before its own writes),
    # sorted so two overlapping batch deletes always request their locks in the same order.
    # A member_add mid-flight for one of these teams either finishes its write and releases
    # the lock before this transaction starts, in which case this sweep reaches what it wrote,
    # or is still waiting on the lock, in which case its own re-read happens after this commits
    # and sees the row gone before it writes anything.
    tx_budget: Final = timedelta(seconds=TEAM_DELETE_TRANSACTION_TIMEOUT_SECONDS)
    async with prisma_client.tx(max_wait=tx_budget, timeout=tx_budget) as tx:
        for team_id in sorted(team_ids):
            await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
        team_tx: Final = _team_delete_tx(tx)
        locked: Final = await _locked_teams_tx(team_ids=team_ids, tx=team_tx)
        member_keys, jwt_mapping_cache_keys = await _delete_roster_member_keys_tx(
            locked=locked,
            tx=tx,
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )
        await _delete_locked_teams_tx(
            locked=locked, tx=team_tx, user_api_key_dict=user_api_key_dict, litellm_changed_by=litellm_changed_by
        )
        detached_per_team: Final = await _sweep_deleted_team_references_tx(team_ids=team_ids, tx=team_tx)
        if before_commit is not None:
            await before_commit(tx, _locked_roster_user_ids(locked))

    rostered_per_team: Final = await _resolve_deleted_team_member_user_ids(teams=locked, prisma_client=prisma_client)
    member_ids_per_team: Final = _members_per_deleted_team(rostered_per_team, detached_per_team)

    # Evict AFTER the rows are gone. Both writers of these keys (`_cache_team_object` and
    # `get_team_object_by_alias`) hydrate from the db, so evicting first leaves a window where a
    # concurrent auth lookup re-caches the still-present team and the delete looks like it never
    # invalidated anything. Nothing fallible runs between the delete and this, or a failure there
    # would strand the deleted team in cache.
    await _invalidate_deleted_team_cache(
        teams=locked,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await _invalidate_deleted_team_member_cache(
        member_ids_per_team=member_ids_per_team,
        user_api_key_cache=user_api_key_cache,
    )
    await _invalidate_deleted_key_cache(
        keys=member_keys,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await evict_and_broadcast(cache_keys=jwt_mapping_cache_keys, user_api_key_cache=user_api_key_cache)

    _schedule_deleted_team_audit_rows(
        teams=locked, user_api_key_dict=user_api_key_dict, litellm_changed_by=litellm_changed_by
    )
    if member_keys:
        KeyManagementEventHooks.create_key_deleted_audit_logs(
            keys_being_deleted=member_keys,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )

    for deleted_team in locked:
        _emit_team_members_metric(deleted_team.model_copy(update={"members_with_roles": ()}))
        await sync_team_access_group_membership(prisma_client=prisma_client, team_id=deleted_team.team_id)

    deleted_team_ids: Final = tuple(team.team_id for team in locked)
    await drop_committed_spend(spend_counter_store, tuple(team_counter(team_id) for team_id in deleted_team_ids))
    return DeletedTeams(team_ids=deleted_team_ids)


def _locked_roster_user_ids(locked: Sequence[LiteLLM_TeamTable]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(chain.from_iterable(_roster_user_ids(team) for team in locked)))


def _members_per_deleted_team(
    rostered: Sequence[tuple[str, Sequence[str]]], detached: Sequence[tuple[str, Sequence[str]]]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    detached_by_team: Final = MappingProxyType({team_id: user_ids for team_id, user_ids in detached})
    return tuple(
        (team_id, tuple(dict.fromkeys((*user_ids, *detached_by_team[team_id])))) for team_id, user_ids in rostered
    )


def _roster_user_ids(team: LiteLLM_TeamTable) -> tuple[str, ...]:
    return tuple(member.user_id for member in team.members_with_roles if member.user_id is not None)


def _is_roster_member_key(
    key: "prisma_models.LiteLLM_VerificationToken", roster_by_team: Mapping[str, frozenset[str]]
) -> bool:
    return key.team_id is not None and key.user_id in roster_by_team.get(key.team_id, frozenset())


async def _locked_teams_tx(team_ids: Sequence[str], tx: _TeamDeleteTx) -> tuple[LiteLLM_TeamTable, ...]:
    rows: Final = await find_many_in(tx.litellm_teamtable, "team_id", team_ids)
    return tuple(LiteLLM_TeamTable.model_validate(row.model_dump()) for row in rows)


async def _delete_roster_member_keys_tx(
    locked: Sequence[LiteLLM_TeamTable],
    tx: "Prisma",
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
) -> tuple[tuple["prisma_models.LiteLLM_VerificationToken", ...], tuple[str, ...]]:
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        persist_deleted_verification_tokens,
    )

    team_tx: Final = _team_delete_tx(tx)
    roster_by_team: Final = MappingProxyType({team.team_id: frozenset(_roster_user_ids(team)) for team in locked})
    team_keys: Final = await find_many_in(team_tx.litellm_verificationtoken, "team_id", tuple(roster_by_team))
    member_keys: Final = tuple(key for key in team_keys if _is_roster_member_key(key, roster_by_team))
    if not member_keys:
        return (), ()
    tokens: Final = tuple(key.token for key in member_keys)
    jwt_mappings: Final = await find_many_in(team_tx.litellm_jwtkeymapping, "token", tokens)
    await persist_deleted_verification_tokens(
        keys=member_keys,  # pyright: ignore[reportArgumentType]  # generated row model carries the same columns as LiteLLM_VerificationToken
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
        tx=tx,
    )
    await delete_many_in(team_tx.litellm_verificationtoken, "token", tokens, atomicity="caller_transaction")
    return member_keys, tuple(
        AuthObject.jwt_key_mapping(mapping.jwt_claim_name, mapping.jwt_claim_value, mapping.jwt_issuer).key
        for mapping in jwt_mappings
    )


async def _delete_locked_teams_tx(
    locked: Sequence[LiteLLM_TeamTable],
    tx: _TeamDeleteTx,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
) -> None:
    await _persist_deleted_team_records(
        teams=locked,
        deleted_teams=tx.litellm_deletedteamtable,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    await delete_many_in(
        tx.litellm_teamtable,
        "team_id",
        tuple(team.team_id for team in locked),
        atomicity="caller_transaction",
    )


def _schedule_deleted_team_audit_rows(
    teams: Sequence[LiteLLM_TeamTable],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
) -> None:
    from litellm.proxy.management_helpers.audit_logs import (
        get_audit_log_changed_by,
        is_audit_logging_enabled,
    )
    from litellm.proxy.proxy_server import (
        create_audit_log_for_update,
        litellm_proxy_admin_name,
    )

    if not is_audit_logging_enabled():
        return
    for team in teams:
        asyncio.create_task(
            create_audit_log_for_update(
                request_data=with_audit_actor(
                    LiteLLM_AuditLogs(
                        id=str(uuid.uuid4()),
                        updated_at=datetime.now(timezone.utc),
                        changed_by=get_audit_log_changed_by(
                            litellm_changed_by=litellm_changed_by,
                            user_api_key_dict=user_api_key_dict,
                            litellm_proxy_admin_name=litellm_proxy_admin_name,
                        ),
                        changed_by_api_key=user_api_key_dict.api_key,
                        table_name=LitellmTableNames.TEAM_TABLE_NAME,
                        object_id=team.team_id,
                        action="deleted",
                        updated_values="{}",
                        before_value=team.model_dump_json(exclude_none=True),
                    ),
                    user_api_key_dict,
                )
            )
        )


async def _sweep_deleted_team_references_tx(
    team_ids: Sequence[str], tx: _TeamDeleteTx
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """
    Strip the deleted team ids from every user and team-membership row still referencing them, on
    the transaction holding the teams' advisory locks. User rows are locked first in
    ``USER_ROWS_LOCK_SQL`` order so the sweep never deadlocks with a SCIM group push, and one
    statement filters each array in place so a team a concurrent ``/team/member_add`` appended is
    kept. Returns, per team, the users read under the lock as referencing it.
    """
    locked: Final = _DetachedMembers.validate_python(await tx.query_raw(_LOCK_DELETED_TEAM_MEMBERS_SQL, list(team_ids)))
    _ = await tx.execute_raw(_STRIP_DELETED_TEAMS_FROM_USERS_SQL, list(team_ids))

    membership_filter: Final[_TeamIdInFilter] = {"team_id": {"in": tuple(team_ids)}}
    _ = await tx.litellm_teammembership.delete_many(where=membership_filter)
    return tuple(
        (team_id, tuple(member.user_id for member in locked if team_id in member.teams)) for team_id in team_ids
    )


async def _invalidate_deleted_key_cache(
    keys: "Sequence[prisma_models.LiteLLM_VerificationToken]",
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """
    Evict the auth cache entry for every key deleted along with the team.

    `/key/delete` evicts as it goes, but the bulk delete above writes straight to the db. Auth
    resolves a cached key object without re-reading the team, so a key belonging to a deleted team
    keeps buying access until its TTL expires.
    """
    await delete_cache_key_objects(
        hashed_tokens=tuple(key.token for key in keys),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


async def _invalidate_deleted_team_cache(
    teams: Sequence[LiteLLM_TeamTable],
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    _ = await asyncio.gather(
        *(
            delete_cache_team_object(
                team_id=team.team_id,
                team_alias=team.team_alias,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
            for team in teams
        )
    )


async def _invalidate_deleted_team_member_cache(
    member_ids_per_team: Sequence[tuple[str, Sequence[str]]],
    user_api_key_cache: UserApiKeyCache,
) -> None:
    for team_id, member_user_ids in member_ids_per_team:
        await _evict_deleted_team_member_cache(
            team_id=team_id,
            member_user_ids=member_user_ids,
            user_api_key_cache=user_api_key_cache,
        )


async def _evict_deleted_team_member_cache(
    team_id: str,
    member_user_ids: Sequence[str],
    user_api_key_cache: UserApiKeyCache,
) -> None:
    _ = await asyncio.gather(
        *(await_inflight_team_membership_load(user_id=user_id, team_id=team_id) for user_id in member_user_ids)
    )
    cache_keys: Final = tuple(member_cache_keys(team_id, member_user_ids))
    evict_local(cache_keys=cache_keys, user_api_key_cache=user_api_key_cache)
    await evict_shared(cache_keys=cache_keys, cache=user_api_key_cache)
    await broadcast_evictions(cache_keys=cache_keys)


def member_cache_keys(team_id: str, user_ids: Sequence[str]) -> Iterator[str]:
    for user_id in user_ids:
        yield user_id
        yield AuthObject.team_membership(team_id=team_id, user_id=user_id).key
        yield AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id).key


async def _resolve_deleted_team_member_user_ids(
    teams: Sequence[LiteLLM_TeamTable],
    prisma_client: PrismaClient,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    resolved: Final = await asyncio.gather(
        *(_deleted_team_member_user_ids(team=team, prisma_client=prisma_client) for team in teams)
    )
    return tuple(zip((team.team_id for team in teams), resolved))


async def _deleted_team_member_user_ids(team: LiteLLM_TeamTable, prisma_client: PrismaClient) -> tuple[str, ...]:
    roster_user_ids: Final = frozenset(
        member.user_id for member in team.members_with_roles if member.user_id is not None
    )
    email_only_member_emails: Final = frozenset(
        member.user_email
        for member in team.members_with_roles
        if member.user_id is None and member.user_email is not None
    )
    if not email_only_member_emails:
        return tuple(sorted(roster_user_ids))
    # One case-insensitive lookup for the whole roster. A per-email fan-out would size the
    # query count by team membership, the same shape as the P2028 fan-out this path removed.
    email_only_users: Final = await UserRepository(prisma_client).find_by_emails(sorted(email_only_member_emails))
    return tuple(sorted(roster_user_ids.union(user.user_id for user in email_only_users)))


def _transform_teams_to_deleted_records(
    teams: Sequence[LiteLLM_TeamTable],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
) -> list[dict[str, object]]:
    """Transform teams into deleted team records ready for persistence."""
    if not teams:
        return []

    deleted_at: Final = datetime.now(timezone.utc)
    records: Final[list[dict[str, object]]] = []
    for team in teams:
        team_payload = team.model_dump()
        deleted_record = LiteLLM_DeletedTeamTable.model_validate(
            {
                **team_payload,
                "deleted_at": deleted_at,
                "deleted_by": user_api_key_dict.user_id,
                "deleted_by_api_key": user_api_key_dict.api_key,
                "litellm_changed_by": litellm_changed_by,
            }
        )
        record = deleted_record.model_dump()

        for json_field in [
            "members_with_roles",
            "metadata",
            "model_spend",
            "model_max_budget",
            "router_settings",
        ]:
            if json_field in record and record[json_field] is not None:
                record[json_field] = json.dumps(record[json_field])

        for rel_key in (
            "litellm_model_table",
            "object_permission",
            "id",
            "budget_limits",  # not in LiteLLM_DeletedTeamTable schema
            "default_team_member_models",  # not in LiteLLM_DeletedTeamTable schema
        ):
            record.pop(rel_key, None)

        records.append(record)

    return records


async def _save_deleted_team_records(
    records: list[dict[str, object]],
    deleted_teams: "TableActions[prisma_models.LiteLLM_DeletedTeamTable]",
) -> None:
    """Save deleted team records to the database."""
    if not records:
        return
    await deleted_teams.create_many(data=records)


async def _persist_deleted_team_records(
    teams: Sequence[LiteLLM_TeamTable],
    deleted_teams: "TableActions[prisma_models.LiteLLM_DeletedTeamTable]",
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
) -> None:
    """Persist deleted team records by transforming and saving them."""
    records: Final = _transform_teams_to_deleted_records(
        teams=teams,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    await _save_deleted_team_records(
        records=records,
        deleted_teams=deleted_teams,
    )


async def validate_membership(user_api_key_dict: UserAPIKeyAuth, team_table: LiteLLM_TeamTable):
    if (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
        or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value
    ):
        return

    if user_api_key_dict.team_id == team_table.team_id:  # allow team keys to check their info
        return

    # Handle case where user_id is None (e.g., team key accessing different team)
    if user_api_key_dict.user_id is None:
        if user_api_key_dict.team_id is not None:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Team key for team={user_api_key_dict.team_id} not authorized to access this team={team_table.team_id}"
                },
            )
        else:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"API key not authorized to access this team={team_table.team_id}. No user_id or team_id associated with this key."
                },
            )

    # Check direct team membership
    if user_api_key_dict.user_id in [m.user_id for m in team_table.members_with_roles]:
        return

    # Check if user is an org admin for the team's organization
    if await get_team_access().allows(user_api_key_dict, team_table, TEAM_OR_ORG_ADMIN):
        return

    raise HTTPException(
        status_code=403,
        detail={"error": f"User={user_api_key_dict.user_id} not authorized to access this team={team_table.team_id}"},
    )


async def _stored_team_member_defaults(
    prisma_client: PrismaClient, team: LiteLLM_TeamTable
) -> TeamMemberDefaults | None:
    budget_id: Final = stored_team_member_budget_id(team)
    if budget_id is None:
        return None
    return team_member_defaults(await BudgetRepository(prisma_client).find_by_id(budget_id))


async def _add_team_member_budget_table(
    team_member_budget_id: str,
    prisma_client: PrismaClient,
    team_info_response_object: TeamInfoResponseObjectTeamTable,
) -> TeamInfoResponseObjectTeamTable:
    try:
        team_budget: Final = await _budget_db(prisma_client).find_unique(where={"budget_id": team_member_budget_id})
        return team_info_response_object.model_copy(update={"team_member_budget_table": team_budget})
    except Exception:
        verbose_proxy_logger.info(
            "Team member budget table not found, passed team_member_budget_id=%s", team_member_budget_id
        )

    return team_info_response_object


async def _hydrate_member_user_details(
    prisma_client: PrismaClient,
    members: Sequence[Member],
) -> tuple[TeamInfoMember, ...]:
    """Attach ``user_alias`` and fill in a missing ``user_email`` from ``LiteLLM_UserTable`` in one query."""
    user_ids: Final = frozenset(m.user_id for m in members if m.user_id is not None)
    user_rows: Final[Sequence[prisma_models.LiteLLM_UserTable]] = (
        await _user_db(prisma_client).find_many(where={"user_id": {"in": sorted(user_ids)}}) if user_ids else ()
    )
    user_by_id: Final = MappingProxyType({u.user_id: u for u in user_rows})

    def hydrate(m: Member) -> TeamInfoMember:
        user_row: Final = user_by_id.get(m.user_id) if m.user_id is not None else None
        return TeamInfoMember(
            role=m.role,
            user_id=m.user_id,
            user_email=m.user_email or (user_row.user_email if user_row is not None else None),
            user_alias=user_row.user_alias if user_row is not None else None,
        )

    return tuple(hydrate(m) for m in members)


class _OrganizationModelsRow(LiteLLMBaseModel):
    models: list[str] = Field(default=[])  # mutable-ok: pydantic field default


class _TeamRowWithOrganization(LiteLLMBaseModel):
    litellm_organization_table: _OrganizationModelsRow | None = None


def _parent_organization_models(team_row: BaseModel) -> list[str] | None:
    """Return the parent org's model allow-list, or None when the team has no org."""
    organization: Final = _TeamRowWithOrganization.model_validate(team_row.model_dump()).litellm_organization_table
    return organization.models if organization is not None else None


def _effective_access_group_skill_names(
    resolved_groups: "Sequence[prisma_models.LiteLLM_AccessGroupTable]", unresolved_ids: Sequence[str]
) -> tuple[str, ...]:
    """Skill names the team's keys can actually use: none while a listed group has no row,
    because the skill check then clamps the team to public plugins (see skill_visibility)."""
    if unresolved_ids:
        return ()
    return tuple(frozenset(chain.from_iterable(group.access_skill_names or () for group in resolved_groups)))


async def _resolve_team_access_group_resources(
    _team_info: TeamInfoResponseObjectTeamTable,
) -> TeamInfoResponseObjectTeamTable:
    """Return a copy of the team info with access_group_models / mcp_server_ids /
    agent_ids / details resolved from its access groups."""
    if not _team_info.access_group_ids:
        return _team_info
    ag_lookup: Final = await _batch_resolve_access_group_resources(_team_info.access_group_ids)
    resolved_groups: Final = tuple(
        ag_lookup[ag_id] for ag_id in dict.fromkeys(_team_info.access_group_ids) if ag_id in ag_lookup
    )
    unresolved_ids: Final = tuple(
        ag_id for ag_id in dict.fromkeys(_team_info.access_group_ids) if ag_id not in ag_lookup
    )
    return _team_info.model_copy(
        update={
            "access_group_models": list({m for group in resolved_groups for m in (group.access_model_names or [])}),
            "access_group_mcp_server_ids": list(
                {s for group in resolved_groups for s in (group.access_mcp_server_ids or [])}
            ),
            "access_group_agent_ids": list({a for group in resolved_groups for a in (group.access_agent_ids or [])}),
            "access_group_skill_names": _effective_access_group_skill_names(resolved_groups, unresolved_ids),
            "access_group_vector_store_ids": tuple(
                dict.fromkeys(chain.from_iterable(group.access_vector_store_ids or () for group in resolved_groups))
            ),
            "unresolved_access_group_ids": unresolved_ids,
            "access_group_details": tuple(
                TeamAccessGroupModelGrant(
                    access_group_id=group.access_group_id,
                    access_group_name=group.access_group_name,
                    models=tuple(group.access_model_names or ()),
                    mcp_server_ids=tuple(group.access_mcp_server_ids or ()),
                    agent_ids=tuple(group.access_agent_ids or ()),
                    skill_names=tuple(group.access_skill_names or ()),
                    vector_store_ids=tuple(group.access_vector_store_ids or ()),
                )
                for group in resolved_groups
            ),
        }
    )


@router.get("/team/info", tags=["team management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def team_info(
    http_request: Request,
    team_id: str = fastapi.Query(default=None, description="Team ID in the request parameters"),
    key_limit: int | None = fastapi.Query(default=None, description="Limit the number of keys returned", gt=0),
    include_members: bool = fastapi.Query(
        default=True,
        description="Set to false to skip loading the roster: `team_info.members_with_roles` and `team_memberships` come back empty. Page through members with `GET /management/v1/teams/{team_id}/members`",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    get info on team + related keys

    Parameters:
    - team_id: str - Required. The unique identifier of the team to get info on.
    - include_members: bool - Optional, default true. Pass false to get the team's settings without its roster.

    ```
    curl --location 'http://localhost:4000/team/info?team_id=your_team_id_here' \
    --header 'Authorization: Bearer your_api_key_here'
    ```
    """
    from litellm.proxy._types import TeamInfoResponseObjectTeamTable
    from litellm.proxy.proxy_server import model_max_budget_limiter, prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
                },
            )
        if team_id is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"message": "Malformed request. No team id passed in."},
            )

        try:
            team_info: BaseModel | None = await _team_db(prisma_client).find_unique(
                where={"team_id": team_id},
                include={
                    "litellm_model_table": True,
                    "object_permission": True,
                    "litellm_organization_table": True,
                },
            )
            if team_info is None:
                raise Exception
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"message": f"Team not found, passed team id: {team_id}."},
            )
        team_table: Final = LiteLLM_TeamTable.model_validate(team_info.model_dump())
        await validate_membership(user_api_key_dict=user_api_key_dict, team_table=team_table)
        access_role: Final = await get_team_access().strongest_role(user_api_key_dict, team_table)
        organization_models: Final[list[str] | None] = (
            _parent_organization_models(team_info) if access_role is not None else None
        )

        ## GET ALL KEYS ##
        key_rows: Final = await prisma_client.get_data(
            team_id=team_id,
            table_name="key",
            query_type="find_all",
            expires=datetime.now(),
            limit=key_limit,
        )
        keys: Final = list[_DumpableKeyRow](key_rows if key_rows is not None else ())

        if team_info is None:
            ## make sure we still return a total spend ##
            spend = 0
            for k in keys:
                spend += getattr(k, "spend", 0)
            team_info = {"spend": spend}

        ## REMOVE HASHED TOKEN INFO before returning ##
        for key in keys:
            try:
                key = key.model_dump()
            except Exception:
                # if using pydantic v1
                key = key.dict()
            key.pop("token", None)

        ## GET ALL MEMBERSHIPS ##
        returned_tm: Final = (
            await get_all_team_memberships(prisma_client, [team_id], user_id=None) if include_members else ()
        )

        if isinstance(team_info, dict):
            _team_info = TeamInfoResponseObjectTeamTable.model_validate(team_info)
        elif isinstance(team_info, BaseModel):
            _team_info = TeamInfoResponseObjectTeamTable.model_validate(team_info.model_dump())
        else:
            _team_info = TeamInfoResponseObjectTeamTable()

        ## GET TEAM BUDGET (if exists) ##
        team_member_budget_id: Final = _team_default_budget_id(_team_info)
        if team_member_budget_id is not None:
            _team_info = await _add_team_member_budget_table(
                team_member_budget_id=team_member_budget_id,
                prisma_client=prisma_client,
                team_info_response_object=_team_info,
            )
        active_default_budget_id: Final = (
            team_member_budget_id if _team_info.team_member_budget_table is not None else None
        )

        # Resolve resources inherited from access groups
        resolved_team_info: Final = await _resolve_team_access_group_resources(_team_info)

        hydrated_members: Final = (
            await _hydrate_member_user_details(
                prisma_client=prisma_client,
                members=resolved_team_info.members_with_roles,
            )
            if include_members
            else ()
        )
        hydrated_team_info: Final = resolved_team_info.model_copy(
            update={
                "members_with_roles": hydrated_members,
                "organization_models": organization_models,
                "model_max_budget_usage": await build_model_max_budget_usage(
                    entity_type=Litellm_EntityType.TEAM,
                    entity_id=team_id,
                    model_max_budget=resolved_team_info.model_max_budget,
                    cache=model_max_budget_limiter.dual_cache,
                ),
                "budget_limits_usage": await build_budget_limits_usage(
                    budget_limits=resolved_team_info.budget_limits,
                    counter_key=lambda duration: team_window_counter(team_id, duration),
                    entity_type="Team",
                    entity_id=team_id,
                ),
                "caller_edit_access": _caller_edit_access(access_role, _general_settings()),
            }
        )

        response_object: Final = TeamInfoResponseObject(
            team_id=team_id,
            team_info=team_without_secrets(hydrated_team_info),
            keys=keys,
            team_memberships=tuple(
                TeamInfoMembership.model_validate(
                    MappingProxyType(
                        {
                            **tm.model_dump(),
                            **tm.rollover_usage(get_utc_datetime()),
                            "budget_source": member_budget_source(tm.budget_id, active_default_budget_id),
                        }
                    )
                )
                for tm in returned_tm
            ),
        )
        return response_object

    except Exception as e:
        verbose_proxy_logger.error(
            "litellm.proxy.management_endpoints.team_endpoints.py::team_info - Exception occurred - %s\n%s",
            e,
            traceback.format_exc(),
        )
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_400_BAD_REQUEST) from e


@router.get(
    "/team/{team_id}/members/me",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=TeamMemberInfoResponse,
)
@management_endpoint_wrapper
async def team_member_me(
    http_request: Request,
    team_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get the caller's own team-membership row for the given team.

    Used by internal users to view their own spend, budget, budget reset
    date, rate limits, and role within a team — without exposing other
    members' data. The caller is resolved from their API key; the path
    `/members/me` always refers to that caller.

    Returns 404 if the caller is not a member of the team.

    ```
    curl --location 'http://localhost:4000/team/your_team_id/members/me' \
    --header 'Authorization: Bearer your_api_key_here'
    ```
    """
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            },
        )

    caller_user_id: Final = user_api_key_dict.user_id
    if caller_user_id is None:
        # Team keys / service-account keys without a user_id can't resolve "me".
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "API key has no associated user_id; cannot resolve 'me' for team membership."},
        )

    team_table: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )

    caller_identity: Final = _TeamListCallerIdentity(
        user_id=caller_user_id,
        user_email=user_api_key_dict.user_email,
    )
    matched_member: Final = next(
        (member for member in team_table.members_with_roles if _team_member_matches_caller(member, caller_identity)),
        None,
    )
    member_role: Final = matched_member.role if matched_member is not None else None

    if member_role is None:
        # Caller is not a member of this team. Even proxy admins get 404 here —
        # they can use /team/info to view all members; "me" only resolves for
        # actual members of the team.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"User user_id={caller_user_id} is not a member of team_id={team_id}."},
        )

    membership: Final = await get_team_membership(
        user_id=caller_user_id,
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )

    user_row: Final = await get_user_object(
        user_id=caller_user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        user_id_upsert=False,
    )
    user_email: Final = getattr(user_row, "user_email", None) if user_row is not None else None

    if membership is None:
        # Member is in members_with_roles but has no membership row yet
        # (no per-member budget/limits configured). Return defaults.
        return TeamMemberInfoResponse(
            user_id=caller_user_id,
            team_id=team_id,
            team_alias=team_table.team_alias,
            role=member_role,
            user_email=user_email,
            spend=0.0,
            total_spend=0.0,
            budget_id=None,
            litellm_budget_table=None,
        )

    floored: Final = with_total_spend_floor(membership)
    credit: Final = floored.active_rollover_credit()
    return TeamMemberInfoResponse(
        user_id=caller_user_id,
        team_id=team_id,
        team_alias=team_table.team_alias,
        role=member_role,
        user_email=user_email,
        spend=floored.spend,
        total_spend=floored.total_spend,
        budget_id=floored.budget_id,
        litellm_budget_table=floored.litellm_budget_table,
        rollover_credit=credit,
        effective_max_budget=floored.effective_budget_with_rollover(get_utc_datetime()) if credit is not None else None,
    )


async def _set_team_blocked(
    team_id: str,
    blocked: bool,
    user_api_key_dict: UserAPIKeyAuth,
) -> "prisma_models.LiteLLM_TeamTable":
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise Exception("No DB Connected.")

    existing_team: Final = await _team_db(prisma_client).find_unique(where={"team_id": team_id})
    if existing_team is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={team_id}"},
        )

    if not await get_team_access().allows(
        user_api_key_dict, LiteLLM_TeamTable.model_validate(existing_team.model_dump()), TEAM_OR_ORG_ADMIN
    ):
        team_access_denied()

    record: Final = await _team_db(prisma_client).update(
        where={"team_id": team_id},
        data={"blocked": blocked},
        include=_TEAM_UPDATE_INCLUDE,
    )
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={team_id}"},
        )

    await refresh_cached_team(
        team_row=record,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    return team_without_secrets(record.model_copy(update=dict.fromkeys(_TEAM_UPDATE_INCLUDE)))


@router.post("/team/block", tags=["team management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def block_team(
    data: BlockTeamRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Blocks all calls from keys with this team id.

    Parameters:
    - team_id: str - Required. The unique identifier of the team to block.

    Example:
    ```
    curl --location 'http://0.0.0.0:4000/team/block' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "team_id": "team-1234"
    }'
    ```

    Returns:
    - The updated team record with blocked=True



    """
    return await _set_team_blocked(team_id=data.team_id, blocked=True, user_api_key_dict=user_api_key_dict)


@router.post("/team/unblock", tags=["team management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def unblock_team(
    data: BlockTeamRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Unblocks a previously blocked team, re-enabling calls from keys with this team id.

    Parameters:
    - team_id: str - Required. The unique identifier of the team to unblock.

    Example:
    ```
    curl --location 'http://0.0.0.0:4000/team/unblock' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "team_id": "team-1234"
    }'
    ```
    """
    return await _set_team_blocked(team_id=data.team_id, blocked=False, user_api_key_dict=user_api_key_dict)


@router.get(
    "/team/metadata_schema",
    tags=["team management"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=TeamMetadataSchemaResponse,
)
async def get_team_metadata_schema():
    """
    Get the team metadata fields declared in ``general_settings.team_metadata_schema``.

    The UI uses this to prepopulate the team metadata form with the declared
    keys. Returns an empty ``fields`` list when no schema is configured. This
    schema is advisory; server-side enforcement stays with
    ``custom_team_metadata_validate``.
    """
    return TeamMetadataSchemaResponse(fields=TEAM_METADATA_SCHEMA_REGISTRY.get())


@router.get("/team/available")
async def list_available_teams(
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    response_model=list[LiteLLM_TeamTable],
):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=400,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    available_teams = cast(
        list[str] | None,
        (
            litellm.default_internal_user_params.get("available_teams")
            if litellm.default_internal_user_params is not None
            else None
        ),
    )
    if available_teams is None:
        return []

    # filter out teams that the user is already a member of
    user_info: Final = await _user_db(prisma_client).find_unique(where={"user_id": user_api_key_dict.user_id})
    if user_info is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "User not found"},
        )
    user_info_correct_type: Final = LiteLLM_UserTable.model_validate(user_info.model_dump())

    available_teams = [team for team in available_teams if team not in user_info_correct_type.teams]

    available_teams_db: Final = await _team_db(prisma_client).find_many(where={"team_id": {"in": available_teams}})

    available_teams_correct_type = [
        team_without_secrets(LiteLLM_TeamTable.model_validate(team.model_dump())) for team in available_teams_db
    ]

    return available_teams_correct_type


async def _get_org_admin_org_ids(
    user_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> list[str] | None:
    """
    Return the list of organization IDs where the user is an org admin.
    Returns None if the user is not an org admin of any organization or if
    the user cannot be found.
    """
    try:
        caller_user: Final = await get_user_object(
            user_id=user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
        )
    except ValueError:
        # get_user_object raises ValueError when the user doesn't exist
        return None

    if caller_user is None:
        return None

    org_ids: Final = [
        m.organization_id
        for m in (caller_user.organization_memberships or [])
        if m.user_role == LitellmUserRoles.ORG_ADMIN.value and m.organization_id is not None
    ]
    return org_ids if org_ids else None


async def _get_user_team_ids_from_db(
    user_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> tuple[str, ...]:
    try:
        user: Final = await get_user_object(
            user_id=user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=True,
        )
    except UserNotFoundError:
        return ()
    return tuple(user.teams or ()) if user is not None else ()


async def _build_team_list_where_conditions(
    prisma_client: PrismaClient,
    team_id: str | None,
    team_alias: str | None,
    organization_id: str | None,
    user_id: str | None,
    use_deleted_table: bool,
    search: str | None = None,
    search_team_id_match: TeamIdSearchMatch = "exact",
    org_admin_org_ids: list[str] | None = None,
    own_team_ids: tuple[str, ...] = (),
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> dict[str, object] | None:
    """
    Build where conditions for team list query.

    An org admin listing their own teams sees the union of the teams in the
    orgs they administer and `own_team_ids`, the teams they are a member of.

    Returns None when the query is guaranteed to yield no results (e.g. user
    has no team memberships), allowing the caller to skip the DB round-trip.
    """
    where_conditions: Final[dict[str, object]] = {}

    if team_id:
        where_conditions["team_id"] = team_id

    if team_alias:
        where_conditions["team_alias"] = {
            "contains": team_alias,
            "mode": "insensitive",  # Case-insensitive search
        }

    if search:
        where_conditions["OR"] = [
            ({"team_id": {"startsWith": search}} if search_team_id_match == "prefix" else {"team_id": search}),
            {"team_alias": {"contains": search, "mode": "insensitive"}},
        ]

    if organization_id:
        where_conditions["organization_id"] = organization_id
    elif org_admin_org_ids is not None and own_team_ids:
        org_or_membership_scope: Final[prisma_types.LiteLLM_TeamTableWhereInput] = {
            "OR": [{"organization_id": {"in": org_admin_org_ids}}, {"team_id": {"in": list(own_team_ids)}}]
        }
        where_conditions["AND"] = [org_or_membership_scope]
    elif org_admin_org_ids is not None:
        # Org admin: always scope to their orgs, even when filtering by user_id.
        where_conditions["organization_id"] = {"in": org_admin_org_ids}

    if user_id:
        try:
            user_object_correct_type: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                proxy_logging_obj=proxy_logging_obj,
            )
        except ValueError:
            raise HTTPException(
                status_code=404,
                detail={"error": f"User not found, passed user_id={user_id}"},
            )
        if user_object_correct_type is None:
            raise HTTPException(
                status_code=404,
                detail={"error": f"User not found, passed user_id={user_id}"},
            )
        user_team_ids: Final = user_object_correct_type.teams or []

        if use_deleted_table:
            where_conditions["members"] = {"has": user_id}
        else:
            # When user_id is provided, filter by that user's direct team
            # memberships. For org admins the access control gate in
            # list_team_v2 already verified the caller's authority — the
            # filter logic is the same as for regular users.
            if not user_team_ids:
                return None  # no memberships — skip the DB query
            elif team_id is not None:
                # team_id exact-match already in where_conditions; verify membership
                if team_id not in user_team_ids:
                    raise HTTPException(
                        status_code=404,
                        detail={"error": f"User is not a member of team_id={team_id}"},
                    )
            else:
                where_conditions["team_id"] = {"in": user_team_ids}

    return where_conditions


async def _batch_resolve_access_group_resources(
    all_access_group_ids: Sequence[str],
) -> "dict[str, prisma_models.LiteLLM_AccessGroupTable]":
    """
    Batch-fetch access groups in a single DB query and return them keyed by
    access_group_id. Missing/invalid groups are silently omitted.
    """
    from litellm.proxy.proxy_server import prisma_client as _prisma_client

    if not all_access_group_ids or _prisma_client is None:
        return {}

    unique_ids: Final = tuple(frozenset(all_access_group_ids))
    rows: Final = await _access_group_db(_prisma_client).find_many(
        where={"access_group_id": {"in": unique_ids}},
    )
    return {row.access_group_id: row for row in rows}


def _convert_teams_to_response_models(
    teams: Sequence,
    use_deleted_table: bool,
    keys_count_by_team: Mapping[str, int] | None = None,
) -> list[TeamListItem | LiteLLM_TeamTable | LiteLLM_DeletedTeamTable]:
    """Convert raw Prisma team rows to response models."""
    team_list: Final[list[TeamListItem | LiteLLM_TeamTable | LiteLLM_DeletedTeamTable]] = []
    counts: Final = keys_count_by_team or {}
    for team in teams:
        try:
            team_dict = team.model_dump()
        except Exception:
            team_dict = team.dict()

        if use_deleted_table:
            team_list.append(LiteLLM_DeletedTeamTable.model_validate(team_dict))
        else:
            members_with_roles = team_dict.get("members_with_roles")
            if not isinstance(members_with_roles, list):
                members_with_roles = []
                team_dict["members_with_roles"] = members_with_roles
            members_count = len(members_with_roles)
            keys_count = counts.get(team_dict.get("team_id") or "", 0)
            team_list.append(
                TeamListItem.model_validate(
                    cast(  # cast-ok: TeamListItem validates the Prisma model dump
                        object,
                        {
                            **team_dict,
                            "members_count": members_count,
                            "keys_count": keys_count,
                            "access_group_skill_names": None,
                        },
                    )
                )
            )
    return team_list


async def _get_keys_count_by_team(
    prisma_client: PrismaClient,
    teams: Sequence[_TeamIdRow],
) -> dict[str, int]:
    """Aggregate virtual-key counts per team for the given page of teams.

    Runs a single GROUP BY against LiteLLM_VerificationToken. The IN clause is
    bounded by page_size and uses the existing @@index([team_id]), so this is
    one DB round-trip per page. Returns an empty map when the page has no teams.
    """
    page_team_ids: Final = [getattr(t, "team_id", None) for t in teams if getattr(t, "team_id", None)]
    if not page_team_ids:
        return {}

    grouped: Final = cast(  # cast-ok: prisma group_by returns one row per `by` key with `count=` nested under "_count"
        "Sequence[_TeamIdGroupRow]",
        await _tokens_db(prisma_client).group_by(
            by=["team_id"],
            where={"team_id": {"in": page_team_ids}},
            count={"team_id": True},
        ),
    )
    return {row["team_id"]: row.get("_count", {}).get("team_id", 0) for row in grouped if row.get("team_id")}


def _team_list_budget_model(budget_row: _TeamListBudgetRow | None) -> LiteLLM_BudgetTable | None:
    if budget_row is None:
        return None
    return LiteLLM_BudgetTable(
        max_budget=budget_row.max_budget,
        temp_budget_expiry=budget_row.temp_budget_expiry,
        temp_budget_increase=budget_row.temp_budget_increase,
    )


@dataclass(frozen=True, slots=True)
class _TeamListCallerIdentity:
    user_id: str | None
    user_email: str | None


def _team_member_matches_caller(member: Member, caller_identity: _TeamListCallerIdentity) -> bool:
    return (member.user_id is not None and member.user_id == caller_identity.user_id) or (
        member.user_email is not None
        and caller_identity.user_email is not None
        and member.user_email == caller_identity.user_email
    )


def _caller_in_roster(team: TeamListItem, caller_identity: _TeamListCallerIdentity) -> bool:
    return any(_team_member_matches_caller(member, caller_identity) for member in team.members_with_roles)


def _team_member_default_budget_id(
    team: TeamListItem,
    caller_identity: _TeamListCallerIdentity,
    memberships_by_team: Mapping[str, _TeamListMembershipRow],
) -> str | None:
    membership_row: Final = memberships_by_team.get(team.team_id)
    if membership_row is None and not _caller_in_roster(team, caller_identity):
        return None
    member_budget: Final = _team_list_budget_model(
        membership_row.litellm_budget_table if membership_row is not None else None
    )
    if member_budget is not None and member_budget.max_budget is not None:
        return None
    metadata: Final = cast(  # cast-ok: team metadata is stored as a JSON object
        "dict[str, object] | None", team.metadata
    )
    if metadata is None:
        return None
    budget_id: Final = metadata.get("team_member_budget_id")
    return budget_id if isinstance(budget_id, str) else None


def _team_list_caller_membership(
    team: TeamListItem,
    caller_identity: _TeamListCallerIdentity,
    memberships_by_team: Mapping[str, _TeamListMembershipRow],
    default_budget_id: str | None,
    budgets_by_id: Mapping[str, _TeamListBudgetRow],
    now: datetime,
) -> TeamListCallerMembership | None:
    membership_row: Final = memberships_by_team.get(team.team_id)
    if membership_row is None and not _caller_in_roster(team, caller_identity):
        return None
    member_budget_row: Final = membership_row.litellm_budget_table if membership_row is not None else None
    member_budget: Final = _team_list_budget_model(member_budget_row)
    default_budget_row: Final = budgets_by_id.get(default_budget_id) if default_budget_id is not None else None
    team_default_budget: Final = _team_list_budget_model(default_budget_row)
    max_budget: Final = resolve_effective_team_member_budget(
        member_budget=member_budget,
        team_default_budget=team_default_budget,
        now=now,
    )
    budget_reset_at: Final = (
        member_budget_row.budget_reset_at if member_budget_row is not None and max_budget is not None else None
    )
    rollover_credit: Final = (
        active_rollover_credit(
            member_budget_row.max_budget,
            member_budget_row.rollover_max_budget,
            member_budget_row.budget_duration,
            membership_row.rollover_credit,
        )
        if membership_row is not None and member_budget_row is not None
        else None
    )
    return TeamListCallerMembership(
        spend=(membership_row.spend if membership_row is not None else 0.0) or 0.0,
        max_budget=max_budget + (rollover_credit or 0.0) if max_budget is not None else None,
        budget_reset_at=budget_reset_at,
    )


async def _enrich_team_list_with_caller_membership(
    prisma_client: PrismaClient,
    teams: Sequence[TeamListItem],
    caller_identity: _TeamListCallerIdentity,
    now: datetime,
) -> tuple[TeamListItem, ...]:
    caller_user_id: Final = caller_identity.user_id
    if caller_user_id is None:
        return tuple(team.model_copy(update={"caller_membership": None}) for team in teams)
    if not teams:
        return ()

    page_team_ids: Final = tuple(team.team_id for team in teams)
    membership_rows: Final[Sequence[_TeamListMembershipRow]] = await _team_membership_db(prisma_client).find_many(
        # bounded-ok: page_team_ids is capped at 100 teams by list_team_v2
        where={"team_id": {"in": page_team_ids}, "user_id": caller_user_id},
        include={"litellm_budget_table": True},
    )
    memberships_by_team: Final = {row.team_id: row for row in membership_rows}
    default_budget_id_by_team: Final = MappingProxyType(
        {team.team_id: _team_member_default_budget_id(team, caller_identity, memberships_by_team) for team in teams}
    )
    default_budget_ids: Final = tuple(
        dict.fromkeys(budget_id for budget_id in default_budget_id_by_team.values() if budget_id is not None)
    )
    default_budget_rows: Final[Sequence[_TeamListBudgetRow]] = (
        await _budget_db(prisma_client).find_many(
            # bounded-ok: default_budget_ids is derived from this page of at most 100 teams
            where={"budget_id": {"in": default_budget_ids}},
        )
        if default_budget_ids
        else ()
    )
    budgets_by_id: Final = {row.budget_id: row for row in default_budget_rows}
    return tuple(
        team.model_copy(
            update={
                "caller_membership": _team_list_caller_membership(
                    team=team,
                    caller_identity=caller_identity,
                    memberships_by_team=memberships_by_team,
                    default_budget_id=default_budget_id_by_team.get(team.team_id),
                    budgets_by_id=budgets_by_id,
                    now=now,
                )
            }
        )
        for team in teams
    )


async def _enforce_list_team_v2_access(
    user_api_key_dict: UserAPIKeyAuth,
    user_id: str | None,
    organization_id: str | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> tuple[str | None, list[str] | None, tuple[str, ...]]:
    """Enforce access control for list_team_v2.

    - Proxy admins and admin viewers can query any teams.
    - Org admins can query teams within their organizations, plus the teams
      they are a member of when listing their own teams.
    - Regular users can only query their own teams.

    Returns the (possibly overridden) user_id, org_admin_org_ids and, for an
    org admin's own query, the caller's own team ids.
    """
    is_proxy_admin: Final = user_api_key_has_admin_view(user_api_key_dict)
    caller_user_id: Final = user_api_key_dict.user_id

    if is_proxy_admin:
        return user_id, None, ()

    # Always check org admin status so that even own-queries see
    # the full set of organisation teams, not just direct memberships.
    org_admin_org_ids: Final = (
        await _get_org_admin_org_ids(
            user_id=caller_user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if caller_user_id
        else None
    )

    if caller_user_id and org_admin_org_ids is not None:
        # Org admin: validate org_id filter if provided
        if organization_id and organization_id not in org_admin_org_ids:
            raise HTTPException(
                status_code=403,
                detail={"error": "You can only view teams within your organizations."},
            )
        is_own_query: Final = user_id is None or user_id == caller_user_id
        own_team_ids: Final = (
            await _get_user_team_ids_from_db(
                user_id=caller_user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
            if is_own_query
            else ()
        )
        verbose_proxy_logger.debug(
            "list_team_v2: org admin access for user=%s, org_ids=%s, user_id_filter=%s",
            _sanitize_for_log(caller_user_id),
            org_admin_org_ids,
            _sanitize_for_log(None if is_own_query else user_id),
        )
        return None if is_own_query else user_id, org_admin_org_ids, own_team_ids

    # Not an org admin — fall back to standard route check
    if not allowed_route_check_inside_route(user_api_key_dict=user_api_key_dict, requested_user_id=user_id):
        raise HTTPException(
            status_code=401,
            detail={
                "error": f"Only admin users can query all teams/other teams. Your user role={user_api_key_dict.user_role}"
            },
        )
    # Regular user — auto-inject caller's user_id
    return user_id if user_id is not None else caller_user_id, None, ()


@router.get(
    "/v2/team/list",
    tags=["team management"],
    response_model=TeamListResponse,
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def list_team_v2(
    http_request: Request,
    user_id: str | None = fastapi.Query(default=None, description="Only return teams which this 'user_id' belongs to"),
    organization_id: str | None = fastapi.Query(
        default=None,
        description="Only return teams which this 'organization_id' belongs to",
    ),
    team_id: str | None = fastapi.Query(default=None, description="Only return teams which this 'team_id' belongs to"),
    team_alias: str | None = fastapi.Query(
        default=None,
        description="Only return teams which this 'team_alias' belongs to. Supports partial matching.",
    ),
    search: str | None = fastapi.Query(
        default=None,
        description="Combined search: matches teams whose 'team_id' matches the value OR whose 'team_alias' contains it (case-insensitive).",
    ),
    search_team_id_match: Annotated[
        TeamIdSearchMatch,
        fastapi.Query(
            description="How 'search' matches 'team_id': 'exact' (default) or 'prefix' for a case-sensitive prefix match."
        ),
    ] = "exact",
    page: int = fastapi.Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = fastapi.Query(default=10, description="Number of teams per page", ge=1, le=100),
    sort_by: str | None = fastapi.Query(
        default=None,
        description="Column to sort by (e.g. 'team_id', 'team_alias', 'created_at')",
    ),
    sort_order: str = fastapi.Query(default="asc", description="Sort order ('asc' or 'desc')"),
    status: str | None = fastapi.Query(default=None, description="Filter by status (e.g. 'deleted')"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> TeamListResponse:
    """
    Get a paginated list of teams with filtering and sorting options.

    Parameters:
        user_id: Optional[str]
            Only return teams which this user belongs to
        organization_id: Optional[str]
            Only return teams which belong to this organization
        team_id: Optional[str]
            Filter teams by exact team_id match
        team_alias: Optional[str]
            Filter teams by partial team_alias match
        page: int
            The page number to return
        page_size: int
            The number of items per page
        sort_by: Optional[str]
            Column to sort by (e.g. 'team_id', 'team_alias', 'created_at')
        sort_order: str
            Sort order ('asc' or 'desc')
        status: Optional[str]
            Filter by status. Currently supports "deleted" to query deleted teams.
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": f"No db connected. prisma client={prisma_client}"},
        )

    # --- Access control ---
    user_id, org_admin_org_ids, own_team_ids = await _enforce_list_team_v2_access(
        user_api_key_dict=user_api_key_dict,
        user_id=user_id,
        organization_id=organization_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    if status is not None and status != "deleted":
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid status value. Currently only 'deleted' is supported."},
        )

    use_deleted_table: Final = status == "deleted"

    # Calculate skip and take for pagination
    skip: Final = (page - 1) * page_size

    # Build where conditions based on provided parameters.
    # Returns None when the query is guaranteed to yield no results.
    where_conditions: Final = await _build_team_list_where_conditions(
        prisma_client=prisma_client,
        team_id=team_id,
        team_alias=team_alias,
        organization_id=organization_id,
        user_id=user_id,
        use_deleted_table=use_deleted_table,
        search=search,
        search_team_id_match=search_team_id_match,
        org_admin_org_ids=org_admin_org_ids,
        own_team_ids=own_team_ids,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    if where_conditions is None:
        return TeamListResponse(
            teams=[],
            total=0,
            page=page,
            page_size=page_size,
            total_pages=0,
        )

    from litellm.proxy.management_helpers.team_list_sorting import (
        COMPUTED_TEAM_SORTS,
        UnsupportedTeamFilter,
        sorted_team_ids,
    )

    valid_sort_columns: Final = (
        "team_id",
        "team_alias",
        "created_at",
        "spend",
        "max_budget",
        "tpm_limit",
        "rpm_limit",
        "updated_at",
    )
    sort_direction: Final = "desc" if str(sort_order).lower() == "desc" else "asc"
    nullable_sort: Final = sort_by in ("max_budget", "tpm_limit", "rpm_limit")
    order_by: Final = (
        (
            {sort_by: {"sort": sort_direction, "nulls": "first" if sort_direction == "desc" else "last"}},
            {"team_id": "asc"},
        )
        if nullable_sort
        else {"team_id": sort_direction}
        if sort_by == "team_id"
        else ({sort_by: sort_direction}, {"team_id": "asc"})
        if sort_by in ("spend", "updated_at") or (where_conditions and sort_by in valid_sort_columns)
        else {sort_by: sort_direction}
        if sort_by in valid_sort_columns
        else ({"created_at": "desc"}, {"team_id": "asc"})
        if where_conditions
        else {"created_at": "desc"}
    )
    computed_sort: Final = not use_deleted_table and sort_by in COMPUTED_TEAM_SORTS
    sorted_ids: Final = (
        await sorted_team_ids(
            prisma_client,
            where=where_conditions,
            sort_by=sort_by or "",
            descending=sort_direction == "desc",
            skip=skip,
            take=page_size,
        )
        if computed_sort
        else ()
    )

    if isinstance(sorted_ids, UnsupportedTeamFilter):
        raise HTTPException(status_code=500, detail="Unsupported team sorting filter")

    # Get teams with pagination
    if use_deleted_table:
        # LiteLLM_DeletedTeamTable has no litellm_model_table relation, unlike below
        teams = await _deleted_team_db(prisma_client).find_many(
            where=where_conditions,
            skip=skip,
            take=page_size,
            order=order_by,
        )
        # Get total count for pagination
        total_count = await _deleted_team_db(prisma_client).count(where=where_conditions)
    else:
        teams = await _team_db(prisma_client).find_many(
            # bounded-ok: sorted_ids comes from LIMIT page_size, capped at 100 by the route
            where={"AND": (where_conditions, {"team_id": {"in": sorted_ids}})} if computed_sort else where_conditions,
            skip=0 if computed_sort else skip,
            take=page_size,
            order=order_by,
            include=_INCLUDE_MODEL_TABLE,
        )
        # Get total count for pagination
        total_count = await _team_db(prisma_client).count(where=where_conditions)

    positions: Final = {team_id: index for index, team_id in enumerate(sorted_ids)}
    sorted_teams: Final = sorted(teams, key=lambda team: positions[team.team_id]) if computed_sort else teams

    # Calculate total pages
    total_pages: Final = -(-total_count // page_size)  # Ceiling division

    # Aggregate virtual-key counts per team for the current page. The deleted
    # table does not carry keys_count, so it is skipped.
    keys_count_by_team: Final = (
        await _get_keys_count_by_team(prisma_client, sorted_teams) if not use_deleted_table else {}
    )

    # Convert Prisma models to response models with members_count and keys_count
    team_list: Final = _convert_teams_to_response_models(
        sorted_teams, use_deleted_table, keys_count_by_team=keys_count_by_team
    )

    # Resolve resources inherited from access groups (single batch query)
    if not use_deleted_table:
        team_items_with_ag: Final = [t for t in team_list if isinstance(t, TeamListItem) and t.access_group_ids]
        if team_items_with_ag:
            all_ag_ids: Final = [ag_id for t in team_items_with_ag for ag_id in (t.access_group_ids or [])]
            ag_lookup: Final = await _batch_resolve_access_group_resources(all_ag_ids)
            for team_item in team_items_with_ag:
                team_groups = tuple(
                    ag_lookup[ag_id] for ag_id in (team_item.access_group_ids or []) if ag_id in ag_lookup
                )
                team_item.access_group_models = list(
                    {m for group in team_groups for m in (group.access_model_names or [])}
                )
                team_item.access_group_mcp_server_ids = list(
                    {s for group in team_groups for s in (group.access_mcp_server_ids or [])}
                )
                team_item.access_group_agent_ids = list(
                    {a for group in team_groups for a in (group.access_agent_ids or [])}
                )
                team_item.access_group_skill_names = _effective_access_group_skill_names(
                    team_groups, tuple(ag_id for ag_id in (team_item.access_group_ids or []) if ag_id not in ag_lookup)
                )

    caller_identity: Final = _TeamListCallerIdentity(
        user_id=user_api_key_dict.user_id,
        user_email=user_api_key_dict.user_email,
    )
    team_list_with_caller_membership: Final = (
        await _enrich_team_list_with_caller_membership(
            prisma_client=prisma_client,
            teams=tuple(team for team in team_list if isinstance(team, TeamListItem)),
            caller_identity=caller_identity,
            now=get_utc_datetime(),
        )
        if not use_deleted_table and team_list
        else team_list
    )
    return TeamListResponse(
        teams=[team_without_secrets(team) for team in team_list_with_caller_membership],
        total=total_count,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@dataclass(frozen=True, slots=True)
class _TeamsWithModelTable:
    table: "TableActions[_RawTeamRow]"

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_RawTeamRow]:
        return await self.table.find_many(where=where, include={"litellm_model_table": True})


_TEAM_IDS_WITH_MEMBER_SQL: Final = """SELECT team_id FROM "LiteLLM_TeamTable"
 WHERE members_with_roles @> $1::text::jsonb
 ORDER BY ctid"""


async def _authorize_and_filter_teams(
    user_api_key_dict: UserAPIKeyAuth,
    user_id: str | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> list:
    """
    Authorize the /team/list request and return filtered teams.

    - Proxy admins: all teams (or filtered by user_id if provided).
    - Org admins: teams from their orgs (scoped to user_id if provided).
    - Own query (user_id matches caller): teams the user is a member of, across all orgs.
    - Others: 401.
    """
    is_proxy_admin: Final = user_api_key_has_admin_view(user_api_key_dict)
    is_own_query: Final = (
        user_id is not None and user_api_key_dict.user_id is not None and user_api_key_dict.user_id == user_id
    )
    allowed_org_ids: list[str] | None = None

    if not is_proxy_admin:
        # Check if user is an org admin (even for own queries, so they see org teams)
        if user_api_key_dict.user_id is not None:
            caller_user: Final = await get_user_object(
                user_id=user_api_key_dict.user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                proxy_logging_obj=proxy_logging_obj,
            )
            if caller_user is not None:
                allowed_org_ids = [
                    m.organization_id
                    for m in (caller_user.organization_memberships or [])
                    if m.user_role == LitellmUserRoles.ORG_ADMIN.value and m.organization_id is not None
                ]
                if not allowed_org_ids:
                    allowed_org_ids = None

        if allowed_org_ids is None and not is_own_query:
            raise HTTPException(
                status_code=401,
                detail={
                    "error": f"Only admin users can query all teams/other teams. Your user role={user_api_key_dict.user_role}"
                },
            )

    if allowed_org_ids is not None and not is_own_query:
        org_teams: Final = await _raw_team_db(TeamRepository(prisma_client)).find_many(
            where={"organization_id": {"in": allowed_org_ids}},
            include={"litellm_model_table": True},
        )
        if not user_id:
            return list(org_teams)
        return [
            team
            for team in org_teams
            if team.members_with_roles and any(m.get("user_id") == user_id for m in team.members_with_roles)
        ]

    if not user_id:
        # Proxy admin: all teams
        return list(await _raw_team_db(TeamRepository(prisma_client)).find_many(include={"litellm_model_table": True}))

    member_filter: Final = json.dumps([{"user_id": user_id}], ensure_ascii=True)
    member_team_ids: Final = [
        str(row["team_id"]) for row in await prisma_client.db.query_raw(_TEAM_IDS_WITH_MEMBER_SQL, member_filter)
    ]
    teams_by_id: Final = {
        team.team_id: team
        for team in await find_many_in(
            _TeamsWithModelTable(_raw_team_db(TeamRepository(prisma_client))), "team_id", member_team_ids
        )
    }
    return [
        team
        for team in (teams_by_id.get(team_id) for team_id in member_team_ids)
        if team is not None
        and team.members_with_roles
        and any(m.get("user_id") == user_id for m in team.members_with_roles)
    ]


@router.get("/team/list", tags=["team management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def list_team(
    http_request: Request,
    user_id: str | None = fastapi.Query(default=None, description="Only return teams which this 'user_id' belongs to"),
    organization_id: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    ```
    curl --location --request GET 'http://0.0.0.0:4000/team/list' \
        --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Parameters:
    - user_id: str - Optional. If passed will only return teams that the user_id is a member of.
    - organization_id: str - Optional. If passed will only return teams that belong to the organization_id. Pass 'default_organization' to get all teams without organization_id.
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=400,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    filtered_response: Final = await _authorize_and_filter_teams(
        user_api_key_dict=user_api_key_dict,
        user_id=user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    _team_ids: Final = [team.team_id for team in filtered_response]
    returned_tm: Final = await get_all_team_memberships(prisma_client, _team_ids, user_id=user_id)

    returned_responses: list[TeamListResponseObject] = []
    for team in filtered_response:
        _team_memberships: list[LiteLLM_TeamMembership] = []
        for tm in returned_tm:
            if tm.team_id == team.team_id:
                _team_memberships.append(tm)

        # add all keys that belong to the team
        keys = _as_list(await _tokens_db(prisma_client).find_many(where={"team_id": team.team_id}))

        try:
            returned_responses.append(
                TeamListResponseObject(
                    **team.model_dump(),
                    team_memberships=_team_memberships,
                    keys=keys,
                )
            )
        except Exception as e:
            team_exception = f"""Invalid team object for team_id: {team.team_id}. team_object={team.model_dump()}.
            Error: {e}
            """
            verbose_proxy_logger.exception(team_exception)
            continue
    # Sort the responses by team_alias
    returned_responses.sort(key=lambda x: getattr(x, "team_alias", "") or "")

    if organization_id is not None:
        if organization_id == SpecialManagementEndpointEnums.DEFAULT_ORGANIZATION.value:
            returned_responses = [team for team in returned_responses if team.organization_id is None]
        else:
            returned_responses = [team for team in returned_responses if team.organization_id == organization_id]

    return [team_without_secrets(team) for team in returned_responses]


async def get_paginated_teams(
    prisma_client: PrismaClient,
    page_size: int = 10,
    page: int = 1,
) -> tuple[list[LiteLLM_TeamTable], int]:
    """
    Get paginated list of teams from team table

    Parameters:
        prisma_client: PrismaClient - The database client
        page_size: int - Number of teams per page
        page: int - Page number (1-based)

    Returns:
        Tuple[List[LiteLLM_TeamTable], int] - (list of teams, total count)
    """
    try:
        # Calculate skip for pagination
        skip: Final = (page - 1) * page_size
        # Get total count
        total_count: Final = await _team_db(prisma_client).count()

        # Get paginated teams
        teams: Final = await _team_db(prisma_client).find_many(
            skip=skip,
            take=page_size,
            order={"team_alias": "asc"},  # Sort by team_alias
        )
        return teams, total_count
    except Exception as e:
        verbose_proxy_logger.exception("[Non-Blocking] Error getting paginated teams: %s", e)
        return [], 0


@router.get(
    "/team/filter/ui",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    responses={
        200: {"model": list[LiteLLM_TeamTable]},
    },
)
async def ui_view_teams(
    team_id: str | None = fastapi.Query(default=None, description="Team ID in the request parameters"),
    team_alias: str | None = fastapi.Query(default=None, description="Team alias in the request parameters"),
    page: int = fastapi.Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = fastapi.Query(default=50, description="Number of items per page", ge=1, le=100),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [PROXY-ADMIN ONLY] Filter teams based on partial match of team_id or team_alias with pagination.

    Args:
        user_id (Optional[str]): Partial user ID to search for
        user_email (Optional[str]): Partial email to search for
        page (int): Page number for pagination (starts at 1)
        page_size (int): Number of items per page (max 100)
        user_api_key_dict (UserAPIKeyAuth): User authentication information

    Returns:
        List[LiteLLM_SpendLogs]: Paginated list of matching user records
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    try:
        # Calculate offset for pagination
        skip: Final = (page - 1) * page_size

        # Build where conditions based on provided parameters
        where_conditions: Final[_TeamUiViewFilters] = {}

        if team_id:
            where_conditions["team_id"] = {
                "contains": team_id,
                "mode": "insensitive",  # Case-insensitive search
            }

        if team_alias:
            where_conditions["team_alias"] = {
                "contains": team_alias,
                "mode": "insensitive",  # Case-insensitive search
            }

        # Query users with pagination and filters
        teams: Final = await _team_db(prisma_client).find_many(
            where=where_conditions,
            skip=skip,
            take=page_size,
            order=({"created_at": "desc"}, {"team_id": "asc"}) if where_conditions else {"created_at": "desc"},
        )

        if not teams:
            return []

        return [team_without_secrets(team) for team in teams]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching teams: {e}")


@router.post(
    "/team/model/add",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def team_model_add(
    data: TeamModelAddRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Add models to a team's allowed model list. Only proxy admin or team admin can add models.

    Parameters:
    - team_id: str - Required. The team to add models to
    - models: List[str] - Required. List of models to add to the team

    Example Request:
    ```
    curl --location 'http://0.0.0.0:4000/team/model/add' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "team_id": "team-1234",
        "models": ["gpt-4", "claude-2"]
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    # Get existing team
    team_row: Final = await _team_db(prisma_client).find_unique(where={"team_id": data.team_id})

    if team_row is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={data.team_id}"},
        )

    team_obj: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())

    # Authorization check - only proxy admin, team admin, or org admin can add models
    if not await get_team_access().allows(user_api_key_dict, team_obj, TEAM_OR_ORG_ADMIN):
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admin or team admin can modify team models"},
        )

    return await append_team_models(
        data=data,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


async def append_team_models(
    *,
    data: TeamModelAddRequest,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> "prisma_models.LiteLLM_TeamTable":
    # Atomic array append with dedup at the database level so concurrent
    # BYOK model creates don't overwrite each other's team.models entries.
    # When the team currently has models=[] (unrestricted access), the
    # CASE expression inserts the 'all-proxy-models' sentinel first.
    models_to_add: Final = list(data.models)
    await _execute_raw(prisma_client)(
        'UPDATE "LiteLLM_TeamTable" '
        "SET models = ("
        "  SELECT ARRAY(SELECT DISTINCT unnest("
        "    CASE WHEN cardinality(COALESCE(models, ARRAY[]::text[])) = 0 "
        "         THEN ARRAY['all-proxy-models']::text[] "
        "         ELSE models "
        "    END || $1::text[]"
        "  ))"
        ") "
        "WHERE team_id = $2",
        models_to_add,
        data.team_id,
    )
    # Re-fetch via update (write-routed) instead of find_unique (read-routed)
    # to avoid returning stale data from a read replica. The models column
    # was already set by execute_raw above; this just retrieves the row from
    # the writer and lets Prisma bump updated_at.
    # `include` mirrors the relations the auth path consumes off the cached
    # team object so that `_refresh_cached_team` doesn't null them out.
    updated_team: Final = await _team_db(prisma_client).update(
        where={"team_id": data.team_id},
        data={"updated_at": datetime.now(timezone.utc)},
        include={"litellm_model_table": True, "object_permission": True},
    )
    if updated_team is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={data.team_id}"},
        )

    await refresh_cached_team(
        team_row=updated_team,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    return team_without_secrets(updated_team)


@router.post(
    "/team/model/delete",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def team_model_delete(
    data: TeamModelDeleteRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Remove models from a team's allowed model list. Only proxy admin or team admin can remove models.

    Parameters:
    - team_id: str - Required. The team to remove models from
    - models: List[str] - Required. List of models to remove from the team

    Example Request:
    ```
    curl --location 'http://0.0.0.0:4000/team/model/delete' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "team_id": "team-1234",
        "models": ["gpt-4"]
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    # Get existing team
    team_row: Final = await _team_db(prisma_client).find_unique(where={"team_id": data.team_id})

    if team_row is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={data.team_id}"},
        )

    team_obj: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())

    # Authorization check - only proxy admin, team admin, or org admin can remove models
    if not await get_team_access().allows(user_api_key_dict, team_obj, TEAM_OR_ORG_ADMIN):
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admin or team admin can modify team models"},
        )

    # Get current models list
    current_models: Final[Sequence[str]] = team_obj.models or []

    # Remove specified models
    updated_models: Final = [m for m in current_models if m not in data.models]

    # Update team. See team_model_add for the rationale on `include`.
    updated_team: Final = await _team_db(prisma_client).update(
        where={"team_id": data.team_id},
        data={"models": updated_models},
        include={"litellm_model_table": True, "object_permission": True},
    )
    if updated_team is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={data.team_id}"},
        )

    await refresh_cached_team(
        team_row=updated_team,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    return team_without_secrets(updated_team)


@router.get(
    "/team/permissions_list",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def team_member_permissions(
    team_id: str = fastapi.Query(default=None, description="Team ID in the request parameters"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> GetTeamMemberPermissionsResponse:
    """
    Get the team member permissions for a team
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    ## CHECK IF USER IS PROXY ADMIN OR TEAM ADMIN OR ORG ADMIN
    existing_team_row: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=None,
        proxy_logging_obj=proxy_logging_obj,
        check_cache_only=False,
        check_db_only=True,
    )

    complete_team_data: Final = LiteLLM_TeamTable.model_validate(existing_team_row.model_dump())

    # Admin Viewer follows the read-parity rule: see team permissions like
    # a Proxy Admin would. Team / org admins keep their existing scope.
    if (
        hasattr(user_api_key_dict, "user_role")
        and not user_api_key_has_admin_view(user_api_key_dict)
        and not await get_team_access().allows(user_api_key_dict, complete_team_data, TEAM_OR_ORG_ADMIN)
        and not _is_available_team(
            team_id=complete_team_data.team_id,
            user_api_key_dict=user_api_key_dict,
        )
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Call not allowed. User not proxy admin OR team admin. route={}, team_id={}".format(
                    "/team/member_add",
                    complete_team_data.team_id,
                )
            },
        )

    if existing_team_row.team_member_permissions is None:
        existing_team_row.team_member_permissions = TeamMemberPermissionChecks.default_team_member_permissions()

    return GetTeamMemberPermissionsResponse(
        team_id=team_id,
        team_member_permissions=existing_team_row.team_member_permissions,
        all_available_permissions=TeamMemberPermissionChecks.get_all_available_team_member_permissions(),
    )


@router.post(
    "/team/permissions_update",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_team_member_permissions(
    data: UpdateTeamMemberPermissionsRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> LiteLLM_TeamTable:
    """
    Update the team member permissions for a team
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    ## CHECK IF USER IS PROXY ADMIN OR TEAM ADMIN OR ORG ADMIN
    existing_team_row: Final = await get_team_object(
        team_id=data.team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=None,
        proxy_logging_obj=proxy_logging_obj,
        check_cache_only=False,
        check_db_only=True,
    )

    complete_team_data: Final = LiteLLM_TeamTable.model_validate(existing_team_row.model_dump())

    # Available-team self-join must NOT grant write access to team-wide
    # permission policies; only proxy/team/org admins can update them.
    if not await get_team_access().allows(user_api_key_dict, complete_team_data, TEAM_OR_ORG_ADMIN):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Call not allowed. User not proxy admin OR team admin. route={}, team_id={}".format(
                    "/team/permissions_update",
                    complete_team_data.team_id,
                )
            },
        )
    # Update the team member permissions
    updated_team: Final = await _team_db(prisma_client).update(
        where={"team_id": data.team_id},
        data={"team_member_permissions": data.team_member_permissions},
    )
    if updated_team is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team not found, passed team_id={data.team_id}"},
        )

    return team_without_secrets(updated_team)  # pyright: ignore[reportReturnType]  # prisma row, coerced by this route's response_model


@router.post(
    "/team/permissions_bulk_update",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BulkUpdateTeamMemberPermissionsResponse,
)
@management_endpoint_wrapper
async def bulk_update_team_member_permissions(
    data: BulkUpdateTeamMemberPermissionsRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Append permissions to existing teams.

    Either pass team_ids to target specific teams, or set
    apply_to_all_teams=True to update every team. For each team,
    the provided permissions are merged with the team's existing
    permissions (duplicates are skipped).
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can bulk-update team permissions"},
        )

    if not data.permissions:
        return {
            "message": "No permissions provided",
            "teams_updated": 0,
        }

    if not data.apply_to_all_teams and not data.team_ids:
        raise HTTPException(
            status_code=400,
            detail={"error": "Must provide team_ids or set apply_to_all_teams=true"},
        )

    if data.apply_to_all_teams and data.team_ids:
        raise HTTPException(
            status_code=400,
            detail={"error": "Cannot set both apply_to_all_teams=true and team_ids"},
        )

    permissions_to_add: Final = set(data.permissions)

    if data.team_ids:
        teams_updated = await _append_permissions_to_specific_teams(prisma_client, data.team_ids, permissions_to_add)
    else:
        teams_updated = await _append_permissions_to_all_teams(prisma_client, permissions_to_add)

    return {
        "message": "Team permissions updated successfully",
        "teams_updated": teams_updated,
        "permissions_appended": data.permissions,
    }


async def _compute_and_batch_updates(
    prisma_client: PrismaClient,
    teams: "Sequence[prisma_models.LiteLLM_TeamTable]",
    permissions_to_add: AbstractSet[str],
) -> int:
    """Compute merged permissions and batch-write updates. Returns count of teams updated."""
    updates: Final[list[tuple[str, list[str]]]] = []
    for team in teams:
        existing = set(team.team_member_permissions or [])
        if permissions_to_add <= existing:
            continue
        merged = sorted(existing | permissions_to_add)  # normalise to alphabetical order
        updates.append((team.team_id, merged))

    if updates:
        batcher: Final = prisma_client.db.batch_()
        for team_id, merged_perms in updates:
            batcher.litellm_teamtable.update(
                where={"team_id": team_id},
                data={"team_member_permissions": merged_perms},
            )
        await batcher.commit()

    return len(updates)


async def _append_permissions_to_specific_teams(
    prisma_client: PrismaClient, team_ids: list[str], permissions_to_add: AbstractSet[str]
) -> int:
    """Fetch specific teams by ID and append permissions."""
    teams: Final = await _team_db(prisma_client).find_many(
        where={"team_id": {"in": team_ids}},
    )

    found_ids: Final = {team.team_id for team in teams}
    missing_ids: Final = set(team_ids) - found_ids
    if missing_ids:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Team(s) not found: {sorted(missing_ids)}"},
        )

    return await _compute_and_batch_updates(prisma_client, teams, permissions_to_add)


async def _append_permissions_to_all_teams(prisma_client: PrismaClient, permissions_to_add: AbstractSet[str]) -> int:
    """Paginated read + batched write across all teams."""
    teams_updated = 0
    cursor = None
    BATCH_SIZE: Final = 500

    while True:
        find_args: _TeamFindManyArgs = {
            "take": BATCH_SIZE,
            "order": {"team_id": "asc"},
        }
        if cursor is not None:
            find_args["cursor"] = {"team_id": cursor}
            find_args["skip"] = 1

        teams = await _team_db(prisma_client).find_many(**find_args)

        if not teams:
            break

        teams_updated += await _compute_and_batch_updates(prisma_client, teams, permissions_to_add)

        cursor = teams[-1].team_id

        if len(teams) < BATCH_SIZE:
            break

    return teams_updated


def _daily_activity_error(*, status_code: int, message: str) -> HTTPException:
    """Single construction site for the `{"error": ...}` detail shape the
    /team/daily/activity endpoints have always returned."""
    return HTTPException(status_code=status_code, detail={"error": message})


class _TeamDailyActivityScope(NamedTuple):
    team_ids: list[str] | None  # mutable-ok: downstream daily-activity signatures take str | list unions
    exclude_team_ids: list[str] | None  # mutable-ok: downstream daily-activity signatures take str | list unions
    team_alias_metadata: dict[str, dict[str, object]]  # mutable-ok: entity_metadata_field shape
    api_key_filter: str | list[str] | None  # mutable-ok: downstream daily-activity signatures take str | list unions


class _TeamAliasRow(TypedDict):
    team_id: ReadOnly[str]
    team_alias: ReadOnly[str | None]


_TEAM_ALIAS_ROWS: Final = TypeAdapter(tuple[_TeamAliasRow, ...])


async def _alias_metadata_of_every_team(
    prisma_client: PrismaClient,
) -> dict[str, dict[str, object]]:  # mutable-ok: entity_metadata_field shape
    rows: Final = _TEAM_ALIAS_ROWS.validate_python(await _team_db(prisma_client).group_by(by=["team_id", "team_alias"]))
    return {row["team_id"]: {"team_alias": row["team_alias"]} for row in rows}


async def _teams_named(
    prisma_client: PrismaClient, team_ids: Sequence[str] | None, *, tolerate_database_outage: bool
) -> Sequence["prisma_models.LiteLLM_TeamTable"]:
    lookup: Final = (
        find_many_in(_team_db(prisma_client), "team_id", team_ids)
        if team_ids
        else _team_db(prisma_client).find_many(where={})
    )
    return await unless_database_fails(lookup, [], "its team aliases") if tolerate_database_outage else await lookup


async def resolve_team_daily_activity_scope(
    *,
    team_ids: str | None,
    exclude_team_ids: str | None,
    api_key: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> _TeamDailyActivityScope:
    """Resolve which teams the caller may see and whether results must be
    narrowed to their own API keys. Shared by the paginated and aggregated
    /team/daily/activity endpoints so both enforce identical permissions."""
    # Convert comma-separated tags string to list if provided
    team_ids_list = team_ids.split(",") if team_ids else None
    exclude_team_ids_list: list[str] | None = None

    if exclude_team_ids:
        exclude_team_ids_list = exclude_team_ids.split(",") if exclude_team_ids else None

    if not user_api_key_has_admin_view(user_api_key_dict):
        user_info: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_id_upsert=False,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=True,
        )
        if user_info is None:
            raise _daily_activity_error(status_code=404, message=f"User= {user_api_key_dict.user_id} not found")

        if team_ids_list is None:
            team_ids_list = user_info.teams
        else:
            # check if all team_ids are in user_info.teams
            for team_id in team_ids_list:
                if team_id not in user_info.teams:
                    raise _daily_activity_error(
                        status_code=404,
                        message=f"User does not belong to Team= {team_id}. Call `/user/info` to see user's teams",
                    )

    has_admin_view: Final = user_api_key_has_admin_view(user_api_key_dict)
    team_aliases: Final[Sequence[prisma_models.LiteLLM_TeamTable]] = (
        ()
        if has_admin_view and not team_ids_list
        else await _teams_named(prisma_client, team_ids_list, tolerate_database_outage=has_admin_view)
    )
    team_alias_metadata: Final[dict[str, dict[str, object]]] = (  # mutable-ok: entity_metadata_field shape
        await unless_database_fails(_alias_metadata_of_every_team(prisma_client), {}, "its team aliases")
        if has_admin_view and not team_ids_list
        else {t.team_id: {"team_alias": _as_object(t.team_alias)} for t in team_aliases}
    )

    # Check if user is team admin or has /team/daily/activity permission
    # If not, filter by user's API keys.
    #
    # Earlier this loop used `any-team admin -> set has_full_team_view=True
    # for the entire request`, so an admin of one team that requested
    # data for several teams would see API-key-level breakdowns for all
    # of them. Require full view on EVERY requested team — if the caller
    # only has admin/permission for a strict subset, fall back to
    # filtering the entire response by their own API keys (they can re-
    # request the admin-only teams separately to get the wider view).
    user_api_keys: list[str] | None = None
    if not user_api_key_has_admin_view(user_api_key_dict) and team_ids_list and team_aliases:
        has_full_team_view = True
        for team_alias in team_aliases:
            team_obj = LiteLLM_TeamTable.model_validate(team_alias.model_dump())
            is_admin = is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team_obj)
            has_perm = team_member_has_permission(
                user_api_key_dict=user_api_key_dict,
                team_obj=team_obj,
                permission="/team/daily/activity",
            )
            if not (is_admin or has_perm):
                has_full_team_view = False
                break

        # If user does not have full team view, filter by their API keys
        if not has_full_team_view:
            # Get all API keys for this user
            user_keys: Final = await _tokens_db(prisma_client).find_many(where={"user_id": user_api_key_dict.user_id})
            user_api_keys = [key.token for key in user_keys if key.token]
            # If user has no API keys, return empty result
            if not user_api_keys:
                user_api_keys = []

    selected_key: Final = api_key_from_bucket(api_key) if api_key else None
    final_api_key_filter: str | list[str] | None
    if user_api_keys is None:
        final_api_key_filter = [selected_key] if selected_key is not None else None
    elif selected_key is not None:
        final_api_key_filter = [selected_key] if selected_key in user_api_keys else []
    else:
        final_api_key_filter = user_api_keys

    return _TeamDailyActivityScope(
        team_ids=team_ids_list,
        exclude_team_ids=exclude_team_ids_list,
        team_alias_metadata=team_alias_metadata,
        api_key_filter=final_api_key_filter,
    )


@router.get(
    "/team/daily/activity",
    response_model=SpendAnalyticsPaginatedResponse,
    tags=["team management"],
)
async def get_team_daily_activity(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    team_ids: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    page: int = 1,
    page_size: int = 10,
    exclude_team_ids: str | None = None,
):
    """
    Get daily activity for specific teams or all teams.

    Args:
        team_ids (Optional[str]): Comma-separated list of team IDs to filter by. If not provided, returns data for all teams.
        start_date (Optional[str]): Start date for the activity period (YYYY-MM-DD).
        end_date (Optional[str]): End date for the activity period (YYYY-MM-DD).
        model (Optional[str]): Filter by model name.
        api_key (Optional[str]): Filter by API key.
        page (int): Page number for pagination.
        page_size (int): Number of items per page.
        exclude_team_ids (Optional[str]): Comma-separated list of team IDs to exclude.
    Returns:
        SpendAnalyticsPaginatedResponse: Paginated response containing daily activity data.
    """
    from litellm.proxy.proxy_server import (
        llm_router,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise _daily_activity_error(status_code=500, message=CommonProxyErrors.db_not_connected_error.value)

    scope: Final = await resolve_team_daily_activity_scope(
        team_ids=team_ids,
        exclude_team_ids=exclude_team_ids,
        api_key=api_key,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    activity: Final = await get_daily_activity(
        prisma_client=prisma_client,
        table_name="litellm_dailyteamspend",
        entity_id_field="team_id",
        entity_id=scope.team_ids,
        entity_metadata_field=scope.team_alias_metadata,
        exclude_entity_ids=scope.exclude_team_ids,
        start_date=start_date,
        end_date=end_date,
        model=model,
        api_key=scope.api_key_filter,
        page=page,
        page_size=page_size,
    )
    return with_ptu_consumption(activity, llm_router, single_team_id(scope.team_ids))


_MAX_AGGREGATED_RANGE_DAYS: Final = 400


def aggregated_date_range_error(start_date: str | None, end_date: str | None) -> str | None:
    """Reject malformed dates and bound the range used to calculate aggregate totals."""
    date_range: Final = parse_canonical_date_range(start_date, end_date)
    if isinstance(date_range, InvalidDateRange):
        return date_range.reason
    if (date_range.end - date_range.start).days > _MAX_AGGREGATED_RANGE_DAYS:
        return f"Date range must be at most {_MAX_AGGREGATED_RANGE_DAYS} days"
    return None


def _team_user_spend_sql(*, team_count: int, restrict_to_user: bool, narrow_to_api_keys: bool) -> str:
    team_placeholders: Final = ", ".join(f"${i}" for i in range(3, 3 + team_count))
    user_clause: Final = f' AND sl."user" = ${3 + team_count}' if restrict_to_user else ""
    api_key_placeholder: Final = 3 + team_count + (1 if restrict_to_user else 0)
    api_key_clause: Final = f" AND sl.api_key = ANY(${api_key_placeholder}::text[])" if narrow_to_api_keys else ""
    return f"""
        SELECT
            sl.team_id,
            sl."user" AS user_id,
            u.user_email,
            u.user_alias,
            SUM(sl.spend)::float AS spend,
            SUM(sl.prompt_tokens)::bigint AS prompt_tokens,
            SUM(sl.completion_tokens)::bigint AS completion_tokens,
            SUM(sl.total_tokens)::bigint AS total_tokens,
            COUNT(*)::bigint AS api_requests,
            COUNT(*) FILTER (WHERE sl.status IS DISTINCT FROM 'failure')::bigint AS successful_requests,
            COUNT(*) FILTER (WHERE sl.status = 'failure')::bigint AS failed_requests
        FROM "LiteLLM_SpendLogs" sl
        LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = sl."user"
        WHERE sl."startTime" >= $1::timestamp
            AND sl."startTime" < $2::timestamp + INTERVAL '1 day'
            AND sl.team_id IN ({team_placeholders}){user_clause}{api_key_clause}
        GROUP BY sl.team_id, sl."user", u.user_email, u.user_alias
        ORDER BY spend DESC, sl.team_id, sl."user"
    """


class _TeamUserSpendDbRow(TypedDict):
    team_id: ReadOnly[str]
    user_id: ReadOnly[str | None]
    user_email: ReadOnly[str | None]
    user_alias: ReadOnly[str | None]
    spend: ReadOnly[float]
    prompt_tokens: ReadOnly[int]
    completion_tokens: ReadOnly[int]
    total_tokens: ReadOnly[int]
    api_requests: ReadOnly[int]
    successful_requests: ReadOnly[int]
    failed_requests: ReadOnly[int]


_TEAM_USER_SPEND_ROWS: Final = TypeAdapter(tuple[_TeamUserSpendDbRow, ...])


@router.get(
    "/team/spend/by_user",
    response_model=TeamUserSpendResponse,
    tags=["team management"],
)
async def get_team_spend_by_user(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    team_ids: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> TeamUserSpendResponse:
    """
    Spend per user within the given teams, attributed per request from spend logs.

    Proxy admins may query any team. Team admins and members holding the
    `/team/daily/activity` permission see every user of the requested teams;
    other members only see their own row.
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise _daily_activity_error(status_code=500, message=CommonProxyErrors.db_not_connected_error.value)

    range_error: Final = aggregated_date_range_error(start_date, end_date)
    if range_error is not None or start_date is None or end_date is None:
        raise _daily_activity_error(status_code=400, message=range_error or "Please provide start_date and end_date")

    if not team_ids:
        raise _daily_activity_error(status_code=400, message="Please provide team_ids")

    scope: Final = await resolve_team_daily_activity_scope(
        team_ids=team_ids,
        exclude_team_ids=None,
        api_key=None,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    scoped_team_ids: Final = tuple(scope.team_ids or ())
    if not scoped_team_ids:
        return TeamUserSpendResponse(start_date=start_date, end_date=end_date, results=())

    own_user_only: Final = scope.api_key_filter is not None
    user_param: Final = (user_api_key_dict.user_id or "",) if own_user_only else ()
    scoped_api_keys: Final = await spend_log_api_keys_for_teams(
        prisma_client, scoped_team_ids, date.fromisoformat(start_date), date.fromisoformat(end_date)
    )
    api_key_param: Final = (list(scoped_api_keys),) if scoped_api_keys is not None else ()
    async with db_span("team_user_spend", "LiteLLM_SpendLogs"):
        rows: Final = _TEAM_USER_SPEND_ROWS.validate_python(
            await query_raw_within_statement_timeout(
                prisma_client,
                _team_user_spend_sql(
                    team_count=len(scoped_team_ids),
                    restrict_to_user=own_user_only,
                    narrow_to_api_keys=scoped_api_keys is not None,
                ),
                start_date,
                end_date,
                *scoped_team_ids,
                *user_param,
                *api_key_param,
                what="Spend per user",
            )
        )
    results: Final = tuple(
        TeamUserSpendRow(
            team_id=row["team_id"],
            team_alias=_team_alias_or_none(scope.team_alias_metadata.get(row["team_id"])),
            user_id=row["user_id"] or "",
            user_email=row["user_email"],
            user_alias=row["user_alias"],
            spend=row["spend"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            api_requests=row["api_requests"],
            successful_requests=row["successful_requests"],
            failed_requests=row["failed_requests"],
        )
        for row in rows
    )
    return TeamUserSpendResponse(start_date=start_date, end_date=end_date, results=results)


def _team_alias_or_none(metadata: Mapping[str, object] | None) -> str | None:
    alias: Final = metadata.get("team_alias") if metadata is not None else None
    return alias if isinstance(alias, str) else None
