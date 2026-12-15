from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Final, TypeAlias
from uuid import uuid4

from fastapi import HTTPException, status
from pydantic import ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_batch import active_request_redis_batches
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.models.object_permission import (
    LiteLLM_ObjectPermissionTable,
    StoredProfileGrantError,
    decode_profile_grants,
)
from litellm.proxy._types import CommonProxyErrors
from litellm.proxy.db.mcp_grant_sql import grant_sql
from litellm.proxy.management_helpers.access_group_key_sync import attach_new_key_to_groups
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import requested_grants
from litellm.proxy.management_helpers.mcp_auth_profile_grants import (
    AmbiguousProfile,
    TooManyGrants,
    UnknownProfile,
    UnknownServer,
    UnreachableServer,
    describe_grant_error,
    describe_stranded_grant,
)
from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    new_permission_row,
    validated_new_permission,
)
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GRANT_LOCK_WAIT,
    GRANT_TX_MARGIN,
    GrantOwner,
    GrantPermissionChanged,
    GrantsWritten,
    NewOwner,
    NothingWritten,
    OwnerMissing,
    PermissionGrantWrite,
    RawQueries,
    bounded_lock_wait,
    write_grants_in,
)
from litellm.types.mcp_server.auth_profile import MCPAuthProfile, profile_id_key
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.management_endpoints.key_requests import UpdateKeyRequest
from litellm.types.proxy.management_endpoints.request_base import MCP_AUTH_PROFILES_FIELD

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.models.verification_token import LiteLLM_VerificationToken
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import KeyWriter, PrismaClient

GRANT_LOCK_BUSY: Final = "Another request is updating data needed for this MCP grant. Retry in a few seconds."
DUPLICATE_KEY: Final = "A key with this value already exists."
KEY_CHANGED: Final = "The key changed while this update was running. Retry the request."
GRANTS_UNREADABLE: Final = (
    "This key's MCP auth profile grants could not be read. Retry, or send mcp_auth_profiles to replace them."
)
_WRITTEN_ELSEWHERE: Final = ("soft_budget", "project_id", "access_group_ids")
REACH_CHANGE_NOT_YET: Final = (
    "A key with MCP auth profile grants cannot change its MCP reach together with soft_budget or project_id yet."
)
REGENERATE_REACH_CHANGE: Final = (
    "A key with MCP auth profile grants cannot change its MCP reach on /key/regenerate yet. Change it on /key/update."
)
_KEY_OWNER_FIELDS: Final = frozenset({"team_id", "user_id", "agent_id", "organization_id", "access_group_ids"})
_MCP_REACH_FIELDS: Final = frozenset({"mcp_servers", "mcp_access_groups", "mcp_tool_permissions", "mcp_toolsets"})


def _refused(status_code: int, message: str) -> HTTPException:
    from litellm.proxy.utils import InsertRefused

    return InsertRefused(status_code=status_code, detail={"error": message})


def _refuse_grants_with(field: str | None) -> None:
    if field is not None:
        raise _refused(status.HTTP_400_BAD_REQUEST, f"mcp_auth_profiles cannot be set together with {field} yet.")


def requested_key_update_grants(data: UpdateKeyRequest, caller: UserAPIKeyAuth) -> Mapping[str, str] | None:
    grants: Final = requested_grants(data.object_permission, caller)
    if grants is not None:
        _refuse_grants_with(next((name for name in _WRITTEN_ELSEWHERE if name in data.model_fields_set), None))
    return grants


def _config_profiles(server_ids: Iterable[str]) -> Mapping[str, Sequence[MCPAuthProfile]]:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    catalog: Final = global_mcp_server_manager.config_mcp_servers
    return {sid: server.additional_auth or () for sid in server_ids if (server := catalog.get(sid)) is not None}


async def granted_key_writer(
    prisma_client: "PrismaClient | None",
    grants: Mapping[str, str],
    permission: object,
    *,
    team_id: str | None,
    org_id: str | None,
    user_id: str | None,
    agent_id: str | None,
    access_group_ids: Sequence[str],
    budget: Mapping[str, object] | None,
) -> "KeyWriter":
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    fields: Final = await validated_new_permission(as_str_mapping(permission) or {}, prisma_client)
    object_permission_id: Final = str(uuid4())
    key_permission: Final = LiteLLM_ObjectPermissionTable.model_validate(
        {**fields, "object_permission_id": object_permission_id}
    )

    async def intent(servers: frozenset[str] | None) -> PermissionGrantWrite:
        reach: Final = (
            frozenset[str]()
            if servers is None
            else await MCPRequestHandler.grant_reach(
                key_permission,
                team_id=team_id,
                org_id=org_id,
                user_id=user_id,
                agent_id=agent_id,
                access_group_ids=access_group_ids,
                group_servers=servers,
            )
        )
        batches: Final = active_request_redis_batches()
        if access_group_ids and batches is not None:
            await batches.flush_pre_call()
        return PermissionGrantWrite(new_permission_row(fields), grants, reach, _config_profiles(grants))

    return GrantedKeyWriter(
        prisma_client, intent, NewOwner(object_permission_id), budget, sorted(set(access_group_ids))
    )


_GROUP_SQL: Final = (
    'SELECT * FROM {schema}."LiteLLM_AccessGroupTable" '
    'WHERE access_group_id = ANY($1::text[]) ORDER BY access_group_id COLLATE "C"'
)


async def _group_servers(db: RawQueries, ids: Sequence[str], *, lock: bool) -> frozenset[str] | None:
    if not ids:
        return frozenset()
    rows: Final = await db.query_raw(grant_sql(db, _GROUP_SQL) + (" FOR UPDATE" if lock else ""), ids)
    if len(rows) != len(ids):
        raise HTTPException(status_code=409, detail={"error": "An access group was removed. Retry the request."})
    try:
        groups: Final = (
            LiteLLM_AccessGroupTable.model_validate({k: v for k, v in row.items() if v is not None}) for row in rows
        )
        return frozenset(chain.from_iterable(group.access_mcp_server_ids for group in groups))
    except ValidationError:
        return None


# Reading the grant through JSON also works before the grant column has been added.
_REACH_SQL: Final = """
SELECT jsonb_build_object(
    'object_permission_id', p.object_permission_id,
    'mcp_servers', p.mcp_servers,
    'mcp_access_groups', p.mcp_access_groups,
    'mcp_toolsets', p.mcp_toolsets,
    'mcp_tool_permissions', p.mcp_tool_permissions,
    'mcp_auth_profiles', to_jsonb(p)->'mcp_auth_profiles'
)::text AS state
FROM {schema}."LiteLLM_ObjectPermissionTable" p WHERE p.object_permission_id = $1"""


async def _permission_state(db: RawQueries, permission_id: str | None, *, lock: bool = False) -> str | None:
    if permission_id is None:
        return None
    rows: Final = await db.query_raw(grant_sql(db, _REACH_SQL) + (" FOR UPDATE" if lock else ""), permission_id)
    if not rows:
        return None
    state: Final = optional_str(rows[0].get("state"))
    if state is None:
        raise _refused(status.HTTP_409_CONFLICT, KEY_CHANGED)
    return state


def _grant_context(
    key: "LiteLLM_VerificationToken | prisma_models.LiteLLM_VerificationToken",
) -> Mapping[str, object]:
    return key.model_dump(include={*_KEY_OWNER_FIELDS, "settings_updated_at"})


@dataclass(frozen=True, slots=True)
class KeyUpdateGuard:
    permission: ObjectPermissionUpsert | None
    check_settings: bool = True
    state: str | None = None
    missing_permission: bool = False

    def check_key(
        self, key: "LiteLLM_VerificationToken", locked: "prisma_models.LiteLLM_VerificationToken | None"
    ) -> None:
        if locked is None or _grant_context(key) != _grant_context(locked):
            raise _refused(status.HTTP_409_CONFLICT, KEY_CHANGED)

    async def lock_permission(self, tx: RawQueries, key: "LiteLLM_VerificationToken") -> None:
        if self.missing_permission:
            created: Final = await tx.query_raw(
                grant_sql(
                    tx,
                    'INSERT INTO {schema}."LiteLLM_ObjectPermissionTable" (object_permission_id) VALUES ($1) '
                    "ON CONFLICT DO NOTHING RETURNING object_permission_id",
                ),
                key.object_permission_id,
            )
            if not created:
                raise _refused(status.HTTP_409_CONFLICT, KEY_CHANGED)
        elif self.state is not None and self.state != await _permission_state(tx, key.object_permission_id, lock=True):
            raise _refused(status.HTTP_409_CONFLICT, KEY_CHANGED)


@dataclass(frozen=True, slots=True)
class KeyGrantUpdate:
    guard: KeyUpdateGuard
    intent: PermissionGrantWrite


async def key_update_grant_write(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str] | None,
    key: "LiteLLM_VerificationToken",
    sent: Mapping[str, object],
    permission: ObjectPermissionUpsert | None,
) -> KeyGrantUpdate | KeyUpdateGuard | None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    sends_owner: Final = not _KEY_OWNER_FIELDS.isdisjoint(sent)
    if grants is None and permission is None and not sends_owner:
        return None
    if not grants and key.object_permission_id is None:
        return KeyUpdateGuard(permission)
    sent_permission: Final = as_str_mapping(sent.get("object_permission")) or {}
    current: Final = _grant_context(key)
    moves: Final = _sends_change(current, sent, _KEY_OWNER_FIELDS)
    if grants is None and not moves and _MCP_REACH_FIELDS.isdisjoint(sent_permission):
        return KeyUpdateGuard(permission, check_settings=sends_owner)
    state: Final = await _permission_state(prisma_client.writer_db, key.object_permission_id)
    guard: Final = KeyUpdateGuard(
        permission, state=state, missing_permission=state is None and key.object_permission_id is not None
    )
    stored: Final = (
        LiteLLM_ObjectPermissionTable.model_validate_json(state)
        if state is not None
        else LiteLLM_ObjectPermissionTable(object_permission_id=str(uuid4()))
    )
    if grants is None:
        if not stored.mcp_auth_profiles:
            return guard
        old_reach: Final = stored.model_dump(include=set(_MCP_REACH_FIELDS))
        if not moves and not _sends_change(old_reach, sent_permission, _MCP_REACH_FIELDS):
            return guard
    owners: Final = key.model_copy(update={field: sent[field] for field in _KEY_OWNER_FIELDS & sent.keys()})
    reach: Final = await MCPRequestHandler.grant_reach(
        stored.model_copy(update=sent_permission),
        team_id=owners.team_id,
        org_id=optional_str(sent.get("organization_id", current.get("organization_id"))),
        user_id=owners.user_id,
        agent_id=owners.agent_id,
        access_group_ids=owners.access_group_ids or (),
    )
    record: Final = {} if permission is None else permission.record
    selected: Final = grants if grants is not None else stored.mcp_auth_profiles
    intent: Final = PermissionGrantWrite(
        permission={field: value for field, value in record.items() if field != "object_permission_id"},
        grants=grants or {},
        reachable=reach,
        config_profiles=_config_profiles(selected if isinstance(selected, Mapping) else ()),
        keep_stored=grants is None,
    )
    return KeyGrantUpdate(guard, intent)


def _sends_change(current: Mapping[str, object], sent: Mapping[str, object], fields: frozenset[str]) -> bool:
    return any(_as_reach(sent[field]) != _as_reach(current.get(field)) for field in fields & sent.keys())


async def regenerate_reach_guard(
    prisma_client: "PrismaClient",
    key: "LiteLLM_VerificationToken",
    sent: Mapping[str, object],
    permission: ObjectPermissionUpsert | None,
) -> KeyUpdateGuard | None:
    write: Final = await key_update_grant_write(prisma_client, None, key, sent, permission)
    if isinstance(write, KeyGrantUpdate):
        raise _refused(status.HTTP_400_BAD_REQUEST, REGENERATE_REACH_CHANGE)
    return write


def _as_reach(value: object) -> object:
    by_server: Final = as_str_mapping(value)
    if by_server is None:
        return _tool_set(value)
    return {server: _tool_set(tools) for server, tools in by_server.items()} or None


def _tool_set(value: object) -> object:
    if isinstance(value, (list, tuple)):
        entries: Final[Sequence[object]] = value
        return frozenset(entries) or None
    return value or None


KeyPermissions: TypeAlias = Mapping[str, Mapping[str, object]]
# Keep the prepared statement's result type stable when a migration adds the grant column.
_KEY_PERMISSIONS_SQL: Final = """
SELECT to_jsonb(p) AS permission, p.mcp_tool_permissions::text AS encoded_tools
FROM {schema}."LiteLLM_ObjectPermissionTable" p WHERE p.object_permission_id = ANY($1::text[])"""


_PERMISSIONS_WITHOUT_GRANTS_SQL: Final = """
SELECT to_jsonb(p) AS permission, p.mcp_tool_permissions::text AS encoded_tools
FROM (SELECT object_permission_id, mcp_servers, mcp_access_groups, mcp_tool_permissions, vector_stores,
             agents, agent_access_groups, models, blocked_tools, mcp_toolsets, search_tools,
             mcp_tool_search_enabled, mcp_tool_search_ranking, mcp_tool_search_embedding_model, skills, apps
      FROM {schema}."LiteLLM_ObjectPermissionTable" WHERE object_permission_id = ANY($1::text[])) p"""


def _key_permission(row: Mapping[str, object]) -> tuple[str, Mapping[str, object]]:
    from prisma.models import LiteLLM_ObjectPermissionTable as PermissionRow

    fields: Final = as_str_mapping(row["permission"]) or {}
    permission: Final = PermissionRow.model_validate({**fields, "mcp_tool_permissions": row["encoded_tools"]})
    grants: Final = (
        decode_profile_grants(fields[MCP_AUTH_PROFILES_FIELD])
        if MCP_AUTH_PROFILES_FIELD in fields
        else StoredProfileGrantError.UNREADABLE
    )
    return permission.object_permission_id, {
        "object_permission": permission.model_dump(),
        **({MCP_AUTH_PROFILES_FIELD: grants} if grants is not None else {}),
    }


async def key_permissions(database: RawQueries, object_permission_ids: Iterable[str | None]) -> KeyPermissions:
    """Read grants and tool permissions from the same version of each row."""
    ids: Final = sorted({pid for pid in object_permission_ids if pid})
    if not ids:
        return {}
    rows: Final = await _permission_rows(database, ids)
    return dict(_key_permission(row) for row in rows)


async def _permission_rows(database: RawQueries, ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
    from prisma.errors import DataError

    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    try:
        return await database.query_raw(grant_sql(database, _KEY_PERMISSIONS_SQL), ids)
    except DataError as error:
        if PrismaDBExceptionHandler.postgres_sqlstate(error) != "42501":
            raise
        return await database.query_raw(grant_sql(database, _PERMISSIONS_WITHOUT_GRANTS_SQL), ids)


class _GrantWriteRefusal(Exception):
    """Keep the driver timeout out of the proxy's outage classification."""


def _grant_write_refusal(error: Exception) -> HTTPException | None:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, prisma_error_code

    code: Final = prisma_error_code(error)
    state: Final = PrismaDBExceptionHandler.postgres_sqlstate(error)
    if state in {"57014", "40001", "40P01"} or (
        PrismaDBExceptionHandler.is_lock_timeout_error(error) or PrismaDBExceptionHandler.is_deadlock_error(error)
    ):
        return _refused(status.HTTP_409_CONFLICT, GRANT_LOCK_BUSY)
    if state == "23503" or code == "P2003":
        return _refused(status.HTTP_400_BAD_REQUEST, "A record referenced by the key no longer exists.")
    if state in {"08P01", "25006", "53100"} or code == "P2028":
        refusal: Final = _refused(status.HTTP_503_SERVICE_UNAVAILABLE, "The database cannot save MCP grants right now.")
        refusal.headers = {"Retry-After": "1"}
        return refusal
    if state in {"42703", "42P01"}:
        return _refused(status.HTTP_500_INTERNAL_SERVER_ERROR, "Run database migrations before saving MCP grants.")
    if state == "42501":
        return _refused(status.HTTP_500_INTERNAL_SERVER_ERROR, "Missing database permission to write MCP grants.")
    return None


@asynccontextmanager
async def grant_transaction(prisma_client: "PrismaClient") -> AsyncGenerator["PrismaTransaction"]:
    try:
        async with prisma_client.writer_db.tx(timeout=GRANT_LOCK_WAIT + GRANT_TX_MARGIN) as tx:
            await bounded_lock_wait(tx, GRANT_LOCK_WAIT)
            yield tx
    except Exception as error:
        refusal: Final = _grant_write_refusal(error)
        if refusal is None:
            raise
        if refusal.status_code >= 500:
            verbose_proxy_logger.error("MCP grant write failed (%s)", type(error).__name__)
        raise refusal from _GrantWriteRefusal()


_COMMITTED_GRANT: Final = """
SELECT p.mcp_auth_profiles, b.soft_budget,
       ARRAY(SELECT access_group_id FROM {schema}."LiteLLM_AccessGroupTable"
             WHERE k.token = ANY(assigned_key_ids)) AS memberships
FROM {schema}."LiteLLM_VerificationToken" k
JOIN {schema}."LiteLLM_ObjectPermissionTable" p USING (object_permission_id)
LEFT JOIN {schema}."LiteLLM_BudgetTable" b USING (budget_id)
WHERE k.token = $1 AND k.object_permission_id = $2
FOR SHARE OF k, p"""


def _same_grants(stored: object, requested: Mapping[str, str]) -> bool:
    grants: Final = decode_profile_grants(stored)
    return isinstance(grants, Mapping) and {k: profile_id_key(v) for k, v in grants.items()} == {
        k: profile_id_key(v) for k, v in requested.items()
    }


async def write_key_grants(
    tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: GrantOwner | NewOwner
) -> str | None:
    written: Final = await write_grants_in(tx, intent, owner)
    match written:
        case GrantsWritten(object_permission_id=object_permission_id):
            return object_permission_id
        case NothingWritten():
            return None
        case UnreachableServer() if intent.keep_stored:
            raise _refused(status.HTTP_400_BAD_REQUEST, describe_stranded_grant(written))
        case TooManyGrants() | UnreachableServer() | UnknownServer() | UnknownProfile() | AmbiguousProfile():
            raise _refused(status.HTTP_400_BAD_REQUEST, describe_grant_error(written))
        case StoredProfileGrantError():
            raise _refused(status.HTTP_503_SERVICE_UNAVAILABLE, GRANTS_UNREADABLE)
        case OwnerMissing():
            raise _refused(status.HTTP_404_NOT_FOUND, "Key not found.")
        case GrantPermissionChanged():
            raise _refused(status.HTTP_409_CONFLICT, KEY_CHANGED)
        case _:
            assert_never(written)


@dataclass(frozen=True, slots=True)
class GrantedKeyWriter:
    prisma_client: "PrismaClient"
    intent: Callable[[frozenset[str] | None], Awaitable[PermissionGrantWrite]]
    owner: NewOwner
    budget: Mapping[str, object] | None
    groups: Sequence[str]

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        from prisma.errors import UniqueViolationError

        servers = await _group_servers(self.prisma_client.writer_db, self.groups, lock=False)
        for _ in range(2):
            # Resolve policy outside the transaction so a writer never waits for a second pool connection.
            intent = await self.intent(servers)
            try:
                async with grant_transaction(self.prisma_client) as tx:
                    locked = await _group_servers(tx, self.groups, lock=True)
                    if locked != servers:
                        servers = locked
                        continue
                    permission_id = await write_key_grants(tx, intent, self.owner)
                    if self.budget is not None:
                        await tx.litellm_budgettable.create(data=self.budget)
                    key = await tx.litellm_verificationtoken.create(
                        data={**data, "object_permission_id": permission_id},
                        include={"litellm_budget_table": True},
                    )
                    await attach_new_key_to_groups(tx, key.token, self.groups)
                    return key
            except UniqueViolationError as error:
                committed: Final = await self._committed_key(data, intent.grants)
                if committed is not None:
                    return committed
                raise _refused(status.HTTP_409_CONFLICT, DUPLICATE_KEY) from error
        raise HTTPException(status_code=409, detail={"error": GRANT_LOCK_BUSY})

    async def _committed_key(
        self, data: Mapping[str, object], grants: Mapping[str, str]
    ) -> "prisma_models.LiteLLM_VerificationToken | None":
        token: Final = optional_str(data.get("token"))
        if token is None or self.owner.object_permission_id is None:
            return None
        async with grant_transaction(self.prisma_client) as tx:
            rows: Final = await tx.query_raw(grant_sql(tx, _COMMITTED_GRANT), token, self.owner.object_permission_id)
            if not rows or not _same_grants(rows[0].get("mcp_auth_profiles"), grants):
                return None
            if self.budget is not None and rows[0].get("soft_budget") != self.budget.get("soft_budget"):
                return None
            groups: Final = data.get("access_group_ids") or ()
            if _as_reach(rows[0].get("memberships")) != _as_reach(groups):
                return None
            key: Final = await tx.litellm_verificationtoken.find_unique(
                where={"token": token}, include={"litellm_budget_table": True}
            )
            if key is None or key.budget_id != data.get("budget_id"):
                return None
            if _as_reach(key.access_group_ids or []) != _as_reach(groups):
                return None
            return key
