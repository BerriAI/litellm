from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Final
from uuid import uuid4

from fastapi import HTTPException, status
from pydantic import ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_batch import active_request_redis_batches
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy._types import CommonProxyErrors
from litellm.proxy.management_helpers.mcp_auth_profile_grants import (
    AmbiguousProfile,
    GrantError,
    TooManyGrants,
    UnknownProfile,
    UnknownServer,
    UnreachableServer,
    describe_grant_error,
)
from litellm.proxy.management_helpers.object_permission_utils import new_permission_row, validated_new_permission
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GRANT_LOCK_WAIT,
    GRANT_TX_MARGIN,
    GrantPermissionChanged,
    GrantsWritten,
    NewOwner,
    NothingWritten,
    OwnerMissing,
    PermissionGrantWrite,
    RawQueries,
    bounded_lock_wait,
    is_lock_contention,
    stored_grants,
    write_grants_in,
)
from litellm.types.mcp_server.auth_profile import MCPAuthProfile, profile_id_key

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import KeyWriter, PrismaClient

GRANT_LOCK_BUSY: Final = "Another request is updating data needed for this MCP grant. Retry in a few seconds."
DUPLICATE_KEY: Final = "A key with this value already exists."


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
    'SELECT * FROM "LiteLLM_AccessGroupTable" '
    'WHERE access_group_id = ANY($1::text[]) ORDER BY access_group_id COLLATE "C"'
)


_ATTACH_KEY_SQL: Final = (
    'UPDATE "LiteLLM_AccessGroupTable" SET assigned_key_ids = array_append(assigned_key_ids, $1) '
    "WHERE access_group_id = ANY($2::text[]) AND array_position(assigned_key_ids, $1) IS NULL RETURNING access_group_id"
)


async def _group_servers(db: RawQueries, ids: Sequence[str], *, lock: bool) -> tuple[frozenset[str], ...] | None:
    if not ids:
        return ()
    rows: Final = await db.query_raw(_GROUP_SQL + (" FOR UPDATE" if lock else ""), ids)
    if len(rows) != len(ids):
        raise HTTPException(status_code=409, detail={"error": "An access group was removed. Retry the request."})
    try:
        groups: Final = (
            LiteLLM_AccessGroupTable.model_validate({k: v for k, v in row.items() if v is not None}) for row in rows
        )
        # An agent may be bounded by just one of the key's groups, even when their union is unchanged.
        return tuple(frozenset(group.access_mcp_server_ids) for group in groups)
    except ValidationError:
        return None


class _LockContended(Exception):
    pass


@asynccontextmanager
async def grant_transaction(prisma_client: "PrismaClient") -> AsyncGenerator["PrismaTransaction"]:
    try:
        async with prisma_client.writer_db.tx(timeout=GRANT_LOCK_WAIT + GRANT_TX_MARGIN) as tx:
            await bounded_lock_wait(tx, GRANT_LOCK_WAIT)
            yield tx
    except Exception as error:
        if not is_lock_contention(error):
            raise
        verbose_proxy_logger.info("MCP auth profile grant write lock contended: %s", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"error": GRANT_LOCK_BUSY}
        ) from _LockContended()  # the driver's own lock timeout reads as a database outage to an error chain walk


@dataclass(frozen=True, slots=True)
class GrantedKeyWriter:
    prisma_client: "PrismaClient"
    intent: Callable[[frozenset[str] | None], Awaitable[PermissionGrantWrite]]
    owner: NewOwner
    budget: Mapping[str, object] | None
    groups: Sequence[str]

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        from prisma.errors import UniqueViolationError

        from litellm.proxy.utils import InsertRefused

        servers = await _group_servers(self.prisma_client.writer_db, self.groups, lock=False)
        for _ in range(2):
            # Resolve policy outside the transaction so a writer never waits for a second pool connection.
            intent = await self.intent(None if servers is None else frozenset(chain.from_iterable(servers)))
            try:
                async with grant_transaction(self.prisma_client) as tx:
                    locked = await _group_servers(tx, self.groups, lock=True)
                    if locked != servers:
                        servers = locked
                        continue
                    permission_id = _written_permission_id(await write_grants_in(tx, intent, self.owner))
                    if self.budget is not None:
                        await tx.litellm_budgettable.create(data=self.budget)
                    key = await tx.litellm_verificationtoken.create(
                        data={**data, "object_permission_id": permission_id},
                        include={"litellm_budget_table": True},
                    )
                    if self.groups:
                        await tx.query_raw(_ATTACH_KEY_SQL, key.token, self.groups)
                    return key
            except UniqueViolationError as error:
                committed = await self._committed_key(data, intent.grants)
                if committed is not None:
                    return committed
                raise InsertRefused(status_code=status.HTTP_409_CONFLICT, detail={"error": DUPLICATE_KEY}) from error
        raise HTTPException(status_code=409, detail={"error": GRANT_LOCK_BUSY})

    async def _committed_key(
        self, data: Mapping[str, object], grants: Mapping[str, str]
    ) -> "prisma_models.LiteLLM_VerificationToken | None":
        token: Final = data.get("token")
        permission_id: Final = self.owner.object_permission_id
        if not isinstance(token, str) or permission_id is None:
            return None
        # Only insert retries share the permission ID. Read the entire result from one writer snapshot.
        async with self.prisma_client.writer_db.tx(timeout=GRANT_LOCK_WAIT + GRANT_TX_MARGIN) as tx:
            await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            key: Final = await tx.litellm_verificationtoken.find_first(
                where={"token": token, "object_permission_id": permission_id}, include={"litellm_budget_table": True}
            )
            if key is None or key.budget_id != data.get("budget_id"):
                return None
            budget: Final = key.litellm_budget_table
            if self.budget is not None and (budget is None or budget.soft_budget != self.budget.get("soft_budget")):
                return None
            stored: Final = (await stored_grants(tx, (permission_id,))).get(permission_id)
            if not isinstance(stored, Mapping) or _grant_ids(stored) != _grant_ids(grants):
                return None
            memberships: Final = await tx.query_raw(
                'SELECT access_group_id FROM "LiteLLM_AccessGroupTable" WHERE $1 = ANY(assigned_key_ids)', token
            )
            groups: Final = set(self.groups)
            if groups != set(key.access_group_ids or ()) or groups != {row["access_group_id"] for row in memberships}:
                return None
            return key


def _grant_ids(grants: Mapping[str, str]) -> Mapping[str, str]:
    return {server: profile_id_key(profile) for server, profile in grants.items()}


def _written_permission_id(
    written: GrantsWritten
    | NothingWritten
    | GrantError
    | StoredProfileGrantError
    | OwnerMissing
    | GrantPermissionChanged,
) -> str:
    match written:
        case GrantsWritten(object_permission_id=object_permission_id):
            return object_permission_id
        case TooManyGrants() | UnreachableServer() | UnknownServer() | UnknownProfile() | AmbiguousProfile():
            from litellm.proxy.utils import InsertRefused

            raise InsertRefused(
                status_code=status.HTTP_400_BAD_REQUEST, detail={"error": describe_grant_error(written)}
            )
        case NothingWritten() | OwnerMissing() | GrantPermissionChanged() | StoredProfileGrantError():
            raise AssertionError(f"a new key's grant write returned {type(written).__name__}")
        case _:
            assert_never(written)
