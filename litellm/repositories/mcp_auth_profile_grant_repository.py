import json
from collections.abc import Awaitable, Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management_helpers.mcp_auth_profile_grants import GrantError, canonicalize_grants
from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles, parse_auth_profiles
from litellm.types.mcp_server.auth_profile import MCPAuthProfile

if TYPE_CHECKING:
    from prisma import types as prisma_types

    from litellm.proxy.db.prisma_client import PrismaTransaction, PrismaTransactionManager

OwnerKind: TypeAlias = Literal["key", "team", "agent"]
_OWNER_TABLES: Final[Mapping[OwnerKind, tuple[str, str]]] = MappingProxyType(
    {
        "key": ("LiteLLM_VerificationToken", "token"),
        "team": ("LiteLLM_TeamTable", "team_id"),
        "agent": ("LiteLLM_AgentsTable", "agent_id"),
    }
)
_LOCK_PERMISSION_SQL: Final = (
    'SELECT object_permission_id FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = $1 FOR UPDATE'
)
_LOCK_SERVERS_SQL: Final = """
SELECT server_id, additional_auth, approval_status FROM "LiteLLM_MCPServerTable"
WHERE server_id = ANY($1::text[]) OR server_id IN (
    SELECT jsonb_object_keys(mcp_auth_profiles) FROM "LiteLLM_ObjectPermissionTable"
    WHERE object_permission_id = $2 AND jsonb_typeof(mcp_auth_profiles) = 'object'
)
ORDER BY server_id COLLATE "C" FOR UPDATE
"""
_WRITE_GRANTS_SQL: Final = (
    'UPDATE "LiteLLM_ObjectPermissionTable" SET "mcp_auth_profiles" = $1::jsonb WHERE object_permission_id = $2'
)
GRANT_LOCK_WAIT: Final = timedelta(seconds=5)
GRANT_TX_MARGIN: Final = timedelta(seconds=10)


@dataclass(frozen=True, slots=True)
class GrantOwner:
    kind: OwnerKind
    owner_id: str


@dataclass(frozen=True, slots=True)
class NewOwner:
    object_permission_id: str | None = None


@dataclass(frozen=True, slots=True)
class PermissionGrantWrite:
    permission: "prisma_types.LiteLLM_ObjectPermissionTableUpdateInput"
    grants: Mapping[str, str]
    reachable: Set[str]
    config_profiles: Mapping[str, Sequence[MCPAuthProfile]]


@dataclass(frozen=True, slots=True)
class GrantsWritten:
    object_permission_id: str
    grants: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class LockBusy:
    pass


@dataclass(frozen=True, slots=True)
class OwnerMissing:
    owner: GrantOwner


GrantWriteResult: TypeAlias = GrantsWritten | GrantError | LockBusy | OwnerMissing


class Transactions(Protocol):
    def tx(self, *, timeout: timedelta) -> "PrismaTransactionManager": ...


@dataclass(frozen=True, slots=True)
class _OwnerRow:
    object_permission_id: str | None


@dataclass(frozen=True, slots=True)
class _ServerRow:
    server_id: str
    additional_auth: JsonValue
    approval_status: str | None


_OWNER_ROWS: Final = TypeAdapter(tuple[_OwnerRow, ...])
_SERVER_ROWS: Final = TypeAdapter(tuple[_ServerRow, ...])
_RUNTIME_STATUSES: Final = frozenset({None, "active", "approved"})


async def _linked_permission(tx: "PrismaTransaction", owner: GrantOwner | NewOwner) -> str | None | OwnerMissing:
    if isinstance(owner, NewOwner):
        return owner.object_permission_id
    table, column = _OWNER_TABLES[owner.kind]
    rows: Final = _OWNER_ROWS.validate_python(
        await tx.query_raw(
            f'SELECT object_permission_id FROM "{table}" WHERE "{column}" = $1 FOR UPDATE', owner.owner_id
        )
    )
    return rows[0].object_permission_id if rows else OwnerMissing(owner)


def _stored_profiles(row: _ServerRow) -> tuple[MCPAuthProfile, ...]:
    parsed: Final = parse_auth_profiles(row.server_id, row.additional_auth or ())
    return () if isinstance(parsed, InvalidAuthProfiles) else parsed


async def _lock_servers(
    tx: "PrismaTransaction", requested: Set[str], object_permission_id: str
) -> Mapping[str, tuple[MCPAuthProfile, ...]]:
    rows: Final = _SERVER_ROWS.validate_python(
        await tx.query_raw(_LOCK_SERVERS_SQL, sorted(requested), object_permission_id)
    )
    return {row.server_id: _stored_profiles(row) for row in rows if row.approval_status in _RUNTIME_STATUSES}


async def write_grants_in(
    tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: GrantOwner | NewOwner
) -> GrantsWritten | GrantError | OwnerMissing:
    linked: Final = await _linked_permission(tx, owner)
    if isinstance(linked, OwnerMissing):
        return linked
    permission: Final = {field: value for field, value in intent.permission.items() if field != "mcp_auth_profiles"}
    if linked is None and intent.keep_stored and not permission:
        return GrantsWritten("", MappingProxyType({}))
    object_permission_id: Final = linked or str(uuid4())
    await tx.query_raw(_LOCK_PERMISSION_SQL, object_permission_id)
    profiles: Final = {
        **await _lock_servers(tx, frozenset(intent.grants), object_permission_id),
        **intent.config_profiles,
    }
    grants: Final = canonicalize_grants(intent.grants, profiles, reachable=intent.reachable)
    if not isinstance(grants, Mapping):
        return grants
    await tx.litellm_objectpermissiontable.upsert(
        where={"object_permission_id": object_permission_id},
        data={
            "create": {**permission, "object_permission_id": object_permission_id},
            "update": permission,
        },
    )
    await tx.execute_raw(_WRITE_GRANTS_SQL, json.dumps(dict(grants)) if grants else None, object_permission_id)
    if linked is None and isinstance(owner, GrantOwner):
        table, column = _OWNER_TABLES[owner.kind]
        await tx.execute_raw(
            f'UPDATE "{table}" SET object_permission_id = $1 WHERE "{column}" = $2',
            object_permission_id,
            owner.owner_id,
        )
    return GrantsWritten(object_permission_id, MappingProxyType(dict(grants)))


async def bounded_lock_wait(tx: "PrismaTransaction", lock_wait: timedelta) -> None:
    await tx.query_raw("SELECT set_config('lock_timeout', $1, true)", f"{int(lock_wait.total_seconds() * 1000)}ms")


def is_lock_contention(error: Exception) -> bool:
    return PrismaDBExceptionHandler.is_lock_timeout_error(error) or PrismaDBExceptionHandler.is_deadlock_error(error)


async def _after_commit(on_commit: Callable[[GrantsWritten], Awaitable[None]], written: GrantsWritten) -> None:
    try:
        await on_commit(written)
    except Exception as error:  # noqa: BLE001  # the grants are committed, so a failed invalidation only logs
        verbose_proxy_logger.warning(
            "MCP auth profile grants were written to object permission %s but invalidation failed: %s",
            written.object_permission_id,
            type(error).__name__,
        )


async def write_permission_with_grants(
    database: Transactions,
    owner: GrantOwner,
    intent: PermissionGrantWrite,
    on_commit: Callable[[GrantsWritten], Awaitable[None]],
    *,
    lock_wait: timedelta = GRANT_LOCK_WAIT,
) -> GrantWriteResult:
    try:
        async with database.tx(timeout=lock_wait + GRANT_TX_MARGIN) as tx:
            await bounded_lock_wait(tx, lock_wait)
            result: Final = await write_grants_in(tx, intent, owner)
    except Exception as error:
        if is_lock_contention(error):
            return LockBusy()
        raise
    if isinstance(result, GrantsWritten):
        await _after_commit(on_commit, result)
    return result
