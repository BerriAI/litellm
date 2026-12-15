import json
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter

from litellm.models.mcp_server import RUNTIME_APPROVAL_STATUSES
from litellm.models.object_permission import DecodedProfileGrants, StoredProfileGrantError, decode_profile_grants
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.db.mcp_grant_sql import grant_sql
from litellm.proxy.management_helpers.mcp_auth_profile_grants import GrantError, canonicalize_grants
from litellm.proxy.mcp_server.auth_profiles import parse_auth_profiles
from litellm.types.mcp_server.auth_profile import MCPAuthProfile

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

OwnerKind: TypeAlias = Literal["key"]
_OWNER_TABLES: Final[Mapping[OwnerKind, tuple[str, str]]] = MappingProxyType(
    {"key": ("LiteLLM_VerificationToken", "token")}
)
_LOCK_SERVERS_SQL: Final = """SELECT server_id, additional_auth, approval_status FROM {schema}."LiteLLM_MCPServerTable"
WHERE server_id = ANY($1::text[]) OR server_id IN (SELECT jsonb_object_keys(mcp_auth_profiles)
FROM {schema}."LiteLLM_ObjectPermissionTable" WHERE object_permission_id = $2 AND jsonb_typeof(mcp_auth_profiles) = 'object')
ORDER BY server_id COLLATE "C" FOR UPDATE"""
_STORED_GRANTS_SQL: Final = """SELECT object_permission_id, mcp_auth_profiles FROM {schema}."LiteLLM_ObjectPermissionTable"
WHERE object_permission_id = ANY($1::text[]) AND mcp_auth_profiles IS NOT NULL AND mcp_auth_profiles <> '{}'::jsonb"""
_LOCK_PERMISSION_SQL: Final = (
    'SELECT 1 FROM {schema}."LiteLLM_ObjectPermissionTable" WHERE object_permission_id = $1 FOR UPDATE'
)
_WRITE_GRANTS_SQL: Final = 'UPDATE {schema}."LiteLLM_ObjectPermissionTable" SET "mcp_auth_profiles" = $1::jsonb WHERE object_permission_id = $2'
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
    permission: Mapping[str, object]
    grants: Mapping[str, str]
    reachable: Set[str]
    config_profiles: Mapping[str, Sequence[MCPAuthProfile]]
    keep_stored: bool = False


@dataclass(frozen=True, slots=True)
class GrantsWritten:
    object_permission_id: str
    grants: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class NothingWritten:
    pass


@dataclass(frozen=True, slots=True)
class GrantPermissionChanged:
    pass


@dataclass(frozen=True, slots=True)
class OwnerMissing:
    owner: GrantOwner


class RawQueries(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


@dataclass(frozen=True, slots=True)
class _ServerRow:
    server_id: str
    additional_auth: JsonValue
    approval_status: str | None


@dataclass(frozen=True, slots=True)
class _StoredGrantRow:
    object_permission_id: str
    mcp_auth_profiles: JsonValue


_OWNER_ROWS: Final = TypeAdapter(tuple[Mapping[Literal["object_permission_id"], str | None], ...])
_SERVER_ROWS: Final = TypeAdapter(tuple[_ServerRow, ...])
_STORED_GRANT_ROWS: Final = TypeAdapter(tuple[_StoredGrantRow, ...])


async def _read_link(tx: RawQueries, sql: str, owner: GrantOwner) -> str | None | OwnerMissing:
    rows: Final = _OWNER_ROWS.validate_python(await tx.query_raw(grant_sql(tx, sql), owner.owner_id))
    return rows[0]["object_permission_id"] if rows else OwnerMissing(owner)


async def _lock_linked_permission(
    tx: RawQueries, owner: GrantOwner | NewOwner
) -> str | None | OwnerMissing | GrantPermissionChanged:
    if isinstance(owner, NewOwner):
        return owner.object_permission_id
    table, column = _OWNER_TABLES[owner.kind]
    sql: Final = f'SELECT object_permission_id FROM {{schema}}."{table}" WHERE "{column}" = $1'
    seen: Final = await _read_link(tx, sql, owner)
    if isinstance(seen, str):
        await tx.query_raw(grant_sql(tx, _LOCK_PERMISSION_SQL), seen)
    locked: Final = await _read_link(tx, f"{sql} FOR UPDATE", owner)
    return locked if isinstance(locked, OwnerMissing) or locked == seen else GrantPermissionChanged()


async def write_grants_in(
    tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: GrantOwner | NewOwner
) -> GrantsWritten | NothingWritten | GrantError | StoredProfileGrantError | OwnerMissing | GrantPermissionChanged:
    linked: Final = await _lock_linked_permission(tx, owner)
    if isinstance(linked, (OwnerMissing, GrantPermissionChanged)):
        return linked
    permission: Final = {k: v for k, v in intent.permission.items() if k != "mcp_auth_profiles"}
    if linked is None and intent.keep_stored and not permission:
        return NothingWritten()
    perm_id: Final = linked or str(uuid4())
    has_perm: Final = bool(await tx.query_raw(grant_sql(tx, _LOCK_PERMISSION_SQL), perm_id))
    server_rows: Final = _SERVER_ROWS.validate_python(
        await tx.query_raw(grant_sql(tx, _LOCK_SERVERS_SQL), sorted(frozenset(intent.grants)), perm_id)
    )
    kept: Final = (await stored_grants(tx, (perm_id,))).get(perm_id, {}) if intent.keep_stored else None
    if isinstance(kept, StoredProfileGrantError):
        return kept
    db_profiles: Final = {
        r.server_id: p if isinstance(p := parse_auth_profiles(r.server_id, r.additional_auth or ()), tuple) else ()
        for r in server_rows
        if r.approval_status in RUNTIME_APPROVAL_STATUSES
    }
    validated: Final = canonicalize_grants(
        dict(sorted(kept.items())) if kept is not None else intent.grants,
        {**intent.config_profiles, **db_profiles},
        reachable=intent.reachable,
    )
    if not isinstance(validated, Mapping):
        return validated
    grants: Final = kept if kept is not None else validated
    if not has_perm or permission:
        await tx.litellm_objectpermissiontable.upsert(
            where={"object_permission_id": perm_id},
            data={"create": {**permission, "object_permission_id": perm_id}, "update": permission},
        )
    if not intent.keep_stored:
        await tx.execute_raw(grant_sql(tx, _WRITE_GRANTS_SQL), json.dumps(dict(grants)) if grants else None, perm_id)
    if linked is None and isinstance(owner, GrantOwner):
        tbl, col = _OWNER_TABLES[owner.kind]
        link_sql: Final = f'UPDATE {{schema}}."{tbl}" SET object_permission_id = $1 WHERE "{col}" = $2'
        await tx.execute_raw(grant_sql(tx, link_sql), perm_id, owner.owner_id)
    return GrantsWritten(perm_id, MappingProxyType(dict(grants)))


async def bounded_lock_wait(tx: RawQueries, lock_wait: timedelta) -> None:
    await tx.query_raw("SELECT set_config('lock_timeout', $1, true)", f"{int(lock_wait.total_seconds() * 1000)}ms")


def is_lock_contention(error: Exception) -> bool:
    return PrismaDBExceptionHandler.is_lock_timeout_error(error) or PrismaDBExceptionHandler.is_deadlock_error(error)


async def stored_grants(
    database: RawQueries, object_permission_ids: Iterable[str | None]
) -> Mapping[str, DecodedProfileGrants]:
    wanted: Final = sorted({pid for pid in object_permission_ids if pid})
    if not wanted:
        return MappingProxyType({})
    rows: Final = _STORED_GRANT_ROWS.validate_python(
        await database.query_raw(grant_sql(database, _STORED_GRANTS_SQL), wanted)
    )
    return MappingProxyType(
        {r.object_permission_id: g for r in rows if (g := decode_profile_grants(r.mcp_auth_profiles)) is not None}
    )
