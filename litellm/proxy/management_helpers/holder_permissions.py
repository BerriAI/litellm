"""The object permission of a key, team or agent, and the MCP account it names for each server.

An endpoint plans an edit before it writes anything, saves it in its holder's transaction, and shows the maps
on the way out. Prisma ignores ``mcp_auth_profiles``, so no other write can change a map. An account is never access.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypeVar, overload

from fastapi import HTTPException
from pydantic import BaseModel
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy._types import LiteLLM_TeamTable, SpecialMCPServerName
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key
from litellm.proxy.management_helpers.mcp_auth_assignment_types import (
    SERVER_LIST,
    AssignmentNotSaved,
    AssignmentRefusal,
    KeepAssignment,
    NothingToWrite,
    NotProxyAdmin,
    ReplaceAssignment,
    RequestedAssignment,
    StoredGrant,
    UnknownServer,
    UnlistedServer,
    WriteAssignment,
    map_to_write,
    requested_assignment,
    with_map,
)
from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    prepare_object_permission_upsert,
)
from litellm.proxy.mcp_server.auth_profile_selection import select_auth_profile
from litellm.proxy.mcp_server.stored_auth_profiles import load_auth_profiles
from litellm.proxy.utils import query_raw_rows
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.types.agents import AgentResponse
from litellm.types.mcp_server.auth_profile import RESERVED_PROFILE_ID, ClientCredentialsAuthProfile, StaticAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.request_base import LiteLLM_ObjectPermissionBase

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction, PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
    from litellm.proxy.utils import PrismaClient

# A permission save waits inside its transaction for the holder's row, so the wait has to fit in the transaction.
# The same 30 s a team save already gets to wait for its organization; Prisma's default is 5 s.
PERMISSION_SAVE_TX_TIMEOUT: Final = timedelta(seconds=30)

HolderKind: TypeAlias = Literal["key", "team", "agent"]

_ACCOUNT_READERS: Final = (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
_LOCK: Final[Mapping[HolderKind, LiteralString]] = MappingProxyType(
    {
        "key": 'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = $1 FOR UPDATE',
        "team": 'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE',
        "agent": 'SELECT object_permission_id FROM "LiteLLM_AgentsTable" WHERE agent_id = $1 FOR UPDATE',
    }
)
_LINK: Final[Mapping[HolderKind, LiteralString]] = MappingProxyType(
    {
        "key": 'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = $1 WHERE token = $2',
        "team": 'UPDATE "LiteLLM_TeamTable" SET object_permission_id = $1 WHERE team_id = $2',
        "agent": 'UPDATE "LiteLLM_AgentsTable" SET object_permission_id = $1 WHERE agent_id = $2',
    }
)

_PERMISSIONS: Final = (
    'SELECT object_permission_id, mcp_servers, mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" '
    "WHERE object_permission_id = ANY(ARRAY(SELECT jsonb_array_elements_text($1::jsonb)))"
)
_WRITE_MAP: Final = (
    "UPDATE \"LiteLLM_ObjectPermissionTable\" SET mcp_auth_profiles = NULLIF($1::jsonb, '{}'::jsonb) "
    "WHERE object_permission_id = $2"
)
_SERVER: Final = (
    "SELECT server_id, server_name, alias, transport, spec_path, is_byok, auth_type, additional_auth "
    'FROM "LiteLLM_MCPServerTable" '
    "WHERE server_id = $1 AND (approval_status IS NULL OR approval_status IN ('active', 'approved'))"
)


class _Database(Protocol):
    @property
    def db(self) -> object: ...

    @property
    def writer_db(self) -> "PrismaWrapper | RoutingPrismaWrapper | PrismaTransaction": ...


@dataclass(frozen=True, slots=True)
class _OnTransaction:
    """A transaction read through, so planning again takes no second connection."""

    tx: "PrismaTransaction"

    @property
    def db(self) -> "PrismaTransaction":
        return self.tx

    @property
    def writer_db(self) -> "PrismaTransaction":
        return self.tx


@dataclass(frozen=True, slots=True)
class PermissionHolder:
    """A key, team or agent. ``id`` is None until its row exists."""

    kind: HolderKind
    id: str | None = None
    permission_id: str | None = None


@dataclass(frozen=True, slots=True)
class _Sent:
    fields: Mapping[str, object]  # what the permission write merges over the stored row
    requested: RequestedAssignment
    can_grant_apps: bool


@dataclass(frozen=True, slots=True)
class PermissionEdit:
    """A checked edit, not yet written. ``accounts`` of None leaves the stored map alone."""

    holder: PermissionHolder
    caller: UserAPIKeyAuth
    sent: _Sent
    write: ObjectPermissionUpsert
    accounts: Mapping[str, str] | None

    @property
    def names_accounts(self) -> bool:
        """Whether the request sent ``mcp_auth_profiles``, even one equal to what is stored."""
        return not isinstance(self.sent.requested, KeepAssignment)


async def _permissions(
    db: "PrismaWrapper | RoutingPrismaWrapper | PrismaTransaction", permission_ids: Iterable[str]
) -> Mapping[str, LiteLLM_ObjectPermissionTable]:
    rows: Final = await query_raw_rows(db, _PERMISSIONS, json.dumps(tuple(permission_ids)))
    return {row.object_permission_id: row for row in map(LiteLLM_ObjectPermissionTable.model_validate, rows)}


async def _read_stored_grant(client: "_Database", permission_id: str | None) -> StoredGrant:
    """One permission row, read on the writer. Database errors propagate."""
    row: Final = (await _permissions(client.writer_db, (permission_id,))).get(permission_id) if permission_id else None
    if row is None:
        return StoredGrant({}, ())
    return StoredGrant(row.mcp_auth_profiles or {}, tuple(row.mcp_servers or ()))


async def check_key_agent(
    client: "PrismaClient | None", caller: UserAPIKeyAuth, agent_id: str | None, held: str | None = None
) -> None:
    """Refuse to put a key on an agent that has an MCP account, unless a proxy admin asks.

    The agent's account is used on every call of its keys. ``held`` is the agent the key is already on.
    Raises 403, or 503 when the agent's permission can't be read.
    """
    if client is None or not agent_id:
        return
    if agent_id == held or caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler  # noqa: PLC0415  # import cycle
    from litellm.proxy.proxy_server import user_api_key_cache  # noqa: PLC0415  # import cycle

    try:
        permission_id: Final = await MCPRequestHandler.agent_object_permission_id_strict(
            agent_id, client, user_api_key_cache, fresh=True
        )
        row: Final = (
            None if permission_id is None else (await _permissions(client.writer_db, (permission_id,)))[permission_id]
        )
    except Exception as exc:  # noqa: BLE001  # an unreadable agent is refused, never taken to have no account
        verbose_proxy_logger.warning("An agent's permission could not be read: %s", type(exc).__name__)
        raise _agent_unreadable() from None
    accounts: Final = None if row is None else row.mcp_auth_profiles
    if isinstance(accounts, StoredProfileGrantError):
        raise _agent_unreadable()
    if accounts:
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Only proxy admins can put a key on an agent that has an MCP account (mcp_auth_profiles)."
            },
        )


def _agent_unreadable() -> HTTPException:
    return HTTPException(status_code=503, detail={"error": "The agent's permissions can't be read. Try again."})


async def _server_entry(client: "_Database", server_id: str) -> MCPServer | None:
    """The database row, else the YAML entry, never this pod's loaded copy of a row."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager  # noqa: PLC0415  # import cycle

    rows: Final = await query_raw_rows(client.writer_db, _SERVER, server_id)
    if not rows:
        return global_mcp_server_manager.config_mcp_servers.get(server_id)
    row: Final = rows[0]
    loaded: Final = load_auth_profiles(server_id, row["additional_auth"], signing_key=get_salt_key() or "")
    return MCPServer.model_validate(
        {
            **row,
            "name": row["alias"] or row["server_name"] or server_id,
            "additional_auth": loaded.profiles,
            "auth_profiles_unreadable": loaded.unreadable,
        }
    )


async def _checked_account(
    client: "_Database", server_id: str, account: str, listed: Sequence[str]
) -> str | AssignmentRefusal:
    """The account's own spelling of its id, or why it can't be assigned."""
    server: Final = await _server_entry(client, server_id)
    if server is None:
        return UnknownServer(server_id)
    names: Final = {SpecialMCPServerName.all_proxy_servers.value, server_id, server.server_name, server.alias}
    if names.isdisjoint(listed):
        return UnlistedServer(server_id)
    selected: Final = select_auth_profile(server, ({server_id: account},))
    if selected is None:
        return RESERVED_PROFILE_ID
    return selected.id if isinstance(selected, (StaticAuthProfile, ClientCredentialsAuthProfile)) else selected


async def _check_assignment(
    client: "_Database",
    *,
    caller: UserAPIKeyAuth,
    stored: StoredGrant,
    requested: RequestedAssignment,
    mcp_servers: Sequence[str] | None,
) -> NothingToWrite | WriteAssignment | AssignmentRefusal:
    """Whether ``caller`` may make this edit. Writes nothing; database errors propagate.

    ``mcp_servers`` is what this edit sets, None keeping the stored list. A map equal to the stored one is allowed
    for anyone, and only new or changed entries are checked, against the database row and then the YAML.
    """
    if isinstance(requested, KeepAssignment):
        return NothingToWrite()
    grants: Final[Mapping[str, str]] = requested.grants if isinstance(requested, ReplaceAssignment) else {}
    if grants == stored.assignment:
        return NothingToWrite()
    if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        return NotProxyAdmin()
    held: Final[Mapping[str, str]] = stored.assignment if isinstance(stored.assignment, Mapping) else {}
    listed: Final = stored.mcp_servers if mcp_servers is None else mcp_servers
    checked: Final = {
        server_id: account
        if held.get(server_id) == account
        else await _checked_account(client, server_id, account, listed)
        for server_id, account in grants.items()
    }
    accounts: Final = {server_id: found for server_id, found in checked.items() if isinstance(found, str)}
    refusal: Final = next((found for found in checked.values() if not isinstance(found, str)), None)
    return WriteAssignment(accounts) if refusal is None else refusal


async def _save_assignment(tx: "PrismaTransaction", permission_id: str, grants: Mapping[str, str]) -> None:
    """Write the map to exactly one permission row, or raise ``AssignmentNotSaved``."""
    if await tx.execute_raw(_WRITE_MAP, json.dumps(dict(grants)), permission_id) != 1:
        raise AssignmentNotSaved


async def _read_assignments(
    db: "PrismaWrapper | RoutingPrismaWrapper", permission_ids: Iterable[str]
) -> Mapping[str, Mapping[str, str] | StoredProfileGrantError]:
    """The maps of the rows that have one, in one query. A failed read marks every asked row unavailable."""
    asked: Final = tuple(permission_ids)
    try:
        rows: Final = await _permissions(db, asked)
    except Exception as exc:  # noqa: BLE001  # a read that only shows accounts never fails the page
        verbose_proxy_logger.warning("MCP account assignments could not be read: %s", type(exc).__name__)
        return dict.fromkeys(asked, StoredProfileGrantError.UNAVAILABLE)
    return {identity: row.mcp_auth_profiles for identity, row in rows.items() if row.mcp_auth_profiles is not None}


async def _planned(
    client: "_Database", caller: UserAPIKeyAuth, holder: PermissionHolder, sent: _Sent, *, on_writer: bool
) -> PermissionEdit:
    write: Final = await prepare_object_permission_upsert(
        sent.fields, holder.permission_id, client, can_grant_apps=sent.can_grant_apps, carries_accounts=on_writer
    )
    accounts: Final = (
        None
        if isinstance(sent.requested, KeepAssignment)
        else map_to_write(
            await _check_assignment(
                client,
                caller=caller,
                stored=await _read_stored_grant(client, holder.permission_id),
                requested=sent.requested,
                mcp_servers=SERVER_LIST.validate_python(write.record.get("mcp_servers")) or (),
            )
        )
    )
    return PermissionEdit(holder, caller, sent, write, accounts)


async def plan_permission_edit(
    client: "_Database",
    caller: UserAPIKeyAuth,
    holder: PermissionHolder,
    fields: Mapping[str, object] | None,
    request: LiteLLM_ObjectPermissionBase | Mapping[str, object] | None,
    *,
    can_grant_apps: bool = False,
) -> PermissionEdit | None:
    """Every read and every refusal (400, 403) of an ``object_permission`` edit, before anything is written.

    ``fields`` is what the holder's write merges, None when the request sends no ``object_permission``.
    ``request`` is the request's own permission: dumps drop its account map, so it is read from here.
    """
    if fields is None:
        return None
    sent: Final = _Sent(fields, requested_assignment(request), can_grant_apps)
    return await _planned(client, caller, holder, sent, on_writer=not isinstance(sent.requested, KeepAssignment))


async def save_permission_edit(tx: "PrismaTransaction", edit: PermissionEdit) -> str:
    """Write the permission row, its map and the holder's link, in the holder's transaction.

    Takes the holder's row lock first, then plans an existing holder again under it, so nothing an edit that held
    the lock before has just written is put back. A refusal from the second plan rolls the transaction back.
    Returns the permission id.
    """
    holder: Final = edit.holder
    found: Final = () if holder.id is None else await tx.query_raw(_LOCK[holder.kind], holder.id)
    current: Final = found[0]["object_permission_id"] if found else None
    planned: Final = (
        await _planned(
            _OnTransaction(tx),
            edit.caller,
            replace(holder, permission_id=None if current is None else str(current)),
            edit.sent,
            on_writer=False,
        )
        if found
        else edit
    )
    permission_id: Final = planned.write.object_permission_id
    await tx.litellm_objectpermissiontable.upsert(
        where={"object_permission_id": permission_id},
        data={"create": planned.write.record, "update": planned.write.record},
    )
    if planned.accounts is not None:
        await _save_assignment(tx, permission_id, planned.accounts)
    if found and current is None:
        await tx.execute_raw(_LINK[holder.kind], permission_id, holder.id)
    return permission_id


def _listed_servers(request: LiteLLM_ObjectPermissionBase | Mapping[str, object] | None) -> Sequence[str] | None:
    if isinstance(request, LiteLLM_ObjectPermissionBase):
        return request.mcp_servers
    return None if request is None else SERVER_LIST.validate_python(request.get("mcp_servers"))


async def plan_new_accounts(
    client: "_Database", caller: UserAPIKeyAuth, request: LiteLLM_ObjectPermissionBase | Mapping[str, object] | None
) -> Mapping[str, str] | None:
    """The map a new holder is saved with, checked before anything is written; None when there is none."""
    return map_to_write(
        await _check_assignment(
            client,
            caller=caller,
            stored=StoredGrant({}, ()),
            requested=requested_assignment(request),
            mcp_servers=_listed_servers(request),
        )
    )


async def save_new_accounts(tx: "PrismaTransaction", permission_id: object, accounts: Mapping[str, str] | None) -> None:
    """Add the planned map to the permission row the new holder's transaction just made."""
    if accounts is not None:
        await _save_assignment(tx, str(permission_id), accounts)


def audited_accounts(accounts: Mapping[str, str] | None) -> Mapping[str, object]:
    """What a team's audit entry says of the map it wrote."""
    return {} if accounts is None else {"object_permission": {"mcp_auth_profiles": dict(accounts)}}


_Request: TypeAlias = LiteLLM_ObjectPermissionBase | Mapping[str, object] | None
_Listed = TypeVar("_Listed")


async def _shown_maps(
    db: "PrismaWrapper | RoutingPrismaWrapper",
    caller: UserAPIKeyAuth,
    permission_ids: Iterable[object],
) -> Mapping[str, Mapping[str, str] | StoredProfileGrantError]:
    """The maps a read shows: none unless a proxy admin asks. One query for the whole page."""
    asked: Final = tuple(dict.fromkeys(identity for identity in permission_ids if isinstance(identity, str)))
    if not asked or caller.user_role not in _ACCOUNT_READERS:
        return {}
    return await _read_assignments(db, asked)


def _permission_id(holder: object) -> object:
    if isinstance(holder, LiteLLM_TeamTable):
        return holder.object_permission_id
    if isinstance(holder, AgentResponse):
        return (holder.object_permission or {}).get("object_permission_id")
    if isinstance(holder, UserAPIKeyAuth):
        return None if holder.object_permission is None else holder.object_permission.object_permission_id
    info: Final = as_str_mapping(holder)
    if info is None or as_str_mapping(info.get("object_permission")) is None:
        return None
    return info.get("object_permission_id")


async def _team_permissions(
    client: "PrismaClient",
    holders: Sequence[object],
    maps: Mapping[str, Mapping[str, str] | StoredProfileGrantError],
    *,
    use_writer: bool,
) -> Mapping[str, LiteLLM_ObjectPermissionTable]:
    """A team row carries no permission, so the rows that hold a map are read to show it on."""
    asked: Final = tuple(
        holder.object_permission_id
        for holder in holders
        if isinstance(holder, LiteLLM_TeamTable) and holder.object_permission_id in maps
    )
    if not asked:
        return {}
    permissions: Final = ObjectPermissionRepository(client)
    table: Final = permissions.writer_table if use_writer else permissions.table
    try:
        rows: Final = await table.find_many(
            where={"object_permission_id": {"in": list(asked)}}  # bounded-ok: only rows that hold a map
        )
    except Exception as exc:  # noqa: BLE001  # a read that only shows accounts never fails the page
        verbose_proxy_logger.warning("MCP accounts could not be shown on teams: %s", type(exc).__name__)
        return {}
    return {
        row.object_permission_id: LiteLLM_ObjectPermissionTable.model_validate(
            {**row.model_dump(), "mcp_auth_profiles": maps[row.object_permission_id]}
        )
        for row in rows
    }


def _with_shown_map(
    holder: object,
    maps: Mapping[str, Mapping[str, str] | StoredProfileGrantError],
    team_permissions: Mapping[str, LiteLLM_ObjectPermissionTable],
) -> object:
    identity: Final = _permission_id(holder)
    if not isinstance(identity, str) or identity not in maps:
        return holder
    if isinstance(holder, LiteLLM_TeamTable):
        row: Final = team_permissions.get(identity)
        return holder if row is None else holder.model_copy(update={"object_permission": row})
    if isinstance(holder, AgentResponse):
        return holder.model_copy(
            update={"object_permission": {**(holder.object_permission or {}), "mcp_auth_profiles": maps[identity]}}
        )
    if isinstance(holder, UserAPIKeyAuth) and holder.object_permission is not None:
        permission: Final = holder.object_permission.model_copy(update={"mcp_auth_profiles": maps[identity]})
        return holder.model_copy(update={"object_permission": permission})
    info: Final = as_str_mapping(holder) or {}
    return with_map(info, maps[identity])


@overload
async def show_accounts(
    client: "PrismaClient | None", caller: UserAPIKeyAuth, holders: Sequence[Mapping[str, object]]
) -> Sequence[Mapping[str, object]]: ...


@overload
async def show_accounts(
    client: "PrismaClient | None", caller: UserAPIKeyAuth, holders: Sequence[_Listed]
) -> Sequence[_Listed]: ...


async def show_accounts(
    client: "PrismaClient | None", caller: UserAPIKeyAuth, holders: Sequence[object]
) -> Sequence[object]:
    """The same holders, with the map on each permission. Unchanged for anyone but a proxy admin.

    A holder that carries no permission (a bare token, a deleted key) passes through. One map read a page,
    on the replica when there is one, like the rest of the page.
    """
    if client is None:
        return holders
    return await _shown_on(client, caller, holders, use_writer=False)


@overload
async def _shown_on(
    client: "PrismaClient", caller: UserAPIKeyAuth, holders: Sequence[LiteLLM_TeamTable], *, use_writer: bool
) -> Sequence[LiteLLM_TeamTable]: ...


@overload
async def _shown_on(
    client: "PrismaClient", caller: UserAPIKeyAuth, holders: Sequence[object], *, use_writer: bool
) -> Sequence[object]: ...


async def _shown_on(
    client: "PrismaClient", caller: UserAPIKeyAuth, holders: Sequence[object], *, use_writer: bool
) -> Sequence[object]:
    db: Final = client.writer_db if use_writer else client.db
    maps: Final = await _shown_maps(db, caller, map(_permission_id, holders))
    if not maps:
        return holders
    team_permissions: Final = await _team_permissions(client, holders, maps, use_writer=use_writer)
    return [_with_shown_map(holder, maps, team_permissions) for holder in holders]


@overload
async def show_saved_accounts(
    client: "PrismaClient", caller: UserAPIKeyAuth, request: _Request, answer: AgentResponse
) -> AgentResponse: ...


@overload
async def show_saved_accounts(
    client: "PrismaClient", caller: UserAPIKeyAuth, request: _Request, answer: Mapping[str, object]
) -> Mapping[str, object]: ...


@overload
async def show_saved_accounts(
    client: "PrismaClient", caller: UserAPIKeyAuth, request: _Request, answer: BaseModel
) -> BaseModel | Mapping[str, object]: ...


async def show_saved_accounts(
    client: "PrismaClient", caller: UserAPIKeyAuth, request: _Request, answer: object
) -> object:
    """A write's answer, showing the map when the request named accounts. Read on the writer, just written."""
    if isinstance(requested_assignment(request), KeepAssignment):
        return answer
    if not isinstance(answer, BaseModel) or isinstance(answer, AgentResponse):
        (shown,) = await _shown_on(client, caller, (answer,), use_writer=True)
        return shown
    # A written team row carries neither its permission nor the type the reads show maps on.
    row: Final = LiteLLM_TeamTable.model_validate(answer.model_dump())
    (team,) = await _shown_on(client, caller, (row,), use_writer=True)
    return {**answer.model_dump(), "object_permission": team.object_permission}
