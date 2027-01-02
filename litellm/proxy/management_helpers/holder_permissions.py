"""The object permission of a key, planned before anything is written and saved in the key's own transaction.

Reads show the MCP account the key names for each server. An account is never access.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeVar, overload

from fastapi import HTTPException
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key
from litellm.proxy.management_helpers.mcp_auth_assignment_types import (
    AssignmentNotSaved,
    AssignmentRefusal,
    KeepAssignment,
    NothingToWrite,
    NotProxyAdmin,
    ReplaceAssignment,
    RequestedAssignment,
    StoredGrant,
    UnknownServer,
    WriteAssignment,
    map_to_write,
    requested_assignment,
    with_permission_fields,
)
from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    prepare_object_permission_upsert,
)
from litellm.proxy.mcp_server.auth_profile_selection import select_auth_profile
from litellm.proxy.mcp_server.stored_auth_profiles import load_auth_profiles
from litellm.proxy.utils import query_raw_rows
from litellm.repositories.prisma_protocols import TransactionDatabase
from litellm.types.mcp_server.auth_profile import RESERVED_PROFILE_ID, ClientCredentialsAuthProfile, StaticAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.request_base import LiteLLM_ObjectPermissionBase

if TYPE_CHECKING:
    from prisma.client import TransactionManager

    from litellm.proxy.db.prisma_client import PrismaTransaction, PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
    from litellm.proxy.utils import PrismaClient

_PERMISSION_SAVE_WAIT: Final = timedelta(seconds=60)

_ACCOUNT_READERS: Final = (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
_LOCK: Final[Mapping[Literal["key"], LiteralString]] = MappingProxyType(
    {"key": 'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = $1 FOR UPDATE'}
)
_LINK: Final[Mapping[Literal["key"], LiteralString]] = MappingProxyType(
    {"key": 'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = $1 WHERE token = $2'}
)
_PERMISSIONS: Final = (
    'SELECT object_permission_id, mcp_servers, mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" '
    "WHERE object_permission_id = ANY(ARRAY(SELECT jsonb_array_elements_text($1::jsonb)))"
)
_WRITE_MAP: Final = (
    "UPDATE \"LiteLLM_ObjectPermissionTable\" SET mcp_auth_profiles = NULLIF($1::jsonb, '{}'::jsonb) "
    "WHERE object_permission_id = $2"
)
_UNSET_SERVER_LIST: Final = (
    'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_servers = NULL WHERE object_permission_id = $1'
)
_EMPTY_SCOPED_LIST: Final = (  # before a write that may clear the scope, so the row keeps reading as ``[]``
    "UPDATE \"LiteLLM_ObjectPermissionTable\" SET mcp_servers = '{}' "
    "WHERE object_permission_id = $1 AND mcp_servers IS NULL AND (cardinality(mcp_access_groups) > 0 "
    "OR cardinality(mcp_toolsets) > 0 OR mcp_tool_permissions NOT IN ('{}'::jsonb, 'null'::jsonb))"
)
_SERVER: Final = (
    "SELECT server_id, server_name, alias, transport, spec_path, is_byok, auth_type, additional_auth AS auth_profiles "
    'FROM "LiteLLM_MCPServerTable" '
    "WHERE server_id = $1 AND (approval_status IS NULL OR approval_status IN ('active', 'approved'))"
)


class _Database(Protocol):
    @property
    def db(self) -> object: ...

    @property
    def writer_db(self) -> "PrismaWrapper | RoutingPrismaWrapper | PrismaTransaction": ...


def permission_save_tx(client: "PrismaClient") -> "TransactionManager":
    """The transaction a permission save runs in.

    A save queues for a connection and then for the holder's row. Without a transaction both waits matched the
    pool's 60 s, so both keep that here.
    """
    return client.tx(max_wait=_PERMISSION_SAVE_WAIT, timeout=_PERMISSION_SAVE_WAIT)


@dataclass(frozen=True, slots=True)
class PermissionHolder:
    """A row that links a permission row. ``permission_id`` is the link when the edit was planned."""

    kind: Literal["key"]
    id: str | None
    permission_id: str | None


@dataclass(frozen=True, slots=True)
class _Sent:
    fields: Mapping[str, object]  # what the permission write merges over the stored row
    requested: RequestedAssignment


@dataclass(frozen=True, slots=True)
class PermissionEdit:
    """A checked edit, not yet written. ``accounts`` of None leaves the stored map alone."""

    holder: PermissionHolder
    caller: UserAPIKeyAuth
    sent: _Sent
    write: ObjectPermissionUpsert
    accounts: Mapping[str, str] | None


async def _read_stored_grant(client: "_Database", permission_id: str | None) -> StoredGrant:
    row: Final = (await _permissions(client.writer_db, (permission_id,))).get(permission_id) if permission_id else None
    return StoredGrant({} if row is None else row.mcp_auth_profiles or {})


async def _server_entry(client: "_Database", server_id: str) -> MCPServer | None:
    """The database row, else the YAML entry, never this pod's loaded copy of a row."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager  # noqa: PLC0415  # import cycle

    rows: Final = await query_raw_rows(client.writer_db, _SERVER, server_id)
    if not rows:
        return global_mcp_server_manager.config_mcp_servers.get(server_id)
    row: Final = rows[0]
    loaded: Final = load_auth_profiles(server_id, row["auth_profiles"], signing_key=get_salt_key() or "")
    return MCPServer.model_validate(
        {
            **row,
            "name": row["alias"] or row["server_name"] or server_id,
            "auth_profiles": loaded.profiles,
            "auth_profiles_unreadable": loaded.unreadable,
        }
    )


async def _checked_account(client: "_Database", server_id: str, account: str) -> str | AssignmentRefusal:
    """The account's own spelling of its id, or why it can't be assigned."""
    server: Final = await _server_entry(client, server_id)
    if server is None:
        return UnknownServer(server_id)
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
) -> NothingToWrite | WriteAssignment | AssignmentRefusal:
    """Whether ``caller`` may make this edit. Only entries that differ from the stored map are checked."""
    if isinstance(requested, KeepAssignment):
        return NothingToWrite()
    grants: Final[Mapping[str, str]] = requested.grants if isinstance(requested, ReplaceAssignment) else {}
    if grants == stored.assignment:
        return NothingToWrite()
    if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        return NotProxyAdmin()
    held: Final[Mapping[str, str]] = stored.assignment if isinstance(stored.assignment, Mapping) else {}
    checked: Final = {
        server_id: account if held.get(server_id) == account else await _checked_account(client, server_id, account)
        for server_id, account in grants.items()
    }
    accounts: Final = {server_id: found for server_id, found in checked.items() if isinstance(found, str)}
    refusal: Final = next((found for found in checked.values() if not isinstance(found, str)), None)
    return WriteAssignment(accounts) if refusal is None else refusal


async def _save_assignment(tx: "PrismaTransaction", permission_id: str, grants: Mapping[str, str]) -> None:
    """Write the map to exactly one permission row, or raise ``AssignmentNotSaved``."""
    if await tx.execute_raw(_WRITE_MAP, json.dumps(dict(grants)), permission_id) != 1:
        raise AssignmentNotSaved


def without_unset_server_list(fields: Mapping[str, object]) -> Mapping[str, object]:
    """``fields`` without a null ``mcp_servers``, which Prisma refuses to write."""
    return {name: value for name, value in fields.items() if name != "mcp_servers" or value is not None}


async def unset_server_list(tx: "PrismaTransaction", created: ObjectPermissionUpsert) -> None:
    """Store no server list on a row ``created`` without one: the column's default ``[]`` would narrow the holder."""
    if "mcp_servers" not in created.record:
        await tx.execute_raw(_UNSET_SERVER_LIST, created.object_permission_id)


async def _planned(
    client: "_Database", caller: UserAPIKeyAuth, holder: PermissionHolder, sent: _Sent, *, on_writer: bool
) -> PermissionEdit:
    fields: Final = without_unset_server_list(sent.fields)  # a sent null is a list left out
    write: Final = await prepare_object_permission_upsert(
        fields, holder.permission_id, client, carries_accounts=on_writer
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
            )
        )
    )
    return PermissionEdit(holder, caller, sent, write, accounts)


async def plan_permission_edit(
    client: "_Database",
    caller: UserAPIKeyAuth,
    holder: PermissionHolder,
    fields: Mapping[str, object] | None,
    request: LiteLLM_ObjectPermissionBase | Mapping[str, object] | None,  # as sent: ``fields`` lost the account map
) -> PermissionEdit | None:
    """Read and check an ``object_permission`` edit, writing nothing. None when the request sends none."""
    if fields is None:
        return None
    sent: Final = _Sent(fields, requested_assignment(request))
    return await _planned(client, caller, holder, sent, on_writer=not isinstance(sent.requested, KeepAssignment))


def key_gone() -> HTTPException:
    """What a save answers when its key's row is gone by the time it writes."""
    return HTTPException(status_code=404, detail={"error": "Key not found. It may have just been rotated."})


async def save_permission_edit(tx: "PrismaTransaction", edit: PermissionEdit) -> str:
    """Write the permission row and the holder's link, in the holder's transaction. Returns the permission id.

    Takes the holder's row lock first, then plans the edit again under it, so nothing an edit that held the lock
    before has just written is put back. A holder whose row is gone by then raises ``key_gone``, and the second
    plan may refuse too: either rolls the transaction back.
    """
    holder: Final = edit.holder
    found: Final = await tx.query_raw(_LOCK[holder.kind], holder.id)
    if not found:
        raise key_gone()
    current: Final = found[0]["object_permission_id"]
    planned: Final = await _planned(
        TransactionDatabase(tx),
        edit.caller,
        replace(holder, permission_id=None if current is None else str(current)),
        edit.sent,
        on_writer=False,
    )
    permission_id: Final = planned.write.object_permission_id
    if current is not None:
        await tx.execute_raw(_EMPTY_SCOPED_LIST, permission_id)
    await tx.litellm_objectpermissiontable.upsert(
        where={"object_permission_id": permission_id},
        data={"create": planned.write.record, "update": planned.write.record},
    )
    if planned.accounts is not None:
        await _save_assignment(tx, permission_id, planned.accounts)
    sent_null: Final = edit.sent.fields.get("mcp_servers", ()) is None
    if current is None and (sent_null or not isinstance(edit.sent.requested, KeepAssignment)):
        await unset_server_list(tx, planned.write)
    if current is None:
        await tx.execute_raw(_LINK[holder.kind], permission_id, holder.id)
    return permission_id


async def _permissions(
    db: "PrismaWrapper | RoutingPrismaWrapper | PrismaTransaction", permission_ids: Iterable[str]
) -> Mapping[str, LiteLLM_ObjectPermissionTable]:
    rows: Final = await query_raw_rows(db, _PERMISSIONS, json.dumps(tuple(permission_ids)))
    return {row.object_permission_id: row for row in map(LiteLLM_ObjectPermissionTable.model_validate, rows)}


async def _read_assignments(
    db: "PrismaWrapper | RoutingPrismaWrapper", permission_ids: Iterable[str], *, accounts: bool
) -> Mapping[str, Mapping[str, object]]:
    """What to show over each row, in one query: a null server list, which Prisma reads as ``[]``, and its map.

    The map only with ``accounts``, where a failed read marks every asked row unavailable.
    """
    asked: Final = tuple(permission_ids)
    try:
        rows: Final = await _permissions(db, asked)
    except Exception as exc:  # noqa: BLE001  # a read that only shows accounts never fails the page
        verbose_proxy_logger.warning("MCP account assignments could not be read: %s", type(exc).__name__)
        return dict.fromkeys(asked, {"mcp_auth_profiles": StoredProfileGrantError.UNAVAILABLE}) if accounts else {}
    return {
        identity: {
            **({"mcp_servers": None} if row.mcp_servers is None else {}),
            **({"mcp_auth_profiles": row.mcp_auth_profiles} if accounts and row.mcp_auth_profiles is not None else {}),
        }
        for identity, row in rows.items()
    }


_Listed = TypeVar("_Listed")


def _listed_servers(holder: object) -> object:
    if isinstance(holder, UserAPIKeyAuth):
        return None if holder.object_permission is None else holder.object_permission.mcp_servers
    permission: Final = as_str_mapping((as_str_mapping(holder) or {}).get("object_permission"))
    return None if permission is None else permission.get("mcp_servers")


def _permission_id(holder: object) -> object:
    if isinstance(holder, UserAPIKeyAuth):
        return None if holder.object_permission is None else holder.object_permission.object_permission_id
    info: Final = as_str_mapping(holder)
    if info is None or as_str_mapping(info.get("object_permission")) is None:
        return None
    return info.get("object_permission_id")


def _with_shown_map(
    holder: object,
    shown: Mapping[str, Mapping[str, object]],
) -> object:
    identity: Final = _permission_id(holder)
    fields: Final = shown.get(identity) if isinstance(identity, str) else None
    if not fields:
        return holder
    if isinstance(holder, UserAPIKeyAuth) and holder.object_permission is not None:
        permission: Final = holder.object_permission.model_copy(update=fields)
        return holder.model_copy(update={"object_permission": permission})
    info: Final = as_str_mapping(holder) or {}
    return with_permission_fields(info, fields)


@overload
async def show_accounts(
    client: "PrismaClient | None",
    caller: UserAPIKeyAuth,
    holders: Sequence[Mapping[str, object]],
    *,
    use_writer: bool = False,
) -> Sequence[Mapping[str, object]]: ...


@overload
async def show_accounts(
    client: "PrismaClient | None", caller: UserAPIKeyAuth, holders: Sequence[_Listed], *, use_writer: bool = False
) -> Sequence[_Listed]: ...


async def show_accounts(
    client: "PrismaClient | None", caller: UserAPIKeyAuth, holders: Sequence[object], *, use_writer: bool = False
) -> Sequence[object]:
    """The same holders, showing a null server list as null and, to a proxy admin, the map on each permission.

    A holder that carries no permission (a bare token, a deleted key) passes through. One read a page,
    on the replica when there is one, like the rest of the page.
    """
    if client is None:
        return holders
    admin: Final = caller.user_role in _ACCOUNT_READERS  # for anyone else, only a ``[]`` needs the read
    ids: Final = (_permission_id(holder) for holder in holders if admin or _listed_servers(holder) == [])
    asked: Final = tuple(dict.fromkeys(identity for identity in ids if isinstance(identity, str)))
    if not asked:
        return holders
    shown: Final = await _read_assignments(client.writer_db if use_writer else client.db, asked, accounts=admin)
    return [_with_shown_map(holder, shown) for holder in holders]


async def show_saved_accounts(
    client: "PrismaClient", caller: UserAPIKeyAuth, answer: Mapping[str, object]
) -> Mapping[str, object]:
    """A write's answer, shown as a read would show it to this caller. Read on the writer, just written."""
    (shown,) = await show_accounts(client, caller, (answer,), use_writer=True)
    return shown
