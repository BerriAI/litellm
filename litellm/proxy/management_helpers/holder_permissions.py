"""The object permission of a key, planned before anything is written and saved in the key's own transaction.

Reads show the MCP account the key names for each server. An account is never access.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeVar, overload

from fastapi import HTTPException
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy.management_helpers.mcp_auth_assignment_types import with_map
from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    prepare_object_permission_upsert,
)
from litellm.proxy.utils import query_raw_rows
from litellm.repositories.prisma_protocols import DatabaseClient, TransactionDatabase
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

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
class PermissionEdit:
    """A planned edit, not yet written. ``fields`` is what ``write`` merged over the stored row."""

    holder: PermissionHolder
    fields: Mapping[str, object]
    write: ObjectPermissionUpsert


async def plan_permission_edit(
    client: DatabaseClient, holder: PermissionHolder, fields: Mapping[str, object] | None
) -> PermissionEdit | None:
    """Read and check an ``object_permission`` edit, writing nothing. None when the request sends none."""
    if fields is None:
        return None
    return PermissionEdit(holder, fields, await prepare_object_permission_upsert(fields, holder.permission_id, client))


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
    planned: Final = await plan_permission_edit(
        TransactionDatabase(tx),
        replace(holder, permission_id=None if current is None else str(current)),
        edit.fields,
    )
    write: Final = (planned or edit).write
    await tx.litellm_objectpermissiontable.upsert(
        where={"object_permission_id": write.object_permission_id},
        data={"create": write.record, "update": write.record},
    )
    if current is None:
        await tx.execute_raw(_LINK[holder.kind], write.object_permission_id, holder.id)
    return write.object_permission_id


async def _permissions(
    db: "PrismaWrapper | RoutingPrismaWrapper", permission_ids: Iterable[str]
) -> Mapping[str, LiteLLM_ObjectPermissionTable]:
    rows: Final = await query_raw_rows(db, _PERMISSIONS, json.dumps(tuple(permission_ids)))
    return {row.object_permission_id: row for row in map(LiteLLM_ObjectPermissionTable.model_validate, rows)}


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
    if isinstance(holder, UserAPIKeyAuth):
        return None if holder.object_permission is None else holder.object_permission.object_permission_id
    info: Final = as_str_mapping(holder)
    if info is None or as_str_mapping(info.get("object_permission")) is None:
        return None
    return info.get("object_permission_id")


def _with_shown_map(
    holder: object,
    maps: Mapping[str, Mapping[str, str] | StoredProfileGrantError],
) -> object:
    identity: Final = _permission_id(holder)
    if not isinstance(identity, str) or identity not in maps:
        return holder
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
    maps: Final = await _shown_maps(client.db, caller, map(_permission_id, holders))
    if not maps:
        return holders
    return [_with_shown_map(holder, maps) for holder in holders]
