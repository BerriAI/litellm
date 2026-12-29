"""The object permission of a key: planned before anything is written, saved in the key's own transaction."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException
from typing_extensions import LiteralString

from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    prepare_object_permission_upsert,
)
from litellm.repositories.prisma_protocols import DatabaseClient, TransactionDatabase

if TYPE_CHECKING:
    from prisma.client import TransactionManager

    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

_PERMISSION_SAVE_WAIT: Final = timedelta(seconds=60)

_LOCK: Final[Mapping[Literal["key"], LiteralString]] = MappingProxyType(
    {"key": 'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = $1 FOR UPDATE'}
)
_LINK: Final[Mapping[Literal["key"], LiteralString]] = MappingProxyType(
    {"key": 'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = $1 WHERE token = $2'}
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
