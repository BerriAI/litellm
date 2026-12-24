"""The object permission of a key: planned before anything is written, saved in the key's own transaction."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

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


async def save_permission_edit(tx: "PrismaTransaction", edit: PermissionEdit) -> str:
    """Write the permission row and the holder's link, in the holder's transaction. Returns the permission id.

    Takes the holder's row lock first, then plans an existing holder again under it, so nothing an edit that held
    the lock before has just written is put back. A refusal from the second plan rolls the transaction back.
    """
    holder: Final = edit.holder
    found: Final = await tx.query_raw(_LOCK[holder.kind], holder.id)
    current: Final = found[0]["object_permission_id"] if found else None
    planned: Final = (
        await plan_permission_edit(
            TransactionDatabase(tx),
            replace(holder, permission_id=None if current is None else str(current)),
            edit.fields,
        )
        if found
        else edit
    )
    write: Final = (planned or edit).write
    await tx.litellm_objectpermissiontable.upsert(
        where={"object_permission_id": write.object_permission_id},
        data={"create": write.record, "update": write.record},
    )
    if found and current is None:
        await tx.execute_raw(_LINK[holder.kind], write.object_permission_id, holder.id)
    return write.object_permission_id
