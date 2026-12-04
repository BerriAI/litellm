from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from pydantic import TypeAdapter

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy.utils import query_raw_rows
from litellm.repositories.mcp_auth_profile_grant_repository import RawQueries, stored_grants

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

GRANTS_FIELD: Final = "mcp_auth_profiles"
StoredGrants: TypeAlias = Mapping[str, Mapping[str, str] | StoredProfileGrantError]
_ROW: Final = TypeAdapter(Mapping[str, object])


@dataclass(frozen=True, slots=True)
class _ProxyReader:
    prisma_client: "PrismaClient"
    use_writer: bool = False

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        db: Final = self.prisma_client.writer_db if self.use_writer else self.prisma_client.db
        return await query_raw_rows(db, query, *args)


def _reader(prisma_client: "PrismaClient", *, use_writer: bool = False) -> RawQueries:
    return _ProxyReader(prisma_client, use_writer=use_writer)


async def stored_grants_by_permission(
    prisma_client: "PrismaClient", permission_ids: Iterable[object], *, use_writer: bool = False
) -> StoredGrants:
    """The grants of every named permission row, in one query. The column is hidden from Prisma, so a relation
    include never carries it."""
    return await stored_grants(
        _reader(prisma_client, use_writer=use_writer),
        (permission_id for permission_id in permission_ids if isinstance(permission_id, str)),
    )


def row_with_stored_grants(row: Mapping[str, object], grants: StoredGrants) -> Mapping[str, object]:
    permission_id: Final = row.get("object_permission_id")
    stored: Final = grants.get(permission_id) if isinstance(permission_id, str) else None
    permission: Final = row.get("object_permission")
    if not isinstance(permission, Mapping):
        return row
    if not stored:
        if GRANTS_FIELD not in permission:
            return row
        return {
            **row,
            "object_permission": {k: v for k, v in _ROW.validate_python(permission).items() if k != GRANTS_FIELD},
        }
    rendered: Final[object] = stored.value if isinstance(stored, StoredProfileGrantError) else dict(stored)
    return {**row, "object_permission": {**_ROW.validate_python(permission), GRANTS_FIELD: rendered}}


async def with_stored_grants(
    prisma_client: "PrismaClient", row: Mapping[str, object], *, use_writer: bool = False
) -> Mapping[str, object]:
    return row_with_stored_grants(
        row,
        await stored_grants_by_permission(prisma_client, (row.get("object_permission_id"),), use_writer=use_writer),
    )


async def rows_with_stored_grants(
    prisma_client: "PrismaClient", rows: Sequence[Mapping[str, object]]
) -> tuple[Mapping[str, object], ...]:
    grants: Final = await stored_grants_by_permission(prisma_client, (row.get("object_permission_id") for row in rows))
    return tuple(row_with_stored_grants(row, grants) for row in rows)


async def permission_with_stored_grants(
    prisma_client: "PrismaClient", permission: LiteLLM_ObjectPermissionTable | None
) -> LiteLLM_ObjectPermissionTable | None:
    if permission is None:
        return None
    stored: Final = (await stored_grants_by_permission(prisma_client, (permission.object_permission_id,))).get(
        permission.object_permission_id
    )
    return permission.model_copy(update={GRANTS_FIELD: stored}) if stored else permission
