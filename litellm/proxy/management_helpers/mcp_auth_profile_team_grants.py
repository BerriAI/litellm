import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from litellm.proxy.management_helpers.mcp_auth_profile_grant_writes import (
    effective_permission,
    grant_write_intent,
    write_grants_bounded,
)
from litellm.proxy.management_helpers.object_permission_utils import prepare_object_permission_upsert
from litellm.proxy.utils import query_raw_rows
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GrantsWritten,
    NewOwner,
    PermissionGrantWrite,
    stored_grants,
)

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient


async def new_team_grant_intent(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    sent_permission: Mapping[str, object],
    org_id: str | None,
    *,
    access_group_ids: Sequence[str] | None = None,
) -> PermissionGrantWrite:
    return await grant_write_intent(
        grants,
        {},
        await effective_permission(prisma_client, None, sent_permission),
        org_id=org_id,
        access_group_ids=access_group_ids or (),
    )


async def write_new_team_grants(
    tx: "PrismaTransaction",
    intent: PermissionGrantWrite,
    object_permission_id: str | None,
) -> GrantsWritten:
    """Grants for a team that is being created. Its permission row is already in this transaction, so only the
    grants are written here and a refusal rolls the team back with them."""
    return await write_grants_bounded(tx, intent, NewOwner(object_permission_id))


async def team_update_grant_intent(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    *,
    existing_object_permission_id: str | None,
    requested_permission: Mapping[str, object],
    permission_record: Mapping[str, object],
    org_id: str | None,
    access_group_ids: Sequence[str] | None = None,
) -> PermissionGrantWrite:
    return await grant_write_intent(
        grants,
        {field: value for field, value in permission_record.items() if field != "object_permission_id"},
        await effective_permission(prisma_client, existing_object_permission_id, requested_permission),
        org_id=org_id,
        access_group_ids=access_group_ids or (),
    )


@dataclass(frozen=True, slots=True)
class TeamGrantEdit:
    intent: PermissionGrantWrite
    team_fields: Mapping[str, object]


_OBJECT_MAPPING: Final = TypeAdapter(dict[str, object])


def _as_mapping(value: object) -> Mapping[str, object]:
    try:
        loaded: Final = json.loads(value) if isinstance(value, str) else value
        return _OBJECT_MAPPING.validate_python(loaded)
    except (ValidationError, json.JSONDecodeError):
        return {}


async def team_grant_edit(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    updated_fields: Mapping[str, object],
    *,
    existing_object_permission_id: str | None,
    org_id: str | None,
    can_grant_apps: bool,
    keep_stored: bool = False,
    access_group_ids: Sequence[str] | None = None,
) -> TeamGrantEdit:
    """The grant write for a team update, and the team's own fields without the permission the write now owns."""
    requested_fields: Final[Mapping[str, object]] = _as_mapping(updated_fields.get("object_permission"))
    upsert: Final = await prepare_object_permission_upsert(
        requested_fields, existing_object_permission_id, prisma_client, can_grant_apps
    )
    intent: Final = await team_update_grant_intent(
        prisma_client,
        grants,
        existing_object_permission_id=existing_object_permission_id,
        requested_permission=requested_fields,
        permission_record=upsert.updates,
        org_id=org_id,
        access_group_ids=access_group_ids,
    )
    team_fields: Final = MappingProxyType(
        {field: value for field, value in updated_fields.items() if field != "object_permission"}
    )
    return TeamGrantEdit(replace(intent, keep_stored=keep_stored), team_fields)


@dataclass(frozen=True, slots=True)
class _Writer:
    prisma_client: "PrismaClient"

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        return await query_raw_rows(self.prisma_client.writer_db, query, *args)


async def stored_team_grants(prisma_client: "PrismaClient", object_permission_id: str | None) -> Mapping[str, str]:
    found: Final = (await stored_grants(_Writer(prisma_client), (object_permission_id,))).get(
        object_permission_id or ""
    )
    return found if isinstance(found, Mapping) else {}
