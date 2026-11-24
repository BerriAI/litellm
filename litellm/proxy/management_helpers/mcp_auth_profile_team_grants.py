from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.proxy.management_helpers.mcp_auth_profile_grant_writes import (
    effective_permission,
    grant_write_intent,
    write_grants_bounded,
)
from litellm.repositories.mcp_auth_profile_grant_repository import GrantsWritten, NewOwner

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient


async def new_team_grant_intent(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    sent_permission: Mapping[str, object],
    org_id: str | None,
) -> PermissionGrantWrite:
    return await grant_write_intent(
        grants, {}, await effective_permission(prisma_client, None, sent_permission), org_id=org_id
    )


async def write_new_team_grants(
    tx: "PrismaTransaction",
    intent: PermissionGrantWrite,
    object_permission_id: str | None,
) -> GrantsWritten:
    """Grants for a team that is being created. Its permission row is already in this transaction, so only the
    grants are written here and a refusal rolls the team back with them."""
    return await write_grants_bounded(tx, intent, NewOwner(object_permission_id))
