from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from uuid import uuid4

from litellm.proxy.management_helpers.mcp_auth_profile_grant_writes import (
    effective_permission,
    grant_transaction,
    grant_write_intent,
    write_grants_or_refuse,
)
from litellm.proxy.management_helpers.object_permission_utils import (
    serialized_permission_fields,
    validated_permission_fields,
)
from litellm.repositories.mcp_auth_profile_grant_repository import NewOwner, PermissionGrantWrite

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient


CUSTOM_KEY_WRITER_GRANTS: Final = (
    "mcp_auth_profiles cannot be set on a key this deployment writes with its own key writer."
)


@dataclass(frozen=True, slots=True)
class GrantedKeyWriter:
    """Writes a new key and its grants in one transaction, so a refused grant leaves no key row."""

    prisma_client: "PrismaClient"
    intent: PermissionGrantWrite
    object_permission_id: str

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        async with grant_transaction(self.prisma_client) as tx:
            await write_grants_or_refuse(tx, self.intent, NewOwner(self.object_permission_id))
            return await tx.litellm_verificationtoken.upsert(
                where={"token": str(data["token"])},
                data={"create": dict(data), "update": {}},
                include={"litellm_budget_table": True},
            )


async def granted_key_writer(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    sent_permission: Mapping[str, object],
    *,
    team_id: str | None,
    org_id: str | None,
    access_group_ids: Sequence[str] | None,
) -> GrantedKeyWriter:
    fields: Final = await validated_permission_fields(sent_permission, prisma_client, can_grant_apps=False)
    intent: Final = await grant_write_intent(
        grants,
        serialized_permission_fields(fields),
        await effective_permission(prisma_client, None, fields),
        team_id=team_id,
        org_id=org_id,
        access_group_ids=access_group_ids or (),
    )
    return GrantedKeyWriter(prisma_client, intent, str(uuid4()))
