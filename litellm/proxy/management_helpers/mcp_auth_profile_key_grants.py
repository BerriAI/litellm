import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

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
    """Writes a new key, its grants, and any soft budget in one transaction, so a refusal leaves no orphan rows."""

    prisma_client: "PrismaClient"
    intent: PermissionGrantWrite
    object_permission_id: str
    budget_data: Mapping[str, object] | None = None

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        async with grant_transaction(self.prisma_client) as tx:
            await write_grants_or_refuse(tx, self.intent, NewOwner(self.object_permission_id))
            budget_id: Final = (
                (await tx.litellm_budgettable.create(data=dict(self.budget_data))).budget_id
                if self.budget_data is not None
                else None
            )
            key_data: Final[Mapping[str, object]] = (
                {**data, "budget_id": budget_id} if budget_id is not None else dict(data)
            )
            return await tx.litellm_verificationtoken.upsert(
                where={"token": str(key_data["token"])},
                data={"create": key_data, "update": {}},
                include={"litellm_budget_table": True},
            )


async def granted_key_writer(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    sent_permission: Mapping[str, object],
    *,
    team_id: str | None,
    org_id: str | None,
    user_id: str | None = None,
    agent_id: str | None = None,
    access_group_ids: Sequence[str] | None,
    budget_data: Mapping[str, object] | None = None,
) -> GrantedKeyWriter:
    fields: Final = await validated_permission_fields(sent_permission, prisma_client, can_grant_apps=False)
    intent: Final = await grant_write_intent(
        grants,
        serialized_permission_fields(fields),
        await effective_permission(prisma_client, None, fields),
        team_id=team_id,
        org_id=org_id,
        user_id=user_id,
        agent_id=agent_id,
        access_group_ids=access_group_ids or (),
    )
    return GrantedKeyWriter(prisma_client, intent, str(uuid4()), budget_data=budget_data)


_OBJECT_MAPPING: Final = TypeAdapter(dict[str, object])


def _as_mapping(permission: object) -> Mapping[str, object]:
    try:
        loaded: Final = json.loads(permission) if isinstance(permission, str) else permission
        return _OBJECT_MAPPING.validate_python(loaded)
    except (ValidationError, json.JSONDecodeError):
        return {}


async def key_update_grant_intent(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str],
    *,
    existing_object_permission_id: str | None,
    requested_permission: object,
    permission_record: Mapping[str, object] | None,
    team_id: str | None,
    org_id: str | None,
    user_id: str | None = None,
    agent_id: str | None = None,
    access_group_ids: Sequence[str] | None,
    keep_stored: bool = False,
) -> PermissionGrantWrite:
    """The write for a key that already exists. ``permission_record`` is the merged row the legacy path would
    have upserted, so the grant write replaces that upsert rather than adding a second one."""
    fields: Final = {
        field: value for field, value in (permission_record or {}).items() if field != "object_permission_id"
    }
    intent: Final = await grant_write_intent(
        grants,
        fields,
        await effective_permission(prisma_client, existing_object_permission_id, _as_mapping(requested_permission)),
        team_id=team_id,
        org_id=org_id,
        user_id=user_id,
        agent_id=agent_id,
        access_group_ids=access_group_ids or (),
    )
    return replace(intent, keep_stored=keep_stored)
