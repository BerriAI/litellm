"""A key created with accounts commits with its permission row, so it never runs as the default account."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.proxy.management_helpers.access_group_key_sync import attach_new_key_to_groups, missing_access_groups
from litellm.proxy.management_helpers.holder_permissions import (
    PermissionEdit,
    PermissionHolder,
    plan_permission_edit,
    save_permission_edit,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest, PermissionWithAccounts

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

_WRITE_MAX_WAIT: Final = timedelta(seconds=60)  # a burst of creates queues for a connection


def requested_grants(data: GenerateKeyRequest, caller: UserAPIKeyAuth) -> Mapping[str, str] | None:
    permission: Final = data.object_permission
    grants: Final = permission.mcp_auth_profiles if isinstance(permission, PermissionWithAccounts) else None
    if grants and caller.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(status_code=403, detail="Only a proxy admin can set mcp_auth_profiles.")
    return grants


@dataclass(frozen=True, slots=True)
class GrantedKeyWriter:
    client: "PrismaClient"
    permission: PermissionEdit
    budget: Mapping[str, object] | None
    groups: tuple[str, ...]

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        from prisma.errors import UniqueViolationError

        try:
            async with self.client.writer_db.tx(max_wait=_WRITE_MAX_WAIT) as tx:
                permission_id: Final = await save_permission_edit(tx, self.permission)
                if self.budget is not None:
                    await tx.litellm_budgettable.create(data=self.budget)
                key: Final = await tx.litellm_verificationtoken.create(
                    data={**data, "object_permission_id": permission_id},
                    include={"litellm_budget_table": True},
                )
                await attach_new_key_to_groups(tx, key.token, self.groups)
                return key
        except UniqueViolationError as exc:
            raise HTTPException(status_code=409, detail="A key with this value already exists.") from exc


async def granted_key_writer(
    client: "PrismaClient | None",
    data: GenerateKeyRequest,
    fields: Mapping[str, object],
    budget: Mapping[str, object] | None,
    caller: UserAPIKeyAuth,
) -> GrantedKeyWriter:
    if client is None:
        raise HTTPException(status_code=503, detail="MCP grants require a database.")
    groups: Final = tuple(dict.fromkeys(data.access_group_ids or ()))
    edit: Final = await plan_permission_edit(client, caller, PermissionHolder("key"), fields, data.object_permission)
    if edit is None:
        raise HTTPException(status_code=400, detail="List each MCP grant's server ID in mcp_servers.")
    missing: Final = await missing_access_groups(client, groups) if groups else ()
    if missing:
        raise HTTPException(status_code=400, detail=f"Access group(s) not found: {', '.join(missing)}")
    return GrantedKeyWriter(client, edit, budget, groups)
