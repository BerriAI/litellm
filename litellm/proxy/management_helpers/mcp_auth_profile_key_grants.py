from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.proxy.management_helpers.access_group_key_sync import attach_new_key_to_groups, missing_access_groups
from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    prepare_object_permission_upsert,
)
from litellm.proxy.mcp_server.catalog import catalog_operation, global_manager
from litellm.types.mcp_server.auth_profile import RESERVED_PROFILE_ID, ClientCredentialsAuthProfile, StaticAuthProfile
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest, PermissionWithAccounts

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.models.team import LiteLLM_TeamTable
    from litellm.proxy.utils import PrismaClient


def requested_grants(data: GenerateKeyRequest, caller: UserAPIKeyAuth) -> Mapping[str, str] | None:
    permission: Final = data.object_permission
    grants: Final = permission.mcp_auth_profiles if isinstance(permission, PermissionWithAccounts) else None
    if grants and caller.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(status_code=403, detail="Only a proxy admin can set mcp_auth_profiles.")
    return grants


@dataclass(frozen=True, slots=True)
class GrantedKeyWriter:
    client: "PrismaClient"
    permission: ObjectPermissionUpsert
    grants: Mapping[str, str]
    budget: Mapping[str, object] | None
    groups: tuple[str, ...]

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        from prisma.errors import UniqueViolationError

        try:
            async with self.client.writer_db.tx() as tx:
                row: Final = await tx.litellm_objectpermissiontable.create(data=self.permission.record)
                # Prisma ignores this JSON column. The permission and its key must commit together.
                written: Final = await tx.execute_raw(
                    'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = $1::jsonb WHERE object_permission_id = $2',
                    safe_dumps(self.grants),
                    row.object_permission_id,
                )
                if written != 1:
                    raise HTTPException(status_code=409, detail="Could not save MCP grants. Retry key creation.")
                if self.budget is not None:
                    await tx.litellm_budgettable.create(data=self.budget)
                key: Final = await tx.litellm_verificationtoken.create(
                    data={**data, "object_permission_id": row.object_permission_id},
                    include={"litellm_budget_table": True},
                )
                await attach_new_key_to_groups(tx, key.token, self.groups)
                return key
        except UniqueViolationError as exc:
            raise HTTPException(status_code=409, detail="A key with this value already exists.") from exc


# Reads the servers as a tool call does, so a save on another worker is seen at once.
@catalog_operation(global_manager)
async def granted_key_writer(
    client: "PrismaClient | None",
    data: GenerateKeyRequest,
    fields: Mapping[str, object],
    grants: Mapping[str, str],
    budget: Mapping[str, object] | None,
    team: "LiteLLM_TeamTable | None",
    owner_role: str | None,
) -> GrantedKeyWriter:
    from litellm.proxy.auth.auth_checks import (
        OrganizationNotFoundError,
        effective_user_role,
        get_org_object,
        personal_key_team_model_access_applies,
    )
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    from litellm.proxy.mcp_server.auth_profile_selection import select_auth_profile
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.proxy_server import user_api_key_cache

    if client is None:
        raise HTTPException(status_code=503, detail="MCP grants require a database.")
    if data.object_permission is None or not grants.keys() <= set(data.object_permission.mcp_servers or ()):
        raise HTTPException(status_code=400, detail="List each MCP grant's server ID in mcp_servers.")
    permission: Final = await prepare_object_permission_upsert(fields, None, client)
    pending: Final = UserAPIKeyAuth(
        user_role=effective_user_role(owner_role),
        user_id=data.user_id,
        team_id=data.team_id,
        org_id=data.organization_id or (team.organization_id if team else None),
        agent_id=data.agent_id,
        access_group_ids=data.access_group_ids or [],
        object_permission=LiteLLM_ObjectPermissionTable.model_validate(
            {**fields, "object_permission_id": permission.object_permission_id}
        ),
    ).model_copy(update={"requires_fresh_policy": True, "via_virtual_key": True})
    # Key defaults can supply a team after the endpoint has loaded the requested team.
    default_team: Final = (
        await MCPRequestHandler.permission_team(pending)
        if pending.team_id and team is None and not pending.org_id
        else None
    )
    holder: Final = (
        pending.model_copy(update={"org_id": default_team.organization_id}) if default_team is not None else pending
    )

    # The access check below reads a missing org as "no MCP limit", so cache one the replica lacks first.
    if holder.org_id:
        with suppress(OrganizationNotFoundError):
            await get_org_object(holder.org_id, client, user_api_key_cache, recheck_writer_on_miss=True)

    # The runtime recognizes a personal key by its token, which doesn't exist yet.
    access: Final = (
        await MCPRequestHandler.resolve_personal_key_team_servers(holder)
        if holder.team_id is None and personal_key_team_model_access_applies(holder)
        else await MCPRequestHandler.get_mcp_server_access(holder, require_readable_team_policy=True)
    )
    allowed: Final = await global_mcp_server_manager.get_allowed_mcp_servers(holder, access=access)

    def profile_id(server_id: str) -> str:
        server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
        if server is None or server_id not in allowed:
            raise HTTPException(status_code=400, detail="MCP grants require an accessible server ID.")
        selected: Final = select_auth_profile(server, (grants,))
        if selected is None:
            return RESERVED_PROFILE_ID
        if isinstance(selected, (ClientCredentialsAuthProfile, StaticAuthProfile)):
            return selected.id
        raise HTTPException(status_code=400, detail=f"Unknown or unusable auth profile for MCP server '{server_id}'.")

    canonical: Final = {server_id: profile_id(server_id) for server_id in grants}
    groups: Final = tuple(dict.fromkeys(data.access_group_ids or ()))
    missing: Final = await missing_access_groups(client, groups) if groups else ()
    if missing:
        raise HTTPException(status_code=400, detail=f"Access group(s) not found: {', '.join(missing)}")
    return GrantedKeyWriter(client, permission, canonical, budget, groups)
