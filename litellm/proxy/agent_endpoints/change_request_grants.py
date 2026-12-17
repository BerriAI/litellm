from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_revision import Refused
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentRequestHandler,
    RestrictedAgentAccess,
    agent_access_default_deny,
)
from litellm.proxy.agent_endpoints.team_grant_planner import (
    AppendToPermission,
    KeepGrant,
    RefuseGrant,
    TeamGrantFacts,
    load_team_facts_in_tx,
    plan_grant,
)

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

TEAM_CHANGED: Final = Refused(409, "team_changed", "Team access changed. Check the team and review again.")
MEMBERSHIP_REQUIRED: Final = Refused(403, "membership_required", "Select an active team you belong to.", "team_id")
_AGENT_NOT_ALLOWED: Final = Refused(
    403, "agent_not_allowed", "Choose an agent your team and key can access.", "resource_id"
)
_APPEND: Final = (
    'UPDATE "LiteLLM_ObjectPermissionTable" SET agents=array_append(agents,$1) '
    "WHERE object_permission_id=$2 AND COALESCE(agents,'{}')=$3::text[]"
)
_INSERT: Final = (
    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id,agents) VALUES ($1,ARRAY[$2]::text[])'
)
_LINK: Final = (
    'UPDATE "LiteLLM_TeamTable" SET object_permission_id=$1, updated_at=clock_timestamp() '
    "WHERE team_id=$2 AND team_generation=$3 AND object_permission_id IS NULL"
)


async def check_proposer(auth: UserAPIKeyAuth, team_id: str, resource_id: str | None) -> Refused | None:
    if auth.user_role in (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY):
        return MEMBERSHIP_REQUIRED
    # Delegation authenticates the user, not a team. The transaction checks current membership.
    delegated_user: Final = auth.impersonated_by is not None and auth.team_id is None
    if team_id == UI_TEAM_ID or (not delegated_user and auth.team_id not in (team_id, UI_TEAM_ID)):
        return MEMBERSHIP_REQUIRED
    if resource_id is not None:
        try:
            key: Final = await AgentRequestHandler.get_allowed_agents_for_key(auth, strict=True)
        except HTTPException:
            return Refused(503, "access_unavailable", "Could not verify the key's access.")
        if isinstance(key, RestrictedAgentAccess) and global_agent_registry.ids_for_agent(resource_id).isdisjoint(
            key.agent_ids
        ):
            return _AGENT_NOT_ALLOWED
    return None


async def team_for_agent(
    tx: PrismaTransaction, team_id: str, generation: int | None, proposer: str, resource_id: str, *, create: bool
) -> TeamGrantFacts | Refused:
    default_deny: Final = agent_access_default_deny()
    facts: Final = await load_team_facts_in_tx(tx, team_id, generation, proposer, default_deny, agent_id=resource_id)
    if isinstance(facts, RefuseGrant):
        if facts.http_status == 409 and generation is None:
            return MEMBERSHIP_REQUIRED
        return Refused(facts.http_status, facts.code, facts.message)
    if not create and not isinstance(plan_grant(facts, resource_id), KeepGrant):
        return _AGENT_NOT_ALLOWED if generation is None else TEAM_CHANGED
    return facts


async def apply_create_grant(tx: PrismaTransaction, facts: TeamGrantFacts, agent_id: str) -> tuple[str, ...] | Refused:
    plan: Final = plan_grant(facts, agent_id)
    if isinstance(plan, RefuseGrant):
        return Refused(plan.http_status, plan.code, plan.message)
    if isinstance(plan, KeepGrant):
        return ()
    if isinstance(plan, AppendToPermission):
        if await tx.execute_raw(_APPEND, plan.agent_id, plan.object_permission_id, list(plan.existing_agents)) != 1:
            return TEAM_CHANGED
    else:
        permission: Final = str(uuid.uuid4())
        if await tx.execute_raw(_INSERT, permission, plan.agent_id) != 1:
            return TEAM_CHANGED
        if await tx.execute_raw(_LINK, permission, plan.team_id, plan.team_generation) != 1:
            return TEAM_CHANGED
    return (f"team_id:{plan.team_id}",)
