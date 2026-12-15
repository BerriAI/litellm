from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple, Protocol

import litellm
from litellm.proxy.change_requests.types import Refusal

LOCK_PROPOSING_TEAM: Final = """
    SELECT 1 FROM "LiteLLM_TeamTable" t
    JOIN "LiteLLM_ResourceVersion" v ON v.team_id = t.team_id
    WHERE t.team_id = $1 AND v.id = $2 AND v.review_team_id = t.team_id
      AND ($3::text IS NULL OR t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $3::text, 'role', 'admin')))
    FOR UPDATE OF t
"""


class _AgentGrants(Protocol):
    @property
    def agents(self) -> Sequence[str] | None: ...

    @property
    def agent_access_groups(self) -> Sequence[str] | None: ...


class _PermissionRow(_AgentGrants, Protocol):
    @property
    def object_permission_id(self) -> str: ...


class _TeamRow(Protocol):
    @property
    def team_alias(self) -> str | None: ...

    @property
    def access_group_ids(self) -> Sequence[str] | None: ...

    @property
    def object_permission(self) -> _PermissionRow | None: ...


class _PermissionTable(Protocol):
    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


class _TeamTable(_PermissionTable, Protocol):
    async def find_unique(self, *, where: Mapping[str, object], include: Mapping[str, object]) -> _TeamRow | None: ...


class GrantTransaction(Protocol):
    async def query_raw(self, query: str, *args: str | None) -> object: ...

    @property
    def litellm_teamtable(self) -> _TeamTable: ...

    @property
    def litellm_objectpermissiontable(self) -> _PermissionTable: ...


class TeamGrantCacheKeys(NamedTuple):
    team_id: str
    team_alias: str | None
    permission_id: str | None


async def invalidate_team_grant(keys: TeamGrantCacheKeys) -> None:
    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.auth.auth_checks import delete_cache_team_object, evict_budget_windows_absent_marker
    from litellm.proxy.management_helpers.object_permission_utils import invalidate_cached_object_permissions
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    await invalidate_cached_object_permissions((keys.permission_id,), user_api_key_cache)
    await delete_cache_team_object(keys.team_id, keys.team_alias, user_api_key_cache, proxy_logging_obj)
    await evict_budget_windows_absent_marker(entity_type=Litellm_EntityType.TEAM, entity_id=keys.team_id)


# interface-ok: the one rule for a team that limits the agents it reaches, shared by the gateway and the deploy grant
def team_restricts_agents(permission: _AgentGrants | None, access_group_ids: Sequence[str] | None) -> bool:
    """Whether the team has an explicit agent scope. Individual keys may be more restrictive."""
    declared: Final = permission is not None and bool(permission.agents or permission.agent_access_groups)
    return declared or bool(access_group_ids)


# interface-ok: runs in the agent writer's transaction, so a failed grant rolls the create back
async def grant_agent_to_restricted_team(
    tx: GrantTransaction, team_id: str, agent_id: str, proposal_id: str, reviewer: str | None = None
) -> TeamGrantCacheKeys | Refusal | None:
    """Under default deny a first grant is necessary, but must not shrink an existing key's access."""
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import agent_access_default_deny

    if not await tx.query_raw(LOCK_PROPOSING_TEAM, team_id, proposal_id, reviewer):
        if reviewer is not None:
            return Refusal(status_code=403, detail="The reviewer no longer administers the proposing team")
        return Refusal(status_code=400, detail=f"Team {team_id} no longer exists")
    team: Final = await tx.litellm_teamtable.find_unique(
        where={"team_id": team_id}, include={"object_permission": True}
    )
    if team is None:
        return Refusal(status_code=400, detail=f"Team {team_id} no longer exists")
    permission: Final = team.object_permission
    if not team_restricts_agents(permission, team.access_group_ids):
        if not agent_access_default_deny():
            return None
        # Inherited personal keys have no team_id. Their existing scope cannot be inferred from team keys.
        if litellm.personal_key_model_access_from_teams:
            return Refusal(
                status_code=409,
                detail="Personal keys inherit team grants. Set an explicit team agent scope before deploying.",
            )
        # The first team scope becomes a ceiling for every individually scoped key.
        if await tx.query_raw(
            """
            SELECT 1 FROM "LiteLLM_VerificationToken" k
            LEFT JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = k.object_permission_id
            WHERE k.team_id = $1 AND (cardinality(k.access_group_ids) > 0
                OR cardinality(p.agents) > 0 OR cardinality(p.agent_access_groups) > 0)
            LIMIT 1
            """,
            team_id,
        ):
            return Refusal(
                status_code=409,
                detail="Set team agent grants that preserve the existing key restrictions before deploying.",
            )
    if permission is None:
        await tx.litellm_teamtable.update(
            where={"team_id": team_id}, data={"object_permission": {"create": {"agents": [agent_id]}}}
        )
        return TeamGrantCacheKeys(team_id, team.team_alias, None)
    if permission.agents and agent_id in permission.agents:
        return None
    await tx.litellm_objectpermissiontable.update(
        where={"object_permission_id": permission.object_permission_id}, data={"agents": {"push": [agent_id]}}
    )
    return TeamGrantCacheKeys(team_id, team.team_alias, permission.object_permission_id)
