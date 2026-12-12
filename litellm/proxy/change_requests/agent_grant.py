from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from litellm.proxy.change_requests.types import Refusal
from litellm.proxy.change_requests.versions import DeployFailed

_TEAM_LOCK_SQL: Final = 'SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE'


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
    def access_group_ids(self) -> Sequence[str] | None: ...

    @property
    def object_permission(self) -> _PermissionRow | None: ...


class _PermissionTable(Protocol):
    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


class _TeamTable(_PermissionTable, Protocol):
    async def find_unique(self, *, where: Mapping[str, object], include: Mapping[str, object]) -> _TeamRow | None: ...


class GrantTransaction(Protocol):
    async def query_raw(self, query: str, *args: str) -> object: ...

    @property
    def litellm_teamtable(self) -> _TeamTable: ...

    @property
    def litellm_objectpermissiontable(self) -> _PermissionTable: ...


# interface-ok: the one rule for a team that limits the agents it reaches, shared by the gateway and the deploy grant
def team_restricts_agents(permission: _AgentGrants | None, access_group_ids: Sequence[str] | None) -> bool:
    """Whether a team limits the agents it reaches: it declares agents or agent access groups, or has access groups.
    A team that declares none of these reaches every agent."""
    declared: Final = permission is not None and bool(permission.agents or permission.agent_access_groups)
    return declared or bool(access_group_ids)


# interface-ok: runs in the agent writer's transaction, so a failed grant rolls the create back
async def grant_agent_to_restricted_team(tx: GrantTransaction, team_id: str, agent_id: str) -> None:
    """Add the agent to the team's object_permission.agents when the team already restricts agents; an unrestricted
    team reaches every agent already."""
    _ = await tx.query_raw(_TEAM_LOCK_SQL, team_id)
    team: Final = await tx.litellm_teamtable.find_unique(
        where={"team_id": team_id}, include={"object_permission": True}
    )
    if team is None:
        raise DeployFailed(Refusal(status_code=400, detail=f"Team {team_id} no longer exists"))
    permission: Final = team.object_permission
    if not team_restricts_agents(permission, team.access_group_ids):
        return
    if permission is None:
        await tx.litellm_teamtable.update(
            where={"team_id": team_id}, data={"object_permission": {"create": {"agents": [agent_id]}}}
        )
        return
    await tx.litellm_objectpermissiontable.update(
        where={"object_permission_id": permission.object_permission_id}, data={"agents": {"push": [agent_id]}}
    )
