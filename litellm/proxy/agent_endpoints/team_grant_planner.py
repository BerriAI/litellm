from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import RestrictedAgentAccess, UnrestrictedAgentAccess


@dataclass(frozen=True, slots=True)
class TeamGrantFacts:
    team_id: str
    team_generation: int
    blocked: bool
    proposer_is_member: bool
    default_deny: bool
    object_permission_id: str | None
    permission_owner_count: int
    direct_agents: tuple[str, ...]
    declared_access_groups: tuple[str, ...]
    team_access_group_ids: tuple[str, ...]
    group_agent_ids: frozenset[str]
    unified_agent_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class KeepGrant:
    team_id: str
    team_generation: int
    object_permission_id: str | None


@dataclass(frozen=True, slots=True)
class AppendToPermission:
    team_id: str
    team_generation: int
    object_permission_id: str
    agent_id: str
    existing_agents: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CreateAndLinkPermission:
    team_id: str
    team_generation: int
    agent_id: str


@dataclass(frozen=True, slots=True)
class RefuseGrant:
    http_status: int
    code: str
    message: str


GrantPlan: TypeAlias = KeepGrant | AppendToPermission | CreateAndLinkPermission | RefuseGrant


def plan_grant(facts: TeamGrantFacts, agent_id: str) -> GrantPlan:
    if not agent_id or not agent_id.strip():
        return RefuseGrant(400, "invalid_agent_id", "Agent ID must be non-empty")
    if facts.blocked or not facts.proposer_is_member:
        return RefuseGrant(409, "team_changed", "Team is blocked or proposer is no longer a member")
    if facts.object_permission_id is not None and facts.permission_owner_count != 1:
        return RefuseGrant(409, "team_changed", "Team object permission is not exclusively owned by this team")
    unrestricted: Final = not (facts.direct_agents or facts.declared_access_groups or facts.team_access_group_ids)
    access: Final = (
        UnrestrictedAgentAccess()
        if unrestricted
        else RestrictedAgentAccess(frozenset(facts.direct_agents) | facts.group_agent_ids | facts.unified_agent_ids)
    )
    if isinstance(access, UnrestrictedAgentAccess) and not facts.default_deny:
        return KeepGrant(facts.team_id, facts.team_generation, facts.object_permission_id)
    if isinstance(access, RestrictedAgentAccess) and not global_agent_registry.ids_for_agent(agent_id).isdisjoint(
        access.agent_ids
    ):
        return KeepGrant(facts.team_id, facts.team_generation, facts.object_permission_id)
    if facts.object_permission_id is not None:
        return AppendToPermission(
            facts.team_id, facts.team_generation, facts.object_permission_id, agent_id, facts.direct_agents
        )
    return CreateAndLinkPermission(facts.team_id, facts.team_generation, agent_id)
