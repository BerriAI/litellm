from dataclasses import dataclass
from datetime import datetime
from typing import Final

from fastapi import HTTPException

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentAccess,
    AgentPolicyUnavailable,
    AgentRequestHandler,
    RestrictedAgentAccess,
    UnrestrictedAgentAccess,
    agent_access_default_deny,
)
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
from litellm.proxy.mcp_server.ui_session_utils import clone_user_api_key_auth_with_team
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import AgentIdentityFailure

MEMBERSHIP_REQUIRED: Final = Refused("membership_required", "Select an active team you belong to.", "team_id")
_NOT_A_PERSON: Final = Refused("forbidden", "An agent's key or an impersonating token cannot propose changes.")
_AGENT_NOT_ALLOWED: Final = Refused("agent_not_allowed", "Choose an agent your team and key can access.", "resource_id")
_MEMBERSHIP_UNAVAILABLE: Final = Refused("membership_unavailable", "Could not verify team membership. Try again.")
_ACCESS_UNAVAILABLE: Final = Refused("access_unavailable", "Could not verify access to this agent. Try again.")
_VIEWERS: Final = (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)


@dataclass(frozen=True, slots=True)
class TeamIdentity:
    """A team's ID can be reused after a deletion. Its creation time tells the two teams apart."""

    team_id: str
    created_at: datetime


async def access_of_author(
    client: PrismaClient, auth: UserAPIKeyAuth, team_id: str, agent_id: str, *, creating: bool
) -> TeamIdentity | Refused:
    """The team this key may propose a change to ``agent_id`` for, or why it may not.

    The key's user must be a member of the team, and unless ``creating``, the team and the key must both be able to
    call the agent. It is stricter than calling in these ways: view-only users, agents' own keys and impersonating
    tokens are refused, and under ``agent_access_default_deny`` a team with no agent rules is refused even when the
    key grants the agent. It reads outside any transaction, so call it before opening one.
    """
    if auth.user_role in _VIEWERS or team_id == UI_TEAM_ID:
        return MEMBERSHIP_REQUIRED
    if auth.agent_id is not None or auth.impersonated_by is not None:
        return _NOT_A_PERSON
    # A dashboard session's key names no real team, so its user picks one of their own.
    if not auth.user_id or auth.team_id not in (team_id, UI_TEAM_ID):
        return MEMBERSHIP_REQUIRED
    team: Final = await _team_of_member(client, team_id, auth.user_id)
    if isinstance(team, Refused):
        return team
    if team.created_at is None:
        return _MEMBERSHIP_UNAVAILABLE
    identity: Final = TeamIdentity(team_id, team.created_at)
    if creating:
        return identity
    # Authentication leaves a permission it could not load empty, which would read as no restriction.
    if auth.object_permission_id is not None and auth.object_permission is None:
        return _ACCESS_UNAVAILABLE
    try:
        refusal: Final = await _call_refusal(client, clone_user_api_key_auth_with_team(auth, team_id), team, agent_id)
    except HTTPException:
        return _ACCESS_UNAVAILABLE
    return identity if refusal is None else refusal


async def _team_of_member(client: PrismaClient, team_id: str, user_id: str) -> LiteLLM_TeamTable | Refused:
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    try:
        team: Final = await get_team_object(
            team_id, client, user_api_key_cache, proxy_logging_obj=proxy_logging_obj, check_db_only=True
        )
    except TeamNotFoundError:
        return MEMBERSHIP_REQUIRED
    except HTTPException:
        return _MEMBERSHIP_UNAVAILABLE
    member: Final = any(member.user_id == user_id for member in team.members_with_roles)
    return team if member and not team.blocked else MEMBERSHIP_REQUIRED


async def _call_refusal(
    client: PrismaClient, auth: UserAPIKeyAuth, team: LiteLLM_TeamTable, agent_id: str
) -> Refused | None:
    """Why calling the agent with ``auth`` would be refused, decided by the functions that guard the call."""
    target: Final = await AgentIdentityStore.from_client(client).agent(agent_id)
    team_access: Final = await AgentRequestHandler._owner_team_agent_grants(  # pyright: ignore[reportPrivateUsage]  # the per-team decision has no public seam
        team, strict=True
    )
    if isinstance(target, AgentIdentityFailure) or isinstance(team_access, AgentPolicyUnavailable):
        return _ACCESS_UNAVAILABLE
    if isinstance(team_access, UnrestrictedAgentAccess) and agent_access_default_deny():
        return _AGENT_NOT_ALLOWED

    async def loaded(_: UserAPIKeyAuth | None, *, strict: bool) -> AgentAccess:
        return team_access

    access: Final = await AgentRequestHandler.resolve_key_team_agent_access(
        auth, strict=True, lookup_team_access=loaded
    )
    return None if _reaches(access, target, agent_id) else _AGENT_NOT_ALLOWED


def _reaches(access: AgentAccess, target: AgentResponse | None, agent_id: str) -> bool:
    registered: Final = global_agent_registry.get_agent_by_id(agent_id)
    if target is None and registered is not None and registered.identity_managed:
        return False
    if target is not None and target.identity_managed:
        # A managed agent is called only when it is enabled and something names it.
        if not target.enabled or target.identity is None or not target.identity.active:
            return False
        return isinstance(access, RestrictedAgentAccess) and target.agent_id in access.agent_ids
    if isinstance(access, UnrestrictedAgentAccess):
        return True
    stable_id: Final = global_agent_registry.stable_agent_id(agent_id)
    return not global_agent_registry.ids_for_agent(stable_id).isdisjoint(access.agent_ids)
