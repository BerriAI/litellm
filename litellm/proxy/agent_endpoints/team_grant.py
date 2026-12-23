from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, TypeAlias

from fastapi import HTTPException

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentAccess,
    AgentPolicyUnavailable,
    AgentRequestHandler,
    UnrestrictedAgentAccess,
    agent_access_default_deny,
)
from litellm.proxy.agent_endpoints.change_refusal import NOT_FOUND, Refused
from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
from litellm.proxy.mcp_server.ui_session_utils import clone_user_api_key_auth_with_team
from litellm.proxy.utils import PrismaClient

MEMBERSHIP_REQUIRED: Final = Refused("membership_required", "Select an active team you belong to.", "team_id")
_NOT_A_PERSON: Final = Refused("forbidden", "An agent's key or an impersonating token cannot use change requests.")
_AGENT_NOT_ALLOWED: Final = Refused("agent_not_allowed", "Choose an agent your team and key can access.", "resource_id")
_MEMBERSHIP_UNAVAILABLE: Final = Refused("membership_unavailable", "Could not verify team membership. Try again.")
_ACCESS_UNAVAILABLE: Final = Refused("access_unavailable", "Could not verify access to this agent. Try again.")
CallGuard: TypeAlias = Callable[[str, UserAPIKeyAuth], Awaitable[bool]]
_VIEWERS: Final = (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)


@dataclass(frozen=True, slots=True)
class TeamIdentity:
    """A team's ID can be reused after a deletion. Its creation time tells the two teams apart."""

    team_id: str
    created_at: datetime


def not_a_person(auth: UserAPIKeyAuth) -> Refused | None:
    """Why no change request route serves this caller: only a person proposes, reads or decides a change."""
    return None if auth.agent_id is None and auth.impersonated_by is None else _NOT_A_PERSON


async def access_of_author(
    client: PrismaClient,
    auth: UserAPIKeyAuth,
    team_id: str,
    agent_id: str,
    *,
    creating: bool,
    may_call: CallGuard = AgentRequestHandler.is_agent_allowed,
) -> TeamIdentity | Refused:
    """The team this key may propose a change to ``agent_id`` for, or why it may not.

    The key's user must be a member of the team, and unless ``creating``, the team and the key must both be able to
    call the agent. It is stricter than calling in these ways: view-only users, agents' own keys and impersonating
    tokens are refused, and under ``agent_access_default_deny`` a team with no agent rules is refused even when the
    key grants the agent. It reads outside any transaction, so call it before opening one.
    """
    machine: Final = not_a_person(auth)
    if machine is not None:
        return machine
    if auth.user_role in _VIEWERS or team_id == UI_TEAM_ID:
        return MEMBERSHIP_REQUIRED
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
    # Marked as a session token, a dashboard login is judged by the picked team alone, not by every team of its user.
    author: Final = clone_user_api_key_auth_with_team(auth, team_id).model_copy(
        update={"is_session_token": auth.is_session_token or auth.team_id == UI_TEAM_ID}
    )
    try:
        refusal: Final = await _call_refusal(author, team, agent_id, may_call)
    except HTTPException as exc:
        # A key that was deleted or expired since it was authenticated answers 401.
        return _AGENT_NOT_ALLOWED if exc.status_code == 401 else _ACCESS_UNAVAILABLE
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
    auth: UserAPIKeyAuth, team: LiteLLM_TeamTable, agent_id: str, may_call: CallGuard
) -> Refused | None:
    """Why this team or this key may not call the agent. What ``may_call`` refuses is never allowed here."""
    team_access: Final = await AgentRequestHandler._owner_team_agent_grants(  # pyright: ignore[reportPrivateUsage]  # the per-team decision has no public seam
        team, strict=True
    )
    if isinstance(team_access, AgentPolicyUnavailable):
        return _ACCESS_UNAVAILABLE
    if isinstance(team_access, UnrestrictedAgentAccess) and agent_access_default_deny():
        return _AGENT_NOT_ALLOWED

    async def loaded(_: UserAPIKeyAuth | None, *, strict: bool) -> AgentAccess:
        return team_access

    access: Final = await AgentRequestHandler.resolve_key_team_agent_access(
        auth, strict=True, lookup_team_access=loaded
    )
    stable_id: Final = global_agent_registry.stable_agent_id(agent_id)
    granted: Final = isinstance(access, UnrestrictedAgentAccess) or not global_agent_registry.ids_for_agent(
        stable_id
    ).isdisjoint(access.agent_ids)
    if granted and await may_call(agent_id, auth):
        return None
    # With nothing restricting the caller, only a managed agent's own rules refuse, and they hide it from the caller too.
    return NOT_FOUND if isinstance(access, UnrestrictedAgentAccess) else _AGENT_NOT_ALLOWED
