from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias

from fastapi import HTTPException
from pydantic import AwareDatetime, BeforeValidator, StrictBool, StrictStr, TypeAdapter

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_versions import StoredAgent
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentAccess,
    AgentPolicyUnavailable,
    AgentRequestHandler,
    RestrictedAgentAccess,
    UnrestrictedAgentAccess,
    agent_access_default_deny,
)
from litellm.proxy.agent_endpoints.change_refusal import NOT_FOUND, Refused
from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
from litellm.proxy.mcp_server.ui_session_utils import clone_user_api_key_auth_with_team
from litellm.proxy.utils import PrismaClient
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import AgentIdentityFailure

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

MEMBERSHIP_REQUIRED: Final = Refused("membership_required", "Select an active team you belong to.", "team_id")
TEAM_CHANGED: Final = Refused("team_changed", "Team access changed. Check the team and review again.")
_NOT_A_PERSON: Final = Refused("forbidden", "An agent's key or an impersonating token cannot use change requests.")
_AGENT_NOT_ALLOWED: Final = Refused("agent_not_allowed", "Choose an agent your team and key can access.", "resource_id")
_MEMBERSHIP_UNAVAILABLE: Final = Refused("membership_unavailable", "Could not verify team membership. Try again.")
_ACCESS_UNAVAILABLE: Final = Refused("access_unavailable", "Could not verify access to this agent. Try again.")
CallGuard: TypeAlias = Callable[[str, UserAPIKeyAuth], Awaitable[bool]]
VIEWERS: Final = (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)


_PERMISSION_TABLE: Final = '"LiteLLM_ObjectPermissionTable"'
_LOCKED_TEAM: Final = (
    "SELECT created_at, blocked, members_with_roles, access_group_ids, object_permission_id "
    'FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE'
)
_LOCKED_PERMISSION: Final = (
    f"SELECT agents, agent_access_groups FROM {_PERMISSION_TABLE} WHERE object_permission_id = $1 FOR UPDATE"
)
_APPEND: Final = f"UPDATE {_PERMISSION_TABLE} SET agents = array_append(agents, $1) WHERE object_permission_id = $2"
_INSERT: Final = f"INSERT INTO {_PERMISSION_TABLE} (object_permission_id, agents) VALUES ($1, ARRAY[$2]::text[])"
_LINK: Final = (
    'UPDATE "LiteLLM_TeamTable" SET object_permission_id = $1, updated_at = clock_timestamp() WHERE team_id = $2'
)


def _listed(value: object) -> object:
    """Older teams store their members as JSON text, and a list that was never set as null or an empty object."""
    parsed: Final[object] = json.loads(value) if isinstance(value, str) else value
    return parsed or ()


_Names: TypeAlias = Annotated[tuple[StrictStr, ...], BeforeValidator(_listed)]


@dataclass(frozen=True, slots=True)
class _Member:
    user_id: StrictStr | None = None


@dataclass(frozen=True, slots=True)
class _Team:
    created_at: AwareDatetime
    blocked: StrictBool
    members_with_roles: Annotated[tuple[_Member, ...], BeforeValidator(_listed)]
    access_group_ids: _Names
    object_permission_id: StrictStr | None


@dataclass(frozen=True, slots=True)
class _Permission:
    agents: _Names = ()
    agent_access_groups: _Names = ()


_TEAM_ROW: Final = TypeAdapter(_Team)
_PERMISSION_ROW: Final = TypeAdapter(_Permission)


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
    tokens are refused, under ``agent_access_default_deny`` a team with no agent rules is refused even when the
    key grants the agent, and a managed agent that only the key names is refused, since ``access_at_review`` would
    refuse its approval. It reads outside any transaction, so call it before opening one.
    """
    member: Final = await _member_of(client, auth, team_id)
    if isinstance(member, Refused):
        return member
    identity, team = member
    if creating:
        return identity
    author: Final = _as_author(auth, team_id)
    if isinstance(author, Refused):
        return author
    try:
        team_access: Final = await _team_access(team)
        access: Final = await _access_through(author, team_access)
        if isinstance(access, Refused):
            return access
        refusal: Final = await _agent_refusal(author, access, agent_id, may_call)
        if refusal is not None:
            return refusal
        target: Final = await AgentIdentityStore.from_client(client).agent(agent_id)
    except HTTPException as exc:
        return _unverified(exc)
    if isinstance(target, AgentIdentityFailure):
        return _ACCESS_UNAVAILABLE
    return identity if _reaches(team_access, target, agent_id) else _AGENT_NOT_ALLOWED


async def editable(
    client: PrismaClient,
    auth: UserAPIKeyAuth,
    team_id: str,
    load: Callable[[], Awaitable[tuple[StoredAgent, ...] | Refused]],
    *,
    may_call: CallGuard = AgentRequestHandler.is_agent_allowed,
) -> tuple[StoredAgent, ...] | Refused:
    """Which agents this key may propose a change to for the team: those ``access_of_author`` accepts.

    ``load`` gives the agents, and runs only for a caller who may propose for the team. The team and the key are read
    once. Only a managed agent costs a read of its own.
    """
    member: Final = await _member_of(client, auth, team_id)
    if isinstance(member, Refused):
        return member
    author: Final = _as_author(auth, team_id)
    if isinstance(author, Refused):
        return author
    try:
        team_access: Final = await _team_access(member[1])
        access: Final = await _access_through(author, team_access)
        if isinstance(access, Refused):
            return () if access == _AGENT_NOT_ALLOWED else access
        agents: Final = await load()
        if isinstance(agents, Refused):
            return agents
        called: Final = await AgentRequestHandler.resolve_agent_access(author, strict=author.requires_fresh_policy)

        async def unmanaged(agent_id: str, _: UserAPIKeyAuth) -> bool:
            """``is_agent_allowed`` for an agent that is not managed, without reading the agent again."""
            return _covers(called, agent_id)

        refusals: Final = [
            (
                agent,
                await _agent_refusal(author, access, agent.agent_id, may_call if agent.identity_managed else unmanaged),
            )
            for agent in agents
        ]
    except HTTPException as exc:
        refused: Final = _unverified(exc)
        return () if refused == _AGENT_NOT_ALLOWED else refused
    return tuple(
        agent
        for agent, refusal in refusals
        if refusal is None and (not agent.identity_managed or _names(team_access, agent.agent_id))
    )


async def _member_of(
    client: PrismaClient, auth: UserAPIKeyAuth, team_id: str
) -> tuple[TeamIdentity, LiteLLM_TeamTable] | Refused:
    """The team, if the person behind this key may propose changes for it at all."""
    machine: Final = not_a_person(auth)
    if machine is not None:
        return machine
    if auth.user_role in VIEWERS or team_id == UI_TEAM_ID:
        return MEMBERSHIP_REQUIRED
    # A dashboard session's key names no real team, so its user picks one of their own.
    if not auth.user_id or auth.team_id not in (team_id, UI_TEAM_ID):
        return MEMBERSHIP_REQUIRED
    team: Final = await _team_of_member(client, team_id, auth.user_id)
    if isinstance(team, Refused):
        return team
    if team.created_at is None:
        return _MEMBERSHIP_UNAVAILABLE
    return TeamIdentity(team_id, team.created_at), team


def _as_author(auth: UserAPIKeyAuth, team_id: str) -> UserAPIKeyAuth | Refused:
    """The key as it is judged when it asks to edit an agent for the team."""
    # Authentication leaves a permission it could not load empty, which would read as no restriction.
    if auth.object_permission_id is not None and auth.object_permission is None:
        return _ACCESS_UNAVAILABLE
    # Marked as a session token, a dashboard login is judged by the picked team alone, not by every team of its user.
    return clone_user_api_key_auth_with_team(auth, team_id).model_copy(
        update={"is_session_token": auth.is_session_token or auth.team_id == UI_TEAM_ID}
    )


def _unverified(exc: HTTPException) -> Refused:
    # A key that was deleted or expired since it was authenticated answers 401.
    return _AGENT_NOT_ALLOWED if exc.status_code == 401 else _ACCESS_UNAVAILABLE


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


async def _team_access(team: LiteLLM_TeamTable) -> AgentAccess | Refused:
    """What the team's own settings let it call."""
    team_access: Final = await AgentRequestHandler._owner_team_agent_grants(  # pyright: ignore[reportPrivateUsage]  # the per-team decision has no public seam
        team, strict=True
    )
    if isinstance(team_access, AgentPolicyUnavailable):
        return _ACCESS_UNAVAILABLE
    if isinstance(team_access, UnrestrictedAgentAccess) and agent_access_default_deny():
        return _AGENT_NOT_ALLOWED
    return team_access


async def _access_through(auth: UserAPIKeyAuth, team_access: AgentAccess | Refused) -> AgentAccess | Refused:
    """What the team and the key let the caller call, together. The same for every agent."""
    if isinstance(team_access, Refused):
        return team_access

    async def loaded(_: UserAPIKeyAuth | None, *, strict: bool) -> AgentAccess:
        return team_access

    return await AgentRequestHandler.resolve_key_team_agent_access(auth, strict=True, lookup_team_access=loaded)


def _covers(access: AgentAccess, agent_id: str) -> bool:
    if isinstance(access, UnrestrictedAgentAccess):
        return True
    stable_id: Final = global_agent_registry.stable_agent_id(agent_id)
    return not global_agent_registry.ids_for_agent(stable_id).isdisjoint(access.agent_ids)


async def _agent_refusal(
    auth: UserAPIKeyAuth, access: AgentAccess, agent_id: str, may_call: CallGuard
) -> Refused | None:
    """Why this team or this key may not call the agent. What ``may_call`` refuses is never allowed here."""
    if _covers(access, agent_id) and await may_call(agent_id, auth):
        return None
    # With nothing restricting the caller, only a managed agent's own rules refuse, and they hide it from the caller too.
    return NOT_FOUND if isinstance(access, UnrestrictedAgentAccess) else _AGENT_NOT_ALLOWED


def _names(access: AgentAccess | Refused, agent_id: str) -> bool:
    return isinstance(access, RestrictedAgentAccess) and agent_id in access.agent_ids


def _reaches(access: AgentAccess | Refused, target: AgentResponse | None, agent_id: str) -> bool:
    """Whether a team with ``access`` can call the agent, decided without a key."""
    registered: Final = global_agent_registry.get_agent_by_id(agent_id)
    if target is None and registered is not None and registered.identity_managed:
        return False
    if target is not None and target.identity_managed:
        # A managed agent is called only when it is enabled and something names it.
        if not target.enabled or target.identity is None or not target.identity.active:
            return False
        return _names(access, target.agent_id)
    if not isinstance(access, RestrictedAgentAccess):
        return isinstance(access, UnrestrictedAgentAccess)
    stable_id: Final = global_agent_registry.stable_agent_id(agent_id)
    return not global_agent_registry.ids_for_agent(stable_id).isdisjoint(access.agent_ids)


async def access_at_review(
    client: PrismaClient, team: TeamIdentity, author: str, agent_id: str, *, creating: bool
) -> Refused | None:
    """Why a proposal made for ``team`` may no longer be approved. It reads outside any transaction.

    The author must still be a member of the same team, and unless ``creating``, the team must still be able to call
    the agent. No key is checked, since an approval is not a call by the author.
    """
    current: Final = await _team_of_member(client, team.team_id, author)
    if isinstance(current, Refused):
        return TEAM_CHANGED if current == MEMBERSHIP_REQUIRED else current
    if current.created_at != team.created_at:
        return TEAM_CHANGED
    if creating:
        return None
    try:
        target: Final = await AgentIdentityStore.from_client(client).agent(agent_id)
        team_access: Final = await _team_access(current)
    except HTTPException:
        return _ACCESS_UNAVAILABLE
    if isinstance(target, AgentIdentityFailure) or team_access == _ACCESS_UNAVAILABLE:
        return _ACCESS_UNAVAILABLE
    if isinstance(team_access, Refused):
        return TEAM_CHANGED
    return None if _reaches(team_access, target, agent_id) else TEAM_CHANGED


async def grant(tx: PrismaTransaction, team: TeamIdentity, author: str, agent_id: str) -> tuple[str, ...] | Refused:
    """Let ``team`` use the agent it has just created, and name the cache entries that no longer hold.

    It decides from rows it locks. A team that restricts no agents already reaches this one and is left as it is.
    """
    row: Final = next(iter(await tx.query_raw(_LOCKED_TEAM, team.team_id)), None)
    if row is None:
        return TEAM_CHANGED
    locked: Final = _TEAM_ROW.validate_python(row)
    members: Final = frozenset(member.user_id for member in locked.members_with_roles)
    if locked.created_at != team.created_at or locked.blocked or author not in members:
        return TEAM_CHANGED
    linked: Final = locked.object_permission_id
    found: Final = () if linked is None else await tx.query_raw(_LOCKED_PERMISSION, linked)
    permission: Final = _PERMISSION_ROW.validate_python(found[0]) if found else _Permission()
    ruled: Final = permission.agents or permission.agent_access_groups or locked.access_group_ids
    if agent_id in permission.agents or not (ruled or agent_access_default_deny()):
        return ()
    team_key: Final = f"team_id:{team.team_id}"
    if linked is None:
        created: Final = str(uuid.uuid4())
        await tx.execute_raw(_INSERT, created, agent_id)
        await tx.execute_raw(_LINK, created, team.team_id)
        return (team_key,)
    await tx.execute_raw(_APPEND, agent_id, linked)
    return (team_key, AuthObject.object_permission(linked).key)
