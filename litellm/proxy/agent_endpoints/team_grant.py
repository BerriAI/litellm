from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias, TypeVar

from fastapi import HTTPException
from pydantic import AwareDatetime, BeforeValidator, StrictBool, StrictStr, TypeAdapter, ValidationError

from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_commit import is_contention, is_outage
from litellm.proxy.agent_endpoints.agent_history import TeamIdentity
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentRequestHandler,
    RestrictedAgentAccess,
    agent_access_default_deny,
)
from litellm.proxy.agent_endpoints.change_refusal import RefusalCode, Refused
from litellm.redis.stores.auth_cache import AuthObject

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

T = TypeVar("T")
TEAM_CHANGED: Final = Refused("team_changed", "Team access changed. Check the team and review again.")
MEMBERSHIP_REQUIRED: Final = Refused("membership_required", "Select an active team you belong to.", "team_id")
_AGENT_NOT_ALLOWED: Final = Refused("agent_not_allowed", "Choose an agent your team and key can access.", "resource_id")
_VIEWERS: Final = (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)
_PERMISSION_TABLE: Final = '"LiteLLM_ObjectPermissionTable"'
_PERMISSION_OWNERS: Final = (
    "LiteLLM_AgentsTable",
    "LiteLLM_EndUserTable",
    "LiteLLM_OrganizationTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_TeamTable",
    "LiteLLM_UserTable",
    "LiteLLM_VerificationToken",
)
_TEAM: Final = (
    "SELECT created_at, blocked, members_with_roles, access_group_ids, object_permission_id "
    'FROM "LiteLLM_TeamTable" WHERE team_id = $1'
)
_GROUPS: Final = (
    'SELECT access_agent_ids FROM "LiteLLM_AccessGroupTable" '
    'WHERE access_group_id = ANY($1::text[]) ORDER BY access_group_id COLLATE "C"'
)
_PERMISSION: Final = f"SELECT agents, agent_access_groups FROM {_PERMISSION_TABLE} WHERE object_permission_id = $1"
_AGENT_IN_GROUPS: Final = (
    'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = ANY($1::text[]) AND agent_access_groups && $2::text[]'
)
_OWNER_ROWS: Final = " UNION ALL ".join(
    f'(SELECT 1 AS owner FROM "{table}" WHERE object_permission_id = $1 LIMIT 2)' for table in _PERMISSION_OWNERS
)
_OWNERS: Final = f"SELECT owner FROM ({_OWNER_ROWS}) AS owners"
_APPEND: Final = f"UPDATE {_PERMISSION_TABLE} SET agents = array_append(agents, $1) WHERE object_permission_id = $2"
_INSERT: Final = f"INSERT INTO {_PERMISSION_TABLE} (object_permission_id, agents) VALUES ($1, ARRAY[$2]::text[])"
_LINK: Final = (
    'UPDATE "LiteLLM_TeamTable" SET object_permission_id = $1, updated_at = clock_timestamp() WHERE team_id = $2'
)


def _names(value: object) -> object:
    return value or ()


def _decoded(value: object) -> object:
    """Older teams store their members as JSON text, and a team without members as null or an empty object."""
    parsed: Final[object] = json.loads(value) if isinstance(value, str) else value
    return parsed or ()


_Names: TypeAlias = Annotated[tuple[StrictStr, ...], BeforeValidator(_names)]


@dataclass(frozen=True, slots=True)
class _Member:
    user_id: StrictStr | None = None


@dataclass(frozen=True, slots=True)
class _Team:
    created_at: AwareDatetime
    blocked: StrictBool
    members_with_roles: Annotated[tuple[_Member, ...], BeforeValidator(_decoded)]
    access_group_ids: _Names
    object_permission_id: StrictStr | None


@dataclass(frozen=True, slots=True)
class _Permission:
    agents: _Names = ()
    agent_access_groups: _Names = ()


@dataclass(frozen=True, slots=True)
class _Group:
    access_agent_ids: _Names


_TEAM_ROW: Final = TypeAdapter(_Team)
_PERMISSION_ROW: Final = TypeAdapter(_Permission)
_GROUP_ROWS: Final = TypeAdapter(tuple[_Group, ...])


@dataclass(frozen=True, slots=True)
class TeamAccess:
    """The agents a team could use at one moment, for a user who was then its member."""

    team: TeamIdentity
    permission_id: str | None
    agents: tuple[str, ...]
    agent_groups: tuple[str, ...]
    access_groups: tuple[str, ...]
    grouped_agents: frozenset[str]
    default_deny: bool

    def reaches(self, agent_id: str) -> bool:
        if self.agents or self.agent_groups or self.access_groups:
            return agent_id in self.agents or agent_id in self.grouped_agents
        return not self.default_deny


async def check_key(auth: UserAPIKeyAuth, team_id: str, agent_id: str | None) -> Refused | None:
    """Whether this key may speak for the team, and reach the agent. Current membership is checked separately."""
    if auth.user_role in _VIEWERS or team_id == UI_TEAM_ID:
        return MEMBERSHIP_REQUIRED
    # A delegated token names its user but no team.
    delegated: Final = auth.impersonated_by is not None and auth.team_id is None
    if not delegated and auth.team_id not in (team_id, UI_TEAM_ID):
        return MEMBERSHIP_REQUIRED
    if agent_id is None:
        return None
    try:
        key: Final = await AgentRequestHandler.get_allowed_agents_for_key(auth, strict=True)
    except HTTPException:
        return Refused("access_unavailable", "Could not verify the key's access.")
    return _AGENT_NOT_ALLOWED if isinstance(key, RestrictedAgentAccess) and agent_id not in key.agent_ids else None


async def _team_of_member(tx: PrismaTransaction, team_id: str, user_id: str, locking: str) -> _Team | None:
    row: Final = await tx.query_first(f"{_TEAM}{locking}", team_id)
    if row is None:
        return None
    team: Final = _TEAM_ROW.validate_python(row)
    return team if not team.blocked and any(member.user_id == user_id for member in team.members_with_roles) else None


async def _access(
    tx: PrismaTransaction, team_id: str, team: _Team, agent_ids: tuple[str, ...], locking: str
) -> TeamAccess:
    groups: Final = team.access_group_ids
    shared: Final = " FOR SHARE" if locking else ""
    members: Final = _GROUP_ROWS.validate_python(
        await tx.query_raw(f"{_GROUPS}{shared}", sorted(set(groups))) if groups else ()
    )
    permission: Final = (
        _Permission()
        if team.object_permission_id is None
        else _PERMISSION_ROW.validate_python(await tx.query_first(f"{_PERMISSION}{locking}", team.object_permission_id))
    )
    declared: Final = permission.agent_access_groups
    own: Final = (
        tuple(
            str(row["agent_id"])
            for row in await tx.query_raw(f"{_AGENT_IN_GROUPS}{locking}", list(agent_ids), list(declared))
        )
        if declared
        else ()
    )
    return TeamAccess(
        team=TeamIdentity(team_id, team.created_at),
        permission_id=team.object_permission_id,
        agents=permission.agents,
        agent_groups=declared,
        access_groups=groups,
        grouped_agents=frozenset(chain(own, chain.from_iterable(group.access_agent_ids for group in members))),
        default_deny=agent_access_default_deny(),
    )


async def _or_unavailable(read: Awaitable[T], code: RefusalCode, message: str) -> T | Refused:
    try:
        return await read
    except ValidationError:
        return Refused(code, message)
    except Exception as exc:
        if is_contention(exc) or not is_outage(exc):
            raise
        return Refused(code, message)


async def editable_ids(
    tx: PrismaTransaction, team_id: str, author: str, agent_ids: tuple[str, ...]
) -> frozenset[str] | Refused:
    team: Final = await _team_of_member(tx, team_id, author, "")
    if team is None:
        return MEMBERSHIP_REQUIRED
    access: Final = await _access(tx, team_id, team, agent_ids, "")
    return frozenset(agent_id for agent_id in agent_ids if access.reaches(agent_id))


async def access_of_author(
    tx: PrismaTransaction, team_id: str, author: str, agent_id: str, *, creating: bool
) -> TeamAccess | Refused:
    """The access of the team ``author`` proposes for. Takes no locks, since a deployment checks everything again."""
    team: Final = await _or_unavailable(
        _team_of_member(tx, team_id, author, ""),
        "membership_unavailable",
        "Could not verify team membership. Try again.",
    )
    if isinstance(team, Refused) or team is None:
        return team or MEMBERSHIP_REQUIRED
    access: Final = await _or_unavailable(
        _access(tx, team_id, team, (agent_id,), ""), "access_unavailable", "Could not verify team access. Try again."
    )
    return access if isinstance(access, Refused) or creating or access.reaches(agent_id) else _AGENT_NOT_ALLOWED


async def access_at_review(
    tx: PrismaTransaction, team: TeamIdentity, author: str, agent_id: str, *, creating: bool
) -> TeamAccess | Refused:
    """The same access while a reviewer deploys, held still until the transaction ends."""
    try:
        current: Final = await _team_of_member(tx, team.team_id, author, " FOR UPDATE")
        if current is None or current.created_at != team.created_at:
            return TEAM_CHANGED
        access: Final = await _access(tx, team.team_id, current, (agent_id,), " FOR UPDATE")
    except ValidationError:
        return Refused("access_unavailable", "Could not verify team access. Try again.")
    return access if creating or access.reaches(agent_id) else TEAM_CHANGED


async def grant(tx: PrismaTransaction, access: TeamAccess, agent_id: str) -> tuple[str, ...] | Refused:
    """Let a team use the agent it just created, and name the cache entries that no longer hold."""
    team_key: Final = f"team_id:{access.team.team_id}"
    if access.reaches(agent_id):
        return ()
    if access.permission_id is None:
        permission_id: Final = str(uuid.uuid4())
        await tx.execute_raw(_INSERT, permission_id, agent_id)
        await tx.execute_raw(_LINK, permission_id, access.team.team_id)
        return (team_key,)
    if len(await tx.query_raw(_OWNERS, access.permission_id)) > 1:
        return Refused("team_changed", "This team shares its access settings. Give it its own, then review again.")
    await tx.execute_raw(_APPEND, agent_id, access.permission_id)
    return (team_key, AuthObject.object_permission(access.permission_id).key)
