from __future__ import annotations

import json
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias, TypeVar

from fastapi import HTTPException
from pydantic import AwareDatetime, BeforeValidator, StrictBool, StrictStr, TypeAdapter, ValidationError

from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_transaction import is_contention, is_outage
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentRequestHandler,
    RestrictedAgentAccess,
    agent_access_default_deny,
)
from litellm.proxy.agent_endpoints.change_refusal import RefusalCode, Refused

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

T = TypeVar("T")
MEMBERSHIP_REQUIRED: Final = Refused("membership_required", "Select an active team you belong to.", "team_id")
_AGENT_NOT_ALLOWED: Final = Refused("agent_not_allowed", "Choose an agent your team and key can access.", "resource_id")
_VIEWERS: Final = (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)
_PERMISSION_TABLE: Final = '"LiteLLM_ObjectPermissionTable"'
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
    'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = $1 AND agent_access_groups && $2::text[]'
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
class TeamIdentity:
    """A team's ID can be reused after a deletion. Its creation time tells the two teams apart."""

    team_id: str
    created_at: datetime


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
    unavailable: Final = Refused("access_unavailable", "Could not verify the key's access.")
    # Authentication leaves a permission it could not load empty, which would read as no restriction.
    if auth.object_permission_id is not None and auth.object_permission is None:
        return unavailable
    try:
        key: Final = await AgentRequestHandler.get_allowed_agents_for_key(auth, strict=True)
    except HTTPException:
        return unavailable
    return _AGENT_NOT_ALLOWED if isinstance(key, RestrictedAgentAccess) and agent_id not in key.agent_ids else None


async def _first_row(tx: PrismaTransaction, query: str, *values: object) -> Mapping[str, object] | None:
    return next(iter(await tx.query_raw(query, *values)), None)


async def _team_of_member(tx: PrismaTransaction, team_id: str, user_id: str) -> _Team | None:
    row: Final = await _first_row(tx, _TEAM, team_id)
    if row is None:
        return None
    team: Final = _TEAM_ROW.validate_python(row)
    return team if not team.blocked and any(member.user_id == user_id for member in team.members_with_roles) else None


async def _access(tx: PrismaTransaction, team_id: str, team: _Team, agent_id: str) -> TeamAccess:
    groups: Final = team.access_group_ids
    members: Final = _GROUP_ROWS.validate_python(await tx.query_raw(_GROUPS, sorted(set(groups))) if groups else ())
    permission: Final = (
        _Permission()
        if team.object_permission_id is None
        else _PERMISSION_ROW.validate_python(await _first_row(tx, _PERMISSION, team.object_permission_id))
    )
    declared: Final = permission.agent_access_groups
    in_group: Final = bool(declared) and await _first_row(tx, _AGENT_IN_GROUPS, agent_id, list(declared))
    own: Final[tuple[str, ...]] = (agent_id,) if in_group else ()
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


async def access_of_author(
    tx: PrismaTransaction, team_id: str, author: str, agent_id: str, *, creating: bool
) -> TeamAccess | Refused:
    """The access of the team ``author`` proposes for."""
    team: Final = await _or_unavailable(
        _team_of_member(tx, team_id, author),
        "membership_unavailable",
        "Could not verify team membership. Try again.",
    )
    if isinstance(team, Refused) or team is None:
        return team or MEMBERSHIP_REQUIRED
    access: Final = await _or_unavailable(
        _access(tx, team_id, team, agent_id), "access_unavailable", "Could not verify team access. Try again."
    )
    return access if isinstance(access, Refused) or creating or access.reaches(agent_id) else _AGENT_NOT_ALLOWED
