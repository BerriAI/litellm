from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter, ValidationError

from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import RestrictedAgentAccess, UnrestrictedAgentAccess
from litellm.types.agents import AgentResponse

_TEAM_LOCK_SQL: Final = (
    "SELECT team_id, team_generation, blocked, members_with_roles, access_group_ids, object_permission_id "
    'FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE'
)
_ACCESS_GROUPS_LOCK_SQL: Final = (
    'SELECT access_group_id, access_agent_ids FROM "LiteLLM_AccessGroupTable" '
    'WHERE access_group_id = ANY($1::text[]) ORDER BY access_group_id COLLATE "C" FOR SHARE'
)
_OBJECT_PERMISSION_LOCK_SQL: Final = (
    'SELECT object_permission_id, agents, agent_access_groups FROM "LiteLLM_ObjectPermissionTable" '
    "WHERE object_permission_id = $1 FOR UPDATE"
)
_PERMISSION_OWNER_COUNT_SQL: Final = (
    'SELECT ((SELECT COUNT(*) FROM "LiteLLM_AgentsTable" WHERE object_permission_id = $1) + '
    '(SELECT COUNT(*) FROM "LiteLLM_EndUserTable" WHERE object_permission_id = $1) + '
    '(SELECT COUNT(*) FROM "LiteLLM_OrganizationTable" WHERE object_permission_id = $1) + '
    '(SELECT COUNT(*) FROM "LiteLLM_ProjectTable" WHERE object_permission_id = $1) + '
    '(SELECT COUNT(*) FROM "LiteLLM_TeamTable" WHERE object_permission_id = $1) + '
    '(SELECT COUNT(*) FROM "LiteLLM_UserTable" WHERE object_permission_id = $1) + '
    '(SELECT COUNT(*) FROM "LiteLLM_VerificationToken" WHERE object_permission_id = $1)) AS owner_count'
)
_AGENTS_BY_ACCESS_GROUPS_SQL: Final = (
    'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_access_groups && $1::text[]'
)


class _MemberEntry(BaseModel):
    model_config = ConfigDict(frozen=True)
    user_id: StrictStr | None = None


_STR_TUPLE_ADAPTER: Final = TypeAdapter(tuple[StrictStr, ...])
_MEMBERS_ADAPTER: Final = TypeAdapter(tuple[_MemberEntry, ...])


class TeamGrantTx(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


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


def _parse_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    return value if isinstance(value, int) else (int(value) if value.isascii() and value.isdigit() else None)


def _parse_str_tuple(value: object) -> tuple[str, ...] | None:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        return None
    try:
        return _STR_TUPLE_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _extract_member_ids(raw: object) -> frozenset[str] | None:
    if raw is None or raw == {}:
        return frozenset()
    if isinstance(raw, str) and raw.strip() == "{}":
        return frozenset()
    if not isinstance(raw, (str, list, tuple)):
        return None
    try:
        entries: Final = (
            _MEMBERS_ADAPTER.validate_json(raw) if isinstance(raw, str) else _MEMBERS_ADAPTER.validate_python(raw)
        )
    except ValidationError:
        return None
    return frozenset(entry.user_id for entry in entries if entry.user_id)


async def _load_unified_group_agents(tx: TeamGrantTx, group_ids: tuple[str, ...]) -> frozenset[str] | RefuseGrant:
    if not group_ids:
        return frozenset()
    rows: Final = await tx.query_raw(_ACCESS_GROUPS_LOCK_SQL, sorted(set(group_ids)))
    parsed: Final = tuple(_parse_str_tuple(row.get("access_agent_ids")) for row in rows)
    if any(item is None for item in parsed):
        return RefuseGrant(503, "access_unavailable", "Access group agent list is unreadable")
    return frozenset(chain.from_iterable(item for item in parsed if item is not None))


async def _load_object_permission(
    tx: TeamGrantTx, permission_id: str | None
) -> tuple[tuple[str, ...], tuple[str, ...], int] | RefuseGrant:
    if permission_id is None:
        return ((), (), 0)
    perm_rows: Final = await tx.query_raw(_OBJECT_PERMISSION_LOCK_SQL, permission_id)
    if not perm_rows:
        return RefuseGrant(503, "access_unavailable", "Team object permission row is unavailable")
    direct, declared = (
        _parse_str_tuple(perm_rows[0].get("agents")),
        _parse_str_tuple(perm_rows[0].get("agent_access_groups")),
    )
    if direct is None or declared is None:
        return RefuseGrant(503, "access_unavailable", "Team object permission fields are unreadable")
    count_rows: Final = await tx.query_raw(_PERMISSION_OWNER_COUNT_SQL, permission_id)
    owner_count: Final = _parse_int(count_rows[0].get("owner_count")) if count_rows else None
    if owner_count is None:
        return RefuseGrant(503, "access_unavailable", "Permission ownership count is unavailable")
    if owner_count != 1:
        return RefuseGrant(409, "team_changed", "Team object permission is not exclusively owned by this team")
    return (direct, declared, owner_count)


async def _load_declared_group_agents(
    tx: TeamGrantTx, declared_groups: tuple[str, ...], config_agents: Sequence[AgentResponse] | None
) -> frozenset[str] | RefuseGrant:
    if not declared_groups:
        return frozenset()
    sorted_groups: Final = sorted(set(declared_groups))
    db_rows: Final = await tx.query_raw(_AGENTS_BY_ACCESS_GROUPS_SQL, sorted_groups)
    db_ids: Final = _parse_str_tuple(tuple(row.get("agent_id") for row in db_rows))
    if db_ids is None:
        return RefuseGrant(503, "access_unavailable", "Agent access group resolution returned invalid agent_id")
    agents_seq: Final = global_agent_registry.agent_list if config_agents is None else config_agents
    group_set: Final = frozenset(sorted_groups)
    config_ids: Final = frozenset(
        agent.agent_id
        for agent in agents_seq
        if (groups := _parse_str_tuple(getattr(agent, "agent_access_groups", None))) and group_set.intersection(groups)
    )
    return frozenset(db_ids) | config_ids


async def load_team_facts_in_tx(
    tx: TeamGrantTx,
    team_id: str,
    expected_generation: int,
    proposer_id: str,
    default_deny: bool,
    *,
    config_agents: Sequence[AgentResponse] | None = None,
) -> TeamGrantFacts | RefuseGrant:
    if isinstance(expected_generation, bool) or expected_generation <= 0:
        return RefuseGrant(409, "team_changed", "Invalid expected team generation")
    team_rows: Final = await tx.query_raw(_TEAM_LOCK_SQL, team_id)
    if not team_rows:
        return RefuseGrant(409, "team_changed", "Team no longer exists")
    row: Final = team_rows[0]
    gen, blocked = _parse_int(row.get("team_generation")), row.get("blocked")
    team_groups, perm_id = _parse_str_tuple(row.get("access_group_ids")), row.get("object_permission_id")
    if gen is None or not isinstance(blocked, bool) or team_groups is None:
        return RefuseGrant(503, "access_unavailable", "Team policy row is unreadable")
    if perm_id is not None and not isinstance(perm_id, str):
        return RefuseGrant(503, "access_unavailable", "Team object permission link is unreadable")
    if gen != expected_generation or blocked:
        return RefuseGrant(409, "team_changed", "Team is blocked" if blocked else "Team was recreated since proposal")
    member_ids: Final = _extract_member_ids(row.get("members_with_roles"))
    if member_ids is None:
        return RefuseGrant(503, "membership_unavailable", "Team membership data is unreadable")
    if not proposer_id or proposer_id not in member_ids:
        return RefuseGrant(409, "team_changed", "Proposer is no longer a member of the team")
    unified: Final = await _load_unified_group_agents(tx, team_groups)
    if isinstance(unified, RefuseGrant):
        return unified
    perm: Final = await _load_object_permission(tx, perm_id)
    if isinstance(perm, RefuseGrant):
        return perm
    direct, declared, owner_count = perm
    groups: Final = await _load_declared_group_agents(tx, declared, config_agents)
    if isinstance(groups, RefuseGrant):
        return groups
    return TeamGrantFacts(
        team_id, gen, False, True, default_deny, perm_id, owner_count, direct, declared, team_groups, groups, unified
    )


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
    if isinstance(access, RestrictedAgentAccess) and agent_id in access.agent_ids:
        return KeepGrant(facts.team_id, facts.team_generation, facts.object_permission_id)
    if facts.object_permission_id is not None:
        return AppendToPermission(
            facts.team_id, facts.team_generation, facts.object_permission_id, agent_id, facts.direct_agents
        )
    return CreateAndLinkPermission(facts.team_id, facts.team_generation, agent_id)
