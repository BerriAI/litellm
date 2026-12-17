from typing import Final

import pytest

from litellm.proxy.agent_endpoints.team_grant_planner import (
    AppendToPermission,
    CreateAndLinkPermission,
    GrantPlan,
    KeepGrant,
    RefuseGrant,
    TeamGrantFacts,
    plan_grant,
)


def _facts(
    *,
    team_id: str = "team-1",
    team_generation: int = 7,
    blocked: bool = False,
    proposer_is_member: bool = True,
    default_deny: bool = False,
    object_permission_id: str | None = "perm-1",
    permission_owner_count: int = 1,
    direct_agents: tuple[str, ...] = (),
    declared_access_groups: tuple[str, ...] = (),
    team_access_group_ids: tuple[str, ...] = (),
    group_agent_ids: frozenset[str] = frozenset(),
    unified_agent_ids: frozenset[str] = frozenset(),
) -> TeamGrantFacts:
    return TeamGrantFacts(
        team_id=team_id,
        team_generation=team_generation,
        blocked=blocked,
        proposer_is_member=proposer_is_member,
        default_deny=default_deny,
        object_permission_id=object_permission_id,
        permission_owner_count=permission_owner_count,
        direct_agents=direct_agents,
        declared_access_groups=declared_access_groups,
        team_access_group_ids=team_access_group_ids,
        group_agent_ids=group_agent_ids,
        unified_agent_ids=unified_agent_ids,
    )


_STATIC_G_VECTORS: Final[tuple[tuple[str, TeamGrantFacts, GrantPlan], ...]] = (
    (
        "G.absent.0",
        _facts(object_permission_id=None, permission_owner_count=0, default_deny=False),
        KeepGrant("team-1", 7, None),
    ),
    (
        "G.absent.1",
        _facts(object_permission_id=None, permission_owner_count=0, default_deny=True),
        CreateAndLinkPermission("team-1", 7, "agent-new"),
    ),
    (
        "G.empty_arrays.0",
        _facts(object_permission_id="perm-1", default_deny=False),
        KeepGrant("team-1", 7, "perm-1"),
    ),
    (
        "G.empty_arrays.1",
        _facts(object_permission_id="perm-1", default_deny=True),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ()),
    ),
    (
        "G.direct_other.0",
        _facts(direct_agents=("agent-other",), default_deny=False),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ("agent-other",)),
    ),
    (
        "G.direct_other.1",
        _facts(direct_agents=("agent-other",), default_deny=True),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ("agent-other",)),
    ),
    (
        "G.direct_has.0",
        _facts(direct_agents=("agent-new",), default_deny=False),
        KeepGrant("team-1", 7, "perm-1"),
    ),
    (
        "G.direct_has.1",
        _facts(direct_agents=("agent-new",), default_deny=True),
        KeepGrant("team-1", 7, "perm-1"),
    ),
    (
        "G.group_hits.0",
        _facts(declared_access_groups=("grp-1",), group_agent_ids=frozenset({"agent-new"}), default_deny=False),
        KeepGrant("team-1", 7, "perm-1"),
    ),
    (
        "G.group_hits.1",
        _facts(declared_access_groups=("grp-1",), group_agent_ids=frozenset({"agent-new"}), default_deny=True),
        KeepGrant("team-1", 7, "perm-1"),
    ),
    (
        "G.group_misses.0",
        _facts(declared_access_groups=("grp-1",), group_agent_ids=frozenset({"agent-other"}), default_deny=False),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ()),
    ),
    (
        "G.group_misses.1",
        _facts(declared_access_groups=("grp-1",), group_agent_ids=frozenset({"agent-other"}), default_deny=True),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ()),
    ),
    (
        "G.unified_hits.0",
        _facts(
            object_permission_id=None,
            permission_owner_count=0,
            team_access_group_ids=("ugrp-1",),
            unified_agent_ids=frozenset({"agent-new"}),
            default_deny=False,
        ),
        KeepGrant("team-1", 7, None),
    ),
    (
        "G.unified_hits.1",
        _facts(
            object_permission_id=None,
            permission_owner_count=0,
            team_access_group_ids=("ugrp-1",),
            unified_agent_ids=frozenset({"agent-new"}),
            default_deny=True,
        ),
        KeepGrant("team-1", 7, None),
    ),
    (
        "G.unified_misses.0",
        _facts(
            object_permission_id=None,
            permission_owner_count=0,
            team_access_group_ids=("ugrp-1",),
            unified_agent_ids=frozenset({"agent-other"}),
            default_deny=False,
        ),
        CreateAndLinkPermission("team-1", 7, "agent-new"),
    ),
    (
        "G.unified_misses.1",
        _facts(
            object_permission_id=None,
            permission_owner_count=0,
            team_access_group_ids=("ugrp-1",),
            unified_agent_ids=frozenset({"agent-other"}),
            default_deny=True,
        ),
        CreateAndLinkPermission("team-1", 7, "agent-new"),
    ),
    (
        "G.declared_no_members.0",
        _facts(declared_access_groups=("empty-grp",), group_agent_ids=frozenset(), default_deny=False),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ()),
    ),
    (
        "G.declared_no_members.1",
        _facts(declared_access_groups=("empty-grp",), group_agent_ids=frozenset(), default_deny=True),
        AppendToPermission("team-1", 7, "perm-1", "agent-new", ()),
    ),
)


@pytest.mark.parametrize(
    ("vector_id", "facts", "expected"),
    _STATIC_G_VECTORS,
    ids=[v[0] for v in _STATIC_G_VECTORS],
)
def test_plan_grant_covers_all_18_static_g_vectors(vector_id: str, facts: TeamGrantFacts, expected: GrantPlan) -> None:
    assert plan_grant(facts, "agent-new") == expected, f"vector {vector_id} returned unexpected grant plan"


def test_plan_grant_unified_miss_with_existing_permission_appends() -> None:
    facts: Final = _facts(
        object_permission_id="perm-1",
        team_access_group_ids=("ugrp-1",),
        unified_agent_ids=frozenset({"agent-other"}),
        default_deny=False,
    )
    assert plan_grant(facts, "agent-new") == AppendToPermission("team-1", 7, "perm-1", "agent-new", ())


@pytest.mark.parametrize(
    ("facts", "agent_id", "expected_status", "expected_code"),
    [
        (_facts(), "", 400, "invalid_agent_id"),
        (_facts(), "   ", 400, "invalid_agent_id"),
        (_facts(blocked=True), "agent-new", 409, "team_changed"),
        (_facts(proposer_is_member=False), "agent-new", 409, "team_changed"),
        (_facts(object_permission_id="perm-1", permission_owner_count=2), "agent-new", 409, "team_changed"),
        (_facts(object_permission_id="perm-1", permission_owner_count=0), "agent-new", 409, "team_changed"),
    ],
)
def test_plan_grant_refuses_invalid_inputs_and_changed_team(
    facts: TeamGrantFacts, agent_id: str, expected_status: int, expected_code: str
) -> None:
    result: Final = plan_grant(facts, agent_id)
    assert isinstance(result, RefuseGrant)
    assert result.http_status == expected_status
    assert result.code == expected_code
