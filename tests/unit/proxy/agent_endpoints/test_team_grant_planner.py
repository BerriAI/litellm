from collections.abc import Mapping, Sequence
from dataclasses import FrozenInstanceError
from typing import Final

import pytest
from httpx import ReadError

from litellm.proxy.agent_endpoints.team_grant_planner import (
    AppendToPermission,
    CreateAndLinkPermission,
    GrantPlan,
    KeepGrant,
    RefuseGrant,
    TeamGrantFacts,
    load_team_facts_in_tx,
    plan_grant,
)

_EXPECTED_FK_TABLES: Final[tuple[str, ...]] = (
    "LiteLLM_AgentsTable",
    "LiteLLM_EndUserTable",
    "LiteLLM_OrganizationTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_TeamTable",
    "LiteLLM_UserTable",
    "LiteLLM_VerificationToken",
)


class _RecordingTx:
    def __init__(self, responses: Sequence[Sequence[Mapping[str, object]] | Exception]) -> None:
        self._responses: Final = list(responses)
        self.calls: Final[list[tuple[str, tuple[object, ...]]]] = []

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        self.calls.append((query, args))
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _team_row(
    *,
    team_id: str = "team-1",
    team_generation: object = 7,
    blocked: object = False,
    members_with_roles: object = None,
    access_group_ids: object = None,
    object_permission_id: object = "perm-1",
) -> dict[str, object]:
    return {
        "team_id": team_id,
        "team_generation": team_generation,
        "blocked": blocked,
        "members_with_roles": [{"user_id": "user-1", "role": "user"}]
        if members_with_roles is None
        else members_with_roles,
        "access_group_ids": [] if access_group_ids is None else access_group_ids,
        "object_permission_id": object_permission_id,
    }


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


@pytest.mark.asyncio
async def test_load_team_facts_enforces_strict_lock_dag_order_and_7_table_fk_count() -> None:
    tx: Final = _RecordingTx(
        [
            [_team_row(access_group_ids=["grp-z", "grp-a", "grp-z"], object_permission_id="perm-1")],
            [
                {"access_group_id": "grp-a", "access_agent_ids": ["agent-u1"]},
                {"access_group_id": "grp-z", "access_agent_ids": ["agent-u2"]},
            ],
            [{"object_permission_id": "perm-1", "agents": ["agent-d1"], "agent_access_groups": ["dg-b", "dg-a"]}],
            [{"owner_count": 1}],
            [{"agent_id": "agent-g1"}],
        ]
    )
    facts: Final = await load_team_facts_in_tx(tx, "team-1", 7, "user-1", False, agent_id="agent-g1")
    assert facts == TeamGrantFacts(
        team_id="team-1",
        team_generation=7,
        blocked=False,
        proposer_is_member=True,
        default_deny=False,
        object_permission_id="perm-1",
        permission_owner_count=1,
        direct_agents=("agent-d1",),
        declared_access_groups=("dg-b", "dg-a"),
        team_access_group_ids=("grp-z", "grp-a", "grp-z"),
        group_agent_ids=frozenset({"agent-g1"}),
        unified_agent_ids=frozenset({"agent-u1", "agent-u2"}),
    )
    assert len(tx.calls) == 5
    q0, a0 = tx.calls[0]
    assert '"LiteLLM_TeamTable"' in q0 and "FOR UPDATE" in q0 and a0 == ("team-1",)
    q1, a1 = tx.calls[1]
    assert '"LiteLLM_AccessGroupTable"' in q1 and 'ORDER BY access_group_id COLLATE "C" FOR SHARE' in q1
    assert a1 == (["grp-a", "grp-z"],)
    q2, a2 = tx.calls[2]
    assert '"LiteLLM_ObjectPermissionTable"' in q2 and "FOR UPDATE" in q2 and a2 == ("perm-1",)
    q3, a3 = tx.calls[3]
    for table_name in _EXPECTED_FK_TABLES:
        assert f'"{table_name}"' in q3, f"missing FK owner table {table_name}"
    assert a3 == ("perm-1",)
    q4, a4 = tx.calls[4]
    assert '"LiteLLM_AgentsTable"' in q4 and "FOR UPDATE" in q4 and a4 == (["dg-a", "dg-b"], "agent-g1")


@pytest.mark.asyncio
async def test_load_team_facts_skips_optional_locks_when_absent() -> None:
    tx: Final = _RecordingTx([[_team_row(access_group_ids=[], object_permission_id=None)]])
    facts: Final = await load_team_facts_in_tx(tx, "team-1", 7, "user-1", False, agent_id="agent-new")
    assert facts == _facts(object_permission_id=None, permission_owner_count=0)
    assert len(tx.calls) == 1


_REFUSAL_CASES: Final[tuple[tuple[str, Sequence[Sequence[Mapping[str, object]]], int, str, int, str], ...]] = (
    ("G.team_deleted", [[]], 7, "user-1", 409, "team_changed"),
    ("G.team_recreated", [[_team_row(team_generation=8)]], 7, "user-1", 409, "team_changed"),
    ("G.team_blocked", [[_team_row(blocked=True)]], 7, "user-1", 409, "team_changed"),
    (
        "G.member_removed",
        [[_team_row(members_with_roles=[{"user_id": "other-user", "role": "user"}])]],
        7,
        "user-1",
        409,
        "team_changed",
    ),
    ("G.member_removed_empty_dict", [[_team_row(members_with_roles={})]], 7, "user-1", 409, "team_changed"),
    ("G.member_removed_empty_json", [[_team_row(members_with_roles="{}")]], 7, "user-1", 409, "team_changed"),
    (
        "G.shared_permission",
        [
            [_team_row(object_permission_id="perm-shared")],
            [{"object_permission_id": "perm-shared", "agents": [], "agent_access_groups": []}],
            [{"owner_count": 2}],
        ],
        7,
        "user-1",
        409,
        "team_changed",
    ),
    (
        "G.orphan_permission",
        [
            [_team_row(object_permission_id="perm-orphan")],
            [{"object_permission_id": "perm-orphan", "agents": [], "agent_access_groups": []}],
            [{"owner_count": 0}],
        ],
        7,
        "user-1",
        409,
        "team_changed",
    ),
    ("invalid_expected_gen_zero", [], 0, "user-1", 409, "team_changed"),
    ("invalid_expected_gen_bool", [], True, "user-1", 409, "team_changed"),
    (
        "corrupt_team_generation",
        [[_team_row(team_generation="not-an-int")]],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
    ("corrupt_blocked_flag", [[_team_row(blocked="false")]], 7, "user-1", 503, "access_unavailable"),
    (
        "corrupt_access_group_ids",
        [[_team_row(access_group_ids="not-a-list")]],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
    ("corrupt_perm_id", [[_team_row(object_permission_id=123)]], 7, "user-1", 503, "access_unavailable"),
    (
        "corrupt_members_json",
        [[_team_row(members_with_roles="{invalid-json")]],
        7,
        "user-1",
        503,
        "membership_unavailable",
    ),
    (
        "missing_permission_row",
        [[_team_row(object_permission_id="perm-missing")], []],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
    (
        "corrupt_permission_agents",
        [
            [_team_row(object_permission_id="perm-1")],
            [{"object_permission_id": "perm-1", "agents": [123], "agent_access_groups": []}],
        ],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
    (
        "corrupt_owner_count",
        [
            [_team_row(object_permission_id="perm-1")],
            [{"object_permission_id": "perm-1", "agents": [], "agent_access_groups": []}],
            [{"owner_count": "bad"}],
        ],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
    (
        "corrupt_unified_agents",
        [
            [_team_row(access_group_ids=["u1"], object_permission_id=None)],
            [{"access_group_id": "u1", "access_agent_ids": [999]}],
        ],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
    (
        "corrupt_declared_group_agent_id",
        [
            [_team_row(object_permission_id="perm-1")],
            [{"object_permission_id": "perm-1", "agents": [], "agent_access_groups": ["g1"]}],
            [{"owner_count": 1}],
            [{"agent_id": 42}],
        ],
        7,
        "user-1",
        503,
        "access_unavailable",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_name", "responses", "expected_gen", "proposer_id", "expected_status", "expected_code"),
    _REFUSAL_CASES,
    ids=[case[0] for case in _REFUSAL_CASES],
)
async def test_load_team_facts_refuses_changed_or_unreadable_state(
    case_name: str,
    responses: Sequence[Sequence[Mapping[str, object]]],
    expected_gen: int,
    proposer_id: str,
    expected_status: int,
    expected_code: str,
) -> None:
    tx: Final = _RecordingTx(responses)
    result: Final = await load_team_facts_in_tx(tx, "team-1", expected_gen, proposer_id, False, agent_id="agent-new")
    assert isinstance(result, RefuseGrant), f"{case_name} did not refuse"
    assert result.http_status == expected_status
    assert result.code == expected_code


@pytest.mark.asyncio
async def test_load_team_facts_accepts_json_string_members_and_unified_or_group_changes() -> None:
    tx_unified_changed: Final = _RecordingTx(
        [
            [
                _team_row(
                    members_with_roles='[{"user_id": "user-1", "role": "user"}]',
                    access_group_ids=["u1"],
                    object_permission_id=None,
                )
            ],
            [{"access_group_id": "u1", "access_agent_ids": ["agent-other"]}],
        ]
    )
    facts_u: Final = await load_team_facts_in_tx(tx_unified_changed, "team-1", 7, "user-1", False, agent_id="agent-new")
    assert isinstance(facts_u, TeamGrantFacts)
    assert plan_grant(facts_u, "agent-new") == CreateAndLinkPermission("team-1", 7, "agent-new")

    tx_group_changed: Final = _RecordingTx(
        [
            [_team_row(object_permission_id="perm-1")],
            [{"object_permission_id": "perm-1", "agents": [], "agent_access_groups": ["g1"]}],
            [{"owner_count": 1}],
            [{"agent_id": "agent-new"}],
        ]
    )
    facts_g: Final = await load_team_facts_in_tx(tx_group_changed, "team-1", 7, "user-1", False, agent_id="agent-new")
    assert isinstance(facts_g, TeamGrantFacts)
    assert plan_grant(facts_g, "agent-new") == KeepGrant("team-1", 7, "perm-1")


@pytest.mark.asyncio
async def test_load_team_facts_propagates_db_errors_instead_of_failing_open() -> None:
    tx: Final = _RecordingTx([RuntimeError("connection reset")])
    with pytest.raises(RuntimeError, match="connection reset"):
        await load_team_facts_in_tx(tx, "team-1", 7, "user-1", False, agent_id="agent-new")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prior", "expected"),
    [
        ((), RefuseGrant(503, "membership_unavailable", "Could not verify team membership. Try again.")),
        (((_team_row(),),), RefuseGrant(503, "access_unavailable", "Could not verify team access. Try again.")),
    ],
)
async def test_proposal_distinguishes_membership_outage_from_permission_outage(
    prior: Sequence[Sequence[Mapping[str, object]]], expected: RefuseGrant
) -> None:
    tx: Final = _RecordingTx([*prior, ReadError("database disconnected")])
    assert await load_team_facts_in_tx(tx, "team-1", None, "user-1", False, agent_id="agent-new") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("generation", [None, 7])
async def test_lock_contention_is_not_misreported_as_a_membership_outage(generation: int | None) -> None:
    tx: Final = _RecordingTx([ReadError("lock timeout")])
    with pytest.raises(ReadError, match="lock timeout"):
        await load_team_facts_in_tx(tx, "team-1", generation, "user-1", False, agent_id="agent-new")


def test_grant_plan_and_facts_are_immutable() -> None:
    facts: Final = _facts()
    plan: Final = plan_grant(facts, "agent-new")
    assert isinstance(plan, KeepGrant)
    with pytest.raises(FrozenInstanceError):
        setattr(facts, "blocked", True)
    with pytest.raises(FrozenInstanceError):
        setattr(plan, "team_id", "team-2")
