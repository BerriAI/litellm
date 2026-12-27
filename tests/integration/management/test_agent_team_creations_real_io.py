from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Final

import psycopg
import pytest

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentAccess,
    RestrictedAgentAccess,
    UnrestrictedAgentAccess,
    accessible_agents,
)
from litellm.types.agents import AgentResponse
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database_relay import dropped_connection_relay, plaintext_database_url
from tests.integration._support.prisma_clients import connected_proxy_database
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

_BORN: Final = datetime(2026, 1, 2, 3, 4, 5, 678000, tzinfo=UTC)
_TEAM: Final = """INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles, blocked, access_group_ids,
    object_permission_id, created_at) VALUES (%s, %s::jsonb, %s, %s, %s, %s)"""
_REVISION: Final = """INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, team_id, team_created_at, kind,
    version, status, created_by, decided_by, decided_at, config)
    VALUES (%s, %s, %s, %s, %s, %s, %s, 'alice', %s, %s, 'sealed')"""
_ALICE: Final = '[{"user_id": "alice", "role": "user"}]'


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    switch_change_requests(monkeypatch, True)
    with psycopg.connect(_migrated_database) as db:
        db.execute('TRUNCATE "LiteLLM_AgentRevision", "LiteLLM_TeamTable", "LiteLLM_ObjectPermissionTable" CASCADE')
    return _migrated_database


def _team(
    db: psycopg.Connection,
    team_id: str,
    *,
    members: str = _ALICE,
    blocked: bool = False,
    access_groups: tuple[str, ...] = (),
    agents: tuple[str, ...] | None = None,
    agent_access_groups: tuple[str, ...] = (),
) -> None:
    permission: Final = None if agents is None and not agent_access_groups else f"permission-{team_id}"
    if permission is not None:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, agent_access_groups) '
            "VALUES (%s, %s, %s)",
            (permission, list(agents or ()), list(agent_access_groups)),
        )
    db.execute(_TEAM, (team_id, members, blocked, list(access_groups), permission, _BORN.replace(tzinfo=None)))


def _creation(
    db: psycopg.Connection,
    agent_id: str,
    team_id: str,
    *,
    born: datetime = _BORN,
    status: str = "deployed",
) -> None:
    decided: Final = {"proposed": None, "withdrawn": "alice"}.get(status, "root")
    db.execute(
        _REVISION,
        (
            f"revision-{agent_id}",
            agent_id,
            team_id,
            born,
            "proposal_create",
            1 if status == "deployed" else None,
            status,
            decided,
            None if decided is None else born,
        ),
    )


def _agents(*names: str) -> tuple[AgentResponse, ...]:
    return tuple(AgentResponse(agent_id=name, agent_name=name, agent_card_params={}) for name in names)


async def _listed(
    database_url: str, names: tuple[str, ...], team_ids: tuple[str, ...], user_id: str | None = "alice"
) -> list[str]:
    caller: Final = UserAPIKeyAuth(user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER)

    async def teams(auth: UserAPIKeyAuth) -> list[UserAPIKeyAuth]:
        return [auth.model_copy(update={"team_id": team_id}) for team_id in team_ids]

    async with connected_proxy_database(database_url) as client:
        listed: Final = await accessible_agents(caller, _agents(*names), effective_contexts=teams, database=client)
    return [agent.agent_name for agent in listed]


@pytest.mark.asyncio
async def test_a_member_sees_only_what_an_open_team_they_are_in_created(database: str) -> None:
    with psycopg.connect(database) as db:
        _team(db, "mine")
        _team(db, "second")
        _team(db, "left", members='[{"user_id": "bob", "role": "user"}]')
        _team(db, "nobody", members="{}")
        _team(db, "blocked", blocked=True)
        _team(db, "grouped", access_groups=("g",))
        _team(db, "listed", agents=("something-else",))
        _team(db, "tagged", agent_access_groups=("g",))
        _team(db, "empty-rule", agents=())
        for team_id in ("mine", "second", "left", "nobody", "blocked", "grouped", "listed", "tagged", "empty-rule"):
            _creation(db, f"by-{team_id}", team_id)
        _creation(db, "reused-id", "mine", born=datetime(2025, 1, 1, tzinfo=UTC))
        _creation(db, "waiting", "mine", status="proposed")
        _creation(db, "turned-down", "mine", status="withdrawn")
    names: Final = (
        "by-mine", "by-second", "by-left", "by-nobody", "by-blocked", "by-grouped", "by-listed", "by-tagged",
        "by-empty-rule", "reused-id", "waiting", "turned-down", "made-by-an-admin",
    )  # fmt: skip
    teams: Final = ("mine", "second", "left", "nobody", "blocked", "grouped", "listed", "tagged", "empty-rule")
    assert await _listed(database, names, teams) == ["by-mine", "by-second", "by-empty-rule"]
    assert await _listed(database, names, teams, user_id="carol") == []
    assert await _listed(database, names, teams, user_id=None) == []


@pytest.mark.asyncio
async def test_a_creation_counts_only_for_the_team_the_caller_reaches_it_through(database: str) -> None:
    with psycopg.connect(database) as db:
        _team(db, "mine")
        _team(db, "second")
        _creation(db, "by-second", "second")
    assert await _listed(database, ("by-second",), ("mine",)) == []
    assert await _listed(database, ("by-second",), ("second",)) == ["by-second"]


@pytest.mark.asyncio
async def test_a_caller_with_agent_rules_gets_nothing_extra(database: str) -> None:
    with psycopg.connect(database) as db:
        _team(db, "mine")
        _creation(db, "by-mine", "mine")
    caller: Final = UserAPIKeyAuth(user_id="alice", team_id="mine", user_role=LitellmUserRoles.INTERNAL_USER)

    async def nothing_granted(_: UserAPIKeyAuth) -> AgentAccess:
        return RestrictedAgentAccess(frozenset())

    async with connected_proxy_database(database) as client:
        listed: Final = await accessible_agents(caller, _agents("by-mine"), nothing_granted, database=client)
    assert listed == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, False])
async def test_nothing_changes_while_change_requests_are_off(
    database: str, monkeypatch: pytest.MonkeyPatch, value: bool | None
) -> None:
    with psycopg.connect(database) as db:
        _team(db, "mine")
        _creation(db, "by-mine", "mine")
    switch_change_requests(monkeypatch, value)
    assert await _listed(database, ("by-mine",), ("mine",)) == []


@pytest.mark.asyncio
async def test_only_the_grants_are_listed_while_the_database_is_away(database: str) -> None:
    with psycopg.connect(database) as db:
        _team(db, "mine")
        _creation(db, "by-mine", "mine")
    caller: Final = UserAPIKeyAuth(user_id="alice", team_id="mine", user_role=LitellmUserRoles.INTERNAL_USER)

    async def teams(auth: UserAPIKeyAuth) -> list[UserAPIKeyAuth]:
        return [auth, auth.model_copy(update={"team_id": "granting"})]

    async def access(auth: UserAPIKeyAuth) -> AgentAccess:
        if auth.team_id == "mine":
            return UnrestrictedAgentAccess()
        return RestrictedAgentAccess(frozenset({"granted"}))

    with dropped_connection_relay(plaintext_database_url(database), b"LiteLLM_AgentRevision") as (relay, url):
        async with connected_proxy_database(url) as client:
            relay.arm_once()
            listed: Final = await accessible_agents(caller, _agents("granted", "by-mine"), access, teams, client)
            assert relay.dropped.is_set()
    assert [agent.agent_name for agent in listed] == ["granted"]
