from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import timedelta
from typing import TYPE_CHECKING, Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints import team_grant
from litellm.proxy.agent_endpoints.agent_commit import transaction
from litellm.proxy.agent_endpoints.agent_history import TeamIdentity
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.team_grant import MEMBERSHIP_REQUIRED, TEAM_CHANGED, TeamAccess
from litellm.proxy.utils import PrismaClient
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_SETTINGS: Final = "litellm.proxy.proxy_server.general_settings"


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    return _migrated_database


def _team(database: str, team: str, permission: str | None, groups: tuple[str, ...] = ()) -> None:
    with psycopg.connect(database) as db:
        if permission is not None:
            db.execute(
                """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agent_access_groups)
                   VALUES (%s, %s) ON CONFLICT DO NOTHING""",
                (permission, list(groups)),
            )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id, members_with_roles) VALUES (%s, %s, %s)',
            (team, permission, '[{"user_id": "alice", "role": "user"}]'),
        )


def _permissions(database: str, team: str) -> list[tuple[list[str]]]:
    with psycopg.connect(database) as db:
        return db.execute(
            """SELECT p.agents FROM "LiteLLM_TeamTable" t JOIN "LiteLLM_ObjectPermissionTable" p
               USING (object_permission_id) WHERE t.team_id = %s""",
            (team,),
        ).fetchall()


async def _access(client: PrismaClient, team: str, author: str, agent: str, creating: bool) -> TeamAccess | Refused:
    return await transaction(client, lambda tx: team_grant.access_of_author(tx, team, author, agent, creating=creating))


@pytest.mark.asyncio
@pytest.mark.parametrize("default_deny", [False, True])
async def test_a_member_reaches_the_agents_in_their_teams_groups_and_no_others(
    database: str, monkeypatch: pytest.MonkeyPatch, default_deny: bool
) -> None:
    monkeypatch.setattr(_SETTINGS, {"agent_access_default_deny": default_deny})
    team: Final = f"grouped-{default_deny}"
    _team(database, team, team, ("operations",))
    with psycopg.connect(database) as db:
        db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, agent_access_groups,
                   created_by, updated_by) VALUES (%s, %s, '{}', %s, 'alice', 'alice')""",
            (team, team, ["operations"]),
        )
    async with connected_proxy_prisma(database) as client:
        access: Final = await _access(client, team, "alice", team, creating=False)
        assert isinstance(access, TeamAccess)
        assert (access.default_deny, access.reaches(team), access.reaches("elsewhere")) == (default_deny, True, False)
        choices: Final = (team, "elsewhere")
        assert await transaction(client, lambda tx: team_grant.editable_ids(tx, team, "alice", choices)) == {team}
        assert (
            await transaction(client, lambda tx: team_grant.editable_ids(tx, team, "bob", choices))
            == MEMBERSHIP_REQUIRED
        )
        outside: Final = await _access(client, team, "alice", "elsewhere", creating=False)
        assert isinstance(outside, Refused) and outside.code == "agent_not_allowed"
        assert await _access(client, team, "bob", team, creating=False) == MEMBERSHIP_REQUIRED
        assert await _access(client, "no such team", "alice", team, creating=False) == MEMBERSHIP_REQUIRED


@pytest.mark.asyncio
async def test_a_team_without_rules_reaches_every_agent_unless_the_proxy_denies_by_default(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _team(database, "open", None)
    async with connected_proxy_prisma(database) as client:
        monkeypatch.setattr(_SETTINGS, {"agent_access_default_deny": False})
        assert isinstance(await _access(client, "open", "alice", "any", creating=False), TeamAccess)
        monkeypatch.setattr(_SETTINGS, {"agent_access_default_deny": True})
        denied: Final = await _access(client, "open", "alice", "any", creating=False)
        assert isinstance(denied, Refused) and denied.code == "agent_not_allowed"


@pytest.mark.asyncio
async def test_a_grant_changes_only_the_team_that_lacks_the_agent(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_SETTINGS, {"agent_access_default_deny": True})
    for team, permission in (("bare", None), ("own", "own"), ("sharing", "shared"), ("peer", "shared")):
        _team(database, team, permission)
    async with connected_proxy_prisma(database) as client:

        async def grant(team: str) -> tuple[str, ...] | Refused:
            access: Final = await _access(client, team, "alice", "new", creating=True)
            assert isinstance(access, TeamAccess)
            return await transaction(client, lambda tx: team_grant.grant(tx, access, "new"))

        assert await grant("bare") == ("team_id:bare",)
        assert await grant("own") == ("team_id:own", "object_permission_id:own")
        assert await grant("own") == ()
        refused: Final = await grant("sharing")
        assert isinstance(refused, Refused) and refused.code == "team_changed"
    assert [_permissions(database, team) for team in ("bare", "own", "sharing", "peer")] == [
        [(["new"],)],
        [(["new"],)],
        [([],)],
        [([],)],
    ]


@pytest.mark.asyncio
async def test_a_review_refuses_a_team_that_was_deleted_and_made_again(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_SETTINGS, {})
    _team(database, "reused", None)
    async with connected_proxy_prisma(database) as client:
        access: Final = await _access(client, "reused", "alice", "any", creating=False)
        assert isinstance(access, TeamAccess)
        older: Final = TeamIdentity("reused", access.team.created_at - timedelta(seconds=1))
        for team, author, expected in (
            (access.team, "alice", access),
            (older, "alice", TEAM_CHANGED),
            (access.team, "bob", TEAM_CHANGED),
        ):
            assert (
                await transaction(
                    client,
                    lambda tx, team=team, author=author: team_grant.access_at_review(
                        tx, team, author, "any", creating=False
                    ),
                )
                == expected
            )


_ROWS_A_REVIEW_READS: Final = (
    """SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = 'held'""",
    """SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = 'held'""",
    """SELECT 1 FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = 'held'""",
    """SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = 'held'""",
)


def _can_be_changed(database: str, row: str) -> bool:
    with psycopg.connect(database) as db:
        try:
            return db.execute(f"{row} FOR NO KEY UPDATE NOWAIT").fetchone() is not None
        except psycopg.errors.LockNotAvailable:
            return False


@pytest.mark.asyncio
async def test_nobody_can_change_a_teams_access_until_the_review_that_read_it_ends(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_SETTINGS, {})
    _team(database, "held", "held", ("held",))
    with psycopg.connect(database) as db:
        db.execute(
            """INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_agent_ids, updated_at)
               VALUES ('held', 'held', '{held}', now())"""
        )
        db.execute("""UPDATE "LiteLLM_TeamTable" SET access_group_ids = '{held}' WHERE team_id = 'held'""")
        db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, agent_access_groups,
                   created_by, updated_by) VALUES ('held', 'held', '{}', '{held}', 'alice', 'alice')"""
        )

    async def changeable() -> tuple[bool, ...]:
        return tuple([await asyncio.to_thread(_can_be_changed, database, row) for row in _ROWS_A_REVIEW_READS])

    async with connected_proxy_prisma(database) as client:
        access: Final = await _access(client, "held", "alice", "held", creating=False)
        assert isinstance(access, TeamAccess)

        async def review(tx: PrismaTransaction) -> tuple[TeamAccess | Refused, tuple[bool, ...]]:
            current: Final = await team_grant.access_at_review(tx, access.team, "alice", "held", creating=False)
            return current, await changeable()

        assert await transaction(client, review) == (access, (False,) * 4)
        assert await changeable() == (True,) * 4
