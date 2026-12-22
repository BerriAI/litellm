from __future__ import annotations

from collections.abc import Iterator
from datetime import timezone
from typing import Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints import team_grant
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.team_grant import MEMBERSHIP_REQUIRED, TeamAccess, TeamIdentity
from litellm.proxy.utils import PrismaClient
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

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
async def test_the_team_read_returns_its_creation_time_and_refuses_what_it_cannot_read(database: str) -> None:
    _team(database, "identified", None)
    _team(database, "blocked", None)
    _team(database, "garbled", None)
    with psycopg.connect(database) as db:
        db.execute('UPDATE "LiteLLM_TeamTable" SET blocked = true WHERE team_id = %s', ("blocked",))
        db.execute(
            'UPDATE "LiteLLM_TeamTable" SET members_with_roles = %s WHERE team_id = %s', ('"not a list"', "garbled")
        )
        row: Final = db.execute(
            'SELECT created_at FROM "LiteLLM_TeamTable" WHERE team_id = %s', ("identified",)
        ).fetchone()
    assert row is not None
    async with connected_proxy_prisma(database) as client:
        access: Final = await _access(client, "identified", "alice", "any", creating=True)
        assert isinstance(access, TeamAccess)
        assert access.team == TeamIdentity("identified", row[0].replace(tzinfo=timezone.utc))
        assert await _access(client, "blocked", "alice", "any", creating=True) == MEMBERSHIP_REQUIRED
        garbled: Final = await _access(client, "garbled", "alice", "any", creating=True)
        assert isinstance(garbled, Refused) and garbled.code == "membership_unavailable"
