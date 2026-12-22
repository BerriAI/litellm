from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import timezone
from itertools import product
from typing import Final

import psycopg
import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.team_grant import MEMBERSHIP_REQUIRED, TeamIdentity, access_of_author
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    return _migrated_database


@asynccontextmanager
async def _proxy(database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    async with connected_proxy_prisma(database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        # The proxy reads teams through its second pool, opened the same way as at startup.
        opened: Final = await Database.open(client, database, None, writer_connections=2, reader_connections=0)
        try:
            yield client
        finally:
            await opened.aclose()


def _team(database: str, team: str, *agents: str, groups: tuple[str, ...] = ()) -> None:
    permission: Final = team if agents or groups else None
    with psycopg.connect(database) as db:
        if permission is not None:
            db.execute(
                """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, agent_access_groups)
                   VALUES (%s, %s, %s)""",
                (permission, list(agents), list(groups)),
            )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id, members_with_roles) VALUES (%s, %s, %s)',
            (team, permission, '[{"user_id": "alice", "role": "user"}]'),
        )


def _agent(database: str, agent: str, *, groups: tuple[str, ...] = (), managed: bool = False) -> None:
    with psycopg.connect(database) as db:
        db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, agent_access_groups,
                   identity_managed, created_by, updated_by) VALUES (%s, %s, '{}', %s, %s, 'alice', 'alice')""",
            (agent, agent, list(groups), managed),
        )
        if managed:
            db.execute(
                """INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision)
                   VALUES (%s, 'microsoft_entra', 'issuer', %s, 'client', 'one')""",
                (agent, agent),
            )


def _key(team: str, *agents: str, agent_id: str | None = None) -> UserAPIKeyAuth:
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="key", agents=list(agents))
    return UserAPIKeyAuth(
        user_id="alice",
        team_id=team,
        agent_id=agent_id,
        object_permission_id="key" if agents else None,
        object_permission=permission if agents else None,
    )


@pytest.mark.parametrize("default_deny", [False, True])
@pytest.mark.asyncio
async def test_a_proposal_is_allowed_only_where_the_call_is(
    database: str, monkeypatch: pytest.MonkeyPatch, default_deny: bool
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"agent_access_default_deny": default_deny})
    plain, managed, disabled, own = (f"{kind}-{default_deny}" for kind in ("plain", "managed", "disabled", "own"))
    open_team, naming_team, grouped_team = (f"{kind}-{default_deny}" for kind in ("open", "naming", "grouped"))
    _agent(database, plain, groups=(f"ops-{default_deny}",))
    _agent(database, managed, managed=True)
    _agent(database, disabled, managed=True)
    _agent(database, own)
    with psycopg.connect(database) as db:
        db.execute('UPDATE "LiteLLM_AgentsTable" SET enabled = false WHERE agent_id = %s', (disabled,))
    _team(database, open_team)
    _team(database, naming_team, managed, disabled)
    _team(database, grouped_team, groups=(f"ops-{default_deny}",))
    keys: Final = {
        "unrestricted": lambda team: _key(team),
        "names_managed": lambda team: _key(team, managed),
        "names_plain": lambda team: _key(team, plain),
        "agent_key": lambda team: _key(team, agent_id=own),
    }
    allowed: Final[set[tuple[str, str, str]]] = set()
    not_callable: Final[set[tuple[str, str, str]]] = set()
    async with _proxy(database, monkeypatch) as client:
        for (name, key), team, agent in product(
            keys.items(), (open_team, naming_team, grouped_team), (plain, managed, disabled)
        ):
            answer = await access_of_author(client, key(team), team, agent, creating=False)
            if isinstance(answer, TeamIdentity):
                allowed.add((name, team, agent))
                if not await AgentRequestHandler.is_agent_allowed(agent, key(team)):
                    not_callable.add((name, team, agent))
    open_rows: Final = {
        ("unrestricted", open_team, plain),
        ("names_managed", open_team, managed),
        ("names_plain", open_team, plain),
    }
    assert not_callable == set()
    assert allowed == (set() if default_deny else open_rows) | {
        ("unrestricted", naming_team, managed),
        ("names_managed", naming_team, managed),
        ("unrestricted", grouped_team, plain),
        ("names_plain", grouped_team, plain),
    }


@pytest.mark.asyncio
async def test_the_team_read_returns_its_creation_time_and_refuses_what_it_cannot_read(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for team in ("identified", "blocked", "garbled", "by_email", "dangling"):
        _team(database, team)
    with psycopg.connect(database) as db:
        db.execute('UPDATE "LiteLLM_TeamTable" SET blocked = true WHERE team_id = %s', ("blocked",))
        members: Final = 'UPDATE "LiteLLM_TeamTable" SET members_with_roles = %s WHERE team_id = %s'
        db.execute(members, ('"not a list"', "garbled"))
        db.execute(members, ('[{"user_email": "alice@example.com", "role": "user"}]', "by_email"))
        db.execute("SET session_replication_role = replica")
        db.execute('UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s', ("gone", "dangling"))
        row: Final = db.execute(
            'SELECT created_at FROM "LiteLLM_TeamTable" WHERE team_id = %s', ("identified",)
        ).fetchone()
    assert row is not None
    async with _proxy(database, monkeypatch) as client:

        async def answer(team: str) -> TeamIdentity | Refused:
            return await access_of_author(client, _key(team), team, "any", creating=False)

        assert await answer("identified") == TeamIdentity("identified", row[0].replace(tzinfo=timezone.utc))
        for refused in ("blocked", "by_email", "no such team"):
            assert await answer(refused) == MEMBERSHIP_REQUIRED, refused
        for unreadable in ("garbled", "dangling"):
            refusal = await answer(unreadable)
            assert isinstance(refusal, Refused) and refusal.code == "membership_unavailable", unreadable
