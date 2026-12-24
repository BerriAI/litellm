from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import timezone
from functools import partial
from itertools import product
from typing import Final

import psycopg
import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_versions import stored_agents
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.team_grant import (
    MEMBERSHIP_REQUIRED,
    TeamIdentity,
    access_at_review,
    access_of_author,
    editable,
)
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


def _code(answer: TeamIdentity | Refused) -> str | None:
    return answer.code if isinstance(answer, Refused) else None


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
    cases: Final = tuple(product(keys, (open_team, naming_team, grouped_team), (plain, managed, disabled)))
    async with _proxy(database, monkeypatch) as client:

        async def outcome(name: str, team: str, agent: str) -> tuple[bool, bool]:
            answer: Final = await access_of_author(client, keys[name](team), team, agent, creating=False)
            return isinstance(answer, TeamIdentity), await AgentRequestHandler.is_agent_allowed(agent, keys[name](team))

        outcomes: Final = {case: await outcome(*case) for case in cases}
    allowed: Final = {case for case, (proposes, _) in outcomes.items() if proposes}
    not_callable: Final = {case for case, (proposes, calls) in outcomes.items() if proposes and not calls}
    open_rows: Final = {("unrestricted", open_team, plain), ("names_plain", open_team, plain)}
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
            assert _code(await answer(unreadable)) == "membership_unavailable", unreadable


def _live_key(database: str, token: str, team: str, agent: str) -> UserAPIKeyAuth:
    with psycopg.connect(database) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, %s)',
            (token, [agent]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_VerificationToken" (token, user_id, team_id, object_permission_id) '
            "VALUES (%s, 'alice', %s, %s)",
            (token, team, token),
        )
    return _key(team, agent).model_copy(update={"api_key": token, "token": token, "object_permission_id": token})


@pytest.mark.asyncio
async def test_a_managed_agent_needs_a_grant_the_key_still_has(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {})
    _agent(database, "guarded", managed=True)
    _team(database, "guarding", "guarded")
    revoked: Final = _live_key(database, "1" * 64, "guarding", "guarded")
    deleted: Final = _live_key(database, "2" * 64, "guarding", "guarded")
    async with _proxy(database, monkeypatch) as client:

        async def answer(auth: UserAPIKeyAuth) -> TeamIdentity | Refused:
            return await access_of_author(client, auth, "guarding", "guarded", creating=False)

        assert isinstance(await answer(revoked), TeamIdentity)
        assert isinstance(await answer(deleted), TeamIdentity)
        with psycopg.connect(database) as db:
            db.execute(
                """UPDATE "LiteLLM_ObjectPermissionTable" SET agents = '{another}' WHERE object_permission_id = %s""",
                ("1" * 64,),
            )
            db.execute('DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s', ("2" * 64,))
        assert [_code(await answer(auth)) for auth in (revoked, deleted)] == ["agent_not_allowed"] * 2


@pytest.mark.parametrize("session_token", [False, True], ids=["stored_key", "session_token"])
@pytest.mark.asyncio
async def test_a_dashboard_login_is_judged_by_the_team_it_picks(
    database: str, monkeypatch: pytest.MonkeyPatch, session_token: bool
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {})
    named, direct, rules_free, naming = (
        f"{kind}-{session_token}" for kind in ("named", "direct", "rules-free", "names-it")
    )
    token: Final = ("4" if session_token else "3") * 64
    _agent(database, named, managed=True)
    _agent(database, direct, managed=True)
    _team(database, rules_free)
    _team(database, naming, named)
    with psycopg.connect(database) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, %s)',
            (token, [direct]),
        )
        db.execute(
            """INSERT INTO "LiteLLM_UserTable" (user_id, teams, object_permission_id) VALUES ('alice', %s, %s)
               ON CONFLICT (user_id) DO UPDATE
               SET teams = excluded.teams, object_permission_id = excluded.object_permission_id""",
            ([rules_free, naming], token),
        )
        db.execute(
            """INSERT INTO "LiteLLM_VerificationToken" (token, user_id, team_id)
               VALUES (%s, 'alice', 'litellm-dashboard')""",
            (token,),
        )
    login: Final = UserAPIKeyAuth(
        user_id="alice", team_id="litellm-dashboard", api_key=token, token=token, is_session_token=session_token
    )
    async with _proxy(database, monkeypatch) as client:
        allowed: Final = [
            case
            for case in product((rules_free, naming), (named, direct))
            if isinstance(await access_of_author(client, login, *case, creating=False), TeamIdentity)
        ]
    assert allowed == [(naming, named)]


@pytest.mark.parametrize("default_deny", [False, True])
@pytest.mark.asyncio
async def test_an_approval_and_a_proposal_agree_on_a_managed_agent(
    database: str, monkeypatch: pytest.MonkeyPatch, default_deny: bool
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"agent_access_default_deny": default_deny})
    states: Final = ("enabled", "disabled", "unbound", "inactive")
    agents: Final = {state: f"agreed-{state}-{default_deny}" for state in states}
    for agent in agents.values():
        _agent(database, agent, managed=True)
    teams: Final = {grant: f"agreed-{grant}-{default_deny}" for grant in ("named", "unnamed", "unruled")}
    _team(database, teams["named"], *agents.values())
    _team(database, teams["unnamed"], "another")
    _team(database, teams["unruled"])
    keys: Final = {
        (team, held): f"{default_deny:d}{index}".ljust(64, "0")
        for index, (team, held) in enumerate(product(teams.values(), (False, True)))
    }
    with psycopg.connect(database) as db:
        db.execute('UPDATE "LiteLLM_AgentsTable" SET enabled = false WHERE agent_id = %s', (agents["disabled"],))
        db.execute('DELETE FROM "LiteLLM_AgentIdentity" WHERE agent_id = %s', (agents["unbound"],))
        db.execute('UPDATE "LiteLLM_AgentIdentity" SET active = false WHERE agent_id = %s', (agents["inactive"],))
        for (team, held), token in keys.items():
            if held:
                db.execute(
                    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, %s)',
                    (token, list(agents.values())),
                )
            db.execute(
                'INSERT INTO "LiteLLM_VerificationToken" (token, user_id, team_id, object_permission_id) '
                "VALUES (%s, 'alice', %s, %s)",
                (token, team, token if held else None),
            )
        created: Final = dict(db.execute('SELECT team_id, created_at FROM "LiteLLM_TeamTable"').fetchall())
    cases: Final = tuple(product(teams, agents, (False, True)))
    async with _proxy(database, monkeypatch) as client:

        def key(grant: str, held: bool) -> UserAPIKeyAuth:
            token: Final = keys[teams[grant], held]
            return _key(teams[grant], *(agents.values() if held else ())).model_copy(
                update={"api_key": token, "token": token, "object_permission_id": token if held else None}
            )

        async def outcome(grant: str, state: str, held: bool) -> tuple[bool, bool]:
            team: Final = teams[grant]
            auth: Final = key(grant, held)
            proposal: Final = await access_of_author(client, auth, team, agents[state], creating=False)
            identity: Final = TeamIdentity(team, created[team].replace(tzinfo=timezone.utc))
            approval: Final = await access_at_review(client, identity, "alice", agents[state], creating=False)
            return isinstance(proposal, TeamIdentity), approval is None

        outcomes: Final = {case: await outcome(*case) for case in cases}
        lists: Final = {
            (grant, held): await editable(client, key(grant, held), teams[grant], partial(stored_agents, client))
            for grant, held in product(teams, (False, True))
        }
    ids: Final = {
        key: frozenset(agent.agent_id for agent in found)
        for key, found in lists.items()
        if not isinstance(found, Refused)
    }
    assert ids.keys() == lists.keys(), lists
    listed: Final = {(grant, state, held) for grant, state, held in cases if agents[state] in ids[grant, held]}
    proposing: Final = {case for case, (proposes, _) in outcomes.items() if proposes}
    approving: Final = {case for case, (_, approves) in outcomes.items() if approves}
    assert listed == proposing == approving == {("named", "enabled", False), ("named", "enabled", True)}
