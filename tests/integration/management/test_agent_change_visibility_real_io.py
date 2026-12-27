"""An agent a member cannot see must answer a proposal exactly as an agent that does not exist."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from itertools import product
from typing import Final
from uuid import uuid4

import httpx2 as httpx
import psycopg
import pytest
from fastapi import FastAPI

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler, accessible_agents
from litellm.proxy.agent_endpoints.change_request_routes import router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

_STATES: Final = ("plain", "disabled", "managed", "managed_disabled", "managed_blocked", "absent")
_GRANTS: Final = ("none", "agent", "other", "group")
_KEY_GRANTS: Final = ("none", "agent", "other")
# (team grant, key grant) under which a caller's own grant still names an agent that no longer exists.
_DANGLING: Final = {
    False: {("none", "agent"), ("agent", "none"), ("agent", "agent")},
    True: {("agent", "none"), ("agent", "agent")},
}


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    switch_change_requests(monkeypatch, True)
    return _migrated_database


@asynccontextmanager
async def _proxy(database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    async with connected_proxy_prisma(database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        opened: Final = await Database.open(client, database, None, writer_connections=2, reader_connections=0)
        try:
            yield client
        finally:
            await opened.aclose()


def _seed_agent(db: psycopg.Connection[tuple[object, ...]], agent: str, state: str) -> None:
    if state == "absent":
        return
    managed: Final = state.startswith("managed")
    db.execute(
        """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, identity_managed, enabled,
               agent_access_groups, created_by, updated_by) VALUES (%s, %s, '{}', %s, %s, %s, 'alice', 'alice')""",
        (agent, agent, managed, state not in ("disabled", "managed_disabled"), [f"group-{agent}"]),
    )
    if managed:
        db.execute(
            """INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision, active)
               VALUES (%s, 'microsoft_entra', 'issuer', %s, %s, 'one', %s)""",
            (agent, agent, agent, state != "managed_blocked"),
        )


def _seed_team(db: psycopg.Connection[tuple[object, ...]], team: str, grant: str, agent: str) -> None:
    permission: Final = None if grant == "none" else team
    if permission is not None:
        db.execute(
            """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, agent_access_groups)
               VALUES (%s, %s, %s)""",
            (
                permission,
                [agent] if grant == "agent" else ["another"] if grant == "other" else [],
                [f"group-{agent}"] if grant == "group" else [],
            ),
        )
    db.execute(
        'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id, members_with_roles) VALUES (%s, %s, %s)',
        (team, permission, '[{"user_id": "alice", "role": "user"}]'),
    )


def _key(team: str, grant: str, agent: str) -> UserAPIKeyAuth:
    agents: Final = [] if grant == "none" else [agent] if grant == "agent" else ["another"]
    return UserAPIKeyAuth(
        user_id="alice",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=team,
        object_permission_id="key" if agents else None,
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="key", agents=agents) if agents else None,
    )


@pytest.mark.parametrize("default_deny", [False, True])
@pytest.mark.asyncio
async def test_a_hidden_agent_answers_as_one_that_does_not_exist(
    database: str, monkeypatch: pytest.MonkeyPatch, default_deny: bool
) -> None:
    monkeypatch.setattr(
        proxy_server, "general_settings", {"agent_access_default_deny": default_deny, "enable_change_requests": True}
    )
    combos: Final = tuple(
        (state, team_grant, key_grant, f"agent-{uuid4().hex}", f"team-{uuid4().hex}")
        for state, team_grant, key_grant in product(_STATES, _GRANTS, _KEY_GRANTS)
    )
    with psycopg.connect(database) as db:
        for state, team_grant, _, agent, team in combos:
            _seed_agent(db, agent, state)
            _seed_team(db, team, team_grant, agent)
    app: Final = FastAPI()
    app.include_router(router)
    caller: list[UserAPIKeyAuth] = []
    app.dependency_overrides[user_api_key_auth] = lambda: caller[-1]
    told_apart: Final[list[tuple[object, ...]]] = []
    dangling: Final[dict[tuple[str, str], tuple[int, bytes]]] = {}
    seen_but_denied_to_exist: Final[list[tuple[object, ...]]] = []
    async with _proxy(database, monkeypatch) as client:
        global_agent_registry.reset_agent_list()
        global_agent_registry.load_agents_from_db_and_config(
            agent_config=(), db_agents=await global_agent_registry.get_all_agents_from_db(client)
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as http:

            async def propose(team: str, agent: str) -> tuple[int, bytes]:
                body: Final = {
                    "resource_type": "agent",
                    "team_id": team,
                    "resource_id": agent,
                    "made_from": 0,
                    "change": {"agent_card_params": {"description": "new"}},
                }
                answer: Final = await http.post("/v1/change_requests", json=body)
                return answer.status_code, answer.content

            for state, team_grant, key_grant, agent, team in combos:
                auth = _key(team, key_grant, agent)
                caller.append(auth)
                mine, random = await propose(team, agent), await propose(team, str(uuid4()))
                listed = any(found.agent_id == agent for found in await accessible_agents(auth))
                visible = listed or (state != "absent" and await AgentRequestHandler.is_agent_allowed(agent, auth))
                combo = (state, team_grant, key_grant, mine, random)
                # A grant can name an agent that is gone. The caller is then told it is gone, as main's GET does.
                if state == "absent" and mine != random:
                    dangling[(team_grant, key_grant)] = mine
                elif not visible and mine != random:
                    told_apart.append(combo)
                if visible and mine[0] == 404:
                    seen_but_denied_to_exist.append(combo)
    assert told_apart == []
    assert dangling == dict.fromkeys(_DANGLING[default_deny], (404, b'{"detail":"Not Found"}'))
    assert seen_but_denied_to_exist == []
