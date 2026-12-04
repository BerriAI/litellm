import json
import os
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Final

import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from pydantic import TypeAdapter

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry as AGENT_REGISTRY
from litellm.proxy.agent_endpoints.endpoints import create_agent, get_agent_by_id, patch_agent, update_agent
from litellm.proxy.management_helpers import mcp_auth_profile_grant_writes
from litellm.types.agents import AgentConfig, PatchAgentRequest
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_database

_LOOP: Final = "module"
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_PROFILES: Final = json.dumps(
    [{"id": "Reader", "auth_type": "bearer_token"}, {"id": "Writer", "auth_type": "bearer_token"}]
)
_READER: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "READER"}}


@pytest.fixture(scope="module")
def agent_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url, autocommit=True) as db:
            db.execute(
                'INSERT INTO "LiteLLM_MCPServerTable" (server_id, additional_auth) VALUES (%s, %s::jsonb)',
                ("tickets", _PROFILES),
            )
            db.execute('INSERT INTO "LiteLLM_MCPServerTable" (server_id) VALUES (%s)', ("wiki",))
        yield url


@pytest_asyncio.fixture(loop_scope=_LOOP)
async def proxy(agent_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    monkeypatch.setenv("DATABASE_URL", agent_database)
    with psycopg.connect(agent_database, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_AgentsTable"')
        db.execute('DELETE FROM "LiteLLM_ObjectPermissionTable"')
    async with connected_proxy_database(agent_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        yield agent_database


def _request(path: str = "/v1/agents") -> Request:
    return Request({"type": "http", "method": "POST", "path": path, "headers": [], "server": ("test", 80)})


def _count(url: str, table: str) -> int:
    with psycopg.connect(url) as db:
        row = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()
    return 0 if row is None else int(row[0])


def _stored(url: str, agent_name: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_auth_profiles, p.mcp_servers FROM "LiteLLM_AgentsTable" a '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE a.agent_name = %s',
            (agent_name,),
        ).fetchone()


_AGENT: Final = TypeAdapter(AgentConfig)
_PATCH: Final = TypeAdapter(PatchAgentRequest)


def _patch(**fields: object) -> PatchAgentRequest:
    return _PATCH.validate_python(fields)


def _agent(name: str, **fields: object) -> AgentConfig:
    return _AGENT.validate_python({"agent_name": name, "litellm_params": {"make_public": False}, **fields})


async def _create(name: str, **fields: object) -> str:
    created: Final = await create_agent(_agent(name, **fields), _request(), _ADMIN)
    return created.agent_id


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_agent_is_created_with_its_canonical_grants_and_shows_them(proxy: str) -> None:
    created: Final = await create_agent(_agent("a1", object_permission=_READER), _request(), _ADMIN)

    assert _stored(proxy, "a1") == ({"tickets": "Reader"}, ["tickets"])
    assert created.object_permission is not None
    assert created.object_permission["mcp_auth_profiles"] == {"tickets": "Reader"}


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_grant_creates_neither_the_agent_nor_its_permission(proxy: str) -> None:
    with pytest.raises(HTTPException) as refused:
        await create_agent(
            _agent("a2", object_permission={"mcp_servers": ["wiki"], "mcp_auth_profiles": {"tickets": "Reader"}}),
            _request(),
            _ADMIN,
        )

    assert refused.value.status_code == 400
    assert (_count(proxy, "LiteLLM_AgentsTable"), _count(proxy, "LiteLLM_ObjectPermissionTable")) == (0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_patch_writes_grants_clears_them_and_keeps_them_when_omitted(proxy: str) -> None:
    agent_id: Final = await _create("a3", object_permission=_READER)

    await patch_agent(agent_id, _patch(object_permission={"mcp_servers": ["tickets", "wiki"]}), _request(), _ADMIN)
    kept: Final = _stored(proxy, "a3")
    await patch_agent(
        agent_id, _patch(object_permission={"mcp_auth_profiles": {"tickets": "writer"}}), _request(), _ADMIN
    )
    changed: Final = _stored(proxy, "a3")
    await patch_agent(agent_id, _patch(object_permission={"mcp_auth_profiles": {}}), _request(), _ADMIN)

    assert kept == ({"tickets": "Reader"}, ["tickets", "wiki"])
    assert changed == ({"tickets": "Writer"}, ["tickets", "wiki"])
    assert _stored(proxy, "a3") == (None, ["tickets", "wiki"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_put_with_a_card_writes_grants_in_the_same_transaction_as_the_agent(proxy: str) -> None:
    agent_id: Final = await _create("a4")

    await update_agent(
        agent_id,
        _agent(
            "a4-renamed",
            agent_card_params={"name": "card", "url": "http://localhost:9999/", "version": "1"},
            object_permission=_READER,
        ),
        _request(),
        _ADMIN,
    )

    assert _stored(proxy, "a4-renamed") == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_patch_changes_neither_the_grants_nor_the_agents_other_fields(proxy: str) -> None:
    agent_id: Final = await _create("a5", object_permission=_READER)

    with pytest.raises(HTTPException) as refused:
        await patch_agent(
            agent_id,
            _patch(agent_name="a5-renamed", object_permission={"mcp_auth_profiles": {"wiki": "Reader"}}),
            _request(),
            _ADMIN,
        )

    assert refused.value.status_code == 400
    assert _stored(proxy, "a5") == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_patch_waiting_on_a_held_server_answers_409_and_changes_nothing(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_id: Final = await _create("a6", object_permission=_READER)
    monkeypatch.setattr(mcp_auth_profile_grant_writes, "GRANT_LOCK_WAIT", timedelta(milliseconds=300))

    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises(HTTPException) as busy:
            await patch_agent(
                agent_id, _patch(object_permission={"mcp_auth_profiles": {"tickets": "Writer"}}), _request(), _ADMIN
            )

    assert busy.value.status_code == 409
    assert _stored(proxy, "a6") == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_agent_the_registry_reloads_keeps_its_grants(proxy: str) -> None:
    await _create("a7", object_permission=_READER)

    reloaded: Final = await AGENT_REGISTRY.get_all_agents_from_db(prisma_client=proxy_server.prisma_client)

    permissions: Final = [agent["object_permission"] for agent in reloaded if agent["agent_name"] == "a7"]
    assert isinstance(permissions[0], dict)
    assert permissions[0]["mcp_auth_profiles"] == {"tickets": "Reader"}


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_patch_that_leaves_the_grants_alone_still_shows_them_in_its_response_and_later_reads(
    proxy: str,
) -> None:
    agent_id: Final = await _create("a8", object_permission=_READER)

    patched: Final = await patch_agent(agent_id, _patch(litellm_params={"make_public": False}), _request(), _ADMIN)
    read: Final = await get_agent_by_id(agent_id=agent_id, request=_request(), user_api_key_dict=_ADMIN)

    assert patched.object_permission is not None and read.object_permission is not None
    assert patched.object_permission["mcp_auth_profiles"] == {"tickets": "Reader"}
    assert read.object_permission["mcp_auth_profiles"] == {"tickets": "Reader"}


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_write_response_never_shows_an_empty_grant_map(proxy: str) -> None:
    agent_id: Final = await _create("a9", object_permission=_READER)

    cleared: Final = await patch_agent(
        agent_id, _patch(object_permission={"mcp_auth_profiles": {}}), _request(), _ADMIN
    )
    put: Final = await update_agent(
        agent_id, _agent("a9", object_permission={"mcp_servers": ["tickets"]}), _request(), _ADMIN
    )

    assert cleared.object_permission is not None and put.object_permission is not None
    assert "mcp_auth_profiles" not in cleared.object_permission
    assert "mcp_auth_profiles" not in put.object_permission


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_narrowing_an_agent_permission_without_sending_grants_refuses_an_unreachable_stored_grant(
    proxy: str,
) -> None:
    created: Final = await create_agent(_agent("a10", object_permission=_READER), _request(), _ADMIN)
    agent_id: Final = created.agent_id

    with pytest.raises(HTTPException) as refused:
        await patch_agent(agent_id, PatchAgentRequest(object_permission={"mcp_servers": ["wiki"]}), _request(), _ADMIN)

    assert refused.value.status_code == 400
    assert "cannot reach: 'tickets'" in str(refused.value.detail)
    assert _stored(proxy, "a10") == ({"tickets": "Reader"}, ["tickets"])
