import asyncio
import os
import uuid
from collections.abc import Sequence
from typing import Final

import psycopg
import pytest
from fastapi import HTTPException
from integration._support.client import eventually
from integration._support.database import read_rows, write_rows

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.management_endpoints.access_group_endpoints import create_access_group, delete_access_group
from litellm.types.access_group import AccessGroupCreateRequest
from litellm.types.agents import AgentCard, AgentConfig
from tests.integration._support.prisma_clients import connected_proxy_prisma

CARD: Final[AgentCard] = {"name": "Agent", "url": "https://upstream.example/a2a", "protocolVersion": "1.0"}


def _agent(name: str) -> AgentConfig:
    return AgentConfig(agent_name=name, agent_card_params=CARD, litellm_params={"model": "a2a/upstream"})


def _versions(agent_id: str) -> Sequence[tuple[object, ...]]:
    rows: Final = read_rows(
        "SELECT version, made_from, status, created_by, decided_by, config->>'agent_name' AS name, "
        "config->'tpm_limit' AS tpm_limit, config IS NULL AS deleted FROM "
        '"LiteLLM_ResourceVersion" '
        "WHERE resource_type = 'agent' AND resource_id = %s ORDER BY version",
        (agent_id,),
    )
    return [
        (
            row["version"],
            row["made_from"],
            row["status"],
            row["created_by"],
            row["decided_by"],
            None if row["deleted"] else (row["name"], row["tpm_limit"]),
        )
        for row in rows
    ]


def _make_legacy(agent_id: str) -> None:
    write_rows(
        'UPDATE "LiteLLM_AgentsTable" SET version = 0, updated_by = %s WHERE agent_id = %s', ("legacy-admin", agent_id)
    )
    write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))


def _live_version(agent_id: str) -> object:
    return read_rows('SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))[0]["version"]


@pytest.mark.asyncio
async def test_every_agent_write_records_the_next_deployed_version() -> None:
    name: Final = f"agent-versions-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        await registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="ben")
        await registry.update_agent_in_db(created.agent_id, _agent(f"{name}-v3"), client, updated_by="cy")
        live_before_delete: Final = _live_version(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
    assert live_before_delete == 3
    assert _versions(created.agent_id) == [
        (1, 0, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "ben", "ben", (name, 7)),
        (3, 2, "deployed", "cy", "cy", (f"{name}-v3", 7)),
        (4, 3, "deployed", "dee", "dee", None),
    ]


async def _until_a_query_waits_on(writer_pid: int) -> None:
    await asyncio.to_thread(
        eventually,
        lambda: read_rows(
            "SELECT count(*) AS n FROM pg_stat_activity WHERE %s::integer = ANY(pg_blocking_pids(pid))",
            (str(writer_pid),),
        ),
        lambda waiting: bool(waiting[0]["n"]),
    )


@pytest.mark.asyncio
async def test_a_delete_that_waits_on_a_concurrent_write_records_the_version_after_it() -> None:
    name: Final = f"agent-delete-race-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute(
                'UPDATE "LiteLLM_AgentsTable" SET version = 2, tpm_limit = 7, updated_by = %s WHERE agent_id = %s',
                ("ben", created.agent_id),
            )
            writer.execute(
                'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, made_from, version, status, '
                "created_by, decided_by, decided_at) VALUES (%s, 'agent', %s, 1, 2, 'deployed', 'ben', 'ben', now())",
                (str(uuid.uuid4()), created.agent_id),
            )
            delete: Final = asyncio.create_task(
                registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
        await delete
    assert [row[:5] for row in _versions(created.agent_id)] == [
        (1, 0, "deployed", "ana", "ana"),
        (2, 1, "deployed", "ben", "ben"),
        (3, 2, "deployed", "dee", "dee"),
    ]


@pytest.mark.asyncio
async def test_an_agent_from_before_versions_gets_version_0_once_from_its_first_write() -> None:
    name: Final = f"agent-legacy-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db({**_agent(name), "tpm_limit": 5}, client, created_by="ana")
        _make_legacy(created.agent_id)
        await asyncio.gather(
            registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 6}, client, updated_by="ben"),
            registry.patch_agent_in_db(created.agent_id, {"rpm_limit": 9}, client, updated_by="cy"),
        )
        live: Final = _live_version(created.agent_id)
        versions: Final = _versions(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    assert live == 2
    baseline: Final = versions[0]
    assert baseline == (0, 0, "deployed", "legacy-admin", "legacy-admin", (name, 5))
    assert [row[0] for row in versions] == [0, 1, 2]


@pytest.mark.asyncio
async def test_deleting_an_agent_from_before_versions_records_version_0_then_the_delete() -> None:
    name: Final = f"agent-legacy-delete-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        _make_legacy(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
    assert _versions(created.agent_id) == [
        (0, 0, "deployed", "legacy-admin", "legacy-admin", (name, None)),
        (1, 0, "deployed", "dee", "dee", None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=("versioned", "from-before-versions"))
async def test_deleting_an_access_group_records_a_version_for_each_agent_it_detaches(
    monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    name: Final = f"agent-group-{uuid.uuid4().hex}"
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        group: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=name), actor)
        created: Final = await registry.add_agent_to_db(
            {**_agent(name), "access_group_ids": [group.access_group_id]}, client, created_by="ana"
        )
        if legacy:
            _make_legacy(created.agent_id)
        await delete_access_group(group.access_group_id, actor)
        stored: Final = read_rows(
            "SELECT version, config->'access_group_ids' AS groups FROM \"LiteLLM_ResourceVersion\" "
            "WHERE resource_id = %s ORDER BY version",
            (created.agent_id,),
        )
        live: Final = _live_version(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    first: Final = 0 if legacy else 1
    assert live == first + 1
    assert [(row["version"], row["groups"]) for row in stored] == [
        (first, [group.access_group_id]),
        (first + 1, []),
    ]


@pytest.mark.asyncio
async def test_a_version_that_cannot_be_recorded_rolls_the_agent_write_back() -> None:
    name: Final = f"agent-rollback-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        write_rows(
            'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, made_from, version, status, '
            "created_by, decided_by, decided_at) VALUES (%s, 'agent', %s, 1, 2, 'deployed', 'x', 'x', now())",
            (str(uuid.uuid4()), created.agent_id),
        )
        with pytest.raises(HTTPException):
            await registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="ben")
        live: Final = read_rows(
            'SELECT version, tpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,)
        )
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = 2', (created.agent_id,))
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    assert live == [{"version": 1, "tpm_limit": None}]
