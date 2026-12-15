import os
import uuid
from collections.abc import Mapping, Sequence
from typing import Final
from unittest.mock import AsyncMock, call

import pytest
from fastapi import HTTPException

from litellm.proxy.agent_endpoints import agent_registry
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.types.agents import AgentCard, AgentConfig
from tests.integration._support.database import read_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma

CARD: Final[AgentCard] = {"name": "Agent", "url": "https://upstream.example/a2a", "protocolVersion": "1.0"}


def _agent(name: str, model: str = "gpt-a") -> AgentConfig:
    return AgentConfig(
        agent_name=name,
        agent_card_params=CARD,
        litellm_params={"model": "a2a/upstream", "api_key": "stub-credential"},
        object_permission={"models": [model]},
    )


def _rows(agent_name: str) -> Sequence[Mapping[str, object]]:
    return read_rows(
        'SELECT a.agent_id, a.agent_name, a.tpm_limit, p.models FROM "LiteLLM_AgentsTable" a '
        'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE a.agent_name = %s',
        (agent_name,),
    )


def _published(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    published: Final = AsyncMock()
    monkeypatch.setattr(agent_registry, "publish_config_change_for_object_type", published)
    return published


@pytest.mark.asyncio
async def test_every_writer_commits_its_nested_rows_and_tells_the_other_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name: Final = f"agent-writes-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    published: Final = _published(monkeypatch)
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="admin")
        after_create: Final = _rows(name)
        await registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="admin")
        after_patch: Final = _rows(name)
        await registry.update_agent_in_db(
            created.agent_id, {**_agent(name), "object_permission": {"models": ["gpt-b"]}}, client, updated_by="admin"
        )
        after_put: Final = _rows(name)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
        published_by_writes: Final = tuple(published.await_args_list)
    assert after_create == [{"agent_id": created.agent_id, "agent_name": name, "tpm_limit": None, "models": ["gpt-a"]}]
    assert after_patch == [{"agent_id": created.agent_id, "agent_name": name, "tpm_limit": 7, "models": ["gpt-a"]}]
    assert after_put == [{"agent_id": created.agent_id, "agent_name": name, "tpm_limit": 7, "models": ["gpt-b"]}]
    assert _rows(name) == []
    assert published_by_writes == (call("litellm_agentstable"),) * 4


@pytest.mark.asyncio
async def test_a_taken_name_is_refused_with_409_and_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"agent-taken-{uuid.uuid4().hex}"
    other: Final = f"agent-other-{uuid.uuid4().hex}"
    taken: Final = _agent(name, model=name)
    permissions: Final = 'SELECT count(*) AS n FROM "LiteLLM_ObjectPermissionTable" WHERE %s = ANY(models)'
    registry: Final = AgentRegistry()
    published: Final = _published(monkeypatch)
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        first: Final = await registry.add_agent_to_db(taken, client, created_by="admin")
        second: Final = await registry.add_agent_to_db(_agent(other), client, created_by="admin")
        permissions_before: Final = read_rows(permissions, (name,))
        published_before: Final = published.await_count
        with pytest.raises(HTTPException) as on_create:
            await registry.add_agent_to_db(taken, client, created_by="admin")
        with pytest.raises(HTTPException) as on_patch:
            await registry.patch_agent_in_db(second.agent_id, {"agent_name": name}, client, updated_by="admin")
        permissions_after: Final = read_rows(permissions, (name,))
        published_by_refusals: Final = published.await_count - published_before
        names_after: Final = (_rows(name), _rows(other))
        for agent_id in (first.agent_id, second.agent_id):
            await registry.delete_agent_from_db(agent_id, client, deleted_by="admin")
    assert (on_create.value.status_code, on_patch.value.status_code) == (409, 409)
    assert permissions_after == permissions_before == [{"n": 1}]
    assert published_by_refusals == 0
    assert [row["agent_id"] for row in names_after[0]] == [first.agent_id]
    assert [row["agent_id"] for row in names_after[1]] == [second.agent_id]
