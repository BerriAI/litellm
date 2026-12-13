import os
import uuid
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, agents_table
from litellm.proxy.change_requests.agent_config import NEW_AGENT_CONFIG, agent_config, apply_change
from litellm.types.agents import AgentConfig, AgentResponse
from tests.integration._support.database import write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest.mark.asyncio
async def test_the_agent_writer_accepts_a_snapshot_with_model_permissions() -> None:
    registry: Final = AgentRegistry()
    agent: Final = AgentConfig(
        agent_name=f"snapshot-{uuid.uuid4().hex}",
        agent_card_params={"name": "Support", "url": "https://upstream.example/a2a", "protocolVersion": "1.0"},
        litellm_params={"model": "a2a/upstream"},
        object_permission={"models": ["gpt-a"]},
    )
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="admin")
        assert created.object_permission is not None
        try:
            snapshot: Final = agent_config(created)
            permission: Final = snapshot["object_permission"]
            assert isinstance(permission, dict) and permission.get("models") == ["gpt-a"]
            replay: Final = TypeAdapter(AgentConfig).validate_python(snapshot, extra="allow")
            assert replay == snapshot
            updated: Final = await registry.update_agent_in_db(created.agent_id, replay, client, updated_by="admin")
            assert updated.object_permission == created.object_permission
            assert agent_config(updated) == snapshot
        finally:
            write_rows(
                """DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_type = 'agent' AND resource_id = %s""",
                (created.agent_id,),
            )
            write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,))
            write_rows(
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (created.object_permission["object_permission_id"],),
            )


@pytest.mark.asyncio
async def test_replaying_an_agent_with_null_headers_and_params_preserves_its_snapshot() -> None:
    registry: Final = AgentRegistry()
    agent: Final = AgentConfig(agent_name=f"snapshot-{uuid.uuid4().hex}", agent_card_params={})
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="admin")
        try:
            assert agent_config(created) == apply_change(NEW_AGENT_CONFIG, {"agent_name": agent["agent_name"]})
            write_rows(
                'UPDATE "LiteLLM_AgentsTable" SET static_headers = NULL, extra_headers = NULL, '
                "litellm_params = NULL WHERE agent_id = %s",
                (created.agent_id,),
            )
            row: Final = await agents_table(client).find_unique(where={"agent_id": created.agent_id})
            assert row is not None
            snapshot: Final = agent_config(AgentResponse.model_validate(row.model_dump()))
            replay: Final = TypeAdapter(AgentConfig).validate_python(snapshot, extra="allow")
            assert replay == snapshot
            updated: Final = await registry.update_agent_in_db(created.agent_id, replay, client, updated_by="admin")
            assert agent_config(updated) == snapshot
            assert (snapshot["static_headers"], snapshot["extra_headers"], snapshot["litellm_params"]) == ({}, [], {})
        finally:
            write_rows(
                """DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_type = 'agent' AND resource_id = %s""",
                (created.agent_id,),
            )
            write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,))
