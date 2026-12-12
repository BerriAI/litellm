import os
import uuid
from typing import Final, cast

import pytest
from integration._support.database import write_rows

from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.change_requests.agent_config import agent_config
from litellm.types.agents import AgentConfig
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
            replay: Final = cast("AgentConfig", snapshot)  # cast-ok: exercise the stored JSON without trimming it
            updated: Final = await registry.update_agent_in_db(created.agent_id, replay, client, updated_by="admin")
            assert updated.object_permission == created.object_permission
            assert agent_config(updated) == snapshot
        finally:
            write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,))
            write_rows(
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (created.object_permission["object_permission_id"],),
            )
