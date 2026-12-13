import uuid
from typing import Final

import pytest
from pydantic import JsonValue, TypeAdapter

from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.change_requests.agent_config import agent_config
from litellm.types.agents import AgentConfig, AgentResponse
from tests.integration._support.client import Gateway, string_value
from tests.integration._support.prisma_clients import connected_proxy_prisma

AGENTS: Final = TypeAdapter(list[dict[str, JsonValue]])


def test_agent_list_and_detail_omit_the_database_version(gateway: Gateway) -> None:
    name: Final = f"demo-agent-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        created: Final = gateway.post(
            "/v1/agents",
            {"agent_name": name, "agent_card_params": {"name": name, "url": "https://example.org"}},
        )
        agent_id: Final = string_value(created["agent_id"])
        path: Final = f"/v1/agents/{agent_id}"
        scenario.cleanups.callback(gateway.request, "DELETE", path)
        assert gateway.rows('SELECT agent_name FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,)) == [
            {"agent_name": name}
        ]

        detail: Final = gateway.get(path)
        assert detail["agent_id"] == agent_id
        assert "version" not in detail

        listed: Final = gateway.request("GET", "/v1/agents")
        assert listed.status_code == 200, listed.text
        agents: Final = AGENTS.validate_json(listed.content)
        (item,) = (agent for agent in agents if agent["agent_id"] == agent_id)
        assert item["agent_name"] == detail["agent_name"] == name
        assert "version" not in item


@pytest.mark.asyncio
async def test_replaying_an_http_created_agent_keeps_the_generated_interfaces(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        created: Final = gateway.post(
            "/v1/agents",
            {
                "agent_name": f"snapshot-{uuid.uuid4().hex}",
                "agent_card_params": {"name": "Support", "url": "https://example.org", "protocolVersion": "1.0"},
            },
        )
        agent_id: Final = string_value(created["agent_id"])
        scenario.cleanups.callback(gateway.request, "DELETE", f"/v1/agents/{agent_id}")
        snapshot: Final = agent_config(AgentResponse.model_validate(created))
        card: Final = snapshot["agent_card_params"]
        assert isinstance(card, dict) and card["supportedInterfaces"]
        replay: Final = TypeAdapter(AgentConfig).validate_python(snapshot, extra="allow")
        assert replay == snapshot
        async with connected_proxy_prisma(gateway.database_url) as client:
            updated: Final = await AgentRegistry().update_agent_in_db(agent_id, replay, client, updated_by="admin")
        assert agent_config(updated) == snapshot
