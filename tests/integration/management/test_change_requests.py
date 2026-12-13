import uuid
from typing import Final

from pydantic import JsonValue, TypeAdapter

from tests.integration._support.client import Gateway, string_value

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
