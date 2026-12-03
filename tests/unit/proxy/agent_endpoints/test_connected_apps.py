import pytest
from pydantic import ValidationError

from litellm.proxy.agent_endpoints.connected_apps import ConnectedSend, connected_agent_card, connected_agent_entry
from litellm.types.agents import AgentResponse


@pytest.mark.parametrize(
    "override",
    [{"contextId": "another-user"}, {"taskId": "existing-task"}, {"metadata": {"api_key": "caller-key"}}],
)
def test_connected_send_rejects_caller_identity_routing_and_continuations(override):
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/send",
        "params": {
            "message": {
                "kind": "message",
                "role": "user",
                "messageId": "id",
                "parts": [{"kind": "text", "text": "Hello"}],
                **override,
            }
        },
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ConnectedSend.model_validate(payload)


def test_connected_agent_projection_omits_backend_settings(monkeypatch):
    monkeypatch.setenv("PROXY_BASE_URL", "https://localhost:45443")
    agent = AgentResponse(
        agent_id="id",
        agent_name="internal-name",
        agent_card_params={
            "name": "Chat",
            "description": "Replies",
            "version": "2",
            "url": "https://backend.example",
            "capabilities": {"streaming": True},
            "skills": [{"id": "chat", "name": "Chat", "description": "Replies", "tags": [], "security": [{}]}],
        },
        litellm_params={"api_key": "server-only"},
    )
    skills = [{"id": "chat", "name": "Chat", "description": "Replies", "tags": []}]
    capabilities = {"streaming": False, "pushNotifications": False, "stateTransitionHistory": False}
    assert connected_agent_entry(agent) == {
        "agent_id": "id",
        "name": "Chat",
        "description": "Replies",
        "card_url": "/a2a/id/.well-known/agent-card.json",
        "capabilities": capabilities,
        "skills": skills,
    }
    assert connected_agent_card(agent) == {
        "protocolVersion": "0.3.0",
        "name": "Chat",
        "description": "Replies",
        "url": "https://localhost:45443/a2a/id",
        "version": "2",
        "capabilities": capabilities,
        "skills": skills,
        "defaultInputModes": [],
        "defaultOutputModes": [],
        "preferredTransport": "JSONRPC",
    }
