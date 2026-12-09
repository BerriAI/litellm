from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import litellm
from litellm.chat.stores import InMemoryChatStore
from litellm.proxy import chat_endpoints, proxy_server
from litellm.proxy._types import UI_TEAM_ID, UserAPIKeyAuth
from litellm.types.agents import AgentResponse


def test_team_key_cannot_read_dashboard_or_other_team_conversations(monkeypatch) -> None:
    auth = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    store = InMemoryChatStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(chat_endpoints.AgentRequestHandler, "is_agent_allowed", AsyncMock(return_value=True))
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router)

    with TestClient(app) as client:
        personal = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        auth = UserAPIKeyAuth(user_id="member", team_id="sales", api_key="sales")
        team = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        auth = UserAPIKeyAuth(user_id="member", team_id="support", api_key="support")
        assert client.get(f"/conversations/{personal.json()['id']}").status_code == 404
        assert client.get(f"/conversations/{team.json()['id']}").status_code == 404


def test_a2a_turn_requires_native_stream_route_permission_even_with_agent_access(monkeypatch) -> None:
    auth = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    store = InMemoryChatStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(chat_endpoints.AgentRequestHandler, "is_agent_allowed", AsyncMock(return_value=True))
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    invoke = AsyncMock()
    monkeypatch.setattr(chat_endpoints, "invoke_agent_a2a", invoke)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router, prefix=chat_endpoints.CHAT_PREFIX)

    with TestClient(app) as client:
        prefix = chat_endpoints.CHAT_PREFIX
        chat_id = client.post(f"{prefix}/conversations", json={"a2a_agent_id": "renewal"}).json()["id"]
        auth.allowed_routes = [f"{prefix}/vercel-ai/chat"]
        response = client.post(
            f"{prefix}/vercel-ai/chat",
            json={"id": chat_id, "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]}},
        )

    assert response.status_code == 403, response.text
    invoke.assert_not_awaited()


def test_agent_model_grant_is_checked_for_saved_default(monkeypatch) -> None:
    auth = UserAPIKeyAuth(api_key="agent")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(model_list=[{"model_name": "saved", "litellm_params": {"model": "openai/gpt-4o"}}]),
    )
    store = InMemoryChatStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    completion = AsyncMock()
    monkeypatch.setattr(proxy_server, "chat_completion", completion)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router)

    with TestClient(app) as client:
        created = client.post("/conversations", json={"default_model": "saved"})
        assert created.is_success, created.text
        auth.managed_agent_policy = AgentResponse(agent_id="agent", agent_name="Agent", agent_card_params={})
        response = client.post(
            "/vercel-ai/chat",
            json={
                "id": created.json()["id"],
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )

    assert response.status_code == 403, response.text
    assert response.json() == {"detail": "This agent has no model grants"}
    completion.assert_not_awaited()
