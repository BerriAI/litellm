import hashlib
import json
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import litellm
from litellm.chat.stores import InMemoryChatStore
from litellm.proxy import chat_endpoints, proxy_server
from litellm.proxy._types import UI_TEAM_ID, UserAPIKeyAuth
from litellm.types.agents import AgentResponse


def test_chat_owner_fingerprints_opaque_credentials() -> None:
    credential = "opaque custom auth credential"
    auth = UserAPIKeyAuth(api_key=credential, user_id="member", team_id="sales")

    assert json.loads(chat_endpoints._principal(auth)) == [
        "key",
        hashlib.sha256(credential.encode()).hexdigest(),
        "member",
        "sales",
    ]


@pytest.mark.parametrize("other_claims", [{"iss": "issuer", "sub": "other"}, {"iss": "other", "sub": "member"}])
def test_mapped_jwt_cannot_read_conversations_of_another_subject_or_issuer(monkeypatch, other_claims) -> None:
    auth = UserAPIKeyAuth(
        user_id="member", team_id=UI_TEAM_ID, api_key="mapped", jwt_claims={"iss": "issuer", "sub": "member"}
    )
    auth.via_virtual_key = True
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
        created = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        assert created.status_code == 201, created.text
        chat_url = f"/conversations/{created.json()['id']}"
        assert client.get(chat_url).status_code == 200
        auth.jwt_claims = other_claims
        assert client.get(chat_url).status_code == 404
        assert client.get("/conversations").json() == {"items": [], "next_cursor": None}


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
