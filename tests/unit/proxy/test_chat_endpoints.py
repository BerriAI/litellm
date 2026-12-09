import asyncio
import hashlib
import json
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

import litellm
from litellm.chat import Chat
from litellm.chat.stores import InMemoryChatStore
from litellm.proxy import chat_endpoints, proxy_server
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_UserTable, ProxyException, UserAPIKeyAuth
from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body


class GatewayTestStore(InMemoryChatStore):
    async def user_owner(self, user_id: str) -> str:
        return f"user:{user_id}"


@pytest.mark.asyncio
async def test_chat_owner_fingerprints_opaque_credentials() -> None:
    credential = "opaque custom auth credential"
    auth = UserAPIKeyAuth(api_key=credential, user_id="member", team_id="sales")

    assert json.loads(await chat_endpoints._principal(auth)) == [
        "key",
        hashlib.sha256(credential.encode()).hexdigest(),
        "member",
        "sales",
        None,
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
    store = GatewayTestStore()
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


@pytest.mark.parametrize("policy", ["key-denies", "proxy-denies", "admin-only", "allowed"])
def test_a2a_turn_requires_native_stream_route_permission_even_with_agent_access(monkeypatch, policy) -> None:
    auth = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(chat_endpoints, "get_user_object", AsyncMock(return_value=LiteLLM_UserTable(user_id="member")))
    store = GatewayTestStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(chat_endpoints.AgentRequestHandler, "is_agent_allowed", AsyncMock(return_value=True))
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    prepare = AsyncMock()

    async def invoke_after_preparation(*args, **kwargs):
        assert prepare.await_args.args[:2] == (auth, "renewal")
        return StreamingResponse(iter(("data: [DONE]\n\n",)))

    monkeypatch.setattr(chat_endpoints, "prepare_agent_invocation", prepare)
    invoke = AsyncMock(side_effect=invoke_after_preparation)
    monkeypatch.setattr(chat_endpoints, "invoke_agent_a2a", invoke)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router, prefix=chat_endpoints.CHAT_PREFIX)

    with TestClient(app) as client:
        prefix = chat_endpoints.CHAT_PREFIX
        chat_id = client.post(f"{prefix}/conversations", json={"a2a_agent_id": "renewal"}).json()["id"]
        auth.allowed_routes = [f"{prefix}/vercel-ai/chat"]
        if policy != "key-denies":
            auth.allowed_routes.append("/a2a/renewal/message/stream")
        if policy == "proxy-denies":
            monkeypatch.setattr(proxy_server, "general_settings", {"allowed_routes": [f"{prefix}/vercel-ai/chat"]})
        elif policy == "admin-only":
            monkeypatch.setattr(
                proxy_server, "general_settings", {"admin_only_routes": ["/a2a/renewal/message/stream"]}
            )
        response = client.post(
            f"{prefix}/vercel-ai/chat",
            json={
                "id": chat_id,
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )

    if policy == "allowed":
        assert response.status_code == 200, response.text
        invoke.assert_awaited_once()
    else:
        assert response.status_code == 403, response.text
        prepare.assert_not_awaited()
        invoke.assert_not_awaited()


def test_gateway_rejects_missing_model_before_dispatch_even_if_default_is_saved(monkeypatch) -> None:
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
        response = client.post(
            "/vercel-ai/chat",
            json={
                "id": created.json()["id"],
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )

    assert response.status_code == 422, response.text
    assert response.json() == {"detail": "Model-backed turns require a model"}
    completion.assert_not_awaited()


def test_gateway_dispatch_uses_the_admitted_model_and_billing_identity(monkeypatch) -> None:
    origin = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    billed = origin.model_copy(update={"team_id": "sales", "team_rpm_limit": 17})
    billed.bind_dashboard_session(origin, model="admitted")
    store = GatewayTestStore()
    saved = asyncio.run(Chat(store=store, default_model="saved").create_conversation(owner="user:member"))
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": "openai/gpt-4o"}} for name in ("saved", "admitted")
            ]
        ),
    )
    dispatched = []

    async def completion(request, _response, *, user_api_key_dict):
        dispatched.append((await read_request_body(request), user_api_key_dict))
        return StreamingResponse(iter(("data: [DONE]\n\n",)))

    async def authorize(request: Request) -> UserAPIKeyAuth:
        body = await request.json()
        if body.get("model") == "alias":
            safe_set_request_parsed_body(request, {"model": "admitted"})
            return billed
        return origin

    monkeypatch.setattr(proxy_server, "chat_completion", completion)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = authorize
    prefix = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        sent = client.post(
            f"{prefix}/vercel-ai/chat",
            json={
                "id": saved.id,
                "model": "alias",
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )

    assert sent.status_code == 200, sent.text
    [(payload, auth)] = dispatched
    assert payload["model"] == "admitted"
    assert auth is billed


def test_custom_auth_model_allowlist_applies_before_chat_dispatch(monkeypatch) -> None:
    auth = UserAPIKeyAuth(api_key="custom principal", models=["allowed"])
    auth.authenticated_by_custom_auth = True
    store = InMemoryChatStore()
    owner = asyncio.run(chat_endpoints._principal(auth))
    saved = asyncio.run(Chat(store=store, default_model="allowed").create_conversation(owner=owner))
    router = litellm.Router(
        model_list=[{"model_name": name, "litellm_params": {"model": "openai/gpt-4o"}} for name in ("allowed", "other")]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    completion = AsyncMock(return_value=StreamingResponse(iter(("data: [DONE]\n\n",))))
    monkeypatch.setattr(proxy_server, "chat_completion", completion)
    app = FastAPI()
    app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    prefix = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        body = {
            "id": saved.id,
            "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
        }
        rejected = client.post(f"{prefix}/vercel-ai/chat", json={**body, "model": "other"})
        assert rejected.status_code == 403, rejected.text
        completion.assert_not_awaited()
        accepted = client.post(f"{prefix}/vercel-ai/chat", json={**body, "model": "allowed"})
        assert accepted.status_code == 200, accepted.text
        completion.assert_awaited_once()
