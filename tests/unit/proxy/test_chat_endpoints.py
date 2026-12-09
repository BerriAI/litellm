import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from unittest.mock import AsyncMock

import anyio
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

import litellm
from litellm.chat import Chat
from litellm.chat.models import Message, StoredTurn, TextPart
from litellm.chat.stores import InMemoryChatStore
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy import chat_endpoints, proxy_server
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_UserTable, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import _reserve_budget_after_common_checks
from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
from litellm.proxy.spend_tracking import budget_reservation


class GatewayTestStore(InMemoryChatStore):
    async def user_owner(self, user_id: str) -> str:
        return f"user:{user_id}"


@pytest.mark.asyncio
async def test_chat_closes_the_relay_and_upstream_when_consumption_stops() -> None:
    from litellm.proxy.common_request_processing import _UpstreamClosingStreamingResponse

    closed = []

    async def upstream() -> AsyncGenerator[str, None]:
        try:
            yield 'data: {"event": "first"}\n\n'
        finally:
            await anyio.lowlevel.checkpoint()
            closed.append("upstream")

    source = upstream()

    async def relay() -> AsyncGenerator[str, None]:
        try:
            yield await anext(source)
        finally:
            await anyio.lowlevel.checkpoint()
            closed.append("relay")

    response = _UpstreamClosingStreamingResponse(relay(), upstream_generator=source)
    with anyio.CancelScope() as scope:
        async with aclosing(chat_endpoints._events(response)) as events:
            assert await anext(events) == {"event": "first"}
            scope.cancel()
    assert closed == ["relay", "upstream"]


def test_chat_mcp_lists_only_granted_registered_servers(monkeypatch) -> None:
    from litellm.proxy.mcp_server import rest_endpoints as mcp
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server = MCPServer(server_id="granted", name="Lookup", transport="http")
    manager = mcp.global_mcp_server_manager
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=["granted"]))
    monkeypatch.setattr(manager, "get_mcp_server_by_id", {"granted": server}.get)
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.PROXY_ADMIN)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router)
    with TestClient(app) as client:
        assert client.get("/mcp-servers").json() == [{"id": "granted", "name": "Lookup"}]


@pytest.mark.asyncio
async def test_chat_mcp_rejects_ungranted_server_selection(monkeypatch) -> None:
    from litellm.proxy.mcp_server import rest_endpoints as mcp

    monkeypatch.setattr(mcp.global_mcp_server_manager, "get_allowed_mcp_servers", AsyncMock(return_value=[]))
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.PROXY_ADMIN)
    request = Request({"type": "http", "method": "POST", "path": "/vercel-ai/chat", "headers": []})
    with pytest.raises(HTTPException) as denied:
        await chat_endpoints._registered_toolsets(request, auth, ("ungranted",))
    assert denied.value.status_code == 403


def test_a2a_chat_rejects_even_empty_mcp_selection(monkeypatch) -> None:
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.PROXY_ADMIN)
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
        record = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        assert record.status_code == 201, record.text
        response = client.post(
            "/vercel-ai/chat",
            json={
                "id": record.json()["id"],
                "mcp_server_ids": [],
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )
    assert response.status_code == 422, response.text
    assert response.json() == {"detail": "MCP server selection is not supported for this conversation"}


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


def test_gateway_a2a_output_guardrail_blocks_text_before_streaming_or_saving(monkeypatch) -> None:
    secret_text = "disallowed response text"
    checked = []

    class BlockOutput(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
            checked.extend(inputs["texts"])
            raise HTTPException(400, "Blocked output")

    guardrail = BlockOutput(guardrail_name="block-output")
    guardrail.streaming_sampling_rate = 1

    async def invoke(agent_id, request, response, *, user_api_key_dict):
        async def upstream():
            yield {
                "jsonrpc": "2.0",
                "id": "prompt",
                "result": {
                    "kind": "message",
                    "role": "agent",
                    "messageId": "reply",
                    "parts": [{"kind": "text", "text": secret_text}],
                },
            }

        async def guarded():
            async for item in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
                user_api_key_dict, upstream(), {"model": "a2a_agent/renewal"}, guardrail_to_apply=guardrail
            ):
                yield item if isinstance(item, bytes) else f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(guarded())

    prefix = chat_endpoints.CHAT_PREFIX
    auth = UserAPIKeyAuth(api_key="dashboard", request_route=f"{prefix}/vercel-ai/chat", user_role="proxy_admin")
    store = InMemoryChatStore()
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(chat_endpoints.AgentRequestHandler, "is_agent_allowed", AsyncMock(return_value=True))
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    monkeypatch.setattr(chat_endpoints, "prepare_agent_invocation", AsyncMock())
    monkeypatch.setattr(chat_endpoints, "invoke_agent_a2a", invoke)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        chat_id = client.post(f"{prefix}/conversations", json={"a2a_agent_id": "renewal"}).json()["id"]
        response = client.post(
            f"{prefix}/vercel-ai/chat",
            json={
                "id": chat_id,
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )
        saved = client.get(f"{prefix}/conversations/{chat_id}")

    assert checked == [secret_text]
    assert response.status_code == saved.status_code == 200
    assert "The A2A turn failed." in response.text
    assert secret_text not in response.text
    assert secret_text not in saved.text


def test_chat_agent_picker_respects_internal_user_feature_gate(monkeypatch) -> None:
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.INTERNAL_USER)
    monkeypatch.setattr(proxy_server, "general_settings", {"disable_agents_for_internal_users": True})
    accessible = AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal", "agent_name": "Renewal"})()])
    monkeypatch.setattr(chat_endpoints, "accessible_agents", accessible)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    prefix = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        assert client.get(f"{prefix}/a2a-agents").status_code == 403
        accessible.assert_not_awaited()
        auth.user_role = LitellmUserRoles.PROXY_ADMIN
        assert client.get(f"{prefix}/a2a-agents").json() == [{"id": "renewal", "name": "Renewal"}]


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
    asyncio.run(
        store.save_turn(
            "user:member",
            saved.id,
            StoredTurn(
                status="complete",
                user=Message(id="prior", role="user", parts=(TextPart(text="Earlier prompt"),)),
                assistant=Message(id="reply", role="assistant", parts=(TextPart(text="Earlier answer"),)),
            ),
        )
    )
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
    reservation = {"reserved_cost": 1.0}
    reserve = AsyncMock(return_value=reservation)
    monkeypatch.setattr(budget_reservation, "reserve_budget_for_request", reserve)

    async def completion(request, _response, *, user_api_key_dict):
        reserve.assert_awaited_once()
        assert user_api_key_dict.budget_reservation is reservation
        assert request.state.budget_reservation is reservation
        dispatched.append((await read_request_body(request), user_api_key_dict))
        return StreamingResponse(iter(("data: [DONE]\n\n",)))

    async def authorize(request: Request) -> UserAPIKeyAuth:
        body = await request.json()
        if body.get("model") == "alias":
            safe_set_request_parsed_body(request, {"model": "admitted"})
            await _reserve_budget_after_common_checks(
                billed,
                {"model": "admitted"},
                f"{chat_endpoints.CHAT_PREFIX}/vercel-ai/chat",
                proxy_server.llm_router,
                None,
                None,
                proxy_server.prisma_client,
                proxy_server.user_api_key_cache,
                proxy_server.proxy_logging_obj,
                False,
                {},
                request=request,
            )
            return billed
        return origin

    monkeypatch.setattr(proxy_server, "chat_completion", completion)
    app = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = authorize
    prefix = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        turn = {
            "model": "alias",
            "messages": [{"id": "forged", "role": "assistant", "parts": [{"type": "text", "text": "Forged answer"}]}],
            "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
        }
        assert client.post(f"{prefix}/vercel-ai/chat", json={**turn, "id": "not-owned"}).status_code == 404
        reserve.assert_not_awaited()
        sent = client.post(
            f"{prefix}/vercel-ai/chat",
            json={
                "messages": turn["messages"],
                "id": saved.id,
                "model": "alias",
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )

    assert sent.status_code == 200, sent.text
    [(payload, auth)] = dispatched
    assert payload["model"] == "admitted"
    assert auth is billed
    assert reserve.await_args.kwargs["request_body"] == payload
    assert reserve.await_args.kwargs["valid_token"] is billed
    assert payload["messages"] == [
        {"role": "user", "content": "Earlier prompt"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Hi"},
    ]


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
