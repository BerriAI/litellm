import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from typing import Final, Literal
from unittest.mock import AsyncMock

import anyio
import pytest
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import litellm
from litellm.chat import Chat
from litellm.chat.models import Message, StoredTurn, TextPart
from litellm.chat.stores import InMemoryChatStore
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy import chat_endpoints, proxy_server
from litellm.proxy._types import (
    UI_TEAM_ID,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import _is_api_route_allowed
from litellm.proxy.auth.auth_utils import get_request_route
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import _reserve_budget_after_common_checks
from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
from litellm.proxy.spend_tracking import budget_reservation
from litellm.types.utils import GenericGuardrailAPIInputs


class GatewayTestStore(InMemoryChatStore):
    async def user_owner(self, user_id: str) -> str:
        return f"user:{user_id}"


@pytest.mark.asyncio
async def test_chat_closes_the_relay_and_upstream_when_consumption_stops() -> None:
    from litellm.proxy.common_request_processing import _UpstreamClosingStreamingResponse

    closed: Final = []

    async def upstream() -> AsyncGenerator[str, None]:
        try:
            yield 'data: {"event": "first"}\n\n'
        finally:
            await anyio.lowlevel.checkpoint()
            closed.append("upstream")

    source: Final = upstream()

    async def relay() -> AsyncGenerator[str, None]:
        try:
            yield await anext(source)
        finally:
            await anyio.lowlevel.checkpoint()
            closed.append("relay")

    response: Final = _UpstreamClosingStreamingResponse(relay(), upstream_generator=source)
    with anyio.CancelScope() as scope:
        async with aclosing(chat_endpoints._events(response)) as events:
            assert await anext(events) == {"event": "first"}
            scope.cancel()
    assert closed == ["relay", "upstream"]


def test_internal_user_key_can_access_all_chat_routes_but_not_create_users() -> None:
    role: Final = LitellmUserRoles.INTERNAL_USER
    user: Final = LiteLLM_UserTable(user_id="member", user_role=role)
    auth: Final = UserAPIKeyAuth(user_id="member", user_role=role, via_virtual_key=True)

    def check_access(method: str, path: str) -> None:
        request: Final = Request({"type": "http", "method": method, "path": path, "headers": []})
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user,
            _user_role=role,
            route=get_request_route(request),
            request=request,
            valid_token=auth,
            request_data={},
        )

    for route in chat_endpoints.router.routes:
        if isinstance(route, APIRoute):
            path: Final = chat_endpoints.CHAT_PREFIX + route.path.replace("{chat_id}", "chat-123")
            for method in route.methods:
                check_access(method, path)

    with pytest.raises(ProxyException, match="Only proxy admin") as denied:
        check_access("POST", "/user/new")
    assert denied.value.code == "401"


@pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.INTERNAL_USER])
def test_chat_mcp_lists_only_granted_registered_servers(
    monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles
) -> None:
    from litellm.proxy.mcp_server import rest_endpoints as mcp
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server: Final = MCPServer(
        server_id="granted", name="Lookup", transport="http", mcp_info={"logo_url": "https://example.com/lookup.svg"}
    )
    without_logo: Final = MCPServer(server_id="other", name="Other", transport="http")
    ungranted: Final = server.model_copy(update={"server_id": "ungranted"})
    manager: Final = mcp.global_mcp_server_manager
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=["granted", "other"]))
    monkeypatch.setattr(
        manager,
        "get_mcp_server_by_id",
        {"granted": server, "other": without_logo, "ungranted": ungranted}.get,
    )
    auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="member", user_role=role, via_virtual_key=True)
    user: Final = LiteLLM_UserTable(user_id="member", user_role=role)
    monkeypatch.setattr(chat_endpoints, "get_user_object", AsyncMock(return_value=user))

    async def authorize(request: Request) -> UserAPIKeyAuth:
        _is_api_route_allowed(get_request_route(request), request, {}, auth, user)
        return auth

    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = authorize
    app.include_router(chat_endpoints.router, prefix=chat_endpoints.CHAT_PREFIX)
    with TestClient(app) as client:
        response: Final = client.get(f"{chat_endpoints.CHAT_PREFIX}/mcp-servers")
        assert response.status_code == 200, response.text
        assert response.json() == [
            {
                "id": "granted",
                "name": "Lookup",
                "logo_url": "https://example.com/lookup.svg",
                "requires_user_oauth": False,
                "oauth_connected": False,
            },
            {
                "id": "other",
                "name": "Other",
                "logo_url": None,
                "requires_user_oauth": False,
                "oauth_connected": False,
            },
        ]


def test_chat_mcp_reports_per_user_oauth_connection_status(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server import db as mcp_db
    from litellm.proxy.mcp_server import rest_endpoints as mcp
    from litellm.types.mcp import MCPAuth
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    connected: Final = MCPServer(server_id="oauth-connected", name="Jira", transport="http", auth_type=MCPAuth.oauth2)
    expired: Final = MCPServer(server_id="oauth-expired", name="Confluence", transport="http", auth_type=MCPAuth.oauth2)
    disconnected: Final = MCPServer(
        server_id="oauth-missing", name="Linear", transport="http", auth_type=MCPAuth.oauth2
    )
    m2m: Final = MCPServer(
        server_id="oauth-m2m",
        name="Internal",
        transport="http",
        auth_type=MCPAuth.oauth2,
        oauth2_flow="client_credentials",
    )
    manager: Final = mcp.global_mcp_server_manager
    servers_by_id: Final = {s.server_id: s for s in (connected, expired, disconnected, m2m)}
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=list(servers_by_id)))
    monkeypatch.setattr(manager, "get_mcp_server_by_id", servers_by_id.get)

    @asynccontextmanager
    async def noop_operation() -> AsyncGenerator[None, None]:
        yield

    monkeypatch.setattr(manager.catalog, "operation", noop_operation)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(
        mcp_db,
        "list_user_oauth_credentials",
        AsyncMock(
            return_value=[
                {"server_id": "oauth-connected", "access_token": "stored-value"},
                {
                    "server_id": "oauth-expired",
                    "access_token": "expired-value",
                    "expires_at": "2000-01-01T00:00:00+00:00",
                },
            ]
        ),
    )
    auth: Final = UserAPIKeyAuth(
        api_key="dashboard", user_id="member", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.PROXY_ADMIN
    )
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router, prefix=chat_endpoints.CHAT_PREFIX)
    with TestClient(app) as client:
        response: Final = client.get(f"{chat_endpoints.CHAT_PREFIX}/mcp-servers")
    assert response.status_code == 200, response.text
    assert response.json() == [
        {
            "id": "oauth-connected",
            "name": "Jira",
            "logo_url": None,
            "requires_user_oauth": True,
            "oauth_connected": True,
        },
        {
            "id": "oauth-expired",
            "name": "Confluence",
            "logo_url": None,
            "requires_user_oauth": True,
            "oauth_connected": False,
        },
        {
            "id": "oauth-missing",
            "name": "Linear",
            "logo_url": None,
            "requires_user_oauth": True,
            "oauth_connected": False,
        },
        {
            "id": "oauth-m2m",
            "name": "Internal",
            "logo_url": None,
            "requires_user_oauth": False,
            "oauth_connected": False,
        },
    ]


@pytest.mark.asyncio
async def test_chat_mcp_uses_dashboard_session_origin_and_get_list_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.types import CallToolResult, TextContent, Tool

    from litellm.proxy.mcp_server import rest_endpoints as mcp
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    origin: Final = UserAPIKeyAuth(
        api_key="dashboard", user_id="member", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.PROXY_ADMIN
    )
    billed: Final = origin.model_copy(update={"team_id": "sales"})
    billed.bind_dashboard_session(origin, model="claude-sonnet")

    server: Final = MCPServer(server_id="jira", name="Jira", transport="http")
    manager: Final = mcp.global_mcp_server_manager
    seen_acting: Final[list[UserAPIKeyAuth]] = []
    seen_list: Final[list[tuple[str, str, UserAPIKeyAuth]]] = []
    seen_call: Final[list[tuple[str, str, UserAPIKeyAuth]]] = []

    async def acting(candidate: UserAPIKeyAuth) -> UserAPIKeyAuth:
        seen_acting.append(candidate)
        return candidate

    async def list_tools(
        request: Request,
        *,
        server_id: str | None = None,
        mcp_server_name: str | None = None,
        toolset_name: str | None = None,
        include_disabled_tools: bool = False,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> dict[str, object]:
        assert server_id == "jira"
        seen_list.append((request.method, request.url.path, user_api_key_dict))
        return {
            "tools": [
                Tool(name="list_issues", description="List Jira issues", inputSchema={"type": "object"}),
            ],
            "error": None,
        }

    async def call_tool(request: Request, user_api_key_dict: UserAPIKeyAuth) -> CallToolResult:
        seen_call.append((request.method, request.url.path, user_api_key_dict))
        return CallToolResult(content=[TextContent(type="text", text="CLOUDOPS-1")], isError=False)

    monkeypatch.setattr(mcp, "acting_user_auth", acting)
    monkeypatch.setattr(mcp, "permitted_mcp_server_ids", AsyncMock(return_value=(("jira",), 0)))
    monkeypatch.setattr(manager, "get_mcp_server_by_id", {"jira": server}.get)
    monkeypatch.setattr(mcp, "list_tool_rest_api", list_tools)
    monkeypatch.setattr(mcp, "call_tool_rest_api", call_tool)
    monkeypatch.setattr(chat_endpoints, "is_zero_cost_mcp_tool_call", lambda _route, _payload: True)

    post_request: Final = Request(
        {"type": "http", "method": "POST", "path": f"{chat_endpoints.CHAT_PREFIX}/vercel-ai/chat", "headers": []}
    )
    toolsets: Final = await chat_endpoints._registered_toolsets(post_request, billed, ("jira",))
    tools: Final = await toolsets[0].tools()
    assert len(tools) == 1
    output: Final = await tools[0].execute("{}")

    assert output == "CLOUDOPS-1"
    assert seen_acting == [origin]
    assert seen_list == [("GET", "/mcp-rest/tools/list", origin)]
    assert len(seen_call) == 1
    assert seen_call[0][:2] == ("POST", "/mcp-rest/tools/call")
    assert seen_call[0][2].team_id == UI_TEAM_ID
    assert seen_call[0][2].user_id == "member"


@pytest.mark.parametrize("failure_mode", ["http_401", "upstream_auth", "unconnected_error"])
def test_chat_mcp_surfaces_authorization_required_when_oauth_server_is_unauthorized(
    monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    from litellm.proxy.mcp_server import db as mcp_db
    from litellm.proxy.mcp_server import rest_endpoints as mcp
    from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
    from litellm.types.mcp import MCPAuth
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    auth: Final = UserAPIKeyAuth(
        api_key="dashboard", user_id="member", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.PROXY_ADMIN
    )
    store: Final = GatewayTestStore()
    saved: Final = asyncio.run(
        Chat(store=store, default_model="claude-sonnet").create_conversation(owner="user:member")
    )
    server: Final = MCPServer(server_id="jira", name="Jira", transport="http", auth_type=MCPAuth.oauth2)
    manager: Final = mcp.global_mcp_server_manager

    async def failing_list(*_args: object, **_kwargs: object) -> dict[str, object]:
        if failure_mode == "http_401":
            raise HTTPException(status_code=401, detail="Authorization required")
        if failure_mode == "upstream_auth":
            raise MCPUpstreamAuthError(401, None, "Jira")
        return {"tools": [], "error": "server_error", "message": "Failed to list tools"}

    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(model_list=[{"model_name": "claude-sonnet", "litellm_params": {"model": "openai/gpt-4o"}}]),
    )
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(mcp, "permitted_mcp_server_ids", AsyncMock(return_value=(("jira",), 0)))
    monkeypatch.setattr(manager, "get_mcp_server_by_id", {"jira": server}.get)

    @asynccontextmanager
    async def noop_operation() -> AsyncGenerator[None, None]:
        yield

    monkeypatch.setattr(manager.catalog, "operation", noop_operation)
    monkeypatch.setattr(mcp_db, "list_user_oauth_credentials", AsyncMock(return_value=[]))
    monkeypatch.setattr(mcp, "list_tool_rest_api", failing_list)

    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router, prefix=chat_endpoints.CHAT_PREFIX)
    with TestClient(app) as client:
        response: Final = client.post(
            f"{chat_endpoints.CHAT_PREFIX}/vercel-ai/chat",
            json={
                "id": saved.id,
                "model": "claude-sonnet",
                "mcp_server_ids": ["jira"],
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Latest issues?"}]},
            },
        )
        history: Final = client.get(f"{chat_endpoints.CHAT_PREFIX}/conversations/{saved.id}").json()

    assert response.status_code == 200, response.text
    assert "Connect Jira in Integrations before using its tools." in response.text
    assert "The chat turn failed." not in response.text
    assert history["messages"] == []


@pytest.mark.asyncio
async def test_chat_mcp_rejects_ungranted_server_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server import rest_endpoints as mcp

    monkeypatch.setattr(mcp.global_mcp_server_manager, "get_allowed_mcp_servers", AsyncMock(return_value=[]))
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.PROXY_ADMIN)
    request: Final = Request({"type": "http", "method": "POST", "path": "/vercel-ai/chat", "headers": []})
    with pytest.raises(HTTPException) as denied:
        await chat_endpoints._registered_toolsets(request, auth, ("ungranted",))
    assert denied.value.status_code == 403


def test_a2a_chat_rejects_even_empty_mcp_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    store: Final = InMemoryChatStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.dependency_overrides[chat_endpoints.agent_grant_checker] = lambda: AsyncMock(return_value=True)
    app.include_router(chat_endpoints.router)
    with TestClient(app) as client:
        record: Final = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        assert record.status_code == 201, record.text
        response: Final = client.post(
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
    credential: Final = "opaque custom auth credential"
    auth = UserAPIKeyAuth(api_key=credential, user_id="member", team_id="sales")

    assert json.loads(await chat_endpoints._principal(auth)) == [
        "key",
        hashlib.sha256(credential.encode()).hexdigest(),
        "member",
        "sales",
        None,
    ]


@pytest.mark.parametrize("other_claims", [{"iss": "issuer", "sub": "other"}, {"iss": "other", "sub": "member"}])
def test_mapped_jwt_cannot_read_conversations_of_another_subject_or_issuer(
    monkeypatch: pytest.MonkeyPatch, other_claims: dict[str, str]
) -> None:
    auth = UserAPIKeyAuth(
        user_id="member", team_id=UI_TEAM_ID, api_key="mapped", jwt_claims={"iss": "issuer", "sub": "member"}
    )
    auth.via_virtual_key = True
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    store: Final = InMemoryChatStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.dependency_overrides[chat_endpoints.agent_grant_checker] = lambda: AsyncMock(return_value=True)
    app.include_router(chat_endpoints.router)

    with TestClient(app) as client:
        created: Final = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        assert created.status_code == 201, created.text
        chat_url: Final = f"/conversations/{created.json()['id']}"
        assert client.get(chat_url).status_code == 200
        auth.jwt_claims = other_claims
        assert client.get(chat_url).status_code == 404
        assert client.get("/conversations").json() == {"items": [], "next_cursor": None}


def test_team_key_cannot_read_dashboard_or_other_team_conversations(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    store: Final = GatewayTestStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.dependency_overrides[chat_endpoints.agent_grant_checker] = lambda: AsyncMock(return_value=True)
    app.include_router(chat_endpoints.router)

    with TestClient(app) as client:
        personal: Final = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        auth = UserAPIKeyAuth(user_id="member", team_id="sales", api_key="sales")
        team: Final = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        auth = UserAPIKeyAuth(user_id="member", team_id="support", api_key="support")
        assert client.get(f"/conversations/{personal.json()['id']}").status_code == 404
        assert client.get(f"/conversations/{team.json()['id']}").status_code == 404


@pytest.mark.parametrize("policy", ["key-denies", "proxy-denies", "admin-only", "allowed"])
def test_a2a_turn_requires_native_stream_route_permission_even_with_agent_access(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    auth = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(chat_endpoints, "get_user_object", AsyncMock(return_value=LiteLLM_UserTable(user_id="member")))
    store: Final = GatewayTestStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    prepare: Final = AsyncMock()

    async def invoke_after_preparation(*args: object, **kwargs: object) -> StreamingResponse:
        assert prepare.await_args.args[:2] == (auth, "renewal")
        return StreamingResponse(iter(("data: [DONE]\n\n",)))

    monkeypatch.setattr(chat_endpoints, "prepare_agent_invocation", prepare)
    invoke: Final = AsyncMock(side_effect=invoke_after_preparation)
    monkeypatch.setattr(chat_endpoints, "invoke_agent_a2a", invoke)
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.dependency_overrides[chat_endpoints.agent_grant_checker] = lambda: AsyncMock(return_value=True)
    app.include_router(chat_endpoints.router, prefix=chat_endpoints.CHAT_PREFIX)

    with TestClient(app) as client:
        prefix: Final = chat_endpoints.CHAT_PREFIX
        chat_id: Final = client.post(f"{prefix}/conversations", json={"a2a_agent_id": "renewal"}).json()["id"]
        auth.allowed_routes = [f"{prefix}/vercel-ai/chat"]
        if policy != "key-denies":
            auth.allowed_routes.append("/a2a/renewal/message/stream")
        if policy == "proxy-denies":
            monkeypatch.setattr(proxy_server, "general_settings", {"allowed_routes": [f"{prefix}/vercel-ai/chat"]})
        elif policy == "admin-only":
            monkeypatch.setattr(
                proxy_server, "general_settings", {"admin_only_routes": ["/a2a/renewal/message/stream"]}
            )
        response: Final = client.post(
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


def test_gateway_a2a_output_guardrail_blocks_text_before_streaming_or_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_text: Final = "disallowed response text"
    checked: Final[list[str]] = []

    class BlockOutput(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: Logging | None = None,
        ) -> GenericGuardrailAPIInputs:
            checked.extend(inputs.get("texts", []))
            raise HTTPException(400, "Blocked output")

    guardrail: Final = BlockOutput(guardrail_name="block-output")
    guardrail.streaming_sampling_rate = 1

    async def invoke(
        agent_id: str, request: Request, response: Response, *, user_api_key_dict: UserAPIKeyAuth
    ) -> StreamingResponse:
        async def upstream() -> AsyncGenerator[object, None]:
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

        async def guarded() -> AsyncGenerator[bytes | str, None]:
            async for item in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
                user_api_key_dict, upstream(), {"model": "a2a_agent/renewal"}, guardrail_to_apply=guardrail
            ):
                yield item if isinstance(item, bytes) else f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(guarded())

    prefix: Final = chat_endpoints.CHAT_PREFIX
    auth = UserAPIKeyAuth(api_key="dashboard", request_route=f"{prefix}/vercel-ai/chat", user_role="proxy_admin")
    store: Final = InMemoryChatStore()
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    monkeypatch.setattr(
        chat_endpoints, "accessible_agents", AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal"})()])
    )
    monkeypatch.setattr(chat_endpoints, "prepare_agent_invocation", AsyncMock())
    monkeypatch.setattr(chat_endpoints, "invoke_agent_a2a", invoke)
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.dependency_overrides[chat_endpoints.agent_grant_checker] = lambda: AsyncMock(return_value=True)
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        chat_id: Final = client.post(f"{prefix}/conversations", json={"a2a_agent_id": "renewal"}).json()["id"]
        response: Final = client.post(
            f"{prefix}/vercel-ai/chat",
            json={
                "id": chat_id,
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )
        saved: Final = client.get(f"{prefix}/conversations/{chat_id}")

    assert checked == [secret_text]
    assert response.status_code == saved.status_code == 200
    assert "The A2A turn failed." in response.text
    assert secret_text not in response.text
    assert secret_text not in saved.text


def test_chat_agent_picker_respects_internal_user_feature_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.INTERNAL_USER)
    monkeypatch.setattr(proxy_server, "general_settings", {"disable_agents_for_internal_users": True})
    accessible: Final = AsyncMock(return_value=[type("Agent", (), {"agent_id": "renewal", "agent_name": "Renewal"})()])
    monkeypatch.setattr(chat_endpoints, "accessible_agents", accessible)
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    prefix: Final = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        assert client.get(f"{prefix}/a2a-agents").status_code == 403
        accessible.assert_not_awaited()
        auth.user_role = LitellmUserRoles.PROXY_ADMIN
        assert client.get(f"{prefix}/a2a-agents").json() == [{"id": "renewal", "name": "Renewal"}]


def test_gateway_rejects_missing_model_before_dispatch_even_if_default_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth = UserAPIKeyAuth(api_key="agent")
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(model_list=[{"model_name": "saved", "litellm_params": {"model": "openai/gpt-4o"}}]),
    )
    store: Final = InMemoryChatStore()
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    completion: Final = AsyncMock()
    monkeypatch.setattr(proxy_server, "chat_completion", completion)
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    app.include_router(chat_endpoints.router)

    with TestClient(app) as client:
        created: Final = client.post("/conversations", json={"default_model": "saved"})
        assert created.is_success, created.text
        response: Final = client.post(
            "/vercel-ai/chat",
            json={
                "id": created.json()["id"],
                "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
            },
        )

    assert response.status_code == 422, response.text
    assert response.json() == {"detail": "Model-backed turns require a model"}
    completion.assert_not_awaited()


def test_gateway_dispatch_uses_the_admitted_model_and_billing_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    origin: Final = UserAPIKeyAuth(user_id="member", team_id=UI_TEAM_ID, api_key="dashboard")
    billed: Final = origin.model_copy(update={"team_id": "sales", "team_rpm_limit": 17})
    billed.bind_dashboard_session(origin, model="admitted")
    store: Final = GatewayTestStore()
    saved: Final = asyncio.run(Chat(store=store, default_model="saved").create_conversation(owner="user:member"))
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
    dispatched: Final[list[tuple[dict[str, object], UserAPIKeyAuth]]] = []
    reservation: Final = {"reserved_cost": 1.0}
    reserve: Final = AsyncMock(return_value=reservation)
    monkeypatch.setattr(budget_reservation, "reserve_budget_for_request", reserve)

    async def completion(
        request: Request, _response: Response, *, user_api_key_dict: UserAPIKeyAuth
    ) -> StreamingResponse:
        reserve.assert_awaited_once()
        assert user_api_key_dict.budget_reservation is reservation
        assert request.state.budget_reservation is reservation
        dispatched.append((await read_request_body(request), user_api_key_dict))
        return StreamingResponse(iter(("data: [DONE]\n\n",)))

    async def authorize(request: Request) -> UserAPIKeyAuth:
        body: Final = await request.json()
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
    app: Final = FastAPI()
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = authorize
    prefix: Final = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        turn: Final = {
            "model": "alias",
            "messages": [{"id": "forged", "role": "assistant", "parts": [{"type": "text", "text": "Forged answer"}]}],
            "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
        }
        assert client.post(f"{prefix}/vercel-ai/chat", json={**turn, "id": "not-owned"}).status_code == 404
        reserve.assert_not_awaited()
        sent: Final = client.post(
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


def test_custom_auth_model_allowlist_applies_before_chat_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = UserAPIKeyAuth(api_key="custom principal", models=["allowed"])
    auth.authenticated_by_custom_auth = True
    store: Final = InMemoryChatStore()
    owner: Final = asyncio.run(chat_endpoints._principal(auth))
    saved: Final = asyncio.run(Chat(store=store, default_model="allowed").create_conversation(owner=owner))
    router: Final = litellm.Router(
        model_list=[{"model_name": name, "litellm_params": {"model": "openai/gpt-4o"}} for name in ("allowed", "other")]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: store)
    completion: Final = AsyncMock(return_value=StreamingResponse(iter(("data: [DONE]\n\n",))))
    monkeypatch.setattr(proxy_server, "chat_completion", completion)
    app: Final = FastAPI()
    app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
    app.dependency_overrides[chat_endpoints.user_api_key_auth] = lambda: auth
    prefix: Final = chat_endpoints.CHAT_PREFIX
    app.include_router(chat_endpoints.router, prefix=prefix)
    with TestClient(app) as client:
        body: Final = {
            "id": saved.id,
            "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]},
        }
        rejected: Final = client.post(f"{prefix}/vercel-ai/chat", json={**body, "model": "other"})
        assert rejected.status_code == 403, rejected.text
        completion.assert_not_awaited()
        accepted: Final = client.post(f"{prefix}/vercel-ai/chat", json={**body, "model": "allowed"})
        assert accepted.status_code == 200, accepted.text
    completion.assert_awaited_once()


@pytest.mark.parametrize(
    ("configured", "stored", "expected"),
    [
        (None, {}, 404),
        (None, {"enable_new_chat_ui": False}, 404),
        (None, {"enable_new_chat_ui": True}, 200),
        (False, {"enable_new_chat_ui": True}, 404),
        (True, {}, 200),
    ],
)
def test_gateway_serves_chat_only_once_the_new_chat_is_opted_into(
    monkeypatch: pytest.MonkeyPatch, configured: bool | None, stored: dict[str, bool], expected: int
) -> None:
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_CACHE_KEY

    auth: Final = UserAPIKeyAuth(api_key="dashboard", user_role=LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(
        proxy_server, "general_settings", {} if configured is None else {"enable_new_chat_ui": configured}
    )
    monkeypatch.setattr(chat_endpoints, "PrismaChatStore", lambda _: InMemoryChatStore())
    anyio.run(lambda: proxy_server.ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value=stored))
    monkeypatch.setitem(proxy_server.app.dependency_overrides, chat_endpoints.user_api_key_auth, lambda: auth)
    try:
        response: Final = TestClient(proxy_server.app).get(f"{chat_endpoints.CHAT_PREFIX}/conversations")
    finally:
        anyio.run(lambda: proxy_server.ui_settings_cache.async_delete_cache(key=UI_SETTINGS_CACHE_KEY))
    assert response.status_code == expected, response.text
