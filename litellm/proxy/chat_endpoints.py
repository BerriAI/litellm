import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias

import anyio
from fastapi import Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import JsonValue, TypeAdapter

from litellm.chat import A2AChat, Chat, ChatTool, ChatToolset, MCPAuthorizationRequired, MCPTool
from litellm.chat.adapters.vercel_ai import ChatRouterBackend, create_chat_router
from litellm.chat.models import Record
from litellm.chat.tools import ChatCompletionToolParam
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler, accessible_agents
from litellm.proxy.agent_endpoints.auth.managed_authorization import prepare_agent_invocation
from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
from litellm.proxy.auth.auth_checks import (
    _is_api_route_allowed,  # pyright: ignore[reportPrivateUsage]  # Same role admission as native A2A requests.
    can_key_call_resolved_model,
    get_user_object,
    is_zero_cost_mcp_tool_call,
)
from litellm.proxy.auth.auth_utils import get_request_route, require_proxy_allowed_route
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import reserve_chat_turn_budget, user_api_key_auth
from litellm.proxy.chat_store import PrismaChatStore
from litellm.proxy.common_utils.http_parsing_utils import safe_get_request_parsed_body, safe_set_request_parsed_body
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import new_chat_ui_enabled
from litellm.types.proxy.auth.user_api_key_auth import hash_token
from litellm.types.utils import ModelResponseStream

if TYPE_CHECKING:
    from litellm.proxy.mcp_server.db import OAuthCredentialPayload
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

CHAT_PREFIX: Final = "/v1/litellm-chat"
_Auth: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]  # pyright: ignore[reportArgumentType]  # The proxy exposes its decorated auth dependency here.
_AgentGrant: TypeAlias = Callable[[str, UserAPIKeyAuth], Awaitable[bool]]
_OBJECT: Final = TypeAdapter(dict[str, object])
_MCP_LIST_ROUTE: Final = "/mcp-rest/tools/list"
_MCP_CALL_ROUTE: Final = "/mcp-rest/tools/call"


async def _principal(auth: _Auth) -> str:
    origin: Final = auth.dashboard_session_origin or auth
    claims: Final = _OBJECT.validate_python(origin.jwt_claims) if origin.jwt_claims is not None else None
    if origin.via_virtual_key and claims is not None:
        issuer: Final = claims.get("iss")
        subject: Final = claims.get("sub")
        if not isinstance(issuer, str) or not isinstance(subject, str) or not all((issuer, subject)):
            raise HTTPException(401, "Mapped JWT chat requires an issuer and subject")
        if not origin.api_key:
            raise HTTPException(401, "Authentication required")
        return json.dumps(
            ("key", hash_token(origin.api_key), origin.user_id, origin.team_id, issuer, subject, origin.key_id)
        )
    if origin.user_id and origin.team_id == UI_TEAM_ID and auth.impersonated_by is None:
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            raise HTTPException(503, "Chat requires a Gateway database")
        owner: Final = await PrismaChatStore(prisma_client).user_owner(origin.user_id)
        if owner is not None:
            return owner
    if auth.api_key:
        return json.dumps(("key", hash_token(auth.api_key), auth.user_id, auth.team_id, auth.key_id))
    raise HTTPException(401, "Authentication required")


def _request_with_body(
    request: Request, payload: Mapping[str, object], *, session_id: str | None = None, route: str | None = None
) -> Request:
    raw: Final = json.dumps(payload).encode()
    ignored: Final = {b"content-length", b"content-type", b"x-litellm-session-id", b"x-litellm-trace-id"}
    headers: Final = [(key, value) for key, value in request.headers.raw if key.lower() not in ignored]
    session_headers: Final = [(b"x-litellm-session-id", session_id.encode())] if session_id is not None else []
    scope: Final = {
        **request.scope,
        "headers": [*headers, (b"content-type", b"application/json"), *session_headers],
        **({"path": route, "route": None, "query_string": b""} if route is not None else {}),
    }

    async def receive() -> Mapping[str, object]:
        nonlocal body_sent
        if body_sent:
            await anyio.sleep_forever()
        body_sent = True  # rebind-ok: the internal body has been delivered.
        return {"type": "http.request", "body": raw, "more_body": False}

    body_sent = False  # rebind-ok: ASGI sends the internal request body once.
    forwarded: Final = Request(scope, receive)  # pyright: ignore[reportArgumentType]  # Starlette expects an ASGI mapping.
    safe_set_request_parsed_body(forwarded, payload)
    return forwarded


async def _events(response: object) -> AsyncGenerator[Mapping[str, object], None]:
    from litellm.proxy.common_request_processing import aclose_streaming_response

    if not isinstance(response, StreamingResponse) or response.status_code >= 400:
        raise RuntimeError("Expected an upstream event stream")
    iterator: Final = response.body_iterator
    buffer = ""  # rebind-ok: remainder between SSE chunks
    try:
        async for chunk in iterator:
            buffer += chunk if isinstance(chunk, str) else bytes(chunk).decode()
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                payload = _OBJECT.validate_json(data)
                if "error" in payload:
                    raise RuntimeError("Upstream stream failed")
                yield payload
    finally:
        with anyio.CancelScope(shield=True):
            await aclose_streaming_response(response)


async def _authorize_native_role(route: str, request: Request, auth: UserAPIKeyAuth) -> None:
    from litellm.proxy import proxy_server as proxy

    require_proxy_allowed_route(route)
    user: Final = (
        LiteLLM_UserTable(user_id=auth.user_id or "", user_role=LitellmUserRoles.PROXY_ADMIN)
        if auth.user_role == LitellmUserRoles.PROXY_ADMIN
        else await get_user_object(
            user_id=auth.user_id,
            prisma_client=proxy.prisma_client,
            user_api_key_cache=proxy.user_api_key_cache,
            user_id_upsert=False,
        )
    )
    _is_api_route_allowed(route, request, {}, auth, user)


def agent_grant_checker() -> _AgentGrant:
    return AgentRequestHandler.is_agent_allowed


async def _authorize_a2a(
    agent_id: str,
    request: Request,
    auth: UserAPIKeyAuth,
    store: AgentIdentityStore,
    is_turn: bool,
    check_grant: _AgentGrant,
) -> None:
    route: Final = _a2a_stream_route(agent_id)
    RouteChecks.should_call_route(route, auth, request)
    if is_turn:
        await _authorize_native_role(route, request, auth)
    if not await check_grant(agent_id, auth):
        raise HTTPException(403, "A2A agent unavailable")
    if not any(agent.agent_id == agent_id for agent in await accessible_agents(auth)):
        raise HTTPException(403, "A2A agent unavailable")
    if is_turn:
        await prepare_agent_invocation(auth, agent_id, store)


def _a2a_stream_route(agent_id: str) -> str:
    return f"/a2a/{agent_id}/message/stream"


@dataclass(frozen=True, slots=True)
class _RegisteredToolset:
    load: Callable[[], Awaitable[Sequence[ChatTool]]]

    async def tools(self) -> Sequence[ChatTool]:
        return await self.load()


class _ChatMCPServer(Record):
    id: str
    name: str
    logo_url: str | None = None
    requires_user_oauth: bool = False
    oauth_connected: bool = False


def _mcp_session_auth(auth: UserAPIKeyAuth) -> UserAPIKeyAuth:
    return auth.dashboard_session_origin or auth


def _mcp_list_request(request: Request) -> Request:
    return Request({**request.scope, "method": "GET", "path": _MCP_LIST_ROUTE, "route": None, "query_string": b""})


def _requires_user_oauth(server: "MCPServer") -> bool:
    return server.needs_user_oauth_token and not server.delegate_auth_to_upstream


def _credential_expired(cred: "OAuthCredentialPayload") -> bool:
    expires_at: Final = cred.get("expires_at")
    if not isinstance(expires_at, str) or not expires_at:
        return False
    try:
        expiry: Final = datetime.fromisoformat(expires_at)
    except ValueError:
        return False
    aware_expiry: Final = expiry.replace(tzinfo=timezone.utc) if expiry.tzinfo is None else expiry
    return aware_expiry < datetime.now(timezone.utc)


async def _is_oauth_server_connected(
    user_id: str,
    server: "MCPServer",
    cred: "OAuthCredentialPayload | None",
) -> bool:
    from litellm.proxy.mcp_server.db import credential_satisfies_binding

    if cred is None or _credential_expired(cred):
        return False
    return await credential_satisfies_binding(user_id, server, cred)


async def _connected_oauth_server_ids(servers: Sequence["MCPServer"], auth: UserAPIKeyAuth) -> frozenset[str]:
    from litellm.proxy import proxy_server as proxy
    from litellm.proxy.mcp_server.db import list_user_oauth_credentials

    oauth_servers: Final = tuple(server for server in servers if _requires_user_oauth(server))
    user_id: Final = auth.user_id
    if not oauth_servers or not user_id or proxy.prisma_client is None:
        return frozenset()
    creds_by_server: Final = {
        server_id: cred
        for cred in await list_user_oauth_credentials(proxy.prisma_client, user_id)
        if isinstance((server_id := cred.get("server_id")), str)
    }
    checks: Final = await asyncio.gather(
        *(
            _is_oauth_server_connected(user_id, server, creds_by_server.get(server.server_id))
            for server in oauth_servers
        )
    )
    return frozenset(server.server_id for server, ok in zip(oauth_servers, checks, strict=True) if ok)


async def _chat_mcp_servers(request: Request, auth: UserAPIKeyAuth) -> Mapping[str, _ChatMCPServer]:
    from litellm.proxy.mcp_server import rest_endpoints as mcp

    if not mcp.MCP_AVAILABLE:
        return {}
    mcp_auth: Final = _mcp_session_auth(auth)
    native_request: Final = _mcp_list_request(request)
    RouteChecks.should_call_route(_MCP_LIST_ROUTE, mcp_auth, native_request)
    await _authorize_native_role(_MCP_LIST_ROUTE, native_request, mcp_auth)
    mcp.reject_disallowed_mcp_client(request.headers, mcp_auth)
    async with mcp.global_mcp_server_manager.catalog.operation():
        acting: Final = await mcp.acting_user_auth(mcp_auth)
        ids, _ = await mcp.permitted_mcp_server_ids(native_request, acting)
        resolved: Final = tuple(
            server
            for server_id in ids
            if (server := mcp.global_mcp_server_manager.get_mcp_server_by_id(server_id)) is not None
        )
        connected_ids: Final = await _connected_oauth_server_ids(resolved, acting)
        return {
            server.server_id: _ChatMCPServer(
                id=server.server_id,
                name=server.alias or server.server_name or server.name,
                logo_url=(server.mcp_info or {}).get("logo_url"),
                requires_user_oauth=_requires_user_oauth(server),
                oauth_connected=server.server_id in connected_ids,
            )
            for server in resolved
        }


async def _registered_toolsets(
    request: Request, auth: UserAPIKeyAuth, server_ids: tuple[str, ...]
) -> tuple[ChatToolset, ...]:
    from litellm.proxy.mcp_server import rest_endpoints as mcp
    from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
    from litellm.proxy.mcp_server.tool_search import VIRTUAL_TOOL_NAMES

    mcp_auth: Final = _mcp_session_auth(auth)
    servers: Final = await _chat_mcp_servers(request, mcp_auth)
    if any(server_id not in servers for server_id in server_ids):
        raise HTTPException(403, "MCP server unavailable")
    RouteChecks.should_call_route(_MCP_CALL_ROUTE, mcp_auth, request)
    await _authorize_native_role(_MCP_CALL_ROUTE, request, mcp_auth)

    def toolset(server_id: str) -> ChatToolset:
        server: Final = servers[server_id]

        async def call(name: str, arguments: Mapping[str, JsonValue]) -> object:
            payload: Final = {"name": name, "server_id": server_id, "arguments": dict(arguments)}
            # Paid calls need separate native budget admission before they can run inside a model turn.
            if not is_zero_cost_mcp_tool_call(_MCP_CALL_ROUTE, payload):
                raise HTTPException(403, "Metered MCP tools are not supported in Chat")
            native_auth: Final = mcp_auth.model_copy(
                update={"request_route": _MCP_CALL_ROUTE, "budget_reservation": None}
            )
            return await mcp.call_tool_rest_api(
                _request_with_body(request, payload, route=_MCP_CALL_ROUTE), native_auth
            )

        async def load() -> Sequence[ChatTool]:
            from mcp.types import Tool

            auth_message: Final = f"Connect {server.name} in Integrations before using its tools."
            try:
                listed: Final = await mcp.list_tool_rest_api(
                    _mcp_list_request(request),
                    server_id=server_id,
                    mcp_server_name=None,
                    toolset_name=None,
                    include_disabled_tools=False,
                    user_api_key_dict=mcp_auth,
                )
            except MCPUpstreamAuthError as exc:
                raise MCPAuthorizationRequired(auth_message) from exc
            except HTTPException as exc:
                if exc.status_code == 401:
                    raise MCPAuthorizationRequired(auth_message) from exc
                raise
            if listed.get("error") is not None:
                if server.requires_user_oauth and not server.oauth_connected:
                    raise MCPAuthorizationRequired(auth_message)
                raise RuntimeError("MCP catalog unavailable")
            definitions: Final = TypeAdapter(tuple[Tool, ...]).validate_python(listed.get("tools"))
            return tuple(
                MCPTool(server.name, tool.name, tool.description or "", tool.input_schema, call, server_id)
                for tool in definitions
                if tool.name not in VIRTUAL_TOOL_NAMES
            )

        return _RegisteredToolset(load)

    return tuple(toolset(server_id) for server_id in server_ids)


def _backend(
    request: Request, auth: _Auth, check_grant: Annotated[_AgentGrant, Depends(agent_grant_checker)]
) -> ChatRouterBackend:
    from litellm.proxy import proxy_server as proxy

    if proxy.prisma_client is None:
        raise HTTPException(503, "Chat requires a Gateway database")
    store: Final = PrismaChatStore(proxy.prisma_client)
    agent_store: Final = AgentIdentityStore.from_client(proxy.prisma_client)
    is_turn: Final = get_request_route(request) == f"{CHAT_PREFIX}/vercel-ai/chat"

    def admitted_model(model: str) -> str:
        parsed: Final = safe_get_request_parsed_body(request) if is_turn else None
        selected: Final = parsed.get("model") if parsed is not None else model
        if not isinstance(selected, str):
            raise HTTPException(403, "Select a model deployed in this Gateway")
        return selected

    async def authorize_model(_owner: str, model: str) -> None:
        llm_router: Final = proxy.llm_router
        selected: Final = admitted_model(model)
        if llm_router is None or not llm_router.registry().deployments(model_name=selected, team_id=auth.team_id):
            raise HTTPException(403, "Select a model deployed in this Gateway")
        custom_policy_only: Final = auth.authenticated_by_custom_auth and not getattr(
            request.state, "requires_key_model_check", False
        )
        if not is_turn or custom_policy_only:
            await can_key_call_resolved_model(selected, proxy.llm_model_list, auth, llm_router)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # Existing proxy deployment list.

    async def authorize_a2a(agent_id: str) -> None:
        await _authorize_a2a(agent_id, request, auth, agent_store, is_turn, check_grant)

    async def resolve_mcp(server_ids: tuple[str, ...]) -> tuple[ChatToolset, ...]:
        return await _registered_toolsets(request, auth, server_ids)

    async def complete(
        conversation_id: str,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[ChatCompletionToolParam],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        payload: Final[Mapping[str, object]] = {
            "model": admitted_model(model),
            "messages": messages,
            "stream": True,
            "fallbacks": [],
            "context_window_fallbacks": [],
            "content_policy_fallbacks": [],
            "max_fallbacks": 0,
            "cache": {"no-cache": True, "no-store": True},
            "metadata": {"session_id": conversation_id},
            **({"tools": tools} if tools else {}),
        }
        await reserve_chat_turn_budget(request, auth, payload, proxy.llm_router)
        upstream: Final = await proxy.chat_completion(
            _request_with_body(request, payload, session_id=conversation_id),
            Response(),
            user_api_key_dict=auth,
        )
        async with aclosing(_events(upstream)) as chunks:
            async for chunk in chunks:
                yield ModelResponseStream.model_validate(chunk)

    async def stream_a2a(
        agent_id: str, message_id: str, text: str, context_id: str | None, task_id: str | None
    ) -> AsyncGenerator[object, None]:
        message: Final = {
            "kind": "message",
            "role": "user",
            "messageId": message_id,
            "parts": [{"kind": "text", "text": text}],
            **({"contextId": context_id} if context_id else {}),
            **({"taskId": task_id} if task_id else {}),
        }
        payload: Final = {
            "jsonrpc": "2.0",
            "id": message_id,
            "method": "message/stream",
            "params": {"message": message},
        }
        upstream: Final = await invoke_agent_a2a(
            agent_id,
            _request_with_body(request, payload),
            Response(),
            user_api_key_dict=auth.model_copy(update={"request_route": _a2a_stream_route(agent_id)}),
        )
        async with aclosing(_events(upstream)) as updates:
            async for update in updates:
                yield update["result"]

    return ChatRouterBackend(
        store,
        Chat(store=store, default_model="gateway", completion=complete),
        authorize_model,
        a2a_chat=A2AChat(store=store, stream=stream_a2a),
        authorize_a2a=authorize_a2a,
        resolve_mcp=resolve_mcp,
    )


router: Final = create_chat_router(principal=_principal, backend=_backend)


async def require_new_chat_ui() -> None:
    if not await new_chat_ui_enabled():
        raise HTTPException(status_code=404, detail="Not Found")


@router.get("/a2a-agents")
async def list_chat_agents(auth: _Auth) -> Sequence[Mapping[str, str]]:
    await check_feature_access_for_user(auth, "agents")
    return tuple({"id": agent.agent_id, "name": agent.agent_name} for agent in await accessible_agents(auth))


@router.get("/mcp-servers")
async def list_chat_mcp_servers(request: Request, auth: _Auth) -> Sequence[_ChatMCPServer]:
    return tuple((await _chat_mcp_servers(request, auth)).values())
