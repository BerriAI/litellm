import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Final

import pytest
from fastapi import HTTPException
from starlette.types import Message, Receive, Scope, Send

from litellm.proxy.proxy_server import _stream_mcp_asgi_response


@pytest.mark.asyncio
async def test_completed_response_finishes_handler_cleanup():
    body_consumed: Final = asyncio.Event()
    completed: Final = asyncio.Event()

    async def handle_fn(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"initialized", "more_body": False})
        await body_consumed.wait()
        completed.set()

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    response: Final = await _stream_mcp_asgi_response(
        handle_fn, {"type": "http", "method": "POST", "path": "/mcp", "headers": []}, receive
    )
    body: Final = aiter(response.body_iterator)
    assert await anext(body) == b"initialized"
    body_consumed.set()
    assert await anext(body, None) is None
    assert completed.is_set()


@pytest.mark.asyncio
async def test_response_ends_when_the_handler_returns_with_the_stream_still_open():
    async def handle_fn(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"event", "more_body": True})

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    response: Final = await _stream_mcp_asgi_response(
        handle_fn, {"type": "http", "method": "GET", "path": "/mcp", "headers": []}, receive
    )
    body: Final = aiter(response.body_iterator)
    assert await anext(body) == b"event"
    assert await asyncio.wait_for(anext(body, None), timeout=5) is None


@pytest.mark.asyncio
async def test_disconnected_response_cancels_handler():
    body_received: Final = asyncio.Event()
    cancelled: Final = asyncio.Event()
    hold_open: Final = asyncio.Event()

    async def handle_fn(_scope: Scope, _receive: Receive, send: Send) -> None:
        try:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"event", "more_body": True})
            await hold_open.wait()
        finally:
            cancelled.set()

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    response: Final = await _stream_mcp_asgi_response(
        handle_fn, {"type": "http", "method": "POST", "path": "/mcp", "headers": []}, receive
    )

    async def consume() -> None:
        async for _ in response.body_iterator:
            body_received.set()

    consumer: Final = asyncio.create_task(consume())
    await body_received.wait()
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_stream_mcp_asgi_response_propagates_pre_header_http_exception():
    async def handle_fn(_scope, _receive, _send):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer authorization_uri=https://example.test/auth"},
        )

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    with pytest.raises(HTTPException) as exc_info:
        await asyncio.wait_for(
            _stream_mcp_asgi_response(
                handle_fn,
                {"type": "http", "method": "POST", "path": "/mcp", "headers": []},
                receive,
            ),
            timeout=1.0,
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == {"WWW-Authenticate": "Bearer authorization_uri=https://example.test/auth"}


class _InMemoryOAuthTokenStore:
    async def fetch(self, _user_id: str, _server_id: str):
        from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import OAuthToken

        return OAuthToken(access_token="<UPSTREAM_OAUTH_TOKEN>")

    async def invalidate(self, _user_id: str, _server_id: str) -> None:
        return None

    async def peek(self, _user_id: str, _server_id: str):
        return await self.fetch(_user_id, _server_id)

    async def refresh_now(self, _user_id: str, _server_id: str, _failed_access_token: str):
        from litellm.proxy.mcp_server.outbound_credentials.result import Ok

        return Ok(await self.fetch(_user_id, _server_id))


@contextlib.asynccontextmanager
async def _managed_oauth_tool_call_via_asgi_bridge(
    monkeypatch: pytest.MonkeyPatch,
    *,
    server_timeout: float | None,
    upstream_started: asyncio.Event,
    upstream_ready: asyncio.Event,
    upstream_cancelled: asyncio.Event,
    elapsed_ref: list[float],
    upstream_challenge_scope: str | None = None,
) -> AsyncIterator[asyncio.Task[tuple[int, dict[str, str], bytes]]]:
    import httpx2
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.types import CallToolResult, TextContent, Tool
    from pydantic import TypeAdapter

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
    from litellm.proxy.mcp_server.legacy_callbacks import get_scope_response
    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.mcp_server_manager import ListedToolsCaller, MCPServerManager
    from litellm.proxy.mcp_server.outbound_credentials.resolver import UpstreamCredentialProvider
    from litellm.proxy.mcp_server.scope_challenge import (
        SCOPE_RESPONSE_KEY,
        OAuthScopeResponse,
        finish_scope_response,
    )
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    monkeypatch.setattr(loop, "time", lambda: real_time() + elapsed_ref[0])

    async def upstream(request: httpx2.Request) -> httpx2.Response:
        rpc: Final = TypeAdapter(dict[str, object]).validate_json(request.content)
        if "id" not in rpc:
            return httpx2.Response(202)
        if rpc["method"] == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rpc["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "analytics", "version": "1"},
                    },
                },
            )
        if rpc["method"] == "tools/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rpc["id"],
                    "result": {"tools": [{"name": "run_report", "inputSchema": {"type": "object"}}]},
                },
            )
        upstream_started.set()
        try:
            await upstream_ready.wait()
        except asyncio.CancelledError:
            upstream_cancelled.set()
            raise
        if upstream_challenge_scope is not None:
            return httpx2.Response(
                403,
                headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{upstream_challenge_scope}"'},
                json={"error": "insufficient_scope"},
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": rpc["id"],
                "result": {"content": [{"type": "text", "text": "report-ready"}], "isError": False},
            },
        )

    token_store: Final = _InMemoryOAuthTokenStore()
    manager: Final = MCPServerManager(
        cred_provider=UpstreamCredentialProvider(oauth_token_store=token_store),
        per_user_oauth_token_store=token_store,
        upstream_transport=httpx2.MockTransport(upstream),
    )
    mcp_server: Final = MCPServer(
        server_id="analytics-id",
        name="analytics",
        server_name="analytics",
        alias="analytics",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="authorization_code",
        client_id="client-id",
        authorization_url="https://idp.example/authorize",
        token_url="https://idp.example/token",
        timeout=server_timeout,
    )
    caller: Final = UserAPIKeyAuth(user_id="alice")
    listed_tools: Final = [Tool(name="run_report", inputSchema={"type": "object"})]
    manager.registry = {"analytics": mcp_server}
    manager.tool_name_to_mcp_server_name_mapping["analytics-run_report"] = "analytics"
    manager._create_prefixed_tools(listed_tools, mcp_server)
    manager.record_listed_tools(mcp_server, listed_tools, ListedToolsCaller(user_api_key_auth=caller))

    async def on_call_tool(context, params) -> CallToolResult:
        ctx_token: Final = active_mcp_request_ctx_var.set(context)
        try:
            try:
                return await manager.call_tool(
                    server_name="analytics",
                    name=params.name,
                    arguments=dict(params.arguments or {}),
                    user_api_key_auth=caller,
                )
            except MCPUpstreamAuthError as err:
                gate: Final = get_scope_response()
                if gate is not None:
                    gate.deny(err)
                return CallToolResult(
                    content=[TextContent(type="text", text=f"Error: HTTP {err.status_code}")],
                    isError=True,
                )
        finally:
            active_mcp_request_ctx_var.reset(ctx_token)

    mcp_sdk_server: Final = Server("gateway-test", on_call_tool=on_call_tool)
    mcp_sdk_server.middleware.append(finish_scope_response)
    session_manager: Final = StreamableHTTPSessionManager(mcp_sdk_server, stateless=True)

    body_bytes: Final = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"run_report","arguments":{}}}'
    sent_body = False

    async def receive() -> Message:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await asyncio.Future()
        return {"type": "http.disconnect"}

    scope: Final[Scope] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": "/mcp",
        "_original_path": "/mcp",
        "query_string": b"",
        "headers": [
            (b"host", b"gateway.example"),
            (b"content-type", b"application/json"),
            (b"accept", b"application/json, text/event-stream"),
            (b"mcp-protocol-version", b"2025-11-25"),
        ],
        "server": ("gateway.example", 443),
    }

    async with session_manager.run():

        async def handle_fn(req_scope: Scope, req_receive: Receive, req_send: Send) -> None:
            gate: Final = OAuthScopeResponse(
                req_send,
                "https://gateway.example",
                "/mcp",
            )
            req_scope[SCOPE_RESPONSE_KEY] = gate
            await session_manager.handle_request(req_scope, req_receive, gate)

        async def call_bridge() -> tuple[int, dict[str, str], bytes]:
            streaming_response: Final = await _stream_mcp_asgi_response(handle_fn, scope, receive)
            chunks: Final[list[bytes]] = []
            async for chunk in streaming_response.body_iterator:
                chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode())
            return streaming_response.status_code, dict(streaming_response.headers), b"".join(chunks)

        task: Final = asyncio.create_task(call_bridge())
        try:
            yield task
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, HTTPException):
                    await task


@pytest.mark.asyncio
async def test_slow_oauth_tool_call_succeeds_past_30s_within_server_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_started: Final = asyncio.Event()
    upstream_ready: Final = asyncio.Event()
    upstream_cancelled: Final = asyncio.Event()
    elapsed: Final = [0.0]

    async with _managed_oauth_tool_call_via_asgi_bridge(
        monkeypatch,
        server_timeout=120.0,
        upstream_started=upstream_started,
        upstream_ready=upstream_ready,
        upstream_cancelled=upstream_cancelled,
        elapsed_ref=elapsed,
    ) as task:
        await asyncio.wait_for(upstream_started.wait(), timeout=2.0)
        elapsed[0] = 45.0
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not upstream_cancelled.is_set()
        upstream_ready.set()
        status_code, _, payload = await asyncio.wait_for(task, timeout=2.0)
        assert status_code == 200
        assert b"report-ready" in payload


@pytest.mark.asyncio
async def test_slow_oauth_scope_challenge_past_30s_replaces_held_headers_with_403(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_started: Final = asyncio.Event()
    upstream_ready: Final = asyncio.Event()
    upstream_cancelled: Final = asyncio.Event()
    elapsed: Final = [0.0]

    async with _managed_oauth_tool_call_via_asgi_bridge(
        monkeypatch,
        server_timeout=120.0,
        upstream_started=upstream_started,
        upstream_ready=upstream_ready,
        upstream_cancelled=upstream_cancelled,
        elapsed_ref=elapsed,
        upstream_challenge_scope="reports.read",
    ) as task:
        await asyncio.wait_for(upstream_started.wait(), timeout=2.0)
        elapsed[0] = 45.0
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not upstream_cancelled.is_set()
        upstream_ready.set()
        status_code, headers, payload = await asyncio.wait_for(task, timeout=2.0)
        assert status_code == 403
        assert 'error="insufficient_scope"' in headers["www-authenticate"]
        assert payload == b'{"detail":"Forbidden"}'


@pytest.mark.asyncio
async def test_slow_oauth_tool_call_honors_mcp_client_timeout_when_server_timeout_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.MCP_CLIENT_TIMEOUT", 90.0)
    monkeypatch.setattr("litellm.proxy.mcp_server.upstream.MCP_CLIENT_TIMEOUT", 90.0)
    upstream_started: Final = asyncio.Event()
    upstream_ready: Final = asyncio.Event()
    upstream_cancelled: Final = asyncio.Event()
    elapsed: Final = [0.0]

    async with _managed_oauth_tool_call_via_asgi_bridge(
        monkeypatch,
        server_timeout=None,
        upstream_started=upstream_started,
        upstream_ready=upstream_ready,
        upstream_cancelled=upstream_cancelled,
        elapsed_ref=elapsed,
    ) as task:
        await asyncio.wait_for(upstream_started.wait(), timeout=2.0)
        elapsed[0] = 60.0
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not upstream_cancelled.is_set()
        upstream_ready.set()
        status_code, _, payload = await asyncio.wait_for(task, timeout=2.0)
        assert status_code == 200
        assert b"report-ready" in payload


@pytest.mark.asyncio
async def test_slow_oauth_tool_call_exceeding_server_timeout_returns_the_tools_own_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_started: Final = asyncio.Event()
    upstream_ready: Final = asyncio.Event()
    upstream_cancelled: Final = asyncio.Event()
    elapsed: Final = [0.0]

    async with _managed_oauth_tool_call_via_asgi_bridge(
        monkeypatch,
        server_timeout=120.0,
        upstream_started=upstream_started,
        upstream_ready=upstream_ready,
        upstream_cancelled=upstream_cancelled,
        elapsed_ref=elapsed,
    ) as task:
        await asyncio.wait_for(upstream_started.wait(), timeout=2.0)
        elapsed[0] = 45.0
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not task.done()
        elapsed[0] = 121.0
        status, _, payload = await asyncio.wait_for(task, timeout=2.0)
        await asyncio.wait_for(upstream_cancelled.wait(), timeout=2.0)

    assert status == 200
    assert b"timed out after 120.0s" in payload


@pytest.mark.asyncio
async def test_stream_mcp_asgi_response_keeps_default_30s_fast_failure_without_server_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    elapsed: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + elapsed[0])
    handler_started: Final = asyncio.Event()
    handler_cancelled: Final = asyncio.Event()
    hold_headers: Final = asyncio.Event()

    async def handle_fn(_scope: Scope, _receive: Receive, _send: Send) -> None:
        handler_started.set()
        try:
            await hold_headers.wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    response_task: Final = asyncio.create_task(
        _stream_mcp_asgi_response(handle_fn, {"type": "http", "method": "POST", "path": "/mcp", "headers": []}, receive)
    )
    await asyncio.wait_for(handler_started.wait(), timeout=2.0)
    elapsed[0] = 31.0
    with pytest.raises(HTTPException) as exc_info:
        await asyncio.wait_for(response_task, timeout=2.0)
    await asyncio.wait_for(handler_cancelled.wait(), timeout=2.0)

    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == "MCP handler did not respond in time"
    assert handler_cancelled.is_set()


@pytest.mark.asyncio
async def test_named_server_timeout_does_not_extend_setup_before_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from starlette.requests import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server import server as server_module
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from litellm.proxy.proxy_server import _mcp_forward_as_path
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    elapsed: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + elapsed[0])

    manager: Final = MCPServerManager()
    scoped_server: Final = MCPServer(
        server_id="analytics-id",
        name="analytics",
        server_name="analytics",
        alias="analytics",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        timeout=240.0,
    )
    manager.registry = {"analytics": scoped_server}
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(
        server_module,
        "extract_mcp_auth_context",
        AsyncMock(return_value=(UserAPIKeyAuth(user_id="alice"), None, ["analytics"], None, None, None)),
    )
    monkeypatch.setattr(server_module, "_SESSION_MANAGERS_INITIALIZED", True)

    handler_waiting: Final = asyncio.Event()

    async def stalled_listing(_scope: Scope, _receive: Receive, _send: Send) -> None:
        handler_waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(server_module.session_manager_stateless, "handle_request", stalled_listing)
    body_bytes: Final = b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
    sent = False

    async def receive() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    request: Final = Request(
        scope={
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "path": "/analytics/mcp",
            "query_string": b"",
            "headers": [(b"host", b"gateway.example"), (b"content-type", b"application/json")],
            "server": ("gateway.example", 443),
        },
        receive=receive,
    )

    forward_task: Final = asyncio.create_task(_mcp_forward_as_path("analytics", request))
    await asyncio.wait_for(handler_waiting.wait(), timeout=2.0)
    elapsed[0] = 31.0
    with pytest.raises(HTTPException) as exc_info:
        await asyncio.wait_for(forward_task, timeout=2.0)
    assert exc_info.value.status_code == 504


@pytest.mark.asyncio
async def test_header_wait_propagates_handler_timeout_without_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    loop: Final = asyncio.get_running_loop()
    original_time: Final = loop.time
    reads: Final = [0]

    def clock() -> float:
        reads[0] += 1
        return original_time() + (60.0 if reads[0] > 100 else 0.0)

    monkeypatch.setattr(loop, "time", clock)

    async def fail(_scope: Scope, _receive: Receive, _send: Send) -> None:
        raise asyncio.TimeoutError("handler failed")

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    with pytest.raises(HTTPException) as exc_info:
        await _stream_mcp_asgi_response(fail, {"type": "http"}, receive)
    assert exc_info.value.status_code == 504
    assert reads[0] <= 100


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "timeout", "expected"),
    [(2.0, 240.0, 272.0), (2.0, 10.0, 42.0), (25.0, 10.0, 65.0), (30.0, 240.0, 30.0)],
)
async def test_only_first_execution_before_header_timeout_sets_deadline(
    monkeypatch: pytest.MonkeyPatch, start: float, timeout: float, expected: float
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline

    loop: Final = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "time", lambda: 0.0)
    deadline: Final = MCPHeaderDeadline()
    monkeypatch.setattr(loop, "time", lambda: start)
    deadline.extend(timeout)
    monkeypatch.setattr(loop, "time", lambda: start + 1)
    deadline.extend(600.0)
    assert deadline.end == expected


@pytest.mark.asyncio
async def test_each_page_of_a_slow_listing_gets_its_own_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    deadline: Final = MCPHeaderDeadline()
    deadline.extend(40.0, listing=True)
    now[0] = 35.0
    deadline.extend(40.0, listing=True)
    assert deadline.end == 105.0


@pytest.mark.asyncio
async def test_cancel_during_extended_wait_reaches_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    started: Final = asyncio.Event()
    cancelled: Final = asyncio.Event()
    elapsed: Final = [0.0]
    async with _managed_oauth_tool_call_via_asgi_bridge(
        monkeypatch,
        server_timeout=120.0,
        upstream_started=started,
        upstream_ready=asyncio.Event(),
        upstream_cancelled=cancelled,
        elapsed_ref=elapsed,
    ) as task:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        elapsed[0] = 45.0
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)


@pytest.mark.asyncio
async def test_slow_tool_does_not_extend_another_requests_header_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    tool: Final = MCPHeaderDeadline()
    tool.extend(240.0)
    now[0] = 3.0
    ping: Final = MCPHeaderDeadline()
    now[0] = 33.0
    with pytest.raises(asyncio.TimeoutError):
        await ping.wait(loop.create_future())
    assert tool.end == 270.0


@pytest.mark.asyncio
@pytest.mark.parametrize(("configured", "expected"), [(120.0, 150.0), (None, 30.0), (10.0, 60.0)])
async def test_paginated_listing_shares_explicit_server_timeout(
    monkeypatch: pytest.MonkeyPatch, configured: float | None, expected: float
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from mcp.server.context import ServerRequestContext
    from mcp.types import ListToolsResult, PaginatedRequestParams
    from starlette.requests import Request

    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from litellm.proxy.mcp_server.scope_challenge import HEADER_DEADLINE_KEY, MCPHeaderDeadline
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    manager: Final = MCPServerManager()
    server: Final = MCPServer(
        server_id="analytics-id",
        name="analytics",
        server_name="analytics",
        alias="analytics",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        timeout=configured,
    )
    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: 0.0)
    deadline: Final = MCPHeaderDeadline()
    context: Final = ServerRequestContext(
        session=MagicMock(),
        lifespan_context={},
        protocol_version="2025-11-25",
        method="tools/list",
        request=Request({"type": "http", HEADER_DEADLINE_KEY: deadline}),
    )
    client: Final = AsyncMock()
    client.list_tools_page.return_value = ListToolsResult(tools=[])
    token: Final = active_mcp_request_ctx_var.set(context)
    try:
        await manager._list_upstream_tools(server, client, PaginatedRequestParams(), MagicMock(), use_cache=False)
    finally:
        active_mcp_request_ctx_var.reset(token)
    client.list_tools_page.assert_awaited_once()
    assert deadline.end == expected


@pytest.mark.asyncio
async def test_listing_wait_extends_only_for_fetch_and_join(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from mcp.server.context import ServerRequestContext
    from mcp.types import ListToolsResult, PaginatedRequestParams
    from starlette.requests import Request

    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from litellm.proxy.mcp_server.scope_challenge import HEADER_DEADLINE_KEY, MCPHeaderDeadline
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    manager: Final = MCPServerManager()
    monkeypatch.setattr(manager, "_list_caching_enabled", True)
    monkeypatch.setattr(manager, "_tools_list_cache_ttl", 60)
    monkeypatch.setattr(manager._tool_discovery_cache, "_ttl", 60)
    server: Final = MCPServer(
        server_id="analytics-id",
        name="analytics",
        server_name="analytics",
        alias="analytics",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        timeout=120.0,
    )
    loop: Final = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "time", lambda: 0.0)
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def fetch(_params: PaginatedRequestParams) -> ListToolsResult:
        started.set()
        await release.wait()
        return ListToolsResult(tools=[])

    client: Final = AsyncMock()
    client.list_tools_page.side_effect = fetch

    async def run(deadline: MCPHeaderDeadline) -> None:
        context: Final = ServerRequestContext(
            session=MagicMock(),
            lifespan_context={},
            protocol_version="2025-11-25",
            method="tools/list",
            request=Request({"type": "http", HEADER_DEADLINE_KEY: deadline}),
        )
        token: Final = active_mcp_request_ctx_var.set(context)
        try:
            await manager._list_upstream_tools(
                server, client, PaginatedRequestParams(), lambda _: (server.server_id, None), use_cache=True
            )
        finally:
            active_mcp_request_ctx_var.reset(token)

    first, second, hit = MCPHeaderDeadline(), MCPHeaderDeadline(), MCPHeaderDeadline()
    client.discovery_auth_fingerprint.return_value = "fingerprint"
    leader: Final = asyncio.create_task(run(first))
    await started.wait()
    follower: Final = asyncio.create_task(run(second))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(leader, follower)
    await run(hit)
    assert (first.end, second.end, hit.end) == (150.0, 150.0, 30.0)
    client.list_tools_page.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_before_extend", [False, True])
async def test_queued_same_session_request_survives_extended_holder_deadline(
    monkeypatch: pytest.MonkeyPatch, queue_before_extend: bool
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, header_deadline, session_turn
    from litellm.proxy.proxy_server import _stream_mcp_asgi_response

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    offset: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + offset[0])

    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    session_lock: Final = asyncio.Lock()
    holder_acquired: Final = asyncio.Event()
    allow_extend: Final = asyncio.Event()
    holder_extended: Final = asyncio.Event()
    holder_done: Final = asyncio.Event()
    waiter_queued: Final = asyncio.Event()

    async def tool_handler(scope: Scope, receive: Receive, send: Send) -> None:
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            holder_acquired.set()
            await allow_extend.wait()
            deadline: Final = header_deadline(scope)
            assert deadline is not None
            deadline.extend(48.0, listing=False)
            holder_extended.set()
            await holder_done.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"tool-ok", "more_body": False})

    async def ping_handler(scope: Scope, receive: Receive, send: Send) -> None:
        waiter_queued.set()
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"pong", "more_body": False})

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    tool_task: Final = asyncio.create_task(_stream_mcp_asgi_response(tool_handler, {"type": "http"}, receive))
    await holder_acquired.wait()

    if not queue_before_extend:
        allow_extend.set()
        await holder_extended.wait()

    offset[0] = 3.0
    ping_task: Final = asyncio.create_task(_stream_mcp_asgi_response(ping_handler, {"type": "http"}, receive))
    await waiter_queued.wait()
    await asyncio.sleep(0)

    if queue_before_extend:
        allow_extend.set()
        await holder_extended.wait()

    offset[0] = 34.0
    await asyncio.sleep(0.02)
    assert not tool_task.done()
    assert not ping_task.done()

    offset[0] = 42.0
    holder_done.set()
    tool_resp, ping_resp = await asyncio.wait_for(asyncio.gather(tool_task, ping_task), timeout=1.0)
    assert tool_resp.status_code == 200
    assert ping_resp.status_code == 200


@pytest.mark.asyncio
async def test_queued_second_slow_tool_extends_own_deadline_and_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, header_deadline, session_turn
    from litellm.proxy.proxy_server import _stream_mcp_asgi_response

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    offset: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + offset[0])

    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    session_lock: Final = asyncio.Lock()
    first_extended: Final = asyncio.Event()
    first_done: Final = asyncio.Event()
    second_queued: Final = asyncio.Event()
    second_extended: Final = asyncio.Event()
    second_done: Final = asyncio.Event()
    third_queued: Final = asyncio.Event()

    async def first_tool(scope: Scope, receive: Receive, send: Send) -> None:
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            deadline: Final = header_deadline(scope)
            assert deadline is not None
            deadline.extend(48.0, listing=False)
            first_extended.set()
            await first_done.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"one", "more_body": False})

    async def second_tool(scope: Scope, receive: Receive, send: Send) -> None:
        second_queued.set()
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            deadline: Final = header_deadline(scope)
            assert deadline is not None
            deadline.extend(60.0, listing=False)
            second_extended.set()
            await second_done.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"two", "more_body": False})

    async def third_ping(scope: Scope, receive: Receive, send: Send) -> None:
        third_queued.set()
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"three", "more_body": False})

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    t1: Final = asyncio.create_task(_stream_mcp_asgi_response(first_tool, {"type": "http"}, receive))
    await first_extended.wait()
    offset[0] = 2.0
    t2: Final = asyncio.create_task(_stream_mcp_asgi_response(second_tool, {"type": "http"}, receive))
    await second_queued.wait()
    await asyncio.sleep(0)
    t3: Final = asyncio.create_task(_stream_mcp_asgi_response(third_ping, {"type": "http"}, receive))
    await third_queued.wait()
    await asyncio.sleep(0)

    offset[0] = 42.0
    first_done.set()
    await asyncio.wait_for(second_extended.wait(), timeout=1.0)

    offset[0] = 95.0
    await asyncio.sleep(0.02)
    assert not t2.done()
    assert not t3.done()

    second_done.set()
    r1, r2, r3 = await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=1.0)
    assert (r1.status_code, r2.status_code, r3.status_code) == (200, 200, 200)


@pytest.mark.asyncio
async def test_queued_request_behind_unextended_hang_keeps_30s_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, header_deadline, session_turn
    from litellm.proxy.proxy_server import _stream_mcp_asgi_response

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    offset: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + offset[0])

    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    session_lock: Final = asyncio.Lock()
    holder_entered: Final = asyncio.Event()
    waiter_entered: Final = asyncio.Event()

    async def hung_handler(scope: Scope, receive: Receive, send: Send) -> None:
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            holder_entered.set()
            await asyncio.Future()

    async def queued_hung_handler(scope: Scope, receive: Receive, send: Send) -> None:
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            waiter_entered.set()
            await asyncio.Future()

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    t1: Final = asyncio.create_task(_stream_mcp_asgi_response(hung_handler, {"type": "http"}, receive))
    await holder_entered.wait()
    offset[0] = 5.0
    t2: Final = asyncio.create_task(_stream_mcp_asgi_response(queued_hung_handler, {"type": "http"}, receive))
    await asyncio.sleep(0)

    offset[0] = 31.0
    with pytest.raises(HTTPException) as first_err:
        await asyncio.wait_for(t1, timeout=1.0)
    assert first_err.value.status_code == 504
    await asyncio.wait_for(waiter_entered.wait(), timeout=1.0)

    offset[0] = 36.0
    with pytest.raises(HTTPException) as second_err:
        await asyncio.wait_for(t2, timeout=1.0)
    assert second_err.value.status_code == 504


@pytest.mark.asyncio
async def test_hang_after_queueing_behind_slow_tool_times_out_30s_after_its_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, header_deadline, session_turn
    from litellm.proxy.proxy_server import _stream_mcp_asgi_response

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    offset: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + offset[0])

    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    session_lock: Final = asyncio.Lock()
    tool_extended: Final = asyncio.Event()
    tool_done: Final = asyncio.Event()
    hang_started: Final = asyncio.Event()

    async def slow_tool(scope: Scope, receive: Receive, send: Send) -> None:
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            deadline: Final = header_deadline(scope)
            assert deadline is not None
            deadline.extend(240.0)
            tool_extended.set()
            await tool_done.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"tool-ok", "more_body": False})

    async def hang(scope: Scope, receive: Receive, send: Send) -> None:
        async with session_turn(session_lock, holders, "session", header_deadline(scope)):
            hang_started.set()
            await asyncio.Future()

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    tool_task: Final = asyncio.create_task(_stream_mcp_asgi_response(slow_tool, {"type": "http"}, receive))
    await tool_extended.wait()
    offset[0] = 3.0
    hang_task: Final = asyncio.create_task(_stream_mcp_asgi_response(hang, {"type": "http"}, receive))
    await asyncio.sleep(0.02)

    offset[0] = 40.0
    await asyncio.sleep(0.02)
    assert not hang_task.done()

    offset[0] = 45.0
    tool_done.set()
    await asyncio.wait_for(hang_started.wait(), timeout=1.0)
    assert (await tool_task).status_code == 200

    offset[0] = 74.0
    await asyncio.sleep(0.02)
    assert not hang_task.done()

    offset[0] = 76.0
    with pytest.raises(HTTPException) as err:
        await asyncio.wait_for(hang_task, timeout=1.0)
    assert err.value.status_code == 504
    await asyncio.wait_for(session_lock.acquire(), timeout=1.0)


@pytest.mark.asyncio
async def test_every_request_queued_behind_a_slow_tool_gets_30s_from_its_own_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    tool, second, third = MCPHeaderDeadline(), MCPHeaderDeadline(), MCPHeaderDeadline()
    finish: Final = {id(d): asyncio.Event() for d in (tool, second, third)}

    async def hold(deadline: MCPHeaderDeadline, timeout: float | None = None) -> None:
        async with session_turn(lock, holders, "session", deadline):
            if timeout is not None:
                deadline.extend(timeout)
            await finish[id(deadline)].wait()

    async def settle() -> None:
        for _ in range(5):
            await asyncio.sleep(0)

    tasks: Final = [asyncio.create_task(hold(tool, 240.0))]
    await settle()
    tasks.extend(asyncio.create_task(hold(d)) for d in (second, third))
    await settle()
    assert (tool.end, second.end, third.end) == (270.0, 300.0, 300.0)

    now[0] = 240.0
    finish[id(tool)].set()
    await settle()
    assert (second.end, third.end) == (270.0, 300.0)

    now[0] = 265.0
    finish[id(second)].set()
    await settle()
    assert third.end == 295.0

    finish[id(third)].set()
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize(("slow_ends", "queued_until"), [(29.0, 55.0), (45.0, 75.0), (54.0, 84.0), (56.0, 86.0)])
async def test_waiting_behind_a_slow_call_does_not_use_up_the_requests_own_30s(
    monkeypatch: pytest.MonkeyPatch, slow_ends: float, queued_until: float
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    slow: Final = MCPHeaderDeadline()
    async with session_turn(lock, holders, "session", slow):
        slow.extend(240.0)
        now[0] = 25.0
        queued: Final = MCPHeaderDeadline()

        async def take_turn() -> float:
            async with session_turn(lock, holders, "session", queued):
                return queued.end

        waiting: Final = asyncio.create_task(take_turn())
        await asyncio.sleep(0)
        now[0] = slow_ends
        answered: Final = loop.create_future()
        answered.set_result(None)
        await slow.wait(answered)
    assert await waiting == queued_until


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrives", "quick_requests", "while_waiting", "in_its_turn"),
    [(31.0, 1, 90.0, 110.0), (31.0, 3, 90.0, 110.0), (61.0, 1, 91.0, 91.0)],
)
async def test_quick_requests_ahead_do_not_take_away_the_30s_owed_after_a_slow_call(
    monkeypatch: pytest.MonkeyPatch, arrives: float, quick_requests: int, while_waiting: float, in_its_turn: float
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    slow_done, quick_done = asyncio.Event(), asyncio.Event()

    async def slow_call() -> None:
        deadline: Final = MCPHeaderDeadline()
        async with session_turn(lock, holders, "session", deadline):
            deadline.extend(240.0)
            await slow_done.wait()

    async def quick_request(deadline: MCPHeaderDeadline) -> None:
        async with session_turn(lock, holders, "session", deadline):
            answered: Final = loop.create_future()
            answered.set_result(None)
            await deadline.wait(answered)
            await quick_done.wait()

    async def take_turn(deadline: MCPHeaderDeadline) -> float:
        async with session_turn(lock, holders, "session", deadline):
            return deadline.end

    async def settle() -> None:
        for _ in range(10):
            await asyncio.sleep(0)

    ahead: Final = [asyncio.create_task(slow_call())]
    await settle()
    now[0] = 31.0
    ahead.extend(asyncio.create_task(quick_request(MCPHeaderDeadline())) for _ in range(quick_requests))
    await settle()
    if arrives > 60.0:
        now[0] = 60.0
        slow_done.set()
        await settle()
    now[0] = arrives
    last: Final = MCPHeaderDeadline()
    waiting: Final = asyncio.create_task(take_turn(last))
    await settle()
    now[0] = max(arrives, 60.0)
    slow_done.set()
    await settle()
    assert last.end == while_waiting

    now[0] = 80.0
    quick_done.set()
    assert await waiting == in_its_turn
    await asyncio.gather(*ahead)


@pytest.mark.asyncio
async def test_hung_request_sent_after_a_slow_call_ended_does_not_hold_the_next_one_past_30s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    async with session_turn(lock, holders, "session", MCPHeaderDeadline()):
        holders["session"].extend(240.0)
        now[0] = 45.0

    now[0] = 50.0
    hung: Final = MCPHeaderDeadline()
    now[0] = 50.5
    async with session_turn(lock, holders, "session", hung):
        now[0] = 52.0
        queued: Final = MCPHeaderDeadline()

        async def take_turn() -> float:
            async with session_turn(lock, holders, "session", queued):
                return queued.end

        waiting: Final = asyncio.create_task(take_turn())
        await asyncio.sleep(0)
        assert (hung.end, queued.end) == (80.0, 82.0)
        now[0] = 80.0
    assert await waiting == 82.0


@pytest.mark.asyncio
async def test_waiting_behind_quick_requests_only_keeps_30s_from_arrival(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    first, second, last = MCPHeaderDeadline(), MCPHeaderDeadline(), MCPHeaderDeadline()
    second_done: Final = asyncio.Event()
    ends: Final[list[float]] = []

    async def take_turn(deadline: MCPHeaderDeadline, done: asyncio.Event | None = None) -> None:
        async with session_turn(lock, holders, "session", deadline):
            ends.append(deadline.end)
            if done is not None:
                await done.wait()

    async with session_turn(lock, holders, "session", first):
        tasks: Final = [asyncio.create_task(take_turn(second, second_done)), asyncio.create_task(take_turn(last))]
        await asyncio.sleep(0)
        now[0] = 10.0
    for _ in range(5):
        await asyncio.sleep(0)
    assert last.end == 30.0
    now[0] = 20.0
    second_done.set()
    await asyncio.gather(*tasks)
    assert ends == [30.0, 30.0]


@pytest.mark.asyncio
async def test_hang_after_a_finished_slow_tool_does_not_keep_the_next_request_past_30s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    tool: Final = MCPHeaderDeadline()
    async with session_turn(lock, holders, "session", tool):
        tool.extend(240.0)

    now[0] = 50.0
    async with session_turn(lock, holders, "session", MCPHeaderDeadline()):
        ping: Final = MCPHeaderDeadline()

        async def queued() -> None:
            async with session_turn(lock, holders, "session", ping):
                pass

        waiting: Final = asyncio.create_task(queued())
        await asyncio.sleep(0)
        assert ping.end == 80.0
    await waiting


@pytest.mark.asyncio
@pytest.mark.parametrize(("answered_at", "queued_until"), [(0.0, 32.0), (29.0, 32.0), (31.0, 300.0), (None, 300.0)])
async def test_only_a_call_still_unanswered_at_30s_gives_the_request_behind_it_more_time(
    monkeypatch: pytest.MonkeyPatch, answered_at: float | None, queued_until: float
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    now: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    slow, queued = MCPHeaderDeadline(), MCPHeaderDeadline()

    async def wait_in_line() -> None:
        async with session_turn(lock, holders, "session", queued):
            pass

    async with session_turn(lock, holders, "session", slow):
        slow.extend(240.0)
        now[0] = 2.0
        queued = MCPHeaderDeadline()
        waiting: Final = asyncio.create_task(wait_in_line())
        await asyncio.sleep(0)
        if answered_at is not None:
            now[0] = answered_at
            answered: Final = loop.create_future()
            answered.set_result(None)
            await slow.wait(answered)
        assert queued.end == queued_until
    await waiting


@pytest.mark.asyncio
async def test_request_arriving_as_one_turn_hands_over_to_the_next_waits_for_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    loop: Final = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "time", lambda: 0.0)
    lock: Final = asyncio.Lock()
    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    release: Final = asyncio.Event()
    arriving: Final = MCPHeaderDeadline()

    async def take_turn(deadline: MCPHeaderDeadline, timeout: float) -> None:
        async with session_turn(lock, holders, "session", deadline):
            deadline.extend(timeout)
            await release.wait()

    async with session_turn(lock, holders, "session", MCPHeaderDeadline()):
        following: Final = asyncio.create_task(take_turn(MCPHeaderDeadline(), 240.0))
        await asyncio.sleep(0)
        last: Final = asyncio.create_task(take_turn(arriving, 1.0))
    assert not lock.locked()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert arriving.end == 300.0
    release.set()
    await asyncio.gather(following, last)


@pytest.mark.asyncio
async def test_cancelled_queued_waiter_cleans_up_without_releasing_holder_lock() -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline, session_turn

    holders: Final[dict[str, MCPHeaderDeadline]] = {}
    session_lock: Final = asyncio.Lock()
    holder_acquired: Final = asyncio.Event()
    release_holder: Final = asyncio.Event()
    holder_deadline: Final = MCPHeaderDeadline()
    waiter_deadline: Final = MCPHeaderDeadline()

    async def holder() -> None:
        async with session_turn(session_lock, holders, "session", holder_deadline):
            holder_deadline.extend(60.0, listing=False)
            holder_acquired.set()
            await release_holder.wait()

    async def waiter() -> None:
        async with session_turn(session_lock, holders, "session", waiter_deadline):
            pass

    holder_task: Final = asyncio.create_task(holder())
    await holder_acquired.wait()
    waiter_task: Final = asyncio.create_task(waiter())
    await asyncio.sleep(0)
    assert waiter_deadline.extended

    waiter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_task
    assert session_lock.locked()

    release_holder.set()
    await holder_task
    assert not session_lock.locked()
