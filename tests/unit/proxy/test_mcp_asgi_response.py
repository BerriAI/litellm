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
            headers={
                "WWW-Authenticate": "Bearer authorization_uri=https://example.test/auth"
            },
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
    assert exc_info.value.headers == {
        "WWW-Authenticate": "Bearer authorization_uri=https://example.test/auth"
    }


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
        header_deadline_from_scope,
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
                header_deadline=header_deadline_from_scope(req_scope),
            )
            scoped: Final[Scope] = {**req_scope, SCOPE_RESPONSE_KEY: gate}
            await session_manager.handle_request(scoped, req_receive, gate)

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
async def test_slow_oauth_tool_call_exceeding_server_timeout_returns_504_and_cancels_handler(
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
        with pytest.raises(HTTPException) as exc_info:
            await asyncio.wait_for(task, timeout=2.0)
        await asyncio.wait_for(upstream_cancelled.wait(), timeout=2.0)

    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == "MCP handler did not respond in time"
    assert upstream_cancelled.is_set()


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
@pytest.mark.parametrize(
    ("server_timeout", "client_timeout", "elapsed_seconds"),
    [
        pytest.param(150.0, 60.0, 60.0, id="explicit-server-timeout"),
        pytest.param(None, 120.0, 75.0, id="fallback-to-mcp-client-timeout"),
    ],
)
async def test_mcp_forward_as_path_wires_scoped_server_timeout_into_streamable_http_handler(
    monkeypatch: pytest.MonkeyPatch,
    server_timeout: float | None,
    client_timeout: float,
    elapsed_seconds: float,
) -> None:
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
    monkeypatch.setattr(server_module, "MCP_CLIENT_TIMEOUT", client_timeout)

    manager: Final = MCPServerManager()
    scoped_server: Final = MCPServer(
        server_id="analytics-id",
        name="analytics",
        server_name="analytics",
        alias="analytics",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        timeout=server_timeout,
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
    release_headers: Final = asyncio.Event()

    async def fake_stateless_handle_request(_scope: Scope, _receive: Receive, local_send: Send) -> None:
        header_task: Final = asyncio.create_task(
            local_send({"type": "http.response.start", "status": 200, "headers": []})
        )
        await asyncio.sleep(0)
        handler_waiting.set()
        await release_headers.wait()
        if isinstance(local_send, server_module.OAuthScopeResponse):
            local_send.allow()
        await header_task
        await local_send({"type": "http.response.body", "body": b"scoped-ok", "more_body": False})

    monkeypatch.setattr(server_module.session_manager_stateless, "handle_request", fake_stateless_handle_request)

    body_bytes: Final = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"run_report","arguments":{}}}'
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
    elapsed[0] = elapsed_seconds
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not forward_task.done()
    release_headers.set()
    response: Final = await asyncio.wait_for(forward_task, timeout=2.0)
    chunks: Final = [chunk async for chunk in response.body_iterator]
    assert response.status_code == 200
    assert chunks == [b"scoped-ok"]


@pytest.mark.asyncio
async def test_header_deadline_returns_result_when_future_completes_on_timeout_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import MCPHeaderDeadline

    loop: Final = asyncio.get_running_loop()
    real_time: Final = loop.time
    elapsed: Final = [0.0]
    monkeypatch.setattr(loop, "time", lambda: real_time() + elapsed[0])

    deadline: Final = MCPHeaderDeadline(30.0)
    ready: Final[asyncio.Future[str]] = loop.create_future()
    wait_task: Final = asyncio.create_task(deadline.wait(ready))
    await asyncio.sleep(0)

    ready.set_result("headers-arrived")
    elapsed[0] = 31.0
    assert await asyncio.wait_for(wait_task, timeout=1.0) == "headers-arrived"


@pytest.mark.asyncio
async def test_stream_mcp_asgi_response_returns_504_without_spinning_on_pre_header_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.scope_challenge import HEADER_DEADLINE_SCOPE_KEY, MCPHeaderDeadline

    loop: Final = asyncio.get_running_loop()
    now: Final = [loop.time()]

    def fake_time() -> float:
        now[0] += 0.01
        return now[0]

    monkeypatch.setattr(loop, "time", fake_time)
    deadline: Final = MCPHeaderDeadline(10.0)

    async def handle_fn(_scope: Scope, _receive: Receive, _send: Send) -> None:
        await asyncio.sleep(0)
        raise TimeoutError("inner pre-header timeout")

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    with pytest.raises(HTTPException) as exc_info:
        await _stream_mcp_asgi_response(
            handle_fn,
            {"type": "http", "method": "POST", "path": "/mcp", "headers": [], HEADER_DEADLINE_SCOPE_KEY: deadline},
            receive,
            header_timeout=10.0,
        )

    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == "MCP handler did not respond in time"
    assert deadline.remaining() > 9.0
