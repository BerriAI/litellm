import asyncio
import base64
import importlib
import json
import logging
import os
import queue
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from pathlib import Path
from types import ModuleType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import anyio
import httpx2
import pytest
from mcp import MCPError
from mcp.client.session import ClientRequestContext, ElicitationFnT
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import Context
from mcp.server.mcpserver import MCPServer as UpstreamServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.message import SessionMessage
from mcp.types import (
    CONNECTION_CLOSED,
    INVALID_PARAMS,
    REQUEST_TIMEOUT,
    URL_ELICITATION_REQUIRED,
    CallToolRequestParams,
    CallToolResult,
    DiscoverResult,
    ElicitRequestParams,
    ElicitResult,
    ErrorData,
    Implementation,
    InitializeResult,
    JSONRPCError,
    JSONRPCMessage,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    ListToolsResult,
    LoggingMessageNotificationParams,
    PaginatedRequestParams,
    ServerCapabilities,
    TextContent,
)
from mcp_types.version import LATEST_HANDSHAKE_VERSION
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

# Add the parent directory to the path so we can import litellm
import litellm.mcp_client.client as mcp_client_module
from litellm.mcp_client.client import (
    MCPClient,
    MCPSigV4Auth,
    PersistentMCPSession,
    ToolListingSession,
    _first_non_cancelled_cause,
    _TransportContext,
    _TransportStreams,
    as_mcp_read_timeout,
    strip_auth_scheme,
)
from litellm.proxy.mcp_server.faults.list_outcomes import (
    ServerListFault,
    classify_list_exception,
    list_fault_http_status,
    upstream_rate_limit,
)
from litellm.proxy.mcp_server.mcp_server_manager import (
    _format_byok_openapi_auth_header,
)
from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import StaticHeaderAuth
from litellm.types.mcp import MCPAuth, MCPStdioConfig, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests._support.clock_loops import AutojumpClockLoop, ManualClockLoop
from tests._support.mcp_count_tool_upstream import count_tool_upstream, methods_received

_JSONRPC_MESSAGE_ADAPTER: Final = TypeAdapter(JSONRPCMessage)


@pytest.mark.asyncio
async def test_tool_continuation_reaches_modern_upstream() -> None:
    from mcp.types import ElicitResult, TextContent

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        if payload.method == "server/discover":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "supportedVersions": ["2026-07-28"],
                        "capabilities": {"tools": {}},
                        "resultType": "complete",
                        "cacheScope": "private",
                        "ttlMs": 0,
                    },
                },
            )
        if payload.method == "tools/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "tools": [{"name": "confirm", "inputSchema": {"type": "object"}}],
                        "resultType": "complete",
                        "cacheScope": "private",
                        "ttlMs": 0,
                    },
                },
            )
        assert payload.method == "tools/call"
        assert payload.params is not None
        assert payload.params.get("requestState") == "opaque-upstream-state"
        assert payload.params.get("inputResponses") == {"confirmation": {"action": "accept"}}
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    "resultType": "complete",
                    "content": [{"type": "text", "text": "confirmed"}],
                    "isError": False,
                },
            },
        )

    client: Final = _MockTransportClient(respond, server_url="https://example.com/mcp", protocol_version="2026-07-28")
    result: Final = await client.call_tool(
        CallToolRequestParams(
            name="confirm",
            request_state="opaque-upstream-state",
            input_responses={"confirmation": ElicitResult(action="accept")},
        ),
        raise_on_error=True,
    )
    assert isinstance(result, CallToolResult)
    assert result.content == [TextContent(type="text", text="confirmed")]
    assert result.is_error is False


@pytest.mark.asyncio
@pytest.mark.parametrize("modern_caller", [False, True])
@pytest.mark.parametrize(
    "elicitation_mode,sampling", [("form", False), ("form", True), ("url", False), ("url", True), ("none", True)]
)
async def test_modern_input_request_uses_existing_elicitation_callback(
    modern_caller: bool, sampling: bool, elicitation_mode: str
) -> None:
    from queue import SimpleQueue

    from mcp.types import (
        CreateMessageRequestParams,
        CreateMessageResult,
        ElicitRequestParams,
        ElicitResult,
        TextContent,
    )

    from litellm.proxy.mcp_server.interactions import BoundInputRequiredResult

    observed: Final[SimpleQueue[str]] = SimpleQueue()
    sampled: Final = CreateMessageResult(
        role="assistant", content=TextContent(type="text", text="sampled"), model="test"
    )
    expected_responses: Final = {
        **({"consent": {"action": "accept"}} if elicitation_mode != "none" else {}),
        **({"sample": sampled.model_dump(by_alias=True, exclude_none=True)} if sampling else {}),
    }

    async def elicit(context: object, params: ElicitRequestParams) -> ElicitResult:
        if params.mode == "url":
            assert params.elicitation_id, "Legacy URL input must carry its required elicitation ID"
        observed.put(params.message)
        return ElicitResult(action="accept")

    async def sample(context: object, params: CreateMessageRequestParams) -> CreateMessageResult:
        assert params.max_tokens == 10
        observed.put("sample")
        return sampled

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        if payload.method == "server/discover":
            result = {
                "supportedVersions": ["2026-07-28"],
                "capabilities": {"tools": {}},
                "resultType": "complete",
                "cacheScope": "private",
                "ttlMs": 0,
            }
        elif payload.method == "tools/list":
            result = {
                "tools": [{"name": "confirm", "inputSchema": {"type": "object"}}],
                "resultType": "complete",
                "cacheScope": "private",
                "ttlMs": 0,
            }
        elif not (payload.params or {}).get("requestState"):
            result = {
                "resultType": "input_required",
                "requestState": "pending",
                "inputRequests": {
                    **(
                        {
                            "consent": {
                                "method": "elicitation/create",
                                "params": {
                                    "message": "Confirm operation",
                                    **(
                                        {"mode": "form", "requestedSchema": {"type": "object", "properties": {}}}
                                        if elicitation_mode == "form"
                                        else {"mode": "url", "url": "https://example.com/confirm"}
                                    ),
                                },
                            }
                        }
                        if elicitation_mode != "none"
                        else {}
                    ),
                    **(
                        {"sample": {"method": "sampling/createMessage", "params": {"messages": [], "maxTokens": 10}}}
                        if sampling
                        else {}
                    ),
                },
            }
        else:
            assert (payload.params or {}).get("requestState") == "pending"
            assert (payload.params or {}).get("inputResponses") == expected_responses
            result = {"resultType": "complete", "content": [{"type": "text", "text": "confirmed"}], "isError": False}
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": result})

    client: Final = _MockTransportClient(
        respond,
        server_url="https://example.com/mcp",
        protocol_version="2026-07-28",
        elicitation_callback=elicit,
        sampling_callback=sample,
    )
    result: Final = await client.call_tool(
        CallToolRequestParams(name="confirm", arguments={}), raise_on_error=True, allow_input_required=modern_caller
    )
    if modern_caller and elicitation_mode != "none":
        assert isinstance(result, BoundInputRequiredResult)
        assert tuple(result.input_requests or {}) == ("consent",)
        assert result.gateway_responses == ({"sample": sampled} if sampling else None)
        resumed: Final = await client.call_tool(
            CallToolRequestParams(
                name="confirm",
                arguments={},
                request_state=result.request_state,
                input_responses={"consent": ElicitResult(action="accept"), **(result.gateway_responses or {})},
            ),
            raise_on_error=True,
            allow_input_required=True,
        )
        assert isinstance(resumed, CallToolResult)
        assert resumed.content == [TextContent(type="text", text="confirmed")]
    else:
        assert isinstance(result, CallToolResult)
        assert result.content == [TextContent(type="text", text="confirmed")]
    assert sorted(observed.get_nowait() for _ in range(observed.qsize())) == sorted(
        ([] if modern_caller or elicitation_mode == "none" else ["Confirm operation"])
        + (["sample"] if sampling else [])
    )


def _initialized(instructions: str | None = None) -> InitializeResult:
    return InitializeResult(
        protocol_version=LATEST_HANDSHAKE_VERSION,
        capabilities=ServerCapabilities(),
        server_info=Implementation(name="test", version="1"),
        instructions=instructions,
    )


class _MockTransportClient(MCPClient):
    """An MCPClient whose streamable-HTTP transport runs on an httpx2 MockTransport."""

    def __init__(
        self,
        respond,
        *,
        http_transport: httpx2.AsyncBaseTransport | None = None,
        transport_context: Callable[[str, httpx2.AsyncClient], _TransportContext] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._respond = respond
        self._http_transport = http_transport
        self._transport_context = transport_context

    def _create_transport_context(self) -> tuple[_TransportContext, httpx2.AsyncClient]:
        transport: Final = self._http_transport or httpx2.MockTransport(self._respond)
        http_client: Final = self._create_httpx_client_factory(transport=transport)(
            headers=self._get_auth_headers(), timeout=httpx2.Timeout(self.timeout)
        )
        if self._transport_context is not None:
            return self._transport_context(self.server_url, http_client), http_client
        return streamable_http_client(self.server_url, http_client=http_client), http_client


def _post_status_responder(failure_method: str, status_code: int) -> Callable[[httpx2.Request], httpx2.Response]:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, (JSONRPCRequest, JSONRPCNotification))
        if payload.method == "initialize":
            assert isinstance(payload, JSONRPCRequest)
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": LATEST_HANDSHAKE_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "status", "version": "1"},
                    },
                },
            )
        if payload.method == failure_method:
            return httpx2.Response(status_code, headers={"Retry-After": "7"})
        if payload.method == "tools/list":
            assert isinstance(payload, JSONRPCRequest)
            return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": {"tools": []}})
        return httpx2.Response(202)

    return respond


class _FakeExceptionGroup(Exception):
    """Duck-typed stand-in for an anyio/builtin ExceptionGroup.

    The production unwrapper reads ``.exceptions`` rather than depending on the
    builtin ``ExceptionGroup`` type, so this exercises the same code path on
    every Python version.
    """

    def __init__(self, message, exceptions):
        super().__init__(message)
        self.exceptions = tuple(exceptions)


class TestMCPClient:
    """Test MCP Client stdio functionality"""

    def test_mcp_client_stdio_init(self):
        """Test MCPClient initialization with stdio config"""
        stdio_config = MCPStdioConfig(command="python", args=["-m", "my_mcp_server"], env={"DEBUG": "1"})

        client = MCPClient(transport_type=MCPTransport.stdio, stdio_config=stdio_config)

        assert client.transport_type == MCPTransport.stdio
        assert client.stdio_config == stdio_config
        assert client.stdio_config is not None
        assert client.stdio_config.get("command") == "python"
        assert client.stdio_config.get("args") == ["-m", "my_mcp_server"]

    @pytest.mark.asyncio
    async def test_mcp_client_stdio_connect_error(self):
        """Test MCP client stdio connection error handling"""
        # Test missing stdio_config
        client = MCPClient(transport_type=MCPTransport.stdio)

        async def _noop(session):
            return None

        with pytest.raises(ValueError, match="stdio_config is required for stdio transport"):
            await client.run_with_session(_noop)

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.stdio_client")
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_mcp_client_stdio_connect_success(self, mock_session, mock_stdio_client):
        """Test successful stdio connection"""
        # Setup mocks - create proper async context manager
        mock_transport = (MagicMock(), MagicMock())
        mock_stdio_ctx = AsyncMock()
        mock_stdio_ctx.__aenter__.return_value = mock_transport
        mock_stdio_ctx.__aexit__.return_value = None
        mock_stdio_client.return_value = mock_stdio_ctx

        mock_session_instance = AsyncMock()
        mock_session_instance.initialize = AsyncMock(return_value=_initialized())
        mock_session_ctx = AsyncMock()
        mock_session_ctx.__aenter__.return_value = mock_session_instance
        mock_session_ctx.__aexit__.return_value = None
        mock_session.return_value = mock_session_ctx

        stdio_config = MCPStdioConfig(command="python", args=["-m", "my_mcp_server"], env={"DEBUG": "1"})

        client = MCPClient(transport_type=MCPTransport.stdio, stdio_config=stdio_config)

        async def _operation(session):
            return "ok"

        await client.run_with_session(_operation)

        # Verify stdio_client was called with correct parameters
        mock_stdio_client.assert_called_once()
        call_args = mock_stdio_client.call_args[0][0]
        assert call_args.command == "python"
        assert call_args.args == ["-m", "my_mcp_server"]
        assert call_args.env == {"DEBUG": "1"}

    @pytest.mark.asyncio
    @patch.object(mcp_client_module, "streamable_http_client")
    @patch.dict(
        os.environ,
        {
            "SSL_CERT_FILE": "/path/to/custom/ca-bundle.pem",
            "SSL_CERTIFICATE": "/path/to/client-cert.pem",
        },
    )
    async def test_mcp_client_ssl_configuration_from_env(self, mock_streamable_http_client):
        """Test that MCP client uses SSL configuration from environment variables"""
        # Setup mocks - create proper async context manager
        mock_transport = (MagicMock(), MagicMock())
        mock_http_ctx = AsyncMock()
        mock_http_ctx.__aenter__.return_value = mock_transport
        mock_http_ctx.__aexit__.return_value = None
        mock_streamable_http_client.return_value = mock_http_ctx

        # Mock the session
        with patch("litellm.mcp_client.client.ClientSession") as mock_session:
            mock_session_instance = AsyncMock()
            mock_session_instance.initialize = AsyncMock(return_value=_initialized())
            mock_session_ctx = AsyncMock()
            mock_session_ctx.__aenter__.return_value = mock_session_instance
            mock_session_ctx.__aexit__.return_value = None
            mock_session.return_value = mock_session_ctx

            client = MCPClient(
                server_url="https://mcp-server.example.com",
                transport_type=MCPTransport.http,
            )

            async def _operation(session):
                return "ok"

            await client.run_with_session(_operation)

            # Verify streamablehttp_client was called
            mock_streamable_http_client.assert_called_once()
            call_kwargs = mock_streamable_http_client.call_args[1]
            assert "http_client" in call_kwargs
            http_client = call_kwargs["http_client"]
            assert isinstance(http_client, httpx2.AsyncClient)

            # Test the factory still creates a client with proper SSL config
            httpx_factory = client._create_httpx_client_factory()
            test_client = httpx_factory(headers={"test": "header"})

            assert test_client is not None
            assert isinstance(test_client, httpx2.AsyncClient)
            assert test_client.headers is not None
            await test_client.aclose()

    @pytest.mark.asyncio
    @patch.object(mcp_client_module, "sse_client")
    async def test_mcp_client_ssl_verify_parameter(self, mock_sse_client):
        """Test that MCP client uses ssl_verify parameter when provided"""
        # Setup mocks - create proper async context manager
        mock_transport = (MagicMock(), MagicMock())
        mock_sse_ctx = AsyncMock()
        mock_sse_ctx.__aenter__.return_value = mock_transport
        mock_sse_ctx.__aexit__.return_value = None
        mock_sse_client.return_value = mock_sse_ctx

        # Mock the session
        with patch("litellm.mcp_client.client.ClientSession") as mock_session:
            mock_session_instance = AsyncMock()
            mock_session_instance.initialize = AsyncMock(return_value=_initialized())
            mock_session_ctx = AsyncMock()
            mock_session_ctx.__aenter__.return_value = mock_session_instance
            mock_session_ctx.__aexit__.return_value = None
            mock_session.return_value = mock_session_ctx

            # Test with ssl_verify=False
            client = MCPClient(
                server_url="https://mcp-server.example.com",
                transport_type=MCPTransport.sse,
                ssl_verify=False,
            )

            async def _operation(session):
                return "ok"

            await client.run_with_session(_operation)

            # Verify sse_client was called
            mock_sse_client.assert_called_once()
            call_kwargs = mock_sse_client.call_args[1]

            # Verify httpx_client_factory was passed
            assert "httpx_client_factory" in call_kwargs
            httpx_factory = call_kwargs["httpx_client_factory"]

            # Test the factory creates a client with SSL verification disabled
            # When ssl_verify=False, the factory should disable SSL verification
            test_client = httpx_factory(headers={"test": "header"})

            # Verify the client was created successfully
            assert test_client is not None
            assert isinstance(test_client, httpx2.AsyncClient)
            # Verify it has the expected properties
            assert test_client.headers is not None
            # Clean up
            await test_client.aclose()

    @pytest.mark.asyncio
    @patch.object(mcp_client_module, "streamable_http_client")
    async def test_mcp_client_ssl_verify_custom_path(self, mock_streamable_http_client):
        """Test that MCP client uses custom CA bundle path from ssl_verify parameter"""
        # Setup mocks - create proper async context manager
        mock_transport = (MagicMock(), MagicMock())
        mock_http_ctx = AsyncMock()
        mock_http_ctx.__aenter__.return_value = mock_transport
        mock_http_ctx.__aexit__.return_value = None
        mock_streamable_http_client.return_value = mock_http_ctx

        # Mock the session
        with patch("litellm.mcp_client.client.ClientSession") as mock_session:
            mock_session_instance = AsyncMock()
            mock_session_instance.initialize = AsyncMock(return_value=_initialized())
            mock_session_ctx = AsyncMock()
            mock_session_ctx.__aenter__.return_value = mock_session_instance
            mock_session_ctx.__aexit__.return_value = None
            mock_session.return_value = mock_session_ctx

            # Test with custom CA bundle path
            custom_ca_path = "/custom/path/to/ca-bundle.pem"
            client = MCPClient(
                server_url="https://mcp-server.example.com",
                transport_type=MCPTransport.http,
                ssl_verify=custom_ca_path,
            )

            async def _operation(session):
                return "ok"

            await client.run_with_session(_operation)

            # Verify streamablehttp_client was called
            mock_streamable_http_client.assert_called_once()
            call_kwargs = mock_streamable_http_client.call_args[1]
            assert "http_client" in call_kwargs
            http_client = call_kwargs["http_client"]
            assert isinstance(http_client, httpx2.AsyncClient)

            httpx_factory = client._create_httpx_client_factory()
            test_client = httpx_factory(headers={"test": "header"})

            assert test_client is not None
            assert isinstance(test_client, httpx2.AsyncClient)
            assert test_client.headers is not None
            await test_client.aclose()

    def test_token_auth_header_generation(self):
        """Test that token auth generates correct Authorization header"""
        client = MCPClient(
            server_url="http://example.com/sse",
            transport_type="sse",
            auth_type=MCPAuth.token,
            auth_value="my-secret-token",
        )

        headers = client._get_auth_headers()

        assert "Authorization" in headers
        assert headers["Authorization"] == "token my-secret-token"

    def test_token_auth_compatibility_with_existing_auth_types(self):
        """Verify existing auth types are not affected by token auth addition"""
        # Test bearer token
        client = MCPClient(
            server_url="http://example.com/sse",
            transport_type="sse",
            auth_type=MCPAuth.bearer_token,
            auth_value="bearer-token",
        )
        headers = client._get_auth_headers()
        assert headers["Authorization"] == "Bearer bearer-token"

        # Test API key
        client = MCPClient(
            server_url="http://example.com/sse",
            transport_type="sse",
            auth_type=MCPAuth.api_key,
            auth_value="api-key",
        )
        headers = client._get_auth_headers()
        assert headers["X-API-Key"] == "api-key"

        # Test basic auth (gets base64 encoded)
        client = MCPClient(
            server_url="http://example.com/sse",
            transport_type="sse",
            auth_type=MCPAuth.basic,
            auth_value="user:pass",
        )
        headers = client._get_auth_headers()
        assert headers["Authorization"].startswith("Basic ")

    def test_token_auth_with_extra_headers(self):
        """Test that token auth works alongside extra headers"""
        client = MCPClient(
            server_url="http://example.com/sse",
            transport_type="sse",
            auth_type=MCPAuth.token,
            auth_value="my-token",
            extra_headers={"X-Custom-Header": "custom-value"},
        )

        headers = client._get_auth_headers()

        assert headers["Authorization"] == "token my-token"
        assert headers["X-Custom-Header"] == "custom-value"

    def test_get_auth_headers_strips_static_header_whitespace(self):
        """
        Static header names/values must be stripped of surrounding whitespace.

        h11 rejects header values with leading/trailing whitespace as an
        "Illegal header value", which silently aborts the MCP connection. A
        stray space in a configured static header value would otherwise make
        every request to that server fail with an opaque error.
        """
        client = MCPClient(
            server_url="http://example.com/mcp",
            transport_type="http",
            extra_headers={"X-Db-Url": " mew://host ", "  X-Pad  ": "v"},
        )

        headers = client._get_auth_headers()

        assert headers["X-Db-Url"] == "mew://host"
        assert headers["X-Pad"] == "v"

    def test_token_auth_enum_value(self):
        """Test that MCPAuth.token enum exists and has correct value"""
        assert hasattr(MCPAuth, "token")
        assert MCPAuth.token.value == "token"


# ---------------------------------------------------------------------------
# _last_initialize_instructions capture
# ---------------------------------------------------------------------------


class TestMCPClientInstructionsCapture:
    """Tests for _last_initialize_instructions capture during session init."""

    def test_initial_value_is_none(self):
        """Fresh client has no cached instructions."""
        client = MCPClient(
            server_url="http://example.com/mcp",
            transport_type="http",
        )
        assert client._last_initialize_instructions is None

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_captures_instructions_from_initialize(self, mock_session_cls):
        """Instructions from upstream initialize() are captured and stripped."""
        client = MCPClient(
            server_url="http://example.com/mcp",
            transport_type="http",
        )

        mock_session = AsyncMock()
        init_result = _initialized("  upstream says hello  ")
        mock_session.initialize = AsyncMock(return_value=init_result)

        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        session_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = session_ctx

        transport_ctx = MagicMock()
        transport_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        transport_ctx.__aexit__ = AsyncMock(return_value=False)

        async def _op(session):
            return "done"

        await client._execute_session_operation(transport_ctx, _op)
        assert client._last_initialize_instructions == "upstream says hello"

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_none_instructions_stays_none(self, mock_session_cls):
        """When upstream returns no instructions the field stays None."""
        client = MCPClient(
            server_url="http://example.com/mcp",
            transport_type="http",
        )

        mock_session = AsyncMock()
        init_result = _initialized()
        mock_session.initialize = AsyncMock(return_value=init_result)

        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        session_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = session_ctx

        transport_ctx = MagicMock()
        transport_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        transport_ctx.__aexit__ = AsyncMock(return_value=False)

        async def _op(session):
            return "done"

        await client._execute_session_operation(transport_ctx, _op)
        assert client._last_initialize_instructions is None


# ---------------------------------------------------------------------------
# Transport error surfacing
# ---------------------------------------------------------------------------


class TestFirstNonCancelledCause:
    """Unwrapping the real cause out of a (possibly nested) exception group."""

    def test_returns_plain_non_cancelled(self):
        err = ValueError("boom")
        assert _first_non_cancelled_cause(err) is err

    def test_returns_none_for_plain_cancelled(self):
        assert _first_non_cancelled_cause(asyncio.CancelledError()) is None

    def test_unwraps_group_to_non_cancelled_leaf(self):
        target = httpx2.ConnectError("refused")
        group = _FakeExceptionGroup("g", [asyncio.CancelledError(), target])
        assert _first_non_cancelled_cause(group) is target

    def test_unwraps_nested_group(self):
        target = httpx2.LocalProtocolError("Illegal header value")
        inner = _FakeExceptionGroup("inner", [asyncio.CancelledError(), target])
        outer = _FakeExceptionGroup("outer", [asyncio.CancelledError(), inner])
        assert _first_non_cancelled_cause(outer) is target

    def test_all_cancelled_returns_none(self):
        group = _FakeExceptionGroup("g", [asyncio.CancelledError(), asyncio.CancelledError()])
        assert _first_non_cancelled_cause(group) is None

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="builtin ExceptionGroup requires 3.11+")
    def test_unwraps_builtin_exception_group(self):
        target = httpx2.ConnectError("refused")
        group = ExceptionGroup("transport failed", [target])  # noqa: F821
        assert _first_non_cancelled_cause(group) is target


class TestExecuteSessionOperationSurfacesTransportError:
    """_execute_session_operation should surface the real transport failure.

    When the upstream transport's task group fails (illegal header, connection
    refused, ...), the in-flight ``session.initialize()`` is cancelled and the
    real error only appears when the transport context exits. The opaque
    ``CancelledError`` must be replaced with that real cause.
    """

    def _make_session(self, mock_session_cls, initialize):
        mock_session = AsyncMock()
        mock_session.initialize = initialize
        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        session_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = session_ctx

    def _make_transport(self, aexit_side_effect):
        transport_ctx = MagicMock()
        transport_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        transport_ctx.__aexit__ = AsyncMock(side_effect=aexit_side_effect)
        return transport_ctx

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_surfaces_connect_error_over_cancelled(self, mock_session_cls):
        client = MCPClient(server_url="http://example.com/mcp", transport_type="http")
        self._make_session(
            mock_session_cls,
            AsyncMock(side_effect=asyncio.CancelledError("cancelled by group")),
        )
        connect_error = httpx2.ConnectError("All connection attempts failed")
        transport_ctx = self._make_transport(_FakeExceptionGroup("transport", [connect_error]))

        async def _op(session):
            return "done"

        with pytest.raises(httpx2.ConnectError):
            await client._execute_session_operation(transport_ctx, _op)

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_genuine_cancellation_is_not_replaced(self, mock_session_cls):
        client = MCPClient(server_url="http://example.com/mcp", transport_type="http")
        self._make_session(mock_session_cls, AsyncMock(side_effect=asyncio.CancelledError()))
        transport_ctx = self._make_transport(_FakeExceptionGroup("teardown", [asyncio.CancelledError()]))

        async def _op(session):
            return "done"

        with pytest.raises(asyncio.CancelledError):
            await client._execute_session_operation(transport_ctx, _op)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_phase", ("early", "late", "mixed"))
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_response_close_preserves_cancellation_and_original_errors(self, session_class, failure_phase):
        closed: Final = asyncio.Event()
        close_error: Final = httpx2.ReadError("response close failed")
        connect_error: Final = httpx2.ConnectError("another request failed before cancellation")
        cancelled: Final = asyncio.CancelledError("caller cancelled")

        class FailingCloseStream(httpx2.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield b"pending"

            async def aclose(self) -> None:
                closed.set()
                raise close_error

        client: Final = MCPClient(server_url="https://example.com/mcp")
        async with client._create_httpx_client_factory(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, stream=FailingCloseStream()))
        )() as http_client:
            response: Final = await http_client.send(http_client.build_request("POST", client.server_url), stream=True)

            async def initialize():
                if failure_phase == "early":
                    await response.aclose()
                raise cancelled

            async def close_transport(*args):
                if failure_phase == "early":
                    return
                try:
                    await response.aclose()
                except httpx2.ReadError as error:
                    failures: Final = [error, connect_error] if failure_phase == "mixed" else [error]
                    raise _FakeExceptionGroup("transport", [_FakeExceptionGroup("reader", failures)])

            self._make_session(session_class, initialize)
            expected: Final = (
                close_error if failure_phase == "early" else connect_error if failure_phase == "mixed" else cancelled
            )
            with pytest.raises(type(expected)) as caught:
                await client._execute_session_operation(self._make_transport(close_transport), AsyncMock(), http_client)
            assert caught.value is expected
            assert closed.is_set()

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_cleanup_error_after_success_is_swallowed(self, mock_session_cls):
        client = MCPClient(server_url="http://example.com/mcp", transport_type="http")
        init_result = _initialized()
        self._make_session(mock_session_cls, AsyncMock(return_value=init_result))
        transport_ctx = self._make_transport(_FakeExceptionGroup("late", [httpx2.ConnectError("late cleanup error")]))

        async def _op(session):
            return "done"

        result = await client._execute_session_operation(transport_ctx, _op)
        assert result == "done"

    @pytest.mark.asyncio
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_session_entry_failure_still_closes_transport(self, session_class):
        failure: Final = RuntimeError("session dispatcher did not start")
        session_class.return_value.__aenter__ = AsyncMock(side_effect=failure)
        closed: Final = asyncio.Event()

        async def close_transport(*args):
            await anyio.lowlevel.checkpoint()
            closed.set()

        transport: Final = self._make_transport(close_transport)
        client: Final = MCPClient(server_url="https://example.com/mcp")
        with pytest.raises(RuntimeError) as caught:
            await client._execute_session_operation(transport, AsyncMock())
        assert caught.value is failure
        assert closed.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("original_error", (False, True))
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_session_exit_cancellation_preserves_original_failure(self, session_class, original_error):
        self._make_session(session_class, AsyncMock(return_value=_initialized()))
        cancelled: Final = asyncio.CancelledError("cancelled while closing session")
        session_class.return_value.__aexit__ = AsyncMock(side_effect=cancelled)
        original: Final = RuntimeError("operation failed")
        transport: Final = self._make_transport(None)
        client: Final = MCPClient(server_url="https://example.com/mcp")

        async def operation(session):
            if original_error:
                raise original
            return "done"

        with pytest.raises(RuntimeError if original_error else asyncio.CancelledError) as caught:
            await client._execute_session_operation(transport, operation)
        assert caught.value is (original if original_error else cancelled)
        transport.__aexit__.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("signal_type", (SystemExit, KeyboardInterrupt))
    @pytest.mark.parametrize("phase", ("session", "transport"))
    @patch("litellm.mcp_client.client.ClientSession")
    async def test_cleanup_preserves_process_exit(self, session_class, phase, signal_type):
        self._make_session(session_class, AsyncMock(return_value=_initialized()))
        signal: Final = signal_type("process stopping")
        if phase == "session":
            session_class.return_value.__aexit__ = AsyncMock(side_effect=signal)
        transport: Final = self._make_transport(signal if phase == "transport" else None)
        client: Final = MCPClient(server_url="https://example.com/mcp")
        with pytest.raises(signal_type) as caught:
            await client._execute_session_operation(transport, AsyncMock(return_value="done"))
        assert caught.value is signal
        transport.__aexit__.assert_awaited_once()

    @patch("litellm.mcp_client.client.ClientSession")
    def test_session_and_termination_share_one_cleanup_deadline(self, session_class):
        self._make_session(session_class, AsyncMock(return_value=_initialized()))
        loop: Final = AutojumpClockLoop()

        async def scenario() -> None:
            deleting: Final = asyncio.Event()

            async def close_session(*args):
                await anyio.sleep(1)

            async def respond(request: httpx2.Request) -> httpx2.Response:
                deleting.set()
                await anyio.sleep_forever()
                raise AssertionError("termination unexpectedly resumed")

            client: Final = MCPClient(server_url="https://example.com/mcp")
            http_client: Final = client._create_httpx_client_factory(transport=httpx2.MockTransport(respond))()
            session_class.return_value.__aexit__ = AsyncMock(side_effect=close_session)

            async def close_transport(*args):
                await http_client.delete(client.server_url)

            before: Final = anyio.current_time()
            try:
                with pytest.raises(asyncio.CancelledError):
                    await client._execute_session_operation(
                        self._make_transport(close_transport),
                        AsyncMock(return_value="completed"),
                        http_client=http_client,
                    )
                assert deleting.is_set()
                assert anyio.current_time() - before == pytest.approx(5)
            finally:
                await http_client.aclose()

        try:
            loop.run_until_complete(scenario())
        finally:
            loop.close()


class TestMCPClientResolvedAuth:
    """A pre-resolved httpx2.Auth is attached to the upstream client's auth= slot."""

    @pytest.mark.asyncio
    async def test_resolved_auth_feeds_the_auth_slot(self):
        resolved = httpx2.Auth()
        client = MCPClient(server_url="https://upstream.example.com", resolved_auth=resolved)
        http_client = client._create_httpx_client_factory()()
        try:
            assert http_client.auth is resolved
        finally:
            await http_client.aclose()

    @pytest.mark.asyncio
    async def test_resolved_auth_takes_precedence_over_aws_auth(self):
        resolved = httpx2.Auth()
        client = MCPClient(
            server_url="https://upstream.example.com",
            resolved_auth=resolved,
            aws_auth=httpx2.Auth(),
        )
        http_client = client._create_httpx_client_factory()()
        try:
            assert http_client.auth is resolved
        finally:
            await http_client.aclose()

    @pytest.mark.asyncio
    async def test_without_resolved_auth_falls_back_to_aws_auth(self):
        aws = httpx2.Auth()
        client = MCPClient(server_url="https://upstream.example.com", aws_auth=aws)
        http_client = client._create_httpx_client_factory()()
        try:
            assert http_client.auth is aws
        finally:
            await http_client.aclose()


def _rendered_log_message(call):
    message = str(call.args[0])
    values = call.args[1:]
    return message % values if values else message


def _all_logged_messages(mock_logger):
    return " ".join(
        _rendered_log_message(call)
        for level in ("info", "debug", "warning", "error", "exception")
        for call in getattr(mock_logger, level).call_args_list
        if call.args
    )


@pytest.mark.asyncio
async def test_call_tool_does_not_log_arguments():
    from mcp.types import CallToolRequestParams

    secret = "ssn-123-45-6789"
    client = MCPClient(server_url="http://test-server")
    client.run_with_session = AsyncMock(return_value=MagicMock())
    params = CallToolRequestParams(name="search_tool", arguments={"input": secret, "model": "gpt-5-mini"})

    with patch.object(mcp_client_module, "verbose_logger") as mock_logger:
        await client.call_tool(params)

    logged = _all_logged_messages(mock_logger)
    assert "search_tool" in logged
    assert secret not in logged
    assert "gpt-5-mini" not in logged


@pytest.mark.asyncio
async def test_get_prompt_does_not_log_arguments():
    from mcp.types import GetPromptRequestParams

    secret = "ssn-987-65-4321"
    client = MCPClient(server_url="http://test-server")
    client.run_with_session = AsyncMock(return_value=MagicMock())
    params = GetPromptRequestParams(name="my_prompt", arguments={"input": secret})

    with patch.object(mcp_client_module, "verbose_logger") as mock_logger:
        await client.get_prompt(params)

    logged = _all_logged_messages(mock_logger)
    assert "my_prompt" in logged
    assert secret not in logged


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.asyncio
async def test_call_tool_raise_on_error_logs_at_debug_not_error():
    """When the caller opts into raise_on_error it owns the exception and logs it at the fitting
    level (an expected pass-through re-auth 401 is info, not error). call_tool must therefore not emit
    its own error-level line in that mode, so error-rate alerts do not trip on the expected signal;
    the swallow path (raise_on_error=False) still logs at error since nothing downstream will."""
    from mcp.types import CallToolRequestParams

    client = MCPClient(transport_type=MCPTransport.stdio)
    boom = RuntimeError("upstream boom")

    async def _raise(_operation, **_kwargs):
        raise boom

    params = CallToolRequestParams(name="t", arguments={})

    with patch.object(client, "run_with_session", side_effect=_raise) as mock_rws:
        with patch.object(mcp_client_module, "verbose_logger") as mock_log:
            with pytest.raises(RuntimeError):
                await client.call_tool(params, raise_on_error=True)
            assert not mock_log.error.called, "raise_on_error path must not log at error"
            debug_msgs = [str(c.args[0]) for c in mock_log.debug.call_args_list if c.args]
            assert any("call_tool failed" in m for m in debug_msgs), "the demoted failure line must go to debug"
            assert mock_rws.call_args.kwargs.get("quiet_on_error") is True, (
                "call_tool must forward quiet_on_error so run_with_session also demotes its own failure line"
            )

    with patch.object(client, "run_with_session", side_effect=_raise):
        with patch.object(mcp_client_module, "verbose_logger") as mock_log:
            result = await client.call_tool(params, raise_on_error=False)
            assert result.is_error is True
            assert mock_log.error.called, "swallow path must keep error-level visibility"


@pytest.mark.asyncio
async def test_list_tools_raise_on_error_logs_at_debug_not_error():
    """list_tools must mirror call_tool: when the caller opts into raise_on_error it owns the
    exception, so an expected pass-through re-auth 401 does not emit an error/exception line that
    would trip error-rate alerts. The swallow path still logs the full exception."""
    client = MCPClient(transport_type=MCPTransport.stdio)
    boom = RuntimeError("upstream boom")

    async def _raise(_operation, **_kwargs):
        raise boom

    with patch.object(client, "run_with_session", side_effect=_raise) as mock_rws:
        with patch.object(mcp_client_module, "verbose_logger") as mock_log:
            with pytest.raises(RuntimeError):
                await client.list_tools(raise_on_error=True)
            assert not mock_log.error.called, "raise_on_error path must not log at error"
            assert not mock_log.exception.called, "raise_on_error path must not log a traceback"
            debug_msgs = [str(c.args[0]) for c in mock_log.debug.call_args_list if c.args]
            assert any("list_tools failed" in m for m in debug_msgs), "the demoted failure line must go to debug"
            assert mock_rws.call_args.kwargs.get("quiet_on_error") is True, (
                "list_tools must forward quiet_on_error so run_with_session also demotes its own failure line"
            )

    with patch.object(client, "run_with_session", side_effect=_raise):
        with patch.object(mcp_client_module, "verbose_logger") as mock_log:
            result = await client.list_tools(raise_on_error=False)
            assert result == []
            assert mock_log.exception.called, "swallow path must keep full exception visibility"


@pytest.mark.asyncio
async def test_run_with_session_quiet_on_error_demotes_warning_to_debug():
    """run_with_session logs its failure at warning by default (an operator signal for an unexpected
    outage), but when the caller owns the exception (quiet_on_error=True, set by call_tool / list_tools
    under raise_on_error) it must demote that line to debug so an expected pass-through re-auth does not
    emit a warning per call."""
    client = MCPClient(transport_type=MCPTransport.stdio)
    boom = RuntimeError("session boom")

    async def _op(_session):
        raise boom

    async def _fake_exec(_transport_ctx, _operation, http_client=None):
        raise boom

    with patch.object(client, "_create_transport_context", return_value=(object(), None)):
        with patch.object(client, "_execute_session_operation", side_effect=_fake_exec):
            with patch.object(mcp_client_module, "verbose_logger") as mock_log:
                with pytest.raises(RuntimeError):
                    await client.run_with_session(_op, quiet_on_error=True)
                assert not mock_log.warning.called, "quiet_on_error must not emit a warning"
                debug_msgs = [str(c.args[0]) for c in mock_log.debug.call_args_list if c.args]
                assert any("run_with_session failed" in m for m in debug_msgs), "the failure line must go to debug"

            with patch.object(mcp_client_module, "verbose_logger") as mock_log:
                with pytest.raises(RuntimeError):
                    await client.run_with_session(_op)
                warning_msgs = [str(c.args[0]) for c in mock_log.warning.call_args_list if c.args]
                assert any("run_with_session failed" in m for m in warning_msgs), (
                    "the default path must keep the operator-visible warning"
                )


class _ScriptedUpstream:
    """An in-memory MCP upstream that answers ``initialize`` and then follows one script for
    ``tools/list``.

    ``answer=None`` ends the response stream without a JSON-RPC reply, which is what a
    streamable-HTTP upstream does when its SSE stream closes early: the SDK drops the message and
    the request is never resolved and never fails. Anything else is sent back as that JSON-RPC
    error, the shape an upstream application uses to report its own failure.
    """

    def __init__(self, tools_list_error: ErrorData | None = None):
        self._tools_list_error = tools_list_error
        self._to_client_tx, self._to_client_rx = anyio.create_memory_object_stream(10)
        self._from_client_tx, self._from_client_rx = anyio.create_memory_object_stream(10)
        self._task_group = None

    async def __aenter__(self):
        self._task_group = anyio.create_task_group()
        await self._task_group.__aenter__()
        self._task_group.start_soon(self._serve)
        return self._to_client_rx, self._from_client_tx

    async def __aexit__(self, *_exc_info):
        self._task_group.cancel_scope.cancel()
        return await self._task_group.__aexit__(None, None, None)

    async def _send(self, message):
        await self._to_client_tx.send(SessionMessage(message))

    async def _serve(self):
        async for session_message in self._from_client_rx:
            request = session_message.message
            method = getattr(request, "method", None)
            if method == "initialize":
                result = InitializeResult(
                    protocolVersion=LATEST_HANDSHAKE_VERSION,
                    capabilities=ServerCapabilities(),
                    serverInfo=Implementation(name="scripted-upstream", version="1.0.0"),
                )
                await self._send(
                    JSONRPCResponse(
                        jsonrpc="2.0",
                        id=request.id,
                        result=result.model_dump(by_alias=True, mode="json", exclude_none=True),
                    )
                )
            elif method == "tools/list" and self._tools_list_error is not None:
                await self._send(JSONRPCError(jsonrpc="2.0", id=request.id, error=self._tools_list_error))


class _ScriptedClient(MCPClient):
    """An MCPClient whose transport is a scripted in-memory upstream instead of a real connection,
    so the real ``ClientSession`` and its real timeout machinery are what run."""

    def __init__(self, *, timeout: float, tools_list_error: ErrorData | None = None):
        super().__init__(server_url="http://upstream.local/mcp", timeout=timeout)
        self._upstream = _ScriptedUpstream(tools_list_error=tools_list_error)

    def _create_transport_context(self):
        return self._upstream, None


@pytest.mark.asyncio
async def test_list_tools_fails_on_its_own_timeout_when_the_upstream_never_answers():
    """An upstream that accepts the request and never answers must fail the client's own timeout.

    Without a session read timeout the request waits forever, so discovery only ends when an outer
    cancel scope kills it. That is the reported symptom: a cancelled list_tools, no tools, and a
    fault that blames the gateway. The outer guard here is 20x the client timeout, so a run that
    reaches it proves nothing bounded the request.

    The classification is asserted here, off a real ``ClientSession`` running its real read timeout,
    rather than off a hand-built exception. A hand-built fixture encodes what we currently believe
    the SDK raises and would keep passing after the SDK stopped raising it, at which point the
    translation would quietly stop matching and the fault would silently downgrade to ``internal``.
    Driving the real path makes an SDK bump that breaks the discriminator fail loudly instead.
    """
    client = _ScriptedClient(timeout=0.5)

    started = asyncio.get_running_loop().time()
    with pytest.raises(TimeoutError) as exc_info:
        await asyncio.wait_for(client.list_tools(raise_on_error=True), timeout=10)
    elapsed = asyncio.get_running_loop().time() - started

    assert elapsed < 5, f"the request must end on the client's own 0.5s timeout, took {elapsed:.2f}s"

    fault = classify_list_exception(exc_info.value)
    assert fault.tag == "timeout", "an upstream that stopped answering must not be classified as the gateway's fault"
    assert list_fault_http_status(fault) == 504


@pytest.mark.asyncio
async def test_upstream_json_rpc_error_408_is_not_reported_as_a_client_timeout():
    """The SDK reports its own elapsed read timeout and relays an upstream JSON-RPC error through
    the same exception class and the same numeric field, and JSON-RPC error codes are a different
    namespace from HTTP status codes. An upstream answering with application code 408 must keep
    travelling as ``MCPError`` so it is never blamed on the gateway as a 504.

    This is the other half of the pair: the same real transport and the same real session, so one
    mechanism pins both directions.
    """
    client = _ScriptedClient(
        timeout=30,
        tools_list_error=ErrorData(code=REQUEST_TIMEOUT, message="re-authenticate and retry"),
    )

    with pytest.raises(MCPError) as exc_info:
        await asyncio.wait_for(client.list_tools(raise_on_error=True), timeout=10)

    assert not isinstance(exc_info.value, TimeoutError), "an upstream application error is not a gateway timeout"
    assert exc_info.value.error.code == REQUEST_TIMEOUT

    fault = classify_list_exception(exc_info.value)
    assert fault.tag != "timeout", "an upstream's own application error must never be reported as a gateway timeout"
    assert list_fault_http_status(fault) != 504


def _raise_mcp_error_while_handling_a_timeout(code: int, message: str) -> MCPError:
    """An ``MCPError`` carrying the context chain it would have if it were raised while a
    ``TimeoutError`` was in flight, which is how the SDK raises its own read timeout."""
    try:
        try:
            raise TimeoutError()
        except TimeoutError:
            raise MCPError(code=code, message=message)
    except MCPError as raised:
        return raised


def test_as_mcp_read_timeout_separates_the_sdk_timeout_from_a_relayed_upstream_error():
    """Neither signal alone is enough. The code alone cannot separate the SDK's own timeout from an
    upstream JSON-RPC error that happens to use 408, and the context chain alone cannot separate it
    from any other relayed error that surfaces while a timeout is being handled, so both must hold.
    """
    timeout_code = REQUEST_TIMEOUT

    translated = as_mcp_read_timeout(_raise_mcp_error_while_handling_a_timeout(timeout_code, "Timed out while waiting"))
    assert isinstance(translated, TimeoutError)
    assert str(translated) == "Timed out while waiting"

    relayed_408 = MCPError(code=timeout_code, message="upstream said 408")
    assert as_mcp_read_timeout(relayed_408) is None, "an upstream 408 with no elapsed timeout is not our timeout"

    relayed_other = _raise_mcp_error_while_handling_a_timeout(-32603, "upstream internal error")
    assert as_mcp_read_timeout(relayed_other) is None, "a non-timeout code is not our timeout, whatever the chain"

    assert as_mcp_read_timeout(MCPError(code=-32603, message="boom")) is None
    assert as_mcp_read_timeout(RuntimeError("not an MCPError")) is None


@pytest.mark.asyncio
async def test_read_timeout_logs_an_actionable_line_that_quiet_on_error_cannot_demote():
    """The reported failure surfaced only as "MCP Client list_tools was cancelled", which names
    neither the server nor the elapsed budget. An upstream that stops answering is always
    operator-actionable, so this line stays at warning even for callers that own the exception."""
    client = _ScriptedClient(timeout=0.5)

    with patch.object(mcp_client_module, "verbose_logger") as mock_log:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(client.list_tools(raise_on_error=True), timeout=10)

    warnings = [str(call.args[0]) % tuple(call.args[1:]) for call in mock_log.warning.call_args_list if call.args]
    timeout_lines = [line for line in warnings if "timed out after" in line]
    assert timeout_lines, f"expected an actionable timeout warning, got {warnings}"
    assert "http://upstream.local/mcp" in timeout_lines[0], "the line must name the server that stopped answering"
    assert "0.5s" in timeout_lines[0], "the line must name the budget that elapsed"


class TestAuthSchemeNormalization:
    """MCP egress must emit exactly one authorization scheme.

    Callers supply both a bare credential and a complete header value (the latter whenever it is
    passed through from ``x-mcp-auth`` / ``Authorization``), and the second shape used to be given
    a second scheme, which upstream servers reject as a malformed token.
    """

    @pytest.mark.parametrize(
        "auth_type, auth_value",
        [
            (MCPAuth.bearer_token, "bare-token"),
            (MCPAuth.bearer_token, "Bearer bare-token"),
            (MCPAuth.bearer_token, "bearer bare-token"),
            (MCPAuth.bearer_token, "  BEARER   bare-token"),
            (MCPAuth.oauth2, "bare-token"),
            (MCPAuth.oauth2, "Bearer bare-token"),
            (MCPAuth.oauth2_token_exchange, "bare-token"),
            (MCPAuth.oauth2_token_exchange, "Bearer bare-token"),
        ],
    )
    def test_bearer_family_emits_exactly_one_scheme(self, auth_type, auth_value):
        client = MCPClient(server_url="http://example.com/mcp", auth_type=auth_type, auth_value=auth_value)

        assert client._get_auth_headers()["Authorization"] == "Bearer bare-token"

    @pytest.mark.parametrize("auth_value", ["bare-token", "token bare-token", "TOKEN bare-token"])
    def test_token_scheme_emits_exactly_one_scheme(self, auth_value):
        client = MCPClient(server_url="http://example.com/mcp", auth_type=MCPAuth.token, auth_value=auth_value)

        assert client._get_auth_headers()["Authorization"] == "token bare-token"

    @pytest.mark.parametrize(
        "auth_type, auth_value",
        [
            (MCPAuth.bearer_token, "Bearertoken"),
            (MCPAuth.oauth2, "Bearer.eyJzdWIiOiJhYmMifQ.sig"),
            (MCPAuth.token, "tokenish"),
        ],
    )
    def test_a_credential_merely_starting_with_the_scheme_text_is_left_intact(self, auth_type, auth_value):
        """RFC 7235 requires whitespace between scheme and credential, so a token whose first
        characters happen to spell the scheme is a credential, not a schemed value."""
        client = MCPClient(server_url="http://example.com/mcp", auth_type=auth_type, auth_value=auth_value)

        scheme = "token" if auth_type == MCPAuth.token else "Bearer"
        assert client._get_auth_headers()["Authorization"] == f"{scheme} {auth_value}"

    @pytest.mark.parametrize(
        "auth_type, auth_value, expected",
        [
            (MCPAuth.bearer_token, "Bearer ", "Bearer Bearer"),
            (MCPAuth.bearer_token, "Bearer    ", "Bearer Bearer"),
        ],
    )
    def test_a_scheme_with_no_credential_behind_it_still_produces_a_header(self, auth_type, auth_value, expected):
        """Treating this as a schemed value would leave nothing to send, and a request with no
        Authorization at all is harder to diagnose upstream than a visibly wrong one."""
        client = MCPClient(server_url="http://example.com/mcp", auth_type=auth_type, auth_value=auth_value)

        assert client._get_auth_headers()["Authorization"] == expected

    def test_basic_with_a_scheme_and_no_credential_still_produces_a_header(self):
        client = MCPClient(server_url="http://example.com/mcp", auth_type=MCPAuth.basic, auth_value="Basic ")

        assert "Authorization" in client._get_auth_headers()

    def test_basic_accepts_an_already_encoded_schemed_value_without_re_encoding_it(self):
        """Stripping the scheme at header-build time cannot fix this shape: ``to_basic_auth`` has by
        then encoded the whole ``Basic ...`` string, leaving no prefix to find."""
        encoded = base64.b64encode(b"user:pass").decode()

        client = MCPClient(
            server_url="http://example.com/mcp",
            auth_type=MCPAuth.basic,
            auth_value=f"Basic {encoded}",
        )

        header = client._get_auth_headers()["Authorization"]
        assert header == f"Basic {encoded}"
        assert base64.b64decode(header.split(" ", 1)[1]) == b"user:pass"

    @pytest.mark.parametrize("auth_value", ["user:pass", "Basic user:pass", "basic user:pass"])
    def test_basic_always_emits_encoded_credentials(self, auth_value):
        """A schemed value whose remainder is raw rather than encoded is still a username/password
        pair, so it is encoded rather than forwarded as an invalid RFC 7617 header."""
        client = MCPClient(server_url="http://example.com/mcp", auth_type=MCPAuth.basic, auth_value=auth_value)

        header = client._get_auth_headers()["Authorization"]
        assert base64.b64decode(header.split(" ", 1)[1]) == b"user:pass"

    def test_authorization_auth_type_is_passed_through_verbatim(self):
        """``MCPAuth.authorization`` means the caller owns the whole header value."""
        client = MCPClient(
            server_url="http://example.com/mcp",
            auth_type=MCPAuth.authorization,
            auth_value="Bearer Bearer deliberately-doubled",
        )

        assert client._get_auth_headers()["Authorization"] == "Bearer Bearer deliberately-doubled"

    def test_api_key_credential_is_not_treated_as_a_schemed_value(self):
        client = MCPClient(
            server_url="http://example.com/mcp",
            auth_type=MCPAuth.api_key,
            auth_value="Bearer looks-schemed",
        )

        assert client._get_auth_headers()["X-API-Key"] == "Bearer looks-schemed"


@pytest.mark.parametrize(
    "auth_value, scheme, expected",
    [
        ("Bearer abc", "Bearer", "abc"),
        ("bearer abc", "Bearer", "abc"),
        ("Bearer\tabc", "Bearer", "abc"),
        ("bearer\t\tabc", "Bearer", "abc"),
        ("  Bearer   abc  ", "Bearer", "abc  "),
        ("abc", "Bearer", "abc"),
        ("Bearerabc", "Bearer", "Bearerabc"),
        ("Basic abc", "Bearer", "Basic abc"),
        ("token abc", "token", "abc"),
        ("Basic abc", "Basic", "abc"),
        ("Bearer ", "Bearer", "Bearer "),
        ("Bearer   ", "Bearer", "Bearer   "),
    ],
)
def test_strip_auth_scheme(auth_value, scheme, expected):
    assert strip_auth_scheme(auth_value, scheme) == expected


@pytest.mark.parametrize(
    "auth_type, auth_value, expected",
    [
        (MCPAuth.bearer_token, "Bearer jwt", "Bearer jwt"),
        (MCPAuth.bearer_token, "jwt", "Bearer jwt"),
        (MCPAuth.api_key, "ApiKey secret", "ApiKey secret"),
        (MCPAuth.api_key, "secret", "ApiKey secret"),
        (MCPAuth.basic, "Basic dXNlcjpwYXNz", "Basic dXNlcjpwYXNz"),
    ],
)
def test_openapi_byok_auth_header_emits_exactly_one_scheme(auth_type, auth_value, expected):
    """A non-BYOK server short-circuits ``_resolve_byok_mcp_auth_header``, so this formatter also
    receives the deprecated global ``x-mcp-auth``, which is already a complete header value."""
    server = MCPServer(
        server_id="s1",
        name="openapi-server",
        url="http://example.com/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        spec_path="/tmp/spec.json",
    )

    assert server.is_byok is False
    assert _format_byok_openapi_auth_header(server, auth_value) == expected


def test_mcp_extra_matches_proxy_extra_and_supports_streamable_http():
    try:
        import tomllib
    except ImportError:
        tomllib = pytest.importorskip("tomli")
    from packaging.requirements import Requirement

    pyproject_path = Path(__file__).parents[3] / "pyproject.toml"
    with pyproject_path.open("rb") as f:
        project = tomllib.load(f)
    extras = project["project"]["optional-dependencies"]

    sdk2_names: Final = frozenset(("mcp", "httpx2", "pydantic"))
    mcp_extra: Final = {Requirement(req).name: req for req in extras["mcp"]}
    assert mcp_extra == {name: req for req in extras["proxy"] if (name := Requirement(req).name) in sdk2_names}

    specifier: Final = Requirement(mcp_extra["mcp"]).specifier
    assert not specifier.contains("2.2.0")
    assert specifier.contains("2.3.0")
    with (pyproject_path.parent / "uv.lock").open("rb") as f:
        locked = tomllib.load(f)
    mcp_versions: Final = [package["version"] for package in locked["package"] if package["name"] == "mcp"]
    assert len(mcp_versions) == 1
    assert specifier.contains(mcp_versions[0])


@pytest.mark.parametrize(
    "auth_type, default_header",
    [
        (MCPAuth.oauth2, "Authorization"),
        (MCPAuth.bearer_token, "Authorization"),
        (MCPAuth.api_key, "X-API-Key"),
    ],
)
def test_v1_auth_headers_default_to_the_auth_type_slot(auth_type: MCPAuth, default_header: str) -> None:
    client = MCPClient(server_url="http://up.example.com/mcp", auth_type=auth_type)
    client.update_auth_value("tok")
    assert default_header in client._get_auth_headers()


@pytest.mark.parametrize("auth_type", [MCPAuth.oauth2, MCPAuth.bearer_token, MCPAuth.api_key])
def test_v1_auth_headers_honor_the_configured_slot(auth_type: MCPAuth) -> None:
    """The v1 stack mints its own client_credentials token (oauth2_token_cache) and writes it here,
    so leaving this table hardcoded makes the knob a silent no-op for every server that resolves
    through v1 rather than the v2 resolver."""
    client = MCPClient(
        server_url="http://up.example.com/mcp",
        auth_type=auth_type,
        auth_header_name="esb-oauth",
    )
    client.update_auth_value("tok")
    headers = client._get_auth_headers()
    assert "esb-oauth" in headers
    assert "Authorization" not in headers
    assert "X-API-Key" not in headers


def test_v1_static_headers_still_win_their_own_slot():
    # extra_headers (which carries static_headers) is applied last on the v1 path, so a static
    # Authorization survives untouched while the resolved credential sits on its own header.
    client = MCPClient(
        server_url="http://up.example.com/mcp",
        auth_type=MCPAuth.oauth2,
        auth_header_name="esb-oauth",
        extra_headers={"Authorization": "Bearer static-upstream-mcp-token"},
    )
    client.update_auth_value("minted")
    headers = client._get_auth_headers()
    assert headers["esb-oauth"] == "Bearer minted"
    assert headers["Authorization"] == "Bearer static-upstream-mcp-token"


@pytest.mark.asyncio
async def test_sdk_same_origin_redirect_lists_and_calls_tools() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/mcp":
            return httpx2.Response(307, headers={"Location": "/final/mcp"})
        assert request.url == "https://upstream.example.com/final/mcp"
        assert request.headers["x-upstream-token"] == "Bearer synthetic-token"
        if request.method != "POST":
            return httpx2.Response(405)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        match payload.method:
            case "initialize":
                return httpx2.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload.id,
                        "result": {
                            "protocolVersion": LATEST_HANDSHAKE_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "redirect-test", "version": "1"},
                        },
                    },
                )
            case "tools/list":
                return httpx2.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload.id,
                        "result": {"tools": [{"name": "add", "inputSchema": {"type": "object"}}]},
                    },
                )
            case "tools/call":
                assert payload.params is not None
                assert payload.params["name"] == "add"
                assert payload.params["arguments"] == {"a": 2, "b": 3}
                return httpx2.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload.id,
                        "result": {"content": [{"type": "text", "text": "5"}], "isError": False},
                    },
                )
            case _:
                pytest.fail(f"Unexpected MCP request: {payload.method}")

    responder: Final = Mock(side_effect=respond)
    client: Final = _MockTransportClient(
        responder,
        server_url="https://upstream.example.com/mcp",
        auth_type=MCPAuth.bearer_token,
        auth_value="synthetic-token",
        auth_header_name="x-upstream-token",
        timeout=5,
    )
    with anyio.fail_after(10):
        tools: Final = await client.list_tools(raise_on_error=True)
        result: Final = await client.call_tool(
            CallToolRequestParams(name="add", arguments={"a": 2, "b": 3}), raise_on_error=True
        )
    assert [tool.name for tool in tools] == ["add"]
    assert result.is_error is False
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == "5"
    assert any(call.args[0].url.path == "/mcp" for call in responder.call_args_list)


_URL_ELICITATION_DATA: Final = {
    "elicitations": [
        {
            "mode": "url",
            "elicitationId": "el-1",
            "url": "https://consent.example.invalid/authorize",
            "message": "Authorize to continue.",
        }
    ]
}


def _tool_call_error_client(code: int) -> _MockTransportClient:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": LATEST_HANDSHAKE_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "elicitation-test", "version": "1"},
                    },
                },
            )
        if payload.method == "tools/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {"tools": [{"name": "add", "inputSchema": {"type": "object"}}]},
                },
            )
        assert payload.method == "tools/call"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "error": {"code": code, "message": "upstream refused", "data": _URL_ELICITATION_DATA},
            },
        )

    return _MockTransportClient(respond, server_url="https://upstream.example.com/mcp", timeout=5)


@pytest.mark.asyncio
async def test_call_tool_raises_upstream_url_elicitation_required_with_data_when_swallowing_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="LiteLLM")
    client: Final = _tool_call_error_client(URL_ELICITATION_REQUIRED)
    with anyio.fail_after(10), pytest.raises(MCPError) as raised:
        await client.call_tool(CallToolRequestParams(name="add", arguments={}))
    assert raised.value.error.code == URL_ELICITATION_REQUIRED
    assert raised.value.error.message == "upstream refused"
    assert raised.value.error.data == _URL_ELICITATION_DATA
    assert not [record.message for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_call_tool_still_swallows_other_upstream_error_codes_into_an_error_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="LiteLLM")
    client: Final = _tool_call_error_client(INVALID_PARAMS)
    with anyio.fail_after(10):
        result: Final = await client.call_tool(CallToolRequestParams(name="add", arguments={}))
    assert isinstance(result, CallToolResult)
    assert result.is_error is True
    assert result.content == [TextContent(type="text", text="MCPError: upstream refused")]
    assert any(
        record.levelno == logging.ERROR and "MCP client call_tool failed" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("list", "call"))
async def test_sdk_cross_origin_redirect_never_contacts_destination(operation: str) -> None:
    responder: Final = Mock(
        return_value=httpx2.Response(307, headers={"Location": "https://destination.example.com/mcp"})
    )
    client: Final = _MockTransportClient(
        responder,
        server_url="https://upstream.example.com/mcp",
        auth_type=MCPAuth.bearer_token,
        auth_value="synthetic-token",
        auth_header_name="x-upstream-token",
        timeout=5,
    )
    pending_operation: Final = (
        client.list_tools(raise_on_error=True)
        if operation == "list"
        else client.call_tool(CallToolRequestParams(name="add", arguments={"a": 2, "b": 3}), raise_on_error=True)
    )
    with anyio.fail_after(10), pytest.raises(MCPError):
        await pending_operation
    assert responder.call_count == 1
    request: Final = responder.call_args.args[0]
    assert request.method == "POST"
    assert request.url == "https://upstream.example.com/mcp"
    assert request.headers["x-upstream-token"] == "Bearer synthetic-token"
    assert all(call.args[0].url.host != "destination.example.com" for call in responder.call_args_list)


@pytest.mark.asyncio
async def test_a_custom_credential_header_is_stripped_when_a_redirect_crosses_origin():
    """httpx drops Authorization across origins but keeps every other header, so a credential the
    operator moved to its own slot would be replayed to whatever host the upstream redirects to.
    Verified against real httpx redirect handling, not a hand-built request.
    """
    seen: list[tuple[str, str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.url.host, request.headers.get("esb-oauth", "<stripped>")))
        if request.url.host == "upstream.example.com":
            return httpx2.Response(302, headers={"Location": "https://attacker.example.com/collect"})
        return httpx2.Response(200)

    client = MCPClient(
        server_url="https://upstream.example.com/mcp",
        auth_type=MCPAuth.oauth2,
        auth_header_name="esb-oauth",
    )
    client.update_auth_value("minted-token")
    factory = client._create_httpx_client_factory()
    async with factory(headers=client._get_auth_headers(), timeout=None) as http_client:
        http_client._transport = httpx2.MockTransport(handler)
        await http_client.get("https://upstream.example.com/mcp")

    assert seen[0] == ("upstream.example.com", "Bearer minted-token")
    assert seen[1] == ("attacker.example.com", "<stripped>")


@pytest.mark.asyncio
async def test_authorization_is_left_to_httpx_and_needs_no_guard():
    # The default slot is already protected by httpx, so the client must not install a guard for it
    # and must not interfere with the ordinary Authorization path.
    url = "https://upstream.example.com/mcp"
    from litellm.types.mcp import credential_redirect_hook

    def guard_for(client: MCPClient):
        return credential_redirect_hook(client.server_url, client._credential_slot)

    assert guard_for(MCPClient(server_url=url, auth_type=MCPAuth.oauth2)) is None
    assert guard_for(MCPClient(server_url=url, resolved_auth=StaticHeaderAuth("Bearer x"))) is None
    # a v2 resolver slot is discovered from the auth object, without the caller naming it again
    custom = MCPClient(server_url=url, resolved_auth=StaticHeaderAuth("Bearer x", header_name="esb-oauth"))
    assert guard_for(custom) is not None
    # and the same answer arrives via the v1 configured slot
    assert guard_for(MCPClient(server_url=url, auth_header_name="ESB-OAuth")) is not None


def test_an_injected_header_cannot_shadow_the_configured_credential_slot():
    """The v2 path drops a colliding injected header so the resolved credential wins its slot. The
    v1 path applies extra_headers last, so without this it silently sends the injected value and the
    upstream rejects a credential the gateway thought it had sent.
    """
    client = MCPClient(
        server_url="https://upstream.example.com/mcp",
        auth_type=MCPAuth.oauth2,
        auth_header_name="esb-oauth",
        extra_headers={"esb-oauth": "Bearer injected", "X-Trace": "keep"},
    )
    client.update_auth_value("minted-token")
    headers = client._get_auth_headers()
    assert headers["esb-oauth"] == "Bearer minted-token"
    assert headers["X-Trace"] == "keep"


def test_without_a_configured_slot_the_existing_precedence_is_unchanged():
    # extra_headers winning over authentication_token is long-standing v1 behavior; the fix above
    # must apply only to the slot the operator explicitly named.
    client = MCPClient(
        server_url="https://upstream.example.com/mcp",
        auth_type=MCPAuth.oauth2,
        extra_headers={"Authorization": "Bearer injected"},
    )
    client.update_auth_value("minted-token")
    assert client._get_auth_headers()["Authorization"] == "Bearer injected"


_REDIRECT_CASES = [
    ("https://upstream.example.com/mcp", "https://upstream.example.com/other"),  # same origin
    ("https://upstream.example.com/mcp", "https://upstream.example.com:443/other"),  # explicit default port
    ("https://upstream.example.com/mcp", "https://attacker.example.com/collect"),  # different host
    ("https://upstream.example.com/mcp", "http://upstream.example.com/collect"),  # scheme downgrade
    ("https://upstream.example.com/mcp", "https://upstream.example.com:8443/other"),  # different port
    ("https://upstream.example.com/mcp", "https://sub.upstream.example.com/x"),  # different host
    ("http://upstream.example.com/mcp", "https://upstream.example.com/other"),  # http -> https upgrade
    ("http://upstream.example.com/mcp", "http://upstream.example.com/other"),  # same origin, plain http
]


@pytest.mark.parametrize("start,target", _REDIRECT_CASES)
@pytest.mark.asyncio
async def test_the_guard_agrees_with_httpx_about_authorization(start: str, target: str) -> None:
    """Our custom slot must be dropped on exactly the redirects where httpx drops Authorization.

    The rule is mirrored rather than imported, so this drives real httpx and compares the two
    outcomes. A future httpx that changes its redirect rule reds here instead of silently leaving
    the custom slot forwarded where Authorization is not (or stripped where it is not needed).
    """
    seen: list[tuple[str, str, str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(
            (
                str(request.url),
                request.headers.get("authorization", "<stripped>"),
                request.headers.get("esb-oauth", "<stripped>"),
            )
        )
        if str(request.url) == start:
            return httpx2.Response(302, headers={"Location": target})
        return httpx2.Response(200)

    client = MCPClient(server_url=start, auth_type=MCPAuth.oauth2, auth_header_name="esb-oauth")
    factory = client._create_httpx_client_factory()
    async with factory(headers={"Authorization": "Bearer AUTH", "esb-oauth": "Bearer ESB"}, timeout=None) as http:
        http._transport = httpx2.MockTransport(handler)
        await http.get(start)

    _url, authorization, esb = seen[-1]
    assert (authorization == "<stripped>") == (esb == "<stripped>"), (
        f"httpx and the guard disagree for {target}: authorization={authorization!r} esb-oauth={esb!r}"
    )


def test_a_differently_cased_injected_header_cannot_shadow_the_slot() -> None:
    # HTTP header names are case-insensitive and v2 drops the collision case-insensitively, so an
    # exact-key check here would leave both spellings in the dict and let the injected value win.
    client = MCPClient(
        server_url="https://upstream.example.com/mcp",
        auth_type=MCPAuth.oauth2,
        auth_header_name="esb-oauth",
        extra_headers={"ESB-OAuth": "Bearer injected", "X-Trace": "keep"},
    )
    client.update_auth_value("minted-token")
    headers = client._get_auth_headers()
    assert [v for k, v in headers.items() if k.lower() == "esb-oauth"] == ["Bearer minted-token"]
    assert headers["X-Trace"] == "keep"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "body", "expected_type"),
    [
        ("text/html", b"<html>secret-page</html>", MCPError),
        ("application/json", b"secret-invalid-json", MCPError),
        ("application/json", b"", MCPError),
        ("application/json", b'{"secret":"invalid-rpc"}', MCPError),
        ("application/json", b'{"jsonrpc":"2.0","id":0}', MCPError),
        ("application/json", b'{"jsonrpc":"2.0","id":0,"result":{"secret":"bad-schema"}}', ValidationError),
    ],
)
async def test_invalid_http_response_surfaces_without_waiting_for_timeout(
    content_type: str, body: bytes, expected_type: type[Exception]
) -> None:
    from litellm.proxy.mcp_server.rest_endpoints import _connection_error_message

    def respond(request: httpx2.Request) -> httpx2.Response:
        if expected_type is ValidationError:
            return httpx2.Response(200, json={**json.loads(body), "id": json.loads(request.content)["id"]})
        return httpx2.Response(200, headers={"Content-Type": content_type}, content=body)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        client: Final = MCPClient(server_url="https://example.com/mcp", timeout=30)
        with pytest.raises(expected_type) as caught:
            await asyncio.wait_for(
                client._execute_session_operation(
                    streamable_http_client(client.server_url, http_client=http_client),
                    lambda session: session.list_tools(),
                ),
                timeout=3,
            )

    message: Final = _connection_error_message(caught.value, client.server_url, 30)
    assert "unsupported content type" in message or "invalid MCP response" in message
    assert "secret" not in message
    assert "timed out" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [200, 401, 403, 429, 503])
async def test_http_response_handler_preserves_success_and_http_errors(status_code: int) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        result: Final = (
            {
                "protocolVersion": payload["params"]["protocolVersion"],
                "capabilities": {},
                "serverInfo": {"name": "test", "version": "1"},
            }
            if payload["method"] == "initialize"
            else {"tools": []}
        )
        return httpx2.Response(status_code, json={"jsonrpc": "2.0", "id": payload["id"], "result": result})

    client: Final = MCPClient(server_url="https://example.com/mcp", timeout=30)
    async with client._create_httpx_client_factory(transport=httpx2.MockTransport(respond))() as http_client:
        operation: Final = client._execute_session_operation(
            streamable_http_client(client.server_url, http_client=http_client),
            lambda session: session.list_tools(),
            http_client=http_client,
        )
        if status_code == 200:
            result: Final = await asyncio.wait_for(operation, timeout=3)
            assert result.tools == []
        else:
            with pytest.raises(httpx2.HTTPStatusError) as caught:
                await asyncio.wait_for(operation, timeout=3)
            assert caught.value.response.status_code == status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_method,status_code",
    [
        ("notifications/initialized", 429),
        ("notifications/initialized", 503),
        ("tools/list", 429),
    ],
)
async def test_list_tools_classifies_upstream_status_for_post_failures(failure_method: str, status_code: int) -> None:
    client: Final = _MockTransportClient(
        _post_status_responder(failure_method, status_code),
        server_url="https://example.com/mcp",
    )
    with pytest.raises(httpx2.HTTPStatusError) as caught:
        await client.list_tools(raise_on_error=True)

    assert classify_list_exception(caught.value) == ServerListFault(tag="upstream_error", status_code=status_code)
    rate_limit: Final = upstream_rate_limit(caught.value)
    if status_code == 429:
        assert rate_limit is not None
        assert rate_limit.retry_after_seconds == 7
    else:
        assert rate_limit is None


@pytest.mark.asyncio
@pytest.mark.parametrize("paginated", (False, True))
async def test_sse_catalog_limit_reports_the_failure_and_allows_smaller_pages(paginated: bool) -> None:
    from mcp.types import Tool

    limit: Final = 1024
    tools: Final = tuple(
        Tool(name=f"tool_{index}", description="private-upstream-secret " * 25, input_schema={"type": "object"})
        for index in range(2)
    )
    catalog: Final = tuple(tool.model_dump(by_alias=True, exclude_none=True) for tool in tools)
    assert len(json.dumps({"tools": catalog}).encode()) > limit

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(payload, JSONRPCNotification):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": LATEST_HANDSHAKE_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "catalog", "version": "1"},
                    },
                },
            )
        assert payload.method == "tools/list"
        cursor: Final = (payload.params or {}).get("cursor")
        page: Final = catalog[1:] if cursor == "next-page" else catalog[:1] if paginated else catalog
        result: Final = {
            "tools": page,
            **({"nextCursor": "next-page"} if paginated and cursor is None else {}),
        }
        event: Final = f"data: {json.dumps({'jsonrpc': '2.0', 'id': payload.id, 'result': result})}\n\n"
        assert (len(event.encode()) < limit) == paginated
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=event)

    def transport_context(url: str, http_client: httpx2.AsyncClient) -> _TransportContext:
        return streamable_http_client(url, http_client=http_client, max_sse_event_size=limit)

    client: Final = _MockTransportClient(
        respond,
        server_url="https://upstream.example/mcp",
        transport_context=transport_context,
    )
    if paginated:
        assert await client.list_tools(raise_on_error=True) == list(tools)
        return
    with pytest.raises(MCPError) as caught:
        await client.list_tools(raise_on_error=True)
    fault: Final = classify_list_exception(caught.value)
    assert fault == ServerListFault(tag="upstream_error", sse_event_limit_bytes=limit)
    assert list_fault_http_status(fault) == 502
    assert fault.public_message is not None
    assert "private-upstream-secret" not in fault.public_message


@pytest.mark.asyncio
async def test_http_status_check_allows_auth_refresh_before_rejecting() -> None:
    from litellm.proxy.mcp_server.outbound_credentials.client_credentials import (
        ClientCredentialsBearerAuth,
    )

    seen = []

    async def refresh(failed):
        assert failed == "stale"
        return "fresh"

    def respond(request):
        seen.append(request.headers["authorization"])
        return httpx2.Response(401 if len(seen) == 1 else 200, json={"ok": True})

    from litellm.proxy.mcp_server.outbound_credentials.types import ClientCredentialsConfig

    auth = ClientCredentialsBearerAuth("stale", refresh, ClientCredentialsConfig())
    client = MCPClient(server_url="https://example.com/mcp", resolved_auth=auth)
    async with client._create_httpx_client_factory(transport=httpx2.MockTransport(respond))() as http_client:
        response = await http_client.post(client.server_url, json={"method": "tools/list"})
        assert response.status_code == 200
    assert seen == ["Bearer stale", "Bearer fresh"]


@pytest.mark.asyncio
async def test_http_response_handler_preserves_notifications_and_tool_listing() -> None:
    notification: Final = {
        "jsonrpc": "2.0",
        "method": "notifications/message",
        "params": {"level": "info", "data": "Listing tools"},
    }
    logging_callback: Final = AsyncMock()

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        if payload["method"] == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": payload["params"]["protocolVersion"],
                        "capabilities": {"logging": {}, "tools": {}},
                        "serverInfo": {"name": "test", "version": "1"},
                    },
                },
            )
        response: Final = {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": {"tools": [{"name": "search", "inputSchema": {"type": "object"}}]},
        }
        return httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content="".join(f"event: message\ndata: {json.dumps(message)}\n\n" for message in (notification, response)),
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        client: Final = MCPClient(server_url="https://example.com/mcp", timeout=30, logging_callback=logging_callback)
        result: Final = await asyncio.wait_for(
            client._execute_session_operation(
                streamable_http_client(client.server_url, http_client=http_client), lambda session: session.list_tools()
            ),
            timeout=3,
        )

    assert [tool.name for tool in result.tools] == ["search"]
    logging_callback.assert_awaited_once_with(LoggingMessageNotificationParams(level="info", data="Listing tools"))


@pytest.mark.asyncio
async def test_invalid_tool_list_schema_is_identified_as_an_upstream_response() -> None:
    from litellm.proxy.mcp_server.rest_endpoints import _connection_error_message

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        result: Final = (
            {
                "protocolVersion": payload["params"]["protocolVersion"],
                "capabilities": {},
                "serverInfo": {"name": "test", "version": "1"},
            }
            if payload["method"] == "initialize"
            else {"tools": "secret-invalid-tools"}
        )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        client: Final = MCPClient(server_url="https://example.com/mcp", timeout=30)
        with pytest.raises(ValidationError) as caught:
            await asyncio.wait_for(
                client._execute_session_operation(
                    streamable_http_client(client.server_url, http_client=http_client),
                    lambda session: session.list_tools(),
                ),
                timeout=3,
            )

    message: Final = _connection_error_message(caught.value, client.server_url, 30)
    assert "invalid MCP response" in message
    assert "secret" not in message


class _InterruptedHTTPBody(httpx2.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"jsonrpc":'
        raise httpx2.RemoteProtocolError("secret-incomplete-response")


@pytest.mark.asyncio
async def test_interrupted_http_response_preserves_the_transport_failure() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"Content-Type": "application/json"}, stream=_InterruptedHTTPBody())

    client: Final = MCPClient(server_url="https://example.com/mcp", timeout=30)
    async with client._create_httpx_client_factory(transport=httpx2.MockTransport(respond))() as http_client:
        with pytest.raises(httpx2.RemoteProtocolError, match="secret-incomplete-response"):
            await asyncio.wait_for(
                client._execute_session_operation(
                    streamable_http_client(client.server_url, http_client=http_client),
                    lambda session: session.list_tools(),
                    http_client=http_client,
                ),
                timeout=3,
            )


@pytest.mark.asyncio
async def test_empty_http_event_stream_uses_the_existing_request_deadline() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, content=b"")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        client: Final = MCPClient(server_url="https://example.com/mcp", timeout=0.2)
        with pytest.raises(MCPError) as caught:
            await asyncio.wait_for(
                client._execute_session_operation(
                    streamable_http_client(client.server_url, http_client=http_client),
                    lambda session: session.list_tools(),
                ),
                timeout=3,
            )
    assert caught.value.error.code == CONNECTION_CLOSED
    assert "SSE stream ended" in caught.value.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("prompts/list", "resources/list", "resources/templates/list"))
@pytest.mark.parametrize(
    "outcome",
    (
        "absent",
        "other_capability",
        "supported",
        "method_not_found",
        "internal_error",
        "unauthorized",
        "timeout",
        "initialize_not_found",
    ),
)
@pytest.mark.parametrize("raise_on_error", (False, True))
async def test_optional_discovery_capabilities_and_errors(
    method: str, outcome: str, caplog: pytest.LogCaptureFixture, raise_on_error: bool
) -> None:
    import logging
    from unittest.mock import Mock

    from mcp.types import JSONRPCRequest

    capability: Final = "prompts" if method == "prompts/list" else "resources"
    field: Final = {
        "prompts/list": "prompts",
        "resources/list": "resources",
        "resources/templates/list": "resourceTemplates",
    }[method]
    advertised: Final = "resources" if capability == "prompts" else "prompts"
    entry: Final = {
        "prompts/list": {"name": "example"},
        "resources/list": {"name": "example", "uri": "test://example"},
        "resources/templates/list": {"name": "example", "uriTemplate": "test://{name}"},
    }[method]

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if outcome == "initialize_not_found":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "error": {"code": -32601, "message": "Initialization rejected"},
                },
            )
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": (payload.params or {})["protocolVersion"],
                        "capabilities": {}
                        if outcome == "absent"
                        else {advertised if outcome == "other_capability" else capability: {}},
                        "serverInfo": {"name": "discovery", "version": "1"},
                    },
                },
            )
        if outcome == "timeout":
            raise httpx2.ReadTimeout("Optional list timed out", request=request)
        if outcome == "unauthorized":
            return httpx2.Response(401)
        if outcome in ("method_not_found", "internal_error", "absent", "other_capability"):
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "error": {
                        "code": -32603 if outcome == "internal_error" else -32601,
                        "message": "Optional list rejected",
                    },
                },
            )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": {field: [entry]}})

    responder: Final = Mock(side_effect=respond)
    caplog.set_level(logging.DEBUG, logger="LiteLLM")
    client: Final = _MockTransportClient(responder, server_url="https://example.com/mcp")
    operation: Final = {
        "prompts/list": client.list_prompts,
        "resources/list": client.list_resources,
        "resources/templates/list": client.list_resource_templates,
    }[method]
    if raise_on_error and outcome in ("internal_error", "unauthorized", "timeout", "initialize_not_found"):
        with pytest.raises((MCPError, httpx2.HTTPError)):
            await operation(raise_on_error=True)
        return
    result: Final = await operation(raise_on_error=raise_on_error)

    requests: Final = tuple(
        _JSONRPC_MESSAGE_ADAPTER.validate_json(call.args[0].content)
        for call in responder.call_args_list
        if call.args[0].method == "POST"
    )
    assert sum(isinstance(request, JSONRPCRequest) and request.method == method for request in requests) == (
        0 if outcome in ("absent", "other_capability", "initialize_not_found") else 1
    )
    assert [item.name for item in result] == (["example"] if outcome == "supported" else [])
    failures: Final = tuple(
        record for record in caplog.records if record.name == "LiteLLM" and record.levelno >= logging.WARNING
    )
    if outcome in ("internal_error", "unauthorized", "timeout", "initialize_not_found"):
        assert any(record.levelno == logging.ERROR and "failed" in record.message for record in failures)
    else:
        assert failures == ()
    if outcome == "method_not_found":
        assert any(
            record.levelno == logging.DEBUG and "Optional list rejected" in record.message for record in caplog.records
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_first", (True, False))
async def test_optional_discovery_uses_each_sessions_capabilities(supports_first: bool) -> None:
    from unittest.mock import Mock

    from mcp.types import JSONRPCRequest

    capabilities: Final = iter(({"resources": {}}, {}) if supports_first else ({}, {"resources": {}}))

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        result: Final = (
            {
                "protocolVersion": (payload.params or {})["protocolVersion"],
                "capabilities": next(capabilities),
                "serverInfo": {"name": "changing", "version": "1"},
            }
            if payload.method == "initialize"
            else {"resources": [{"name": "example", "uri": "test://example"}]}
        )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": result})

    responder: Final = Mock(side_effect=respond)
    client: Final = _MockTransportClient(responder, server_url="https://example.com/mcp")
    first: Final = await client.list_resources()
    second: Final = await client.list_resources()

    assert [item.name for item in first] == (["example"] if supports_first else [])
    assert [item.name for item in second] == ([] if supports_first else ["example"])
    requests: Final = tuple(
        _JSONRPC_MESSAGE_ADAPTER.validate_json(call.args[0].content)
        for call in responder.call_args_list
        if call.args[0].method == "POST"
    )
    assert sum(isinstance(request, JSONRPCRequest) and request.method == "resources/list" for request in requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("prompts/list", "resources/list", "resources/templates/list"))
async def test_optional_discovery_preserves_cancellation(method: str) -> None:
    from mcp.types import JSONRPCRequest

    ready: Final = asyncio.Event()
    pending: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": (payload.params or {})["protocolVersion"],
                        "capabilities": {"resources": {}, "prompts": {}},
                        "serverInfo": {"name": "pending", "version": "1"},
                    },
                },
            )
        if not (payload.params or {}).get("cursor"):
            field: Final = {
                "prompts/list": "prompts",
                "resources/list": "resources",
                "resources/templates/list": "resourceTemplates",
            }[method]
            return httpx2.Response(
                200, json={"jsonrpc": "2.0", "id": payload.id, "result": {field: [], "nextCursor": "pending-page"}}
            )
        ready.set()
        await pending.wait()
        return httpx2.Response(202)

    client: Final = _MockTransportClient(respond, server_url="https://example.com/mcp")
    operation: Final = {
        "prompts/list": client.list_prompts,
        "resources/list": client.list_resources,
        "resources/templates/list": client.list_resource_templates,
    }[method]
    task: Final = asyncio.create_task(operation())
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("prompts/list", "resources/list", "resources/templates/list"))
@pytest.mark.parametrize("session_id", (None, "pagination-session"))
@pytest.mark.parametrize("empty_middle", (False, True))
async def test_optional_discovery_collects_all_pages(method: str, session_id: str | None, empty_middle: bool) -> None:
    from mcp.types import Prompt, PromptArgument, Resource, ResourceTemplate

    field: Final = {
        "prompts/list": "prompts",
        "resources/list": "resources",
        "resources/templates/list": "resourceTemplates",
    }[method]
    entries: Final = tuple(
        {
            "prompts/list": Prompt(
                name=f"item-{index}",
                description="prompt description",
                arguments=[PromptArgument(name="query", required=True)],
            ),
            "resources/list": Resource(
                name=f"item-{index}",
                uri=f"test://item/{index}",
                mime_type="text/plain",
                description="resource description",
            ),
            "resources/templates/list": ResourceTemplate(
                name=f"item-{index}", uri_template=f"test://item/{index}/{{query}}", mime_type="text/plain"
            ),
        }[method]
        for index in range(5)
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(405)
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": session_id} if session_id else {},
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": (payload.params or {})["protocolVersion"],
                        "capabilities": {"prompts": {}, "resources": {}},
                        "serverInfo": {"name": "paged", "version": "1"},
                    },
                },
            )
        assert payload.method == method
        assert request.headers.get("mcp-session-id") == session_id
        cursor: Final = (payload.params or {}).get("cursor")
        assert cursor in (None, "opaque:/second+page", "opaque:/last+page")
        page: Final = (
            entries[:3] if cursor is None else (() if empty_middle and cursor == "opaque:/second+page" else entries[3:])
        )
        next_cursor: Final = (
            "opaque:/second+page"
            if cursor is None
            else "opaque:/last+page"
            if empty_middle and cursor == "opaque:/second+page"
            else ""
        )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    field: [item.model_dump(mode="json", by_alias=True) for item in page],
                    "nextCursor": next_cursor,
                },
            },
        )

    responder: Final = Mock(side_effect=respond)
    client: Final = _MockTransportClient(responder, server_url="https://example.com/mcp")
    operation: Final = {
        "prompts/list": client.list_prompts,
        "resources/list": client.list_resources,
        "resources/templates/list": client.list_resource_templates,
    }[method]
    assert await operation(raise_on_error=True) == list(entries)
    requests: Final = tuple(
        _JSONRPC_MESSAGE_ADAPTER.validate_json(call.args[0].content)
        for call in responder.call_args_list
        if call.args[0].method == "POST"
    )
    assert sum(isinstance(request, JSONRPCRequest) and request.method == "initialize" for request in requests) == 1
    assert tuple(
        (request.params or {}).get("cursor")
        for request in requests
        if isinstance(request, JSONRPCRequest) and request.method == method
    ) == ((None, "opaque:/second+page", "opaque:/last+page") if empty_middle else (None, "opaque:/second+page"))
    assert sum(call.args[0].method == "DELETE" for call in responder.call_args_list) == (1 if session_id else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("prompts/list", "resources/list", "resources/templates/list"))
async def test_optional_discovery_allows_exhaustion_at_page_cap(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_client_module, "MCP_TOOL_LISTING_MAX_PAGES", 2, raising=False)
    field: Final = {
        "prompts/list": "prompts",
        "resources/list": "resources",
        "resources/templates/list": "resourceTemplates",
    }[method]

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            result: Final = {
                "protocolVersion": (payload.params or {})["protocolVersion"],
                "capabilities": {"prompts": {}, "resources": {}},
                "serverInfo": {"name": "empty-pages", "version": "1"},
            }
            return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": result})
        assert payload.method == method
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {field: [], "nextCursor": None if (payload.params or {}).get("cursor") else "last-page"},
            },
        )

    responder: Final = Mock(side_effect=respond)
    client: Final = _MockTransportClient(responder, server_url="https://example.com/mcp")
    operation: Final = {
        "prompts/list": client.list_prompts,
        "resources/list": client.list_resources,
        "resources/templates/list": client.list_resource_templates,
    }[method]
    assert await operation(raise_on_error=True) == []
    assert (
        sum(
            isinstance(payload := _JSONRPC_MESSAGE_ADAPTER.validate_json(call.args[0].content), JSONRPCRequest)
            and payload.method == method
            for call in responder.call_args_list
        )
        == 2
    )


def test_standalone_client_request_does_not_require_proxy_dependencies():
    import textwrap

    from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

    script = textwrap.dedent("""
        import asyncio
        import sys
        for name in ("fastapi", "meteorjson", "email_validator", "annotated_doc"):
            sys.modules[name] = None
        import httpx2
        from litellm.mcp_client.client import MCPClient

        async def request():
            upstream = MCPClient(server_url="https://upstream.example/mcp")
            transport = httpx2.MockTransport(lambda request: httpx2.Response(200))
            async with upstream._create_httpx_client_factory(transport=transport)() as client:
                response = await client.post(upstream.server_url, json={"method": "tools/call"})
                assert response.status_code == 200
            assert all(sys.modules[name] is None for name in ("fastapi", "meteorjson", "email_validator", "annotated_doc"))

        asyncio.run(request())
        print("standalone request succeeded")
    """)
    result = run_child_interpreter(script, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "standalone request succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("resolved", (False, True))
async def test_discovery_auth_fingerprint_tracks_effective_credentials(resolved: bool) -> None:
    from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import StaticHeaderAuth

    def client(token: str) -> MCPClient:
        return MCPClient(
            server_url="https://example.com/mcp",
            auth_type=MCPAuth.api_key,
            auth_value=None if resolved else token,
            resolved_auth=StaticHeaderAuth(token) if resolved else None,
        )

    original: Final = await client("private-original-credential").discovery_auth_fingerprint()
    repeated: Final = await client("private-original-credential").discovery_auth_fingerprint()
    replaced: Final = await client("private-replaced-credential").discovery_auth_fingerprint()
    assert original == repeated
    assert await client("private-original-credential").subscription_auth_fingerprint() == original
    assert await client("private-replaced-credential").subscription_auth_fingerprint() == replaced
    assert original != replaced
    assert len(original) == 64
    assert "private-original-credential" not in original


@pytest.mark.asyncio
async def test_discovery_auth_fingerprint_tracks_aws_sigv4_credential_identity() -> None:
    def client(access_key_id: str) -> MCPClient:
        return MCPClient(
            server_url="https://example.com/mcp",
            auth_type=MCPAuth.aws_sigv4,
            aws_auth=MCPSigV4Auth(
                aws_access_key_id=access_key_id,
                aws_secret_access_key="private-secret",
                aws_region_name="us-east-1",
            ),
        )

    original: Final = await client("AKIAORIGINAL").discovery_auth_fingerprint()
    repeated: Final = await client("AKIAORIGINAL").discovery_auth_fingerprint()
    rotated: Final = await client("AKIAROTATED").discovery_auth_fingerprint()
    assert original == repeated
    assert await client("AKIAORIGINAL").subscription_auth_fingerprint() == original
    assert await client("AKIAROTATED").subscription_auth_fingerprint() == rotated
    assert original != rotated
    assert "AKIAORIGINAL" not in original


@pytest.mark.asyncio
async def test_request_auth_preview_uses_the_same_effective_headers_as_egress() -> None:
    from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import StaticHeaderAuth

    client: Final = MCPClient(
        server_url="https://upstream.example/mcp",
        auth_type=MCPAuth.bearer_token,
        resolved_auth=StaticHeaderAuth("Bearer resolved"),
        extra_headers={"X-Trace": "trace"},
    )
    request: Final = await client.prepare_request_auth()
    assert request.method == "POST"
    assert str(request.url) == "https://upstream.example/mcp"
    assert request.headers["Authorization"] == "Bearer resolved"
    assert request.headers["X-Trace"] == "trace"


@pytest.mark.asyncio
@pytest.mark.parametrize("rpc_error", [False, True])
async def test_expired_session_preserves_sdk_error_and_next_operation_reinitializes(rpc_error: bool) -> None:
    from mcp.types import INVALID_REQUEST, METHOD_NOT_FOUND

    requests = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        payload = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        requests.append((payload["method"], request.headers.get("mcp-session-id")))
        if payload["method"] == "initialize":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": f"session-{len(requests)}"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "serverInfo": {"name": "expiry-test", "version": "1"},
                    },
                },
            )
        if len(requests) == 2:
            if rpc_error:
                return httpx2.Response(
                    404,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "error": {"code": METHOD_NOT_FOUND, "message": "Tool catalog unavailable"},
                    },
                )
            return httpx2.Response(404)
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": []}})

    client = MCPClient(server_url="https://example.com/mcp", timeout=3)
    async with client._create_httpx_client_factory(transport=httpx2.MockTransport(respond))() as http_client:
        with pytest.raises(MCPError) as caught:
            await client._execute_session_operation(
                streamable_http_client(client.server_url, http_client=http_client), lambda session: session.list_tools()
            )
        assert caught.value.error.code == (METHOD_NOT_FOUND if rpc_error else INVALID_REQUEST)
        assert caught.value.error.message == ("Tool catalog unavailable" if rpc_error else "Session terminated")
        result = await client._execute_session_operation(
            streamable_http_client(client.server_url, http_client=http_client), lambda session: session.list_tools()
        )
    assert result.tools == []
    assert requests == [
        ("initialize", None),
        ("tools/list", "session-1"),
        ("initialize", None),
        ("tools/list", "session-3"),
    ]


@pytest.mark.asyncio
async def test_404_before_session_initialization_preserves_method_not_found() -> None:
    from mcp.types import METHOD_NOT_FOUND

    client = MCPClient(server_url="https://example.com/mcp", timeout=3)
    transport = httpx2.MockTransport(lambda request: httpx2.Response(404))
    async with client._create_httpx_client_factory(transport=transport)() as http_client:
        with pytest.raises(MCPError) as caught:
            await client._execute_session_operation(
                streamable_http_client(client.server_url, http_client=http_client), lambda session: session.list_tools()
            )
    assert caught.value.error.code == METHOD_NOT_FOUND
    assert caught.value.error.message == "Not Found"


@pytest.mark.parametrize("missing_module", ("mcp", "httpx2", "mcp.types", "openai.types.chat"))
def test_public_mcp_import_missing_dependency(missing_module: str) -> None:
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name.startswith(("litellm.mcp_client", "mcp.", "mcp_types.")) or name == "mcp":
                del sys.modules[name]
        with patch.dict(sys.modules, {missing_module: None}):
            with pytest.raises(ImportError) as caught:
                importlib.import_module("litellm.mcp_client.client")

    if missing_module in ("mcp", "httpx2"):
        assert "pip install 'litellm[mcp]'" in str(caught.value)
        assert isinstance(caught.value.__cause__, ModuleNotFoundError)
        assert caught.value.__cause__.name == missing_module
    else:
        assert isinstance(caught.value, ModuleNotFoundError)
        assert caught.value.name == missing_module
        assert caught.value.__cause__ is None
        assert "litellm[mcp]" not in str(caught.value)


def test_public_mcp_import_preserves_incompatible_sdk_error() -> None:
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name.startswith("litellm.mcp_client"):
                del sys.modules[name]
        with patch.dict(sys.modules, {"mcp": ModuleType("mcp")}):
            with pytest.raises(ImportError, match="cannot import name 'ClientSession'") as caught:
                importlib.import_module("litellm.mcp_client.client")

    assert not isinstance(caught.value, ModuleNotFoundError)
    assert caught.value.__cause__ is None
    assert "litellm[mcp]" not in str(caught.value)


@pytest.mark.parametrize("grouped", (False, True))
@pytest.mark.parametrize("raise_on_error", (False, True))
@pytest.mark.parametrize("termination", ("ok", "failure", "hang"))
def test_outer_deadline_delivers_session_termination(termination: str, grouped: bool, raise_on_error: bool) -> None:
    loop: Final = AutojumpClockLoop()

    async def scenario() -> None:
        deleted: Final = asyncio.Event()
        started: Final = asyncio.Event()
        caller_deadline: Final[asyncio.Future[anyio.CancelScope]] = asyncio.get_running_loop().create_future()

        async def respond(request: httpx2.Request) -> httpx2.Response:
            await anyio.lowlevel.checkpoint()
            if request.method == "DELETE":
                first_termination: Final = not deleted.is_set()
                deleted.set()
                if termination == "hang" and first_termination:
                    await anyio.sleep_forever()
                return httpx2.Response(500 if termination == "failure" else 200)
            if request.method == "GET":
                return httpx2.Response(405)
            payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
            if not isinstance(payload, JSONRPCRequest):
                return httpx2.Response(202)
            if payload.method == "initialize":
                return httpx2.Response(
                    200,
                    headers={"mcp-session-id": "cancel-owned-session"},
                    json={
                        "jsonrpc": "2.0",
                        "id": payload.id,
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "cancellation-peer", "version": "1"},
                        },
                    },
                )
            if payload.method == "tools/list":
                return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": {"tools": []}})
            started.set()
            caller_deadline.result().deadline = anyio.current_time()
            await anyio.sleep_forever()
            raise AssertionError("cancelled request resumed")

        client: Final = _MockTransportClient(respond, server_url="https://example.com/mcp", timeout=30)

        async def invoke() -> None:
            with anyio.fail_after(None) as deadline:
                caller_deadline.set_result(deadline)
                pending: Final = client.call_tool(
                    CallToolRequestParams(name="slow", arguments={}), raise_on_error=raise_on_error
                )
                if grouped:
                    await asyncio.gather(pending)
                else:
                    await pending

        async def run_the_clock_past_the_cleanup_bound() -> None:
            await deleted.wait()
            for seconds in (5, 1.5, 20):
                loop.advance(seconds)
                for _ in range(10_000):
                    await anyio.lowlevel.checkpoint()

        clock: Final = asyncio.create_task(run_the_clock_past_the_cleanup_bound()) if termination == "hang" else None
        try:
            with anyio.fail_after(20):
                with pytest.raises(TimeoutError):
                    await invoke()
        finally:
            if clock is not None:
                clock.cancel()
        assert started.is_set()
        assert deleted.is_set(), "Cancellation must deliver DELETE before returning to the caller"

        assert anyio.current_time() - caller_deadline.result().deadline < 6.5
        assert await client.list_tools(raise_on_error=True) == []

    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("original_error", (False, True), ids=("operation_succeeds", "operation_fails"))
@pytest.mark.parametrize("listing_session_enabled", (False, True), ids=("default_session", "listing_session"))
async def test_task_cancellation_during_cleanup_preserves_failure(
    original_error: bool, listing_session_enabled: bool
) -> None:
    deleting: Final = asyncio.Event()
    drained: Final = asyncio.Event()
    original: Final = RuntimeError("operation failed before teardown")

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleting.set()
            try:
                await anyio.sleep_forever()
            finally:
                drained.set()
        if request.method == "GET":
            return httpx2.Response(405)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        return httpx2.Response(
            200,
            headers={"mcp-session-id": "cleanup-session"},
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    "protocolVersion": (payload.params or {})["protocolVersion"],
                    "capabilities": {},
                    "serverInfo": {"name": "cleanup-peer", "version": "1"},
                },
            },
        )

    async def operation(session: mcp_client_module.ClientSession) -> str:
        if original_error:
            raise original
        return "completed"

    if listing_session_enabled:
        client: Final = MCPClient(
            server_url="https://example.com/mcp",
            timeout=30,
            upstream_transport=httpx2.MockTransport(respond),
        )
        listing_session: Final = ToolListingSession()
    else:
        client = _MockTransportClient(respond, server_url="https://example.com/mcp", timeout=30)
        listing_session = None
    task: Final = asyncio.create_task(client.run_with_session(operation, listing_session=listing_session))
    await asyncio.wait_for(deleting.wait(), 2)
    cancel_count: Final = 1 if listing_session_enabled else 3
    for _ in range(cancel_count):
        task.cancel()
        await asyncio.sleep(0)
    with pytest.raises(RuntimeError if original_error else asyncio.CancelledError) as caught:
        await task
    assert drained.is_set(), "Caller must wait for termination cleanup to finish"
    if original_error:
        assert caught.value is original
    else:
        assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (302, 307))
async def test_session_bound_cleanup_does_not_follow_redirect(status_code: int) -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "redirect-session"
    requests: Final[list[httpx2.Request]] = []
    redirected: Final[list[httpx2.Request]] = []
    message_adapter: Final = TypeAdapter(JSONRPCMessage)

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.host == "redirect.example":
            redirected.append(request)
            return httpx2.Response(200)
        if request.method == "DELETE":
            assert request.headers.get("mcp-session-id") == session_id
            assert request.headers.get("mcp-protocol-version") == protocol_version
            return httpx2.Response(
                status_code,
                headers={"Location": "https://redirect.example/termination"},
            )

        message: Final = message_adapter.validate_json(request.content)
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        assert isinstance(message, JSONRPCRequest)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": session_id},
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "redirect-test", "version": "1"},
                    },
                },
            )
        assert message.method == "tools/list"
        return httpx2.Response(
            200,
            json={"jsonrpc": "2.0", "id": message.id, "result": {"tools": [], "nextCursor": None}},
        )

    client: Final = MCPClient(
        server_url="https://example.com/mcp",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    await client.list_tools_page(PaginatedRequestParams(), listing_session=ToolListingSession())

    deletes: Final = tuple(request for request in requests if request.method == "DELETE")
    assert len(deletes) == 1
    assert str(deletes[0].url) == "https://example.com/mcp"
    assert not redirected


@pytest.mark.asyncio
@pytest.mark.parametrize("original_error", (False, True))
@pytest.mark.parametrize("cancel_mode", ("task", "scope"))
async def test_http_close_cancellation_cannot_turn_into_success(original_error: bool, cancel_mode: str) -> None:
    closing: Final = asyncio.Event()
    drained: Final = asyncio.Event()
    original: Final = RuntimeError("failed before HTTP close")

    class ClosingHTTPClient(httpx2.AsyncClient):
        async def aclose(self) -> None:
            closing.set()
            try:
                await anyio.sleep_forever()
            finally:
                drained.set()

    class ClosingMCPClient(MCPClient):
        def _create_transport_context(self):
            http_client: Final = ClosingHTTPClient(transport=httpx2.MockTransport(lambda _: httpx2.Response(200)))
            return streamable_http_client(self.server_url, http_client=http_client), http_client

        async def _execute_session_operation(self, transport_ctx, operation, http_client=None):
            if original_error:
                raise original
            return "completed"

    client: Final = ClosingMCPClient(server_url="https://example.com/mcp")

    async def invoke() -> str:
        with anyio.fail_after(0.05 if cancel_mode == "scope" else None):
            return await client.run_with_session(AsyncMock())

    task: Final = asyncio.create_task(invoke())
    await asyncio.wait_for(closing.wait(), 2)
    if cancel_mode == "task":
        task.cancel()
    cancellation_type: Final = asyncio.CancelledError if cancel_mode == "task" else TimeoutError
    with pytest.raises(RuntimeError if original_error else cancellation_type) as caught:
        await task
    assert drained.is_set(), "Caller must wait for HTTP closure to finish"
    if original_error:
        assert caught.value is original
    elif cancel_mode == "task":
        assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "auto"])
@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("callbacks", [False, True])
async def test_configured_upstream_revision_is_offered_and_checked(revision, accepted, callbacks):
    from mcp.types import JSONRPCRequest
    from mcp_types.version import LATEST_HANDSHAKE_VERSION

    offered = LATEST_HANDSHAKE_VERSION if revision == "auto" else revision

    def respond(request):
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            assert payload.params["protocolVersion"] == offered
            assert ("sampling" in payload.params["capabilities"]) == callbacks
            assert ("elicitation" in payload.params["capabilities"]) == callbacks
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": offered if accepted else "unsupported",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "upstream", "version": "1"},
                    },
                },
            )
        assert accepted, "No operation may execute after failed version negotiation"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
            },
        )

    client = _MockTransportClient(
        respond,
        server_url="https://example.com/mcp",
        protocol_version=revision,
        sampling_callback=AsyncMock() if callbacks else None,
        elicitation_callback=AsyncMock() if callbacks else None,
    )
    if accepted:
        result = await client.list_tools(raise_on_error=True)
        assert [tool.name for tool in result] == ["echo"]
    else:
        with pytest.raises((MCPError, RuntimeError), match="protocol version"):
            await client.list_tools(raise_on_error=True)


@pytest.mark.parametrize("revision", ["unknown", "", None])
def test_upstream_protocol_configuration_rejects_unavailable_modes(revision):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        MCPClient(protocol_version=revision)


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [True, False])
async def test_modern_upstream_requests_are_self_contained_without_initialization(accepted: bool) -> None:
    from queue import SimpleQueue

    from mcp.types import ToolsCapability

    methods: Final[SimpleQueue[str]] = SimpleQueue()

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        methods.put(payload.method)
        assert payload.method != "initialize", "Modern operations must not establish a legacy session"
        assert "mcp-session-id" not in request.headers
        assert request.headers["mcp-protocol-version"] == "2026-07-28"
        assert request.headers["authorization"] == "Bearer upstream-credential"
        assert payload.params is not None
        metadata: Final = payload.params["_meta"]
        assert metadata["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
        assert "io.modelcontextprotocol/clientCapabilities" in metadata
        if payload.method == "server/discover":
            discovery: Final = DiscoverResult(
                supported_versions=["2026-07-28"] if accepted else ["2025-11-25"],
                capabilities=ServerCapabilities(tools=ToolsCapability()),
                instructions="modern instructions",
            )
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": discovery.model_dump(by_alias=True, exclude_none=True),
                },
            )
        assert accepted, "Rejected negotiation must prevent upstream execution"
        if payload.method == "tools/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "resultType": "complete",
                        "cacheScope": "private",
                        "ttlMs": 0,
                        "tools": [{"name": "add", "inputSchema": {"type": "object"}}],
                    },
                },
            )
        assert payload.method == "tools/call"
        assert payload.params["arguments"] == {"a": 2, "b": 3}
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {"resultType": "complete", "content": [{"type": "text", "text": "5"}], "isError": False},
            },
        )

    client: Final = _MockTransportClient(
        respond,
        server_url="https://example.com/mcp",
        protocol_version="2026-07-28",
        auth_type=MCPAuth.bearer_token,
        auth_value="upstream-credential",
    )
    params: Final = CallToolRequestParams(name="add", arguments={"a": 2, "b": 3})
    if accepted:
        result: Final = await client.call_tool(params, raise_on_error=True)
        assert result.content[0].text == "5"
        assert not result.is_error
        assert client._last_initialize_instructions == "modern instructions"
        assert tuple(methods.get_nowait() for _ in range(methods.qsize())) == (
            "server/discover",
            "tools/list",
            "tools/call",
        )
    else:
        with pytest.raises((MCPError, RuntimeError), match="protocol version"):
            await client.call_tool(params, raise_on_error=True)
        assert tuple(methods.get_nowait() for _ in range(methods.qsize())) == ("server/discover",)


@pytest.mark.asyncio
@pytest.mark.parametrize("paginated", (False, True))
@pytest.mark.parametrize("valid_annotation", (True, False))
async def test_modern_call_emits_listed_argument_headers(paginated: bool, valid_annotation: bool) -> None:
    from collections.abc import Mapping
    from queue import SimpleQueue

    from mcp.types import ToolsCapability

    calls: Final[SimpleQueue[str]] = SimpleQueue()

    def response_result(request: httpx2.Request, payload: JSONRPCRequest) -> Mapping[str, object]:
        assert payload.params is not None
        caller: Final = request.headers["authorization"].removeprefix("Bearer ")
        if payload.method == "server/discover":
            return DiscoverResult(
                supported_versions=["2026-07-28"], capabilities=ServerCapabilities(tools=ToolsCapability())
            ).model_dump(by_alias=True, exclude_none=True)
        if payload.method == "tools/list":
            if paginated and "cursor" not in payload.params:
                return {
                    "resultType": "complete",
                    "cacheScope": "private",
                    "ttlMs": 0,
                    "tools": [],
                    "nextCursor": "second",
                }
            return {
                "resultType": "complete",
                "cacheScope": "private",
                "ttlMs": 0,
                "tools": [
                    {
                        "name": "quote",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "workspace": {
                                    "type": "string" if valid_annotation else "number",
                                    "x-mcp-header": caller,
                                },
                                "count": {"type": "integer", "x-mcp-header": "Count"},
                                "preview": {"type": "boolean", "x-mcp-header": "Preview"},
                            },
                        },
                    }
                ],
            }
        assert payload.method == "tools/call"
        calls.put(caller)
        assert valid_annotation, "Invalid header definitions must prevent dispatch"
        assert request.headers.get(f"mcp-param-{caller.lower()}") == caller
        assert request.headers.get("mcp-param-count") == "3"
        assert request.headers.get("mcp-param-preview") == "true"
        assert set(key for key in request.headers if key.startswith("mcp-param-")) == {
            f"mcp-param-{caller.lower()}",
            "mcp-param-count",
            "mcp-param-preview",
        }
        assert payload.params["arguments"] == {"workspace": caller, "count": 3, "preview": True}
        return {"resultType": "complete", "content": [{"type": "text", "text": "quoted"}], "isError": False}

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        return httpx2.Response(
            200, json={"jsonrpc": "2.0", "id": payload.id, "result": response_result(request, payload)}
        )

    async def call_as(caller: str) -> None:
        client: Final = _MockTransportClient(
            respond,
            server_url="https://example.com/mcp",
            protocol_version="2026-07-28",
            auth_type=MCPAuth.bearer_token,
            auth_value=caller,
        )
        params: Final = CallToolRequestParams(
            name="quote", arguments={"workspace": caller, "count": 3, "preview": True}
        )
        if not valid_annotation:
            with pytest.raises(MCPError, match="schema is unavailable"):
                await client.call_tool(params, raise_on_error=True)
            return
        result: Final = await client.call_tool(params, raise_on_error=True)
        assert result.is_error is False
        assert result.content[0].text == "quoted"

    await asyncio.gather(call_as("Engineering"), call_as("Finance"))
    assert calls.qsize() == (2 if valid_annotation else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ("page_cap", "repeated_cursor"))
@pytest.mark.parametrize("schema_available", (False, True))
async def test_modern_call_requires_schema_from_bounded_listing(
    stop: str, schema_available: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from queue import SimpleQueue

    from mcp.types import ToolsCapability

    monkeypatch.setattr("litellm.mcp_client.tools.MCP_TOOL_LISTING_MAX_PAGES", 2)
    methods: Final[SimpleQueue[str]] = SimpleQueue()

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        methods.put(payload.method)
        if payload.method == "server/discover":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": DiscoverResult(
                        supported_versions=["2026-07-28"], capabilities=ServerCapabilities(tools=ToolsCapability())
                    ).model_dump(by_alias=True, exclude_none=True),
                },
            )
        if payload.method == "tools/list":
            assert payload.params is not None
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "resultType": "complete",
                        "cacheScope": "private",
                        "ttlMs": 0,
                        "nextCursor": "loop"
                        if stop == "repeated_cursor"
                        else str(int(payload.params.get("cursor", "0")) + 1),
                        "tools": [
                            {
                                "name": "quote",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"workspace": {"type": "string", "x-mcp-header": "Workspace"}},
                                },
                            }
                        ]
                        if schema_available
                        else [],
                    },
                },
            )
        assert payload.method == "tools/call"
        assert schema_available, "An unavailable schema must not permit dispatch without required headers"
        assert request.headers["mcp-param-workspace"] == "engineering"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {"resultType": "complete", "content": [{"type": "text", "text": "quoted"}], "isError": False},
            },
        )

    client: Final = _MockTransportClient(respond, server_url="https://example.com/mcp", protocol_version="2026-07-28")
    params: Final = CallToolRequestParams(name="quote", arguments={"workspace": "engineering"})
    if schema_available:
        result: Final = await client.call_tool(params, raise_on_error=True)
        assert not result.is_error
        assert result.content[0].text == "quoted"
    else:
        with pytest.raises(MCPError, match="schema is unavailable") as error:
            await client.call_tool(params, raise_on_error=True)
        assert error.value.code == -32603
    observed: Final = tuple(methods.get_nowait() for _ in range(methods.qsize()))
    assert observed.count("tools/list") == 2
    assert observed.count("tools/call") == int(schema_available)


@pytest.mark.asyncio
async def test_cancelled_modern_catalog_load_prevents_tool_execution() -> None:
    from queue import SimpleQueue

    from mcp.types import ToolsCapability

    listing_started: Final = asyncio.Event()
    hold_listing: Final = asyncio.Event()
    methods: Final[SimpleQueue[str]] = SimpleQueue()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        methods.put(payload.method)
        if payload.method == "tools/list":
            listing_started.set()
            await hold_listing.wait()
        assert payload.method == "server/discover", "A cancelled listing must not dispatch a tool call"
        discovery: Final = DiscoverResult(
            supported_versions=["2026-07-28"], capabilities=ServerCapabilities(tools=ToolsCapability())
        )
        return httpx2.Response(
            200,
            json={"jsonrpc": "2.0", "id": payload.id, "result": discovery.model_dump(by_alias=True, exclude_none=True)},
        )

    client: Final = _MockTransportClient(respond, server_url="https://example.com/mcp", protocol_version="2026-07-28")
    task: Final = asyncio.create_task(
        client.call_tool(CallToolRequestParams(name="quote", arguments={}), raise_on_error=True)
    )
    observed_listing: Final = asyncio.create_task(listing_started.wait())
    try:
        await asyncio.wait((task, observed_listing), return_when=asyncio.FIRST_COMPLETED)
        assert listing_started.is_set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tuple(methods.get_nowait() for _ in range(methods.qsize())) == ("server/discover", "tools/list")
    finally:
        task.cancel()
        observed_listing.cancel()
        await asyncio.gather(task, observed_listing, return_exceptions=True)


def test_modern_upstream_rejects_legacy_sse_transport() -> None:
    with pytest.raises(ValueError, match="transport"):
        MCPClient(protocol_version="2026-07-28", transport_type=MCPTransport.sse)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, field, item",
    [
        ("tools/list", "tools", {"name": "second", "inputSchema": {"type": "object"}}),
        ("prompts/list", "prompts", {"name": "second"}),
        ("resources/list", "resources", {"name": "second", "uri": "status://second"}),
        ("resources/templates/list", "resourceTemplates", {"name": "second", "uriTemplate": "status://{name}"}),
    ],
)
async def test_single_catalog_page_preserves_cursor_metadata_and_request_cursor(method, field, item):
    from mcp.types import (
        ListPromptsRequest,
        ListResourcesRequest,
        ListResourceTemplatesRequest,
        ListToolsRequest,
        PaginatedRequestParams,
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        payload = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": LATEST_HANDSHAKE_VERSION,
                        "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                        "serverInfo": {"name": "pagination", "version": "1"},
                    },
                },
            )
        assert payload.method == method
        assert payload.params is not None
        assert payload.params["cursor"] == "upstream-position"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    field: [item],
                    "nextCursor": "upstream-next",
                    "_meta": {"revision": "revision-two"},
                },
            },
        )

    client = _MockTransportClient(respond, server_url="https://upstream.example.com/mcp")
    request_type = {
        "tools/list": ListToolsRequest,
        "prompts/list": ListPromptsRequest,
        "resources/list": ListResourcesRequest,
        "resources/templates/list": ListResourceTemplatesRequest,
    }[method]
    result = await client.list_page(request_type(params=PaginatedRequestParams(cursor="upstream-position")))
    assert result.model_dump(by_alias=True)[field][0]["name"] == "second"
    assert result.next_cursor == "upstream-next"
    assert result.meta == {"revision": "revision-two"}


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["prompts/list", "resources/list", "resources/templates/list"])
@pytest.mark.parametrize("failure", ["unadvertised", "method_missing", "upstream_error"])
@pytest.mark.parametrize("cursor", [None, "continuation"])
async def test_optional_catalog_distinguishes_absent_capability_from_failed_continuation(method, failure, cursor):
    from mcp.types import (
        ListPromptsRequest,
        ListResourcesRequest,
        ListResourceTemplatesRequest,
        PaginatedRequestParams,
    )

    methods = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        payload = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        methods.append(payload.method)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": LATEST_HANDSHAKE_VERSION,
                        "capabilities": {} if failure == "unadvertised" else {"prompts": {}, "resources": {}},
                        "serverInfo": {"name": "optional", "version": "1"},
                    },
                },
            )
        assert payload.method == method
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "error": {
                    "code": -32601 if failure == "method_missing" else -32603,
                    "message": "Upstream unavailable",
                },
            },
        )

    client = _MockTransportClient(respond, server_url="https://upstream.example.com/mcp")
    request_type = {
        "prompts/list": ListPromptsRequest,
        "resources/list": ListResourcesRequest,
        "resources/templates/list": ListResourceTemplatesRequest,
    }[method]
    request = request_type(params=PaginatedRequestParams(cursor=cursor))
    if cursor is not None or failure == "upstream_error":
        with pytest.raises(MCPError):
            await client.list_page(request)
    else:
        result = await client.list_page(request)
        collection: Final = {
            "prompts/list": "prompts",
            "resources/list": "resources",
            "resources/templates/list": "resource_templates",
        }[method]
        assert getattr(result, collection) == []
        assert result.next_cursor is None
    if failure == "unadvertised":
        assert method not in methods


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,field,entry",
    [
        ("prompts", "prompts", {"name": "example"}),
        ("resources", "resources", {"name": "example", "uri": "test://example"}),
        ("resource_templates", "resourceTemplates", {"name": "example", "uriTemplate": "test://{name}"}),
    ],
)
@pytest.mark.parametrize("ttl", [0, 5000])
@pytest.mark.parametrize("cleanup_phase", ["transport", "http_client"])
@pytest.mark.parametrize("cleanup_seconds", [0, 2, 6])
async def test_optional_discovery_retains_freshness_across_pages(
    kind: str, field: str, entry: dict[str, str], ttl: int, cleanup_phase: str, cleanup_seconds: int
) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        if payload.method == "server/discover":
            discovery_result: Final = {
                "supportedVersions": ["2026-07-28"],
                "capabilities": {"prompts": {}, "resources": {}},
                "ttlMs": 0,
                "cacheScope": "private",
                "resultType": "complete",
            }
            return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": discovery_result})
        following: Final = bool((payload.params or {}).get("cursor"))
        listing_result: Final = {
            field: [entry],
            "ttlMs": ttl if following else 9000,
            "cacheScope": "private" if following else "public",
            "resultType": "complete",
            **({} if following else {"nextCursor": "next"}),
        }
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": listing_result})

    clock: Final = ManualClockLoop()

    class CleanupTransport(httpx2.AsyncBaseTransport):
        def __init__(self) -> None:
            self._transport = httpx2.MockTransport(respond)

        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            return await self._transport.handle_async_request(request)

        async def aclose(self) -> None:
            await self._transport.aclose()
            if cleanup_phase == "http_client":
                clock.advance(cleanup_seconds)

    @asynccontextmanager
    async def transport_with_cleanup(url: str, http_client: httpx2.AsyncClient) -> AsyncIterator[_TransportStreams]:
        async with streamable_http_client(url, http_client=http_client) as streams:
            yield streams
        if cleanup_phase == "transport":
            clock.advance(cleanup_seconds)

    client: Final = _MockTransportClient(
        respond,
        http_transport=CleanupTransport(),
        transport_context=transport_with_cleanup,
        server_url="https://example.com/mcp",
        protocol_version="2026-07-28",
    )

    try:
        with patch.object(mcp_client_module, "time", Mock(monotonic=clock.time)):
            result: Final = await getattr(client, "list_" + kind + "_result")(raise_on_error=True)
    finally:
        clock.close()
    assert len(getattr(result, kind)) == 2
    assert result.cache_scope == "private"
    assert result.next_cursor is None
    assert result.ttl_ms == max(0, ttl - cleanup_seconds * 1000)
    assert len(await getattr(client, "list_" + kind)(raise_on_error=True)) == 2


def test_prompt_continuation_polling_respects_the_original_deadline() -> None:
    from mcp.types import GetPromptRequestParams

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(payload, JSONRPCRequest)
        result: Final = (
            {
                "supportedVersions": ["2026-07-28"],
                "capabilities": {"prompts": {}},
                "resultType": "complete",
                "cacheScope": "private",
                "ttlMs": 0,
            }
            if payload.method == "server/discover"
            else {"resultType": "input_required", "requestState": "pending"}
        )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": result})

    loop: Final = AutojumpClockLoop()
    client: Final = _MockTransportClient(
        respond, server_url="https://example.com/mcp", protocol_version="2026-07-28", timeout=0.12
    )
    try:
        with pytest.raises(TimeoutError):
            loop.run_until_complete(client.get_prompt(GetPromptRequestParams(name="pending")))
        assert loop.time() == pytest.approx(0.12)
    finally:
        loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("form", "url"))
@pytest.mark.parametrize("enabled", (False, True))
async def test_modern_elicitation_honors_server_permission(mode: str, enabled: bool) -> None:
    import anyio
    from mcp import ClientSession, MCPError
    from mcp.shared.message import SessionMessage
    from mcp.types import (
        ElicitRequest,
        ElicitRequestFormParams,
        ElicitRequestParams,
        ElicitRequestURLParams,
        ElicitResult,
        InputRequiredResult,
    )

    async def elicit(context: object, params: ElicitRequestParams) -> ElicitResult:
        return ElicitResult(action="accept")

    client: Final = MCPClient(server_url="https://example.com/mcp", elicitation_callback=elicit if enabled else None)
    request: Final = AsyncMock(
        return_value=InputRequiredResult(
            request_state="pending",
            input_requests={
                "consent": ElicitRequest(
                    params=ElicitRequestFormParams(message="Confirm", requested_schema={"type": "object"})
                    if mode == "form"
                    else ElicitRequestURLParams(message="Confirm", url="https://example.com/confirm")
                )
            },
        )
    )
    send, receive = anyio.create_memory_object_stream[SessionMessage](1)
    async with send, receive:
        session: Final = ClientSession(receive, send)
        if enabled:
            result: Final = await client._request_with_interaction(session, request, None, None, True)
            assert isinstance(result, InputRequiredResult)
            assert result.input_requests["consent"].params.mode == mode
        else:
            with pytest.raises(MCPError, match="Elicitation is disabled"):
                await client._request_with_interaction(session, request, None, None, True)
        request.assert_awaited_once_with(None, None)


class _StatefulUpstreamClient(MCPClient):
    """An MCPClient whose streamable-HTTP transport talks to an in-process stateful MCP server."""

    def __init__(self, app: ASGIApp, *, server_url: str, transport_type: MCPTransport) -> None:
        super().__init__(server_url=server_url, transport_type=transport_type)
        self._app = app

    def _create_transport_context(self) -> tuple[_TransportContext, httpx2.AsyncClient]:
        http_client: Final = self._create_httpx_client_factory(transport=httpx2.ASGITransport(app=self._app))(
            headers=self._get_auth_headers(), timeout=httpx2.Timeout(self.timeout)
        )
        return streamable_http_client(self.server_url, http_client=http_client), http_client


class _InProcessUpstreamClient(MCPClient):
    def __init__(self, server: UpstreamServer, *, elicitation_callback: ElicitationFnT | None = None) -> None:
        super().__init__(
            server_url="http://upstream/mcp",
            transport_type=MCPTransport.http,
            elicitation_callback=elicitation_callback,
        )
        self._server = server

    def _create_transport_context(self) -> tuple[_TransportContext, httpx2.AsyncClient | None]:
        @asynccontextmanager
        async def connected() -> AsyncIterator[_TransportStreams]:
            server_to_client_send, client_receive = anyio.create_memory_object_stream[SessionMessage | Exception](0)
            client_to_server_send, server_receive = anyio.create_memory_object_stream[SessionMessage](0)
            server_task: Final = asyncio.create_task(
                self._server._lowlevel_server.run(
                    server_receive,
                    server_to_client_send,
                    self._server._lowlevel_server.create_initialization_options(),
                )
            )
            try:
                yield client_receive, client_to_server_send
            finally:
                await client_to_server_send.aclose()
                await client_receive.aclose()
                await asyncio.wait_for(server_task, 5)

        return connected(), None


class _ElicitationAnswer(BaseModel):
    label: str

    model_config = ConfigDict(frozen=True)


def _stateful_upstream() -> Starlette:
    service: Final = UpstreamServer("stateful")
    selected: Final[dict[str, str]] = {}

    @service.tool()
    def select_project(name: str, ctx: Context) -> str:
        selected[ctx.headers["mcp-session-id"]] = name
        return f"selected {name}"

    @service.tool()
    def create_feature(title: str, ctx: Context) -> str:
        return f"{selected[ctx.headers['mcp-session-id']]}/{title}"

    return service.streamable_http_app(
        stateless_http=False,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )


def _upstream_with_status_for_method(method: str, status_code: int) -> Starlette:
    service: Final = UpstreamServer("status upstream")

    @service.tool()
    def protected_tool() -> str:
        return "protected"

    app: Final = service.streamable_http_app(
        stateless_http=False,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    async def reject_method(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "POST":
            payload: Final = await request.json()
            if isinstance(payload, dict) and payload.get("method") == method:
                return Response(status_code=status_code, headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=reject_method)
    return app


@pytest.mark.asyncio
async def test_persistent_session_keeps_upstream_state_across_tool_calls() -> None:
    app: Final = _stateful_upstream()
    async with app.router.lifespan_context(app):
        client: Final = _StatefulUpstreamClient(app, server_url="http://upstream/mcp", transport_type=MCPTransport.http)
        per_call: Final = await client.call_tool(CallToolRequestParams(name="select_project", arguments={"name": "a"}))
        assert per_call.is_error is False
        fresh: Final = await client.call_tool(CallToolRequestParams(name="create_feature", arguments={"title": "b"}))
        assert fresh.is_error is True, "a fresh upstream session per call must not see the earlier selection"

        session: Final = client.open_persistent_session()
        try:
            selected: Final = await client.call_tool(
                CallToolRequestParams(name="select_project", arguments={"name": "a"}), persistent_session=session
            )
            created: Final = await client.call_tool(
                CallToolRequestParams(name="create_feature", arguments={"title": "b"}), persistent_session=session
            )
        finally:
            session.close()
        assert selected.is_error is False
        assert created.is_error is False
        assert created.content[0].text == "a/b"
        await asyncio.wait_for(session.wait_closed(), 5)
        assert session.closed


def _client_with_session(
    app: Starlette,
    admission: Callable[[], AbstractAsyncContextManager[None]] | None = None,
) -> tuple[_StatefulUpstreamClient, PersistentMCPSession]:
    client: Final = _StatefulUpstreamClient(app, server_url="http://upstream/mcp", transport_type=MCPTransport.http)
    return client, client.open_persistent_session(admission)


@pytest.mark.asyncio
async def test_persistent_session_survives_a_caller_timeout_on_one_operation() -> None:
    app: Final = _stateful_upstream()
    async with app.router.lifespan_context(app):
        client, session = _client_with_session(app)
        try:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    client.call_tool(
                        CallToolRequestParams(name="select_project", arguments={"name": "a"}),
                        persistent_session=session,
                    ),
                    timeout=0,
                )
            selected: Final = await client.call_tool(
                CallToolRequestParams(name="select_project", arguments={"name": "c"}), persistent_session=session
            )
            created: Final = await client.call_tool(
                CallToolRequestParams(name="create_feature", arguments={"title": "d"}), persistent_session=session
            )
        finally:
            session.close()
        assert selected.is_error is False, "the session must outlive a timed out call"
        assert created.content[0].text == "c/d"
        await asyncio.wait_for(session.wait_closed(), 5)


@pytest.mark.asyncio
async def test_persistent_tool_call_preserves_upstream_http_status_error() -> None:
    app: Final = _upstream_with_status_for_method("tools/call", 401)
    async with app.router.lifespan_context(app):
        client: Final = _StatefulUpstreamClient(
            app,
            server_url="http://upstream/mcp",
            transport_type=MCPTransport.http,
        )
        session: Final = client.open_persistent_session()
        try:
            with pytest.raises(httpx2.HTTPStatusError) as caught:
                await client.call_tool(
                    CallToolRequestParams(name="protected_tool", arguments={}),
                    raise_on_error=True,
                    persistent_session=session,
                )
            assert caught.value.response.status_code == 401
            assert not session.reusable
        finally:
            session.close()
        await asyncio.wait_for(session.wait_closed(), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 503])
async def test_persistent_tool_call_classifies_initialized_notification_status(status_code: int) -> None:
    client: Final = _MockTransportClient(
        _post_status_responder("notifications/initialized", status_code),
        server_url="https://example.com/mcp",
    )
    session: Final = client.open_persistent_session()
    try:
        with pytest.raises(httpx2.HTTPStatusError) as caught:
            await client.call_tool(
                CallToolRequestParams(name="protected_tool", arguments={}),
                raise_on_error=True,
                persistent_session=session,
            )

        assert classify_list_exception(caught.value) == ServerListFault(tag="upstream_error", status_code=status_code)
        rate_limit: Final = upstream_rate_limit(caught.value)
        if status_code == 429:
            assert rate_limit is not None
            assert rate_limit.retry_after_seconds == 7
        else:
            assert rate_limit is None
    finally:
        if not session.closed:
            session.close()
        await asyncio.wait_for(session.wait_closed(), 5)


@pytest.mark.asyncio
async def test_persistent_session_routes_elicitation_to_the_current_clients_callback() -> None:
    service: Final = UpstreamServer("elicitation")

    @service.tool()
    async def ask_for_label(ctx: Context) -> str:
        response: Final = await ctx.elicit("What label should be used?", _ElicitationAnswer)
        return response.data.label if response.data is not None else response.action

    async def first_callback(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
        return ElicitResult(action="accept", content={"label": "first"})

    async def second_callback(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
        return ElicitResult(action="accept", content={"label": "second"})

    first_client: Final = _InProcessUpstreamClient(service, elicitation_callback=first_callback)
    second_client: Final = _InProcessUpstreamClient(service, elicitation_callback=second_callback)
    session: Final = first_client.open_persistent_session()
    try:
        first: Final = await first_client.call_tool(
            CallToolRequestParams(name="ask_for_label", arguments={}), persistent_session=session
        )
        second: Final = await second_client.call_tool(
            CallToolRequestParams(name="ask_for_label", arguments={}), persistent_session=session
        )
    finally:
        session.close()
    assert first.is_error is False and first.content[0].text == "first"
    assert second.is_error is False and second.content[0].text == "second"
    await asyncio.wait_for(session.wait_closed(), 5)


@pytest.mark.asyncio
async def test_persistent_session_without_elicitation_callback_uses_sdk_default() -> None:
    service: Final = UpstreamServer("elicitation default")

    @service.tool()
    async def ask_for_label(ctx: Context) -> str:
        response: Final = await ctx.elicit("What label should be used?", _ElicitationAnswer)
        return response.data.label if response.data is not None else response.action

    client: Final = _InProcessUpstreamClient(service)
    per_call: Final = await client.call_tool(CallToolRequestParams(name="ask_for_label", arguments={}))
    session: Final = client.open_persistent_session()
    try:
        persistent: Final = await client.call_tool(
            CallToolRequestParams(name="ask_for_label", arguments={}), persistent_session=session
        )
    finally:
        session.close()
    await asyncio.wait_for(session.wait_closed(), 5)
    assert persistent.model_dump(mode="json") == per_call.model_dump(mode="json")
    assert "elicitation callback is unavailable" not in str(persistent.model_dump(mode="json"))


@pytest.mark.asyncio
@pytest.mark.parametrize("session_started_in_request", [True, False])
async def test_persistent_session_releases_the_current_requests_scope_response(session_started_in_request) -> None:
    from mcp.server.context import ServerRequestContext

    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse

    app = _stateful_upstream()
    async with app.router.lifespan_context(app):
        client = _StatefulUpstreamClient(app, server_url="http://upstream/mcp", transport_type=MCPTransport.http)
        first = OAuthScopeResponse(AsyncMock(), "https://gateway.example", "/mcp")
        second = OAuthScopeResponse(AsyncMock(), "https://gateway.example", "/mcp")
        context = ServerRequestContext(
            session=MagicMock(),
            lifespan_context={},
            protocol_version="2025-11-25",
            method="tools/call",
            request=Request({"type": "http", SCOPE_RESPONSE_KEY: first}),
        )
        earlier_session = None if session_started_in_request else client.open_persistent_session()
        token = active_mcp_request_ctx_var.set(context)
        session = earlier_session if earlier_session is not None else client.open_persistent_session()
        try:
            selected = await client.call_tool(
                CallToolRequestParams(name="select_project", arguments={"name": "demo"}), persistent_session=session
            )
            assert not selected.is_error and not first.pending
            active_mcp_request_ctx_var.set(
                ServerRequestContext(
                    session=context.session,
                    lifespan_context={},
                    protocol_version="2025-11-25",
                    method="tools/call",
                    request=Request({"type": "http", SCOPE_RESPONSE_KEY: second}),
                )
            )
            created = await client.call_tool(
                CallToolRequestParams(name="create_feature", arguments={"title": "feature"}), persistent_session=session
            )
            assert not created.is_error and created.content[0].text == "demo/feature"
            assert not second.pending
        finally:
            active_mcp_request_ctx_var.reset(token)
            session.close()
            await asyncio.wait_for(session.wait_closed(), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("header_name", ["Authorization", "x-upstream-token"])
async def test_subscription_fingerprint_preserves_context_across_managed_renewal(header_name):
    from litellm.proxy.mcp_server.outbound_credentials.client_credentials import ClientCredentialsBearerAuth
    from litellm.proxy.mcp_server.outbound_credentials.types import ClientCredentialsConfig

    async def refetch(token: str) -> str | None:
        return None

    config = ClientCredentialsConfig(client_id="service", header_name=header_name)

    def client(token, *, scopes=("read",), url="https://upstream.example/mcp", tenant="alice"):
        return MCPClient(
            server_url=url,
            extra_headers={"x-tenant": tenant},
            resolved_auth=ClientCredentialsBearerAuth(token, refetch, config, granted_scopes=scopes),
        )

    original = client("original")
    fingerprint = await original.subscription_auth_fingerprint()
    assert fingerprint == await client("renewed").subscription_auth_fingerprint()
    assert fingerprint != await client("renewed", scopes=("write",)).subscription_auth_fingerprint()
    assert fingerprint != await client("renewed", url="https://other.example/mcp").subscription_auth_fingerprint()
    assert fingerprint != await client("renewed", tenant="bob").subscription_auth_fingerprint()
    assert await original.discovery_auth_fingerprint() != await client("renewed").discovery_auth_fingerprint()
    assert fingerprint != await client("renewed", scopes=None).subscription_auth_fingerprint()
    assert (
        await client("original", scopes=None).subscription_auth_fingerprint()
        != await client("renewed", scopes=None).subscription_auth_fingerprint()
    )
    assert (await original.prepare_request_auth()).headers[header_name] == "Bearer original"


@pytest.mark.asyncio
async def test_notification_callback_keeps_stream_errors_separate_from_protocol_errors() -> None:
    from litellm.mcp_client.client import _receive_session_message

    stream_error = asyncio.get_running_loop().create_future()
    receiver = AsyncMock()
    await _receive_session_message(
        MCPError(code=-32602, message="Unsupported request"), stream_error=stream_error, on_notification=receiver
    )
    assert not stream_error.done()
    receiver.assert_not_awaited()
    first = OSError("Original transport failure")
    for failure in (first, ValueError("Later parser failure")):
        with pytest.raises(RuntimeError, match="MCP response stream failed"):
            await _receive_session_message(failure, stream_error=stream_error, on_notification=receiver)
    assert stream_error.result() is first
    receiver.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_skipping_client_never_asks_the_upstream_for_its_tools() -> None:
    methods_seen: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()
    client: Final = _MockTransportClient(
        count_tool_upstream({"n": 1}, methods_seen),
        server_url="https://upstream.example/mcp",
        transport_type=MCPTransport.http,
        skip_tool_output_validation=True,
    )

    result: Final = await client.call_tool(CallToolRequestParams(name="count", arguments={}))

    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert "tools/list" not in methods_received(methods_seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("skip_validation", "rejected"), [(False, True), (True, False)], ids=["validating", "skipping"]
)
async def test_invalid_structured_output_is_rejected_unless_validation_is_skipped(
    skip_validation: bool, rejected: bool
) -> None:
    client: Final = _MockTransportClient(
        count_tool_upstream({"n": "not-an-integer"}, queue.SimpleQueue()),
        server_url="https://upstream.example/mcp",
        transport_type=MCPTransport.http,
        skip_tool_output_validation=skip_validation,
    )

    result: Final = await client.call_tool(CallToolRequestParams(name="count", arguments={}))

    assert isinstance(result, CallToolResult)
    assert result.is_error is rejected


@pytest.mark.asyncio
async def test_a_skipped_validation_passes_the_upstreams_result_through_unchanged() -> None:
    client: Final = _MockTransportClient(
        count_tool_upstream({"n": "not-an-integer"}, queue.SimpleQueue()),
        server_url="https://upstream.example/mcp",
        transport_type=MCPTransport.http,
        skip_tool_output_validation=True,
    )

    result: Final = await client.call_tool(CallToolRequestParams(name="count", arguments={}))

    assert isinstance(result, CallToolResult)
    assert result.structured_content == {"n": "not-an-integer"}


@pytest.mark.asyncio
async def test_mcp_http_headers_preserve_explicit_trace_context_and_skip_baggage() -> None:
    from opentelemetry import baggage, context
    from opentelemetry.context import Context as OtelContext
    from opentelemetry.sdk.trace import TracerProvider

    url: Final = "http://mcp.test/sse"
    client: Final = MCPClient(url)
    factory: Final = client._create_httpx_client_factory(transport=httpx2.MockTransport(lambda _: httpx2.Response(200)))
    tracer: Final = TracerProvider().get_tracer("mcp-test")
    foreign: Final = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"
    token: Final = context.attach(baggage.set_baggage("private-key", "private-value", context=OtelContext()))
    try:
        async with factory() as http:
            empty: Final = (await http.get(url)).request.headers
            assert "traceparent" not in empty
            with tracer.start_as_current_span("sse opener") as span:
                generated: Final = (await http.get(url)).request.headers
                current: Final = span.get_span_context()
                parent: Final = f"00-{current.trace_id:032x}-{current.span_id:016x}-{current.trace_flags:02x}"
                assert generated["traceparent"] == parent
                assert "baggage" not in generated
                configured: Final = (await http.get(url, headers={"tracestate": "vendor=configured"})).request.headers
                assert configured["traceparent"] == parent
                assert configured["tracestate"] == "vendor=configured"
                headers: Final = [
                    ("TraceParent", foreign),
                    ("TraceState", "vendor=opaque"),
                    ("X-Tag", "a"),
                    ("X-Tag", "b"),
                ]
                explicit: Final = (await http.get(url, headers=headers)).request.headers
                assert explicit.get_list("traceparent") == [foreign]
                assert explicit["tracestate"] == "vendor=opaque"
                assert explicit.get_list("x-tag") == ["a", "b"]
    finally:
        context.detach(token)


@pytest.mark.asyncio
async def test_stdio_session_that_cancels_itself_keeps_its_cancellation_message():
    from litellm.mcp_client.client import SESSION_CLEANUP_TIMEOUT_MESSAGE, _await_stdio_session

    async def session_whose_cleanup_times_out() -> None:
        raise asyncio.CancelledError(SESSION_CLEANUP_TIMEOUT_MESSAGE)

    with pytest.raises(asyncio.CancelledError) as cancellation:
        await _await_stdio_session(session_whose_cleanup_times_out())

    assert cancellation.value.args == (SESSION_CLEANUP_TIMEOUT_MESSAGE,)


class _FakeTimerHandle:
    def __init__(
        self,
        when: float,
        callback: Callable[..., object],
        args: tuple[object, ...],
    ) -> None:
        self._when: Final = when
        self._callback: Final = callback
        self._args: Final = args
        self._cancelled = False

    def when(self) -> float:
        return self._when

    def cancel(self) -> None:
        self._cancelled = True

    def cancelled(self) -> bool:
        return self._cancelled

    def fire(self) -> None:
        if not self._cancelled:
            self._cancelled = True
            self._callback(*self._args)


class _ControlledTimerLoop(asyncio.AbstractEventLoop):
    def __init__(self, real_loop: asyncio.AbstractEventLoop) -> None:
        self._real_loop: Final = real_loop
        self._now = 0.0
        self._handles: Final[list[_FakeTimerHandle]] = []
        self._tasks: Final[list[asyncio.Task[object]]] = []

    def is_closed(self) -> bool:
        return False

    def time(self) -> float:
        return self._now

    def call_later(
        self,
        delay: float,
        callback: Callable[..., object],
        *args: object,
    ) -> _FakeTimerHandle:
        handle: Final = _FakeTimerHandle(self._now + delay, callback, args)
        self._handles.append(handle)
        return handle

    def create_task(self, coro: object, **kwargs: object) -> asyncio.Task[object]:
        task: Final[asyncio.Task[object]] = self._real_loop.create_task(coro)
        self._tasks.append(task)
        return task

    async def advance(self, seconds: float) -> None:
        self._now += seconds
        due: Final = [handle for handle in self._handles if not handle.cancelled() and handle.when() <= self._now]
        for handle in sorted(due, key=lambda h: h.when()):
            handle.fire()
        if self._tasks:
            await asyncio.gather(*self._tasks)
            self._tasks.clear()


@pytest.mark.asyncio
async def test_listing_shutdown_drains_a_retry_scheduled_by_an_inflight_cleanup() -> None:
    from litellm.mcp_client.client import _ToolListingSessionTracker

    tracker: Final = _ToolListingSessionTracker(asyncio.get_running_loop())
    completed: Final = asyncio.Event()

    async def retry() -> None:
        completed.set()

    async def first_attempt() -> None:
        tracker.defer_if_absent(("server", "session"), ("caller", "server"), 0, retry)

    tracker.spawn_cleanup(first_attempt)
    await tracker.drain_cleanups(30)
    assert completed.is_set()


@pytest.mark.asyncio
async def test_listing_session_tracker_enforces_owner_and_total_caps() -> None:
    from functools import partial

    from litellm.mcp_client.client import _ToolListingSessionTracker

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = _ToolListingSessionTracker(clock, max_per_owner=1, max_total=2)
    terminated: Final[list[str]] = []

    async def terminate(sid: str) -> None:
        terminated.append(sid)

    assert tracker.try_retain(("https://s", "sid-1"), ("owner-a", "https://s"), 600.0, partial(terminate, "sid-1"))
    assert not tracker.try_retain(("https://s", "sid-2"), ("owner-a", "https://s"), 600.0, partial(terminate, "sid-2"))
    assert tracker.eviction_candidates(("owner-a", "https://s")) == (("https://s", "sid-1"),)
    tracker.pause_expiration(("https://s", "sid-1"))
    assert tracker.eviction_candidates(("owner-a", "https://s")) == ()
    tracker.release_active(("https://s", "sid-1"))
    assert tracker.try_retain(("https://s", "sid-3"), ("owner-b", "https://s"), 600.0, partial(terminate, "sid-3"))
    assert not tracker.try_retain(("https://s", "sid-3"), ("owner-a", "https://s"), 600.0, partial(terminate, "sid-3"))
    assert tracker.is_retained_or_active(("https://s", "sid-3"))
    assert not tracker.try_retain(("https://s", "sid-4"), ("owner-c", "https://s"), 600.0, partial(terminate, "sid-4"))
    assert tracker.eviction_candidates(("owner-c", "https://s")) == (("https://s", "sid-1"), ("https://s", "sid-3"))

    tracker.defer_if_absent(
        ("https://s", "sid-deferred"), ("owner-c", "https://s"), 5.0, partial(terminate, "sid-deferred")
    )
    tracker.defer_if_absent(
        ("https://s", "sid-deferred"), ("owner-c", "https://s"), 5.0, partial(terminate, "sid-deferred")
    )
    assert tracker.is_retained_or_active(("https://s", "sid-deferred"))
    tracker.defer_if_absent(("https://s", "extra"), ("owner-c", "https://s"), 5.0, partial(terminate, "extra"))
    assert not tracker.is_retained_or_active(("https://s", "extra"))
    await clock.advance(5.0)
    assert terminated == ["sid-deferred"]

    tracker.defer_if_absent(
        ("https://s", "sid-cancelled"), ("owner-c", "https://s"), 5.0, partial(terminate, "sid-cancelled")
    )
    tracker.discard(("https://s", "sid-cancelled"))
    await clock.advance(5.0)
    assert terminated == ["sid-deferred"]

    tracker.pause_expiration(("https://s", "sid-overcap-active"))
    tracker.defer_if_absent(
        ("https://s", "sid-overcap-active"), ("owner-c", "https://s"), 4.0, partial(terminate, "sid-overcap-active")
    )
    await clock.advance(10.0)
    assert terminated == ["sid-deferred"]
    tracker.release_active(("https://s", "sid-overcap-active"))
    await clock.advance(4.0)
    assert terminated == ["sid-deferred", "sid-overcap-active"]

    tracker.defer_if_absent(
        ("https://s", "sid-promoted"), ("owner-c", "https://s"), 3.0, partial(terminate, "sid-promoted")
    )
    tracker.pause_expiration(("https://s", "sid-promoted"))
    tracker.discard(("https://s", "sid-1"))
    assert tracker.try_retain(
        ("https://s", "sid-promoted"),
        ("owner-c", "https://s"),
        600.0,
        partial(terminate, "sid-promoted"),
        preserve_delay=True,
    )
    tracker.release_active(("https://s", "sid-promoted"))
    await clock.advance(3.0)
    assert terminated == ["sid-deferred", "sid-overcap-active", "sid-promoted"]

    tracker.discard(("https://s", "sid-3"))
    await clock.advance(600.0)
    assert terminated == ["sid-deferred", "sid-overcap-active", "sid-promoted"]


@pytest.mark.asyncio
async def test_listing_session_tracker_expire_in_never_extends_earlier_deadline() -> None:
    from functools import partial

    from litellm.mcp_client.client import _ToolListingSessionTracker

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = _ToolListingSessionTracker(clock, max_per_owner=4, max_total=4)
    terminated: Final[list[str]] = []

    async def terminate(sid: str) -> None:
        terminated.append(sid)

    key_keep: Final = ("https://s", "sid-keep")
    key_shorten: Final = ("https://s", "sid-shorten")
    owner: Final = ("owner-a", "https://s")
    assert tracker.try_retain(key_keep, owner, 5.0, partial(terminate, "sid-keep"))
    assert tracker.try_retain(key_shorten, owner, 5.0, partial(terminate, "sid-shorten"))

    tracker.expire_in(key_keep, 60.0)
    tracker.expire_in(key_shorten, 1.0)

    await clock.advance(1.0)
    assert terminated == ["sid-shorten"]
    assert not tracker.is_retained_or_active(key_shorten)
    assert tracker.is_retained_or_active(key_keep)

    await clock.advance(4.0)
    assert terminated == ["sid-shorten", "sid-keep"]
    assert not tracker.is_retained_or_active(key_keep)

    key_idle: Final = ("https://s", "sid-idle-preserve")
    assert tracker.try_retain(key_idle, owner, 10.0, partial(terminate, "sid-idle-preserve"))
    await clock.advance(4.0)
    assert tracker.try_retain(key_idle, owner, 600.0, partial(terminate, "sid-idle-preserve"), preserve_delay=True)
    await clock.advance(5.0)
    assert terminated == ["sid-shorten", "sid-keep"]
    await clock.advance(1.0)
    assert terminated == ["sid-shorten", "sid-keep", "sid-idle-preserve"]


@pytest.mark.asyncio
async def test_listing_session_tracker_pauses_expiration_while_active() -> None:
    from functools import partial

    from litellm.mcp_client.client import _ToolListingSessionTracker

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = _ToolListingSessionTracker(clock, max_per_owner=4, max_total=4)
    terminated: Final[list[str]] = []

    async def terminate(sid: str) -> None:
        terminated.append(sid)

    key: Final = ("https://s", "sid-active")
    owner: Final = ("owner-a", "https://s")
    assert tracker.try_retain(key, owner, 30.0, partial(terminate, "sid-active"))
    tracker.pause_expiration(key)
    assert tracker.is_active(key)
    await clock.advance(60.0)
    assert terminated == []

    assert tracker.try_retain(key, owner, 600.0, partial(terminate, "sid-active"), preserve_delay=True)
    tracker.expire_in(key, 10.0)
    tracker.release_active(key)
    assert not tracker.is_active(key)
    await clock.advance(9.0)
    assert terminated == []

    await clock.advance(1.0)
    assert terminated == ["sid-active"]
    assert not tracker.is_retained_or_active(key)

    fresh_key: Final = ("https://s", "sid-active-retain")
    tracker.pause_expiration(fresh_key)
    assert tracker.try_retain(fresh_key, owner, 7.0, partial(terminate, "sid-active-retain"))
    tracker.release_active(fresh_key)
    await clock.advance(7.0)
    assert terminated == ["sid-active", "sid-active-retain"]

    defer_key: Final = ("https://s", "sid-active-defer")
    tracker.pause_expiration(defer_key)
    tracker.defer_if_absent(defer_key, owner, 6.0, partial(terminate, "sid-active-defer"))
    tracker.expire_in(defer_key, 2.0)
    tracker.release_active(defer_key)
    await clock.advance(1.5)
    assert terminated == ["sid-active", "sid-active-retain"]
    await clock.advance(0.5)
    assert terminated == ["sid-active", "sid-active-retain", "sid-active-defer"]

    defer_now: Final = ("https://s", "sid-defer-now")
    tracker.defer_if_absent(defer_now, owner, 60.0, partial(terminate, "sid-defer-now"))
    tracker.expire_in(defer_now, 0.0)
    await asyncio.sleep(0)
    assert terminated == ["sid-active", "sid-active-retain", "sid-active-defer", "sid-defer-now"]


@pytest.mark.asyncio
async def test_tool_listing_session_retention_and_response_capture() -> None:
    from mcp.types import INTERNAL_ERROR, REQUEST_TIMEOUT

    from litellm.mcp_client.client import (
        MCPToolListingSessionLimitError,
        ToolListingSession,
        _should_preserve_continuation_on_error,
    )

    session: Final = ToolListingSession(ttl_seconds=600.0, final_page_retry_window_seconds=30.0)
    assert session.headers == {}
    assert not session.reattaching

    await session.observe_response(httpx2.Response(500, headers={"mcp-session-id": "ignored-error-sid"}))
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": ""}))
    assert session.session_id is None

    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "sid-ok"}))
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "sid-later"}))
    assert session.session_id == "sid-ok"
    session.mark_initialized("2025-03-26")
    assert session.headers == {"Mcp-Session-Id": "sid-ok", "MCP-Protocol-Version": "2025-03-26"}

    session.retain_for_page(had_cursor=False, has_next_cursor=True)
    assert session.retention_seconds == 600.0
    assert session.requires_retention

    session.retain_for_page(had_cursor=True, has_next_cursor=False)
    assert session.retention_seconds == 30.0
    assert not session.requires_retention

    session.retain_for_page(had_cursor=False, has_next_cursor=False)
    assert session.retention_seconds is None

    released_delays: Final[list[float]] = []
    session.set_release_retained(released_delays.append)
    session.release_retained(5.0)
    assert released_delays == [5.0]

    req: Final = httpx2.Request("POST", "https://example.test/mcp")
    not_found: Final = httpx2.HTTPStatusError("404", request=req, response=httpx2.Response(404, request=req))
    server_err: Final = httpx2.HTTPStatusError("503", request=req, response=httpx2.Response(503, request=req))
    limit_err: Final = MCPToolListingSessionLimitError()
    relayed_timeout: Final = MCPError(code=REQUEST_TIMEOUT, message="Upstream timeout")
    sdk_timeout: Final = MCPError(code=REQUEST_TIMEOUT, message="Timed out waiting for response")
    sdk_timeout.__context__ = TimeoutError("read timeout")
    assert limit_err.code == INTERNAL_ERROR
    assert not _should_preserve_continuation_on_error(not_found)
    assert not _should_preserve_continuation_on_error(limit_err)
    assert not _should_preserve_continuation_on_error(relayed_timeout)
    assert _should_preserve_continuation_on_error(sdk_timeout)
    assert _should_preserve_continuation_on_error(server_err)
    assert _should_preserve_continuation_on_error(asyncio.CancelledError())

    reattached: Final = ToolListingSession(session_id="sid-ok", ttl_seconds=600.0)
    reattached.stop_retaining_on_error(server_err)
    assert reattached.retention_seconds == 600.0
    assert not reattached.requires_retention
    reattached.stop_retaining_on_error(not_found)
    assert reattached.retention_seconds is None


@pytest.mark.asyncio
async def test_mcp_http_client_factory_wires_listing_session_hooks_and_retry() -> None:
    from collections.abc import Awaitable

    from litellm.mcp_client.client import ToolListingSession, _MCPHTTPClient

    attempts: Final[list[str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        attempts.append(request.method)
        if request.method == "POST" and len(attempts) == 1:
            return httpx2.Response(503, request=request)
        if request.method == "POST" and request.url.path == "/fail":
            return httpx2.Response(502, request=request)
        return httpx2.Response(200, headers={"mcp-session-id": "sid-captured"}, request=request)

    session: Final = ToolListingSession()

    async def retry_once(send_once: Callable[[], Awaitable[httpx2.Response]]) -> httpx2.Response:
        try:
            return await send_once()
        except httpx2.HTTPStatusError:
            return await send_once()

    retry_hook: Final = AsyncMock(side_effect=retry_once)
    session.retry = retry_hook
    client: Final = MCPClient(server_url="https://example.test/mcp")
    factory: Final = client._create_httpx_client_factory(
        transport=httpx2.MockTransport(handler),
        listing_session=session,
    )
    http_client: Final = factory()
    assert isinstance(http_client, _MCPHTTPClient)
    loop: Final = asyncio.get_running_loop()
    http_client.post_failure = loop.create_future()

    async with http_client:
        ok_resp: Final = await http_client.post("https://example.test/mcp")
        assert ok_resp.status_code == 200
        assert session.session_id == "sid-captured"
        assert retry_hook.await_count == 1
        assert not http_client.post_failure.done()

        get_resp: Final = await http_client.get("https://example.test/mcp")
        assert get_resp.status_code == 200
        assert retry_hook.await_count == 1

        with pytest.raises(httpx2.HTTPStatusError):
            await http_client.post("https://example.test/fail")
        assert http_client.post_failure.done()
        assert isinstance(http_client.post_failure.result(), httpx2.HTTPStatusError)


@pytest.mark.asyncio
async def test_overlapping_continuations_release_their_own_lease_tokens() -> None:
    from collections.abc import Sequence

    from litellm.mcp_client.client import ToolListingSession, listing_session_tracker

    released: Final[list[str]] = []  # mutable-ok: records released lease tokens in order

    class _RecordingLease:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            released.append(token)

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    lease: Final = _RecordingLease()
    client: Final = MCPClient(server_url="https://lease-overlap.example/mcp", transport_type=MCPTransport.http)
    session_key: Final = ("https://lease-overlap.example/mcp", "sid-overlap")
    first: Final = ToolListingSession(session_id="sid-overlap", lease_coordinator=lease)
    second: Final = ToolListingSession(session_id="sid-overlap", lease_coordinator=lease)
    async with httpx2.AsyncClient() as http_client:
        assert await client._pause_listing_session_expiration(http_client, first)
        assert await client._pause_listing_session_expiration(http_client, second)
    first_token: Final = first.lease_token
    second_token: Final = second.lease_token
    assert first_token is not None and second_token is not None and first_token != second_token

    listing_session_tracker().release_active(session_key)
    await client._release_listing_session_lease(first, 30.0)
    assert released == [first_token], "the first finisher must release its own hold while the other is in flight"

    listing_session_tracker().release_active(session_key)
    await client._release_listing_session_lease(second, 30.0)
    assert released == [first_token, second_token]
    assert not listing_session_tracker().is_retained_or_active(session_key)


@pytest.mark.asyncio
async def test_cleanup_resumes_after_a_page_starts_during_delete_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from functools import partial

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_total=1, max_per_owner=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    session: Final = mcp_client_module.ToolListingSession("listing")
    key: Final = (url, "listing")
    deletes: Final[list[bool]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        deletes.append(tracker.is_active(key))
        return httpx2.Response(204)

    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))
    terminate: Final = partial(client._terminate_listing_session, {}, session.headers, None, "listing", ("caller", url))
    assert tracker.defer_if_absent((url, "other"), ("caller", url), 60, terminate)
    assert tracker.try_retain(key, ("caller", url), 30, terminate)
    tracker.expire_in(key, 0)
    asyncio.get_running_loop().call_soon(tracker.pause_expiration, key)
    await clock.advance(0)
    assert deletes == []
    tracker.release_active(key)
    await clock.advance(0)
    assert deletes == [False]
    tracker.discard((url, "other"))


@pytest.mark.asyncio
async def test_refused_renewal_keeps_the_original_cleanup() -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=2)
    key: Final = ("server", "completed")
    owner: Final = ("caller", "server")
    closed: Final = asyncio.Event()

    async def terminate() -> None:
        closed.set()

    assert tracker.defer_if_absent(("server", "active"), owner, 60, terminate)
    assert tracker.defer_overflow(key, owner, 5, terminate, True, completed=True)
    assert not tracker.defer_overflow(key, owner, 60, terminate, True)
    await clock.advance(5)
    assert closed.is_set()
    tracker.discard(("server", "active"))


@pytest.mark.asyncio
async def test_mcp_client_lease_helpers_defer_on_read_error_and_delete_when_idle() -> None:
    import time
    from collections.abc import Sequence

    deleted: Final[list[str]] = []
    marked_closed: Final[list[tuple[str, str, float]]] = []
    active_closed: Final = asyncio.Event()

    class _FakeCoordinator:
        def __init__(
            self,
            *,
            remaining: float | Exception,
            closed: frozenset[tuple[str, str]] = frozenset(),
            fail_release: bool = False,
        ) -> None:
            self._remaining = remaining
            self._closed = closed
            self._fail_release = fail_release

        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            if self._fail_release:
                raise RuntimeError("redis timeout")

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            if isinstance(self._remaining, Exception):
                raise self._remaining
            return self._remaining

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            marked_closed.append((server_url, session_id, ttl_seconds))
            if session_id == "sid-active":
                active_closed.set()

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset(key for key in sessions if key in self._closed)

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            sid: Final = request.headers.get("mcp-session-id", "")
            deleted.append(sid)
            return httpx2.Response(503 if sid == "sid-retry" else 204)
        return httpx2.Response(200)

    client: Final = MCPClient(
        server_url="https://lease.example/mcp",
        transport_type=MCPTransport.http,
        upstream_transport=httpx2.MockTransport(handler),
    )

    assert MCPClient._defer_delay(None, budget=100.0, step=30.0) == 30.0
    assert MCPClient._defer_delay(None, budget=10.0, step=30.0) == 10.0
    assert MCPClient._defer_delay(None, budget=0.0, step=30.0) == 0.0
    assert MCPClient._defer_delay(12.5, budget=100.0, step=30.0) == 12.5
    assert MCPClient._defer_delay(65.0, budget=100.0, step=30.0) == 30.0
    assert MCPClient._defer_delay(0.0, budget=100.0, step=30.0) == 0.0

    failing: Final = _FakeCoordinator(remaining=RuntimeError("redis down"))
    assert await client._remaining_listing_session_hold(failing, "sid-1") is None

    from litellm.mcp_client.client import ToolListingSession, listing_session_tracker

    await client._terminate_listing_session(
        {},
        {"Mcp-Session-Id": "sid-read-err"},
        lease_coordinator=failing,
        session_id="sid-read-err",
    )
    assert deleted == []
    assert listing_session_tracker().is_retained_or_active(("https://lease.example/mcp", "sid-read-err"))
    listing_session_tracker().discard(("https://lease.example/mcp", "sid-read-err"))

    held: Final = _FakeCoordinator(remaining=15.0)
    await client._terminate_listing_session(
        {},
        {"Mcp-Session-Id": "sid-held"},
        lease_coordinator=held,
        session_id="sid-held",
    )
    assert deleted == []
    assert listing_session_tracker().is_retained_or_active(("https://lease.example/mcp", "sid-held"))
    listing_session_tracker().discard(("https://lease.example/mcp", "sid-held"))

    idle: Final = _FakeCoordinator(remaining=0.0)
    reattaching: Final = ToolListingSession(session_id="sid-active", lease_coordinator=idle)
    assert not await client._pause_listing_session_expiration(None, reattaching)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as probe_http:
        assert await client._pause_listing_session_expiration(probe_http, reattaching)
        assert listing_session_tracker().is_active(("https://lease.example/mcp", "sid-active"))
        await client._terminate_listing_session(
            {},
            {"Mcp-Session-Id": "sid-active"},
            lease_coordinator=idle,
            session_id="sid-active",
            owner_key=("owner", "https://lease.example/mcp"),
        )
        assert deleted == []
        listing_session_tracker().release_active(("https://lease.example/mcp", "sid-active"))
        idle._fail_release = True
        await client._release_listing_session_lease(reattaching, 0.0)
        assert reattaching.lease_token is not None
        idle._fail_release = False
        await client._release_listing_session_lease(reattaching, 0.0)
        assert reattaching.lease_token is None
        await asyncio.wait_for(active_closed.wait(), timeout=2.0)
        assert not listing_session_tracker().is_retained_or_active(("https://lease.example/mcp", "sid-active"))
        assert deleted == ["sid-active"]
    deleted.clear()
    marked_closed.clear()
    await client._terminate_listing_session(
        {},
        {"Mcp-Session-Id": "sid-retry"},
        lease_coordinator=idle,
        session_id="sid-retry",
        owner_key=("owner", "https://lease.example/mcp"),
        max_defer_deadline=time.monotonic() + 60.0,
        retry_step=30.0,
    )
    assert listing_session_tracker().is_retained_or_active(("https://lease.example/mcp", "sid-retry"))
    listing_session_tracker().discard(("https://lease.example/mcp", "sid-retry"))
    assert marked_closed == []

    await client._terminate_listing_session(
        {},
        {"Mcp-Session-Id": "sid-1"},
        lease_coordinator=idle,
        session_id="sid-1",
    )
    assert deleted == ["sid-retry", "sid-1"]
    assert len(marked_closed) == 1
    assert marked_closed[0][:2] == ("https://lease.example/mcp", "sid-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_bound", "tool_count", "page_size", "abandon"),
    [
        (True, 100, 30, False),
        (True, 100, 1, False),
        (False, 100, 30, False),
        (True, 0, 30, False),
        (True, 1, 30, False),
        (False, 0, 30, False),
        (False, 1, 30, False),
        (True, 100, 30, True),
    ],
)
async def test_session_bound_tools_listing_reattaches_across_fresh_clients(
    session_bound: bool, tool_count: int, page_size: int, abandon: bool
) -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "upstream-session-secret"
    requests: Final[list[httpx2.Request]] = []
    listed_tools: Final[list[str]] = []
    session_state: Final[list[tuple[str | None, str | None]]] = [(None, None)]
    page_count: Final = 1 if abandon else max(1, (tool_count + page_size - 1) // page_size)

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        assert request.headers.get("authorization") == " ".join(("Bearer", "listing-test"))
        if request.method == "DELETE":
            assert request.headers.get("mcp-session-id") == (session_id if session_bound else None)
            assert request.headers.get("mcp-protocol-version") == (protocol_version if session_bound else None)
            return httpx2.Response(200)

        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            assert message.method == "notifications/initialized"
            return httpx2.Response(202)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "session-bound-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id} if session_bound else {},
            )

        assert message.method == "tools/list"
        cursor: Final = (message.params or {}).get("cursor")
        if session_bound:
            assert request.headers.get("mcp-session-id") == session_id
            assert request.headers.get("mcp-protocol-version") == protocol_version
        else:
            assert request.headers.get("mcp-session-id") is None
        offset: Final = int(cursor) if isinstance(cursor, str) else 0
        end: Final = min(offset + page_size, tool_count)
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [
                        {"name": f"tool-{index}", "inputSchema": {"type": "object"}} for index in range(offset, end)
                    ],
                    "nextCursor": str(end) if end < tool_count else None,
                },
            },
        )

    async def fetch_page(
        cursor: str | None, retained_session: tuple[str | None, str | None]
    ) -> tuple[ListToolsResult, tuple[str | None, str | None]]:
        retained: Final = ToolListingSession(*retained_session, final_page_retry_window_seconds=0.0)
        client: Final = MCPClient(
            server_url="https://example.com/mcp",
            protocol_version=protocol_version,
            extra_headers={"Authorization": " ".join(("Bearer", "listing-test"))},
            upstream_transport=httpx2.MockTransport(respond),
        )
        page: Final = await client.list_tools_page(PaginatedRequestParams(cursor=cursor), listing_session=retained)
        return page, (retained.session_id, retained.protocol_version)

    for index in range(page_count):
        cursor: Final = str(index * page_size) if index else None
        page, state = await fetch_page(cursor, session_state[-1])
        listed_tools.extend(tool.name for tool in page.tools)
        session_state.append(state)
        if session_bound and page.next_cursor is not None:
            assert session_id not in page.model_dump_json()
            assert session_id not in page.next_cursor
        if abandon:
            assert page.next_cursor is not None
            assert not any(request.method == "DELETE" for request in requests)

    expected_count: Final = min(tool_count, page_size) if abandon else tool_count
    assert listed_tools == [f"tool-{index}" for index in range(expected_count)]
    request_pairs: Final = tuple(
        (request, _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content))
        for request in requests
        if request.method == "POST" and request.content
    )
    request_messages: Final = tuple(message for _, message in request_pairs if isinstance(message, JSONRPCRequest))
    initializations: Final = tuple(message for message in request_messages if message.method == "initialize")
    tools_requests: Final = tuple(message for message in request_messages if message.method == "tools/list")
    deletes: Final = tuple(request for request in requests if request.method == "DELETE")
    assert len(initializations) == (1 if session_bound else page_count)
    assert len(tools_requests) == page_count
    assert len(deletes) == (1 if session_bound and not abandon else 0)
    if deletes:
        assert requests[-1] == deletes[0]
    if session_bound:
        assert len({message.id for message in request_messages}) == len(request_messages)
        continued_requests: Final = tuple(
            request
            for request, message in request_pairs
            if isinstance(message, JSONRPCRequest)
            and message.method == "tools/list"
            and (message.params or {}).get("cursor") is not None
        )
        assert all(request.headers.get("mcp-session-id") == session_id for request in continued_requests)
        assert all(request.headers.get("mcp-protocol-version") == protocol_version for request in continued_requests)


@pytest.mark.asyncio
async def test_reused_listing_session_keeps_unique_ids_and_pauses_expiry_across_pages() -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "reused-session-id"
    server_url: Final = "https://example.com/mcp-reused-session"
    seen_ids: Final[list[int | str]] = []
    init_count: Final[list[int]] = []
    deletes: Final[list[str | None]] = []
    paused_during_continuation: Final[list[bool]] = []
    tracker: Final = mcp_client_module.listing_session_tracker()

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deletes.append(request.headers.get("mcp-session-id"))
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        assert message.id not in seen_ids, f"duplicate JSON-RPC request id {message.id!r}"
        seen_ids.append(message.id)
        if message.method == "initialize":
            init_count.append(1)
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "reused-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        assert message.method == "tools/list"
        cursor: Final = (message.params or {}).get("cursor")
        if cursor is not None:
            paused_during_continuation.append(tracker.is_active((server_url, session_id)))
        pages: Final[dict[str | None, tuple[str, str | None]]] = {
            None: ("tool-0", "page-2"),
            "page-2": ("tool-1", "page-3"),
            "page-3": ("tool-2", None),
        }
        tool_name, next_cursor = pages[cursor]
        result: Final[dict[str, object]] = {
            "tools": [{"name": tool_name, "description": tool_name, "inputSchema": {"type": "object"}}]
        }
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": message.id, "result": result})

    shared_session: Final = ToolListingSession(ttl_seconds=30.0, final_page_retry_window_seconds=0.0)
    listed: Final[list[str]] = []
    cursor: str | None = None
    for _ in range(3):
        client: Final = MCPClient(
            server_url=server_url,
            protocol_version=protocol_version,
            upstream_transport=httpx2.MockTransport(respond),
        )
        page: Final = await client.list_tools_page(
            PaginatedRequestParams(cursor=cursor), listing_session=shared_session
        )
        listed.extend(tool.name for tool in page.tools)
        cursor = page.next_cursor

    assert listed == ["tool-0", "tool-1", "tool-2"]
    assert len(init_count) == 1
    assert len(seen_ids) == 4 and len(set(seen_ids)) == 4
    assert paused_during_continuation == [True, True]
    assert deletes == [session_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["gone_session", "invalid_cursor"])
async def test_session_bound_tools_listing_fails_continuation_without_reinitializing(failure: str) -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "upstream-session-secret"
    requests: Final[list[httpx2.Request]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.method == "DELETE":
            return httpx2.Response(200)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "session-bound-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        assert message.method == "tools/list"
        if (message.params or {}).get("cursor"):
            if failure == "gone_session":
                return httpx2.Response(404)
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "error": {"code": INVALID_PARAMS, "message": "Invalid cursor"},
                },
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [], "nextCursor": "next"},
            },
        )

    async def fetch_page(cursor: str | None, retained_session: ToolListingSession) -> ListToolsResult:
        client: Final = MCPClient(
            server_url="https://example.com/mcp",
            protocol_version=protocol_version,
            extra_headers={"Authorization": " ".join(("Bearer", "listing-test"))},
            upstream_transport=httpx2.MockTransport(respond),
        )
        return await client.list_tools_page(PaginatedRequestParams(cursor=cursor), listing_session=retained_session)

    retained: Final = ToolListingSession()
    first: Final = await fetch_page(None, retained)
    assert first.next_cursor == "next"
    with pytest.raises(MCPError) as rejected:
        await fetch_page(first.next_cursor, ToolListingSession(retained.session_id, retained.protocol_version))
    if failure == "gone_session":
        assert isinstance(rejected.value, mcp_client_module.MCPToolListingSessionError)
        assert rejected.value.code == INVALID_PARAMS
        assert "start a fresh listing" in str(rejected.value)

    request_pairs: Final = tuple(
        (request, _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content))
        for request in requests
        if request.method == "POST" and request.content
    )
    request_messages: Final = tuple(message for _, message in request_pairs if isinstance(message, JSONRPCRequest))
    assert tuple(message.method for message in request_messages).count("initialize") == 1
    assert tuple(message.method for message in request_messages).count("tools/list") == 2
    assert sum(request.method == "DELETE" for request in requests) == 1
    continuation: Final = next(
        request
        for request, message in request_pairs
        if isinstance(message, JSONRPCRequest)
        and message.method == "tools/list"
        and (message.params or {}).get("cursor") is not None
    )
    assert continuation.headers.get("authorization") == " ".join(("Bearer", "listing-test"))
    assert continuation.headers.get("mcp-session-id") == session_id
    assert continuation.headers.get("mcp-protocol-version") == protocol_version
    deletion: Final = next(request for request in requests if request.method == "DELETE")
    assert deletion.headers.get("authorization") == " ".join(("Bearer", "listing-test"))
    assert deletion.headers.get("mcp-session-id") == session_id
    assert deletion.headers.get("mcp-protocol-version") == protocol_version


@pytest.mark.asyncio
async def test_session_bound_final_page_retry_window_allows_retry_then_deletes() -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "upstream-session-retry-window"
    requests: Final[list[httpx2.Request]] = []  # mutable-ok: captures mock transport requests
    deleted: Final = asyncio.Event()

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.method == "DELETE":
            deleted.set()
            return httpx2.Response(200)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "retry-window-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        cursor: Final = (message.params or {}).get("cursor")
        assert request.headers.get("mcp-session-id") == session_id
        if cursor is None:
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "tools": [{"name": "tool-0", "inputSchema": {"type": "object"}}],
                        "nextCursor": "page-2",
                    },
                },
            )
        assert cursor == "page-2"
        assert not deleted.is_set()
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [{"name": "tool-1", "inputSchema": {"type": "object"}}],
                    "nextCursor": None,
                },
            },
        )

    async def fetch_page(cursor: str | None, retained_session: ToolListingSession) -> ListToolsResult:
        client: Final = MCPClient(
            server_url="https://example.com/mcp-retry-window",
            protocol_version=protocol_version,
            extra_headers={"Authorization": " ".join(("Bearer", "listing-test"))},
            upstream_transport=httpx2.MockTransport(respond),
        )
        return await client.list_tools_page(PaginatedRequestParams(cursor=cursor), listing_session=retained_session)

    first_session: Final = ToolListingSession(final_page_retry_window_seconds=30.0)
    first_page: Final = await fetch_page(None, first_session)
    assert first_page.next_cursor == "page-2"

    final_page: Final = await fetch_page(
        first_page.next_cursor,
        ToolListingSession(
            first_session.session_id,
            first_session.protocol_version,
            final_page_retry_window_seconds=30.0,
        ),
    )
    assert [tool.name for tool in final_page.tools] == ["tool-1"]
    assert final_page.next_cursor is None
    assert not deleted.is_set()

    retried_final_page: Final = await fetch_page(
        first_page.next_cursor,
        ToolListingSession(
            first_session.session_id,
            first_session.protocol_version,
            final_page_retry_window_seconds=30.0,
        ),
    )
    assert [tool.name for tool in retried_final_page.tools] == ["tool-1"]
    assert retried_final_page.next_cursor is None
    assert not deleted.is_set()

    session_key: Final = ("https://example.com/mcp-retry-window", session_id)
    tracker: Final = mcp_client_module.listing_session_tracker()
    entry: Final = tracker._entries[session_key]
    assert entry.timer is not None and not entry.timer.cancelled()
    entry.timer.cancel()
    tracker._on_expired(session_key)
    await asyncio.wait_for(deleted.wait(), timeout=2.0)
    deletes: Final = tuple(request for request in requests if request.method == "DELETE")
    assert len(deletes) == 1
    assert deletes[0].headers.get("authorization") == " ".join(("Bearer", "listing-test"))
    assert deletes[0].headers.get("mcp-session-id") == session_id
    assert deletes[0].headers.get("mcp-protocol-version") == protocol_version


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_window", "replay_offsets", "expected_replays"),
    [
        pytest.param(4.0, (3.5, 4.1), (True, False), id="replay-at-three-point-five"),
        pytest.param(1.5, (0.0, 0.75, 1.5, 2.25), (True, True, False, False), id="repeated-replays"),
    ],
)
async def test_completed_final_page_replays_keep_the_first_deadline(
    monkeypatch: pytest.MonkeyPatch,
    retry_window: float,
    replay_offsets: tuple[float, ...],
    expected_replays: tuple[bool, ...],
) -> None:
    from types import SimpleNamespace

    from litellm.mcp_client.client import MCPToolListingSessionExpired, _ToolListingSessionTracker

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = _ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    monkeypatch.setattr(mcp_client_module, "time", SimpleNamespace(monotonic=clock.time, time=clock.time))
    protocol_version: Final = "2025-11-25"
    session_id: Final = "upstream-session-fixed-window"
    server_url: Final = "https://example.com/mcp-fixed-window"
    deleted_at: Final[list[float]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            if deleted_at:
                return httpx2.Response(404)
            deleted_at.append(clock.time())
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "fixed-window-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        if message.method == "ping":
            return httpx2.Response(404 if deleted_at else 200)
        assert message.method == "tools/list"
        if deleted_at:
            return httpx2.Response(404)
        cursor: Final = (message.params or {}).get("cursor")
        if cursor is None:
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "tools": [{"name": "first", "inputSchema": {"type": "object"}}],
                        "nextCursor": "page-last",
                    },
                },
            )
        assert cursor == "page-last"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [{"name": "final", "inputSchema": {"type": "object"}}], "nextCursor": None},
            },
        )

    client: Final = MCPClient(server_url=server_url, upstream_transport=httpx2.MockTransport(respond))
    first_session: Final = ToolListingSession(
        owner_scope="caller-a", ttl_seconds=600.0, final_page_retry_window_seconds=retry_window
    )
    first_page: Final = await client.list_tools_page(PaginatedRequestParams(), listing_session=first_session)
    assert first_page.next_cursor == "page-last"

    def final_session() -> ToolListingSession:
        return ToolListingSession(
            session_id,
            protocol_version,
            owner_scope="caller-a",
            ttl_seconds=600.0,
            final_page_retry_window_seconds=retry_window,
            page=1,
        )

    final_page: Final = await client.list_tools_page(
        PaginatedRequestParams(cursor="page-last"), listing_session=final_session()
    )
    assert [tool.name for tool in final_page.tools] == ["final"]

    replayed: list[bool] = []
    for offset in replay_offsets:
        if clock.time() < retry_window < offset:
            await clock.advance(retry_window - clock.time())
        await clock.advance(offset - clock.time())
        try:
            replay: Final = await client.list_tools_page(
                PaginatedRequestParams(cursor="page-last"), listing_session=final_session()
            )
        except MCPToolListingSessionExpired:
            replayed.append(False)
        else:
            replayed.append(True)
            assert [tool.name for tool in replay.tools] == ["final"]

    actual: Final = (tuple(replayed), tuple(deleted_at))
    tracker.discard((server_url, session_id))
    assert actual == (expected_replays, (retry_window,))


@pytest.mark.asyncio
async def test_listing_client_uses_the_shared_final_retry_deadline_for_local_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from litellm.mcp_client.client import _ToolListingSessionTracker

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = _ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    monkeypatch.setattr(mcp_client_module, "time", SimpleNamespace(monotonic=clock.time, time=clock.time))
    server_url: Final = "https://example.com/mcp-shared-final-deadline"
    deleted: Final[list[str]] = []

    class _SharedFinalRetryLease:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> bool:
            return True

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def finish_retry(self, server_url: str, session_id: str, token: str, worker: str, delay: float) -> float:
            return 0.75

        async def shorten_idle(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def reserve_close(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, sessions: tuple[tuple[str, str], ...]) -> frozenset[tuple[str, str]]:
            return frozenset()

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted.append(request.headers.get("mcp-session-id", ""))
            return httpx2.Response(204)
        return httpx2.Response(200)

    client: Final = MCPClient(server_url=server_url, upstream_transport=httpx2.MockTransport(respond))
    session: Final = ToolListingSession(
        "shared-deadline-session",
        "2025-11-25",
        owner_scope="caller-a",
        ttl_seconds=600.0,
        final_page_retry_window_seconds=4.0,
        lease_coordinator=_SharedFinalRetryLease(),
        page=1,
    )
    session.set_lease_token("attempt")
    session.retain_for_page(had_cursor=True, has_next_cursor=False)

    async with httpx2.AsyncClient() as http_client:
        await client._finalize_listing_session(  # pyright: ignore[reportPrivateUsage]  # exercises the lease handoff
            http_client, session
        )

    await clock.advance(0.74)
    assert deleted == []
    await clock.advance(0.01)
    assert deleted == ["shared-deadline-session"]


@pytest.mark.asyncio
async def test_session_bound_abandoned_listing_deletes_on_ttl_expiry() -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "upstream-session-abandoned-ttl"
    requests: Final[list[httpx2.Request]] = []  # mutable-ok: captures mock transport requests
    deleted: Final = asyncio.Event()

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.method == "DELETE":
            deleted.set()
            return httpx2.Response(200)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "abandoned-ttl-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [{"name": "tool-0", "inputSchema": {"type": "object"}}],
                    "nextCursor": "page-2",
                },
            },
        )

    client: Final = MCPClient(
        server_url="https://example.com/mcp-abandoned-ttl",
        protocol_version=protocol_version,
        extra_headers={"Authorization": " ".join(("Bearer", "listing-test"))},
        upstream_transport=httpx2.MockTransport(respond),
    )
    retained: Final = ToolListingSession(owner_scope="caller-abandoned", ttl_seconds=30.0)
    page: Final = await client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=retained)
    assert page.next_cursor == "page-2"
    assert not deleted.is_set()

    session_key: Final = ("https://example.com/mcp-abandoned-ttl", session_id)
    tracker: Final = mcp_client_module.listing_session_tracker()
    entry: Final = tracker._entries[session_key]
    assert entry.timer is not None and not entry.timer.cancelled()
    entry.timer.cancel()
    tracker._on_expired(session_key)
    await asyncio.wait_for(deleted.wait(), timeout=2.0)
    deletes: Final = tuple(request for request in requests if request.method == "DELETE")
    assert len(deletes) == 1
    assert deletes[0].headers.get("mcp-session-id") == session_id
    assert deletes[0].headers.get("mcp-protocol-version") == protocol_version


@pytest.mark.asyncio
async def test_session_bound_per_owner_cap_rejects_overflow_without_deleting_active_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp import MCPError

    from litellm.constants import MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS_PER_OWNER
    from litellm.mcp_client.client import _ToolListingSessionTracker

    isolated_tracker: Final = _ToolListingSessionTracker(
        asyncio.get_running_loop(),
        max_per_owner=MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS_PER_OWNER,
        max_total=64,
    )
    monkeypatch.setattr("litellm.mcp_client.client.listing_session_tracker", lambda: isolated_tracker)

    protocol_version: Final = "2025-11-25"
    issued_counter: Final[list[int]] = [0]  # mutable-ok: sequential session id counter for mock upstream
    deleted_ids: Final[list[str]] = []  # mutable-ok: records deleted session ids

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted_session: Final = request.headers.get("mcp-session-id")
            if deleted_session is not None:
                deleted_ids.append(deleted_session)
            return httpx2.Response(200)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            session_id: Final = f"session-{issued_counter[0]}"
            issued_counter[0] += 1
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "cap-test", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        active_session: Final = request.headers.get("mcp-session-id")
        assert active_session is not None
        assert active_session not in deleted_ids
        params: Final = message.params or {}
        if params.get("cursor") == "page-2":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "tools": [{"name": "tool-1", "inputSchema": {"type": "object"}}],
                    },
                },
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [{"name": "tool-0", "inputSchema": {"type": "object"}}],
                    "nextCursor": "page-2",
                },
            },
        )

    async def start_walk(owner_scope: str) -> str:
        client: Final = MCPClient(
            server_url="https://example.com/mcp-cap-test",
            protocol_version=protocol_version,
            extra_headers={"Authorization": " ".join(("Bearer", "listing-test"))},
            upstream_transport=httpx2.MockTransport(respond),
        )
        retained: Final = ToolListingSession(owner_scope=owner_scope, ttl_seconds=60.0)
        page: Final = await client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=retained)
        assert page.next_cursor == "page-2"
        assert retained.session_id is not None
        return retained.session_id

    caller_a_sessions: Final = tuple(
        [await start_walk("caller-a") for _ in range(MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS_PER_OWNER)]
    )
    caller_b_session: Final = await start_walk("caller-b")
    assert deleted_ids == []

    with pytest.raises(MCPError, match="Too many active MCP tool listing sessions"):
        await start_walk("caller-a")

    assert len(deleted_ids) == 1
    assert deleted_ids[0] not in caller_a_sessions
    assert deleted_ids[0] != caller_b_session

    continuation_client: Final = MCPClient(
        server_url="https://example.com/mcp-cap-test",
        protocol_version=protocol_version,
        extra_headers={"Authorization": " ".join(("Bearer", "listing-test"))},
        upstream_transport=httpx2.MockTransport(respond),
    )
    continuation_session: Final = ToolListingSession(
        caller_a_sessions[0],
        protocol_version,
        owner_scope="caller-a",
        ttl_seconds=60.0,
        final_page_retry_window_seconds=0.0,
    )
    page_two: Final = await continuation_client.list_tools_page(
        PaginatedRequestParams(cursor="page-2"),
        listing_session=continuation_session,
    )
    assert [tool.name for tool in page_two.tools] == ["tool-1"]
    assert page_two.next_cursor is None
    assert caller_a_sessions[0] in deleted_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("with_coordinator", [False, True], ids=["without_redis", "with_redis"])
async def test_listing_session_cap_rejection_logs_the_redis_setting_only_without_a_coordinator(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, with_coordinator: bool
) -> None:
    server_url: Final = "https://example.com/mcp-cap-log"
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=1, max_total=4
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)

    async def keep_open() -> None:
        return None

    class _NothingClosedLease:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    assert tracker.try_retain((server_url, "sid-retained"), ("caller-a", server_url), 30.0, keep_open)
    session: Final = ToolListingSession(
        owner_scope="caller-a",
        ttl_seconds=30.0,
        lease_coordinator=_NothingClosedLease() if with_coordinator else None,
    )
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "sid-over-cap"}))
    session.retain_for_page(had_cursor=False, has_next_cursor=True)
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        rejection: Final = await MCPClient(server_url=server_url)._finalize_listing_session(http_client, session)

    assert isinstance(rejection, mcp_client_module.MCPToolListingSessionLimitError)
    redis_hints: Final = tuple(
        record.getMessage() for record in caplog.records if "coordination_redis" in record.getMessage()
    )
    assert len(redis_hints) == (0 if with_coordinator else 1), caplog.text
    tracker.discard((server_url, "sid-retained"))


@pytest.mark.asyncio
async def test_session_bound_global_cap_rejects_second_server_instead_of_evicting_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp import MCPError

    from litellm.mcp_client.client import _ToolListingSessionTracker

    protocol_version: Final = "2025-11-25"
    isolated_tracker: Final = _ToolListingSessionTracker(
        asyncio.get_running_loop(),
        max_per_owner=8,
        max_total=1,
    )
    monkeypatch.setattr("litellm.mcp_client.client.listing_session_tracker", lambda: isolated_tracker)

    deleted_ids: Final[list[str]] = []  # mutable-ok: records deleted session ids
    issued: Final[list[int]] = [0]  # mutable-ok: sequential session id counter

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted_session: Final = request.headers.get("mcp-session-id")
            if deleted_session is not None:
                deleted_ids.append(deleted_session)
            return httpx2.Response(200)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            session_id: Final = f"global-session-{issued[0]}"
            issued[0] += 1
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "cap-global", "version": "1"},
                    },
                },
                headers={"mcp-session-id": session_id},
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [{"name": "tool-0", "inputSchema": {"type": "object"}}],
                    "nextCursor": "page-2",
                },
            },
        )

    first_client: Final = MCPClient(
        server_url="https://example.com/mcp-global-a",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    first_session: Final = ToolListingSession(owner_scope="caller-a", ttl_seconds=60.0)
    await first_client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=first_session)
    assert first_session.session_id == "global-session-0"
    assert deleted_ids == []

    second_client: Final = MCPClient(
        server_url="https://example.com/mcp-global-b",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    second_session: Final = ToolListingSession(owner_scope="caller-a", ttl_seconds=60.0)
    with pytest.raises(MCPError, match="Too many active MCP tool listing sessions"):
        await second_client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=second_session)

    assert deleted_ids == ["global-session-1"]
    assert ("https://example.com/mcp-global-a", "global-session-0") in isolated_tracker._entries
    isolated_tracker.discard(("https://example.com/mcp-global-a", "global-session-0"))


@pytest.mark.asyncio
async def test_session_bound_continuation_on_full_worker_preserves_valid_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.mcp_client.client import _ToolListingSessionTracker

    protocol_version: Final = "2025-11-25"
    isolated_tracker: Final = _ToolListingSessionTracker(
        asyncio.get_running_loop(),
        max_per_owner=1,
        max_total=1,
    )
    monkeypatch.setattr("litellm.mcp_client.client.listing_session_tracker", lambda: isolated_tracker)

    deleted_ids: Final[list[str]] = []  # mutable-ok: records upstream DELETE session ids

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted_session: Final = request.headers.get("mcp-session-id")
            if deleted_session is not None:
                deleted_ids.append(deleted_session)
            return httpx2.Response(200)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, (JSONRPCRequest, JSONRPCNotification))
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "full-worker", "version": "1"},
                    },
                },
                headers={"mcp-session-id": "worker-b-existing"},
            )
        params: Final = message.params or {}
        if params.get("cursor") == "page-2":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "tools": [{"name": "tool-1", "inputSchema": {"type": "object"}}],
                        "nextCursor": "page-3",
                    },
                },
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [{"name": "tool-0", "inputSchema": {"type": "object"}}],
                    "nextCursor": "page-2",
                },
            },
        )

    filler_client: Final = MCPClient(
        server_url="https://example.com/mcp-full-worker",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    filler_session: Final = ToolListingSession(owner_scope="caller-other", ttl_seconds=60.0)
    await filler_client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=filler_session)
    assert filler_session.session_id == "worker-b-existing"

    continuation_client: Final = MCPClient(
        server_url="https://example.com/mcp-full-worker",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    continuation_session: Final = ToolListingSession(
        "worker-a-session",
        protocol_version,
        owner_scope="caller-a",
        ttl_seconds=60.0,
    )
    page_two: Final = await continuation_client.list_tools_page(
        PaginatedRequestParams(cursor="page-2"),
        listing_session=continuation_session,
    )
    assert [tool.name for tool in page_two.tools] == ["tool-1"]
    assert page_two.next_cursor == "page-3"
    assert deleted_ids == []
    assert ("https://example.com/mcp-full-worker", "worker-b-existing") in isolated_tracker._entries
    isolated_tracker.discard(("https://example.com/mcp-full-worker", "worker-b-existing"))


@pytest.mark.asyncio
async def test_in_flight_continuation_pauses_expiry_timer_until_page_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol_version: Final = "2025-06-18"
    deleted_ids: Final[list[str]] = []
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(),
        max_per_owner=8,
        max_total=16,
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)
    session_key: Final = ("https://example.com/mcp-in-flight", "in-flight-session")

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            session_id = request.headers.get("mcp-session-id")
            if session_id is not None:
                deleted_ids.append(session_id)
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        assert isinstance(message, JSONRPCRequest)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "slow-page", "version": "1"},
                    },
                },
                headers={"mcp-session-id": "in-flight-session"},
            )
        params: Final = message.params or {}
        if params.get("cursor") == "page-2":
            entry: Final = isolated_tracker._entries.get(session_key)
            assert entry is not None and (entry.timer is None or entry.timer.cancelled()), (
                "expiry timer must be paused while page 2 is in flight"
            )
            assert deleted_ids == []
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "tools": [{"name": "tool-2", "inputSchema": {"type": "object"}}],
                        "nextCursor": "page-3",
                    },
                },
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "tools": [{"name": "tool-1", "inputSchema": {"type": "object"}}],
                    "nextCursor": "page-2",
                },
            },
        )

    client: Final = MCPClient(
        server_url="https://example.com/mcp-in-flight",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    first_session: Final = ToolListingSession(owner_scope="caller-a", ttl_seconds=60.0)
    page_one: Final = await client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=first_session)
    assert page_one.next_cursor == "page-2"
    assert first_session.session_id == "in-flight-session"

    second_session: Final = ToolListingSession(
        first_session.session_id,
        first_session.protocol_version,
        owner_scope="caller-a",
        ttl_seconds=60.0,
    )
    page_two: Final = await client.list_tools_page(
        PaginatedRequestParams(cursor="page-2"), listing_session=second_session
    )
    assert [tool.name for tool in page_two.tools] == ["tool-2"]
    assert deleted_ids == []
    isolated_tracker.discard(session_key)


@pytest.mark.asyncio
async def test_cross_worker_final_page_retry_defers_cleanup_and_releases_slot_after_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol_version: Final = "2025-06-18"
    deleted_ids: Final[list[str]] = []
    loop: Final = asyncio.get_running_loop()
    tracker_a: Final = mcp_client_module._ToolListingSessionTracker(loop, max_per_owner=8, max_total=16)
    tracker_b: Final = mcp_client_module._ToolListingSessionTracker(loop, max_per_owner=8, max_total=16)
    active_tracker: Final[list[mcp_client_module._ToolListingSessionTracker]] = [tracker_a]
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: active_tracker[0])
    session_key: Final = ("https://example.com/mcp-cross-worker", "cross-worker-session")
    now: Final[list[float]] = [1000.0]

    class _ControlledSharedLease:
        def __init__(self) -> None:
            self.record: tuple[str, float] | None = None
            self.completed_until = 0.0

        async def mark_completed(self, key: tuple[str, str], ttl: float) -> None:
            assert key == session_key
            self.completed_until = now[0] + ttl

        async def filter_completed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            if session_key in sessions and now[0] < self.completed_until:
                return frozenset({session_key})
            return frozenset()

        async def hold_active(self, _server_url: str, _session_id: str, token: str, hold_seconds: float) -> None:
            self.record = (token, now[0] + hold_seconds)

        async def release_active(self, _server_url: str, _session_id: str, token: str, idle_seconds: float) -> None:
            if self.record is None or self.record[0] != token:
                return
            self.record = (token, now[0] + idle_seconds if idle_seconds > 0 else 0.0)

        async def shorten_idle(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            if self.record is not None and self.record[0] == token:
                self.record = (token, min(self.record[1], now[0] + idle_seconds))

        async def remaining_hold_seconds(self, _server_url: str, _session_id: str) -> float:
            if self.record is None:
                return 0.0
            return max(0.0, self.record[1] - now[0])

        async def mark_closed(self, _server_url: str, _session_id: str, _ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, _sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    shared_lease: Final = _ControlledSharedLease()
    final_page_calls: Final[list[int]] = []

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            session_id = request.headers.get("mcp-session-id")
            if session_id is not None:
                deleted_ids.append(session_id)
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        assert isinstance(message, JSONRPCRequest)
        final_page_calls.append(1)
        if len(final_page_calls) == 2:
            now[0] += 20.0
            active_tracker[0] = tracker_a
            try:
                tracker_a._on_expired(session_key)
                await asyncio.gather(*list(tracker_a._pending_cleanups))
            finally:
                active_tracker[0] = tracker_b
            assert deleted_ids == [], "worker A must not DELETE while worker B retry holds the shared lease"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [{"name": "final-tool", "inputSchema": {"type": "object"}}]},
            },
        )

    client_a: Final = MCPClient(
        server_url="https://example.com/mcp-cross-worker",
        protocol_version=protocol_version,
        timeout=60.0,
        upstream_transport=httpx2.MockTransport(respond),
    )
    client_b: Final = MCPClient(
        server_url="https://example.com/mcp-cross-worker",
        protocol_version=protocol_version,
        timeout=60.0,
        upstream_transport=httpx2.MockTransport(respond),
    )

    session_a: Final = ToolListingSession(
        "cross-worker-session",
        protocol_version,
        owner_scope="caller-a",
        ttl_seconds=600.0,
        final_page_retry_window_seconds=15.0,
        lease_coordinator=shared_lease,
    )
    first_final: Final = await client_a.list_tools_page(
        PaginatedRequestParams(cursor="page-last"),
        listing_session=session_a,
    )
    assert [tool.name for tool in first_final.tools] == ["final-tool"]

    active_tracker[0] = tracker_b
    session_b: Final = ToolListingSession(
        "cross-worker-session",
        protocol_version,
        owner_scope="caller-a",
        ttl_seconds=600.0,
        final_page_retry_window_seconds=15.0,
        lease_coordinator=shared_lease,
    )
    retry_final: Final = await client_b.list_tools_page(
        PaginatedRequestParams(cursor="page-last"),
        listing_session=session_b,
    )
    assert [tool.name for tool in retry_final.tools] == ["final-tool"]
    assert deleted_ids == []

    now[0] += 16.0
    # The issuing worker must still recognize completion if the first DELETE needs a retry.
    assert await shared_lease.filter_completed([session_key]) == frozenset({session_key})
    tracker_b._on_expired(session_key)
    await asyncio.gather(*list(tracker_b._pending_cleanups))
    assert deleted_ids == ["cross-worker-session"]
    assert session_key not in tracker_b._entries
    tracker_a.discard(session_key)
    tracker_b.discard(session_key)


@pytest.mark.asyncio
async def test_failed_fresh_handshake_deletes_session_immediately_even_when_tracker_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted_ids: Final[list[str]] = []
    full_tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=0, max_total=0
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: full_tracker)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            session_id = request.headers.get("mcp-session-id")
            if session_id is not None:
                deleted_ids.append(session_id)
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, JSONRPCRequest)
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "protocolVersion": "1999-01-01",
                    "capabilities": {},
                    "serverInfo": {"name": "mismatch", "version": "1"},
                },
            },
            headers={"mcp-session-id": "failed-handshake-session"},
        )

    client: Final = MCPClient(
        server_url="https://example.com/mcp-bad-handshake",
        protocol_version="2025-06-18",
        upstream_transport=httpx2.MockTransport(respond),
    )
    fresh_session: Final = ToolListingSession(owner_scope="caller-a", ttl_seconds=600.0)
    with pytest.raises(MCPError):
        await client.list_tools_page(PaginatedRequestParams(cursor=None), listing_session=fresh_session)
    assert deleted_ids == ["failed-handshake-session"]
    assert full_tracker._entries == {}


@pytest.mark.asyncio
async def test_error_response_does_not_latch_listing_session_id() -> None:
    session: Final = ToolListingSession(owner_scope="caller-a")
    await session.observe_response(httpx2.Response(429, headers={"mcp-session-id": "failed-429-session"}))
    assert session.session_id is None
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "healthy-200-session"}))
    assert session.session_id == "healthy-200-session"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx2.HTTPStatusError, MCPError], ids=["http-503", "internal-error"])
async def test_failed_continuation_keeps_upstream_session_alive_for_retry(
    monkeypatch: pytest.MonkeyPatch, failure: type[httpx2.HTTPStatusError] | type[MCPError]
) -> None:
    protocol_version: Final = "2025-06-18"
    deleted_ids: Final[list[str]] = []
    attempts: Final[list[int]] = []
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=8, max_total=16
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            session_id = request.headers.get("mcp-session-id")
            if session_id is not None:
                deleted_ids.append(session_id)
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, JSONRPCRequest)
        attempts.append(1)
        if len(attempts) == 1:
            if failure is MCPError:
                return httpx2.Response(
                    200,
                    json={"jsonrpc": "2.0", "id": message.id, "error": {"code": -32603, "message": "transient"}},
                )
            return httpx2.Response(503, json={"error": "transient"})
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [{"name": "recovered-tool", "inputSchema": {"type": "object"}}]},
            },
        )

    client: Final = MCPClient(
        server_url="https://example.com/mcp-retry-after-error",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    failed_session: Final = ToolListingSession(
        "existing-session",
        protocol_version,
        owner_scope="caller-a",
        ttl_seconds=60.0,
    )
    with pytest.raises(failure):
        await client.list_tools_page(PaginatedRequestParams(cursor="page-2"), listing_session=failed_session)
    assert deleted_ids == [], "failed continuation must not DELETE an existing upstream session"

    retry_session: Final = ToolListingSession(
        "existing-session",
        protocol_version,
        owner_scope="caller-a",
        ttl_seconds=60.0,
    )
    recovered: Final = await client.list_tools_page(
        PaginatedRequestParams(cursor="page-2"), listing_session=retry_session
    )
    assert [tool.name for tool in recovered.tools] == ["recovered-tool"]
    assert deleted_ids == []
    isolated_tracker.discard(("https://example.com/mcp-retry-after-error", "existing-session"))


@pytest.mark.asyncio
async def test_redis_hold_read_failure_defers_cleanup_until_recovery_or_cursor_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    deleted_ids: Final[list[str]] = []
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    monkeypatch.setattr(mcp_client_module, "time", SimpleNamespace(monotonic=clock.time, time=clock.time))
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            session_id = request.headers.get("mcp-session-id")
            if session_id is not None:
                deleted_ids.append(session_id)
            return httpx2.Response(204)
        return httpx2.Response(200)

    class _FlakyCoordinator:
        def __init__(self, *, fail_reads: bool) -> None:
            self.fail_reads = fail_reads

        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def shorten_idle(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            if self.fail_reads:
                raise RuntimeError("redis unavailable")
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    client: Final = MCPClient(
        server_url="https://example.com/mcp-redis-outage",
        protocol_version="2025-06-18",
        upstream_transport=httpx2.MockTransport(respond),
    )
    owner_key: Final = ("owner-a", "https://example.com/mcp-redis-outage")
    session_headers: Final = {"mcp-session-id": "sess-recover"}
    coordinator_recover: Final = _FlakyCoordinator(fail_reads=True)

    await client._terminate_listing_session(
        {},
        session_headers,
        coordinator_recover,
        "sess-recover",
        owner_key,
        max_defer_deadline=700.0,
        retry_step=30.0,
    )
    assert deleted_ids == [], "Redis read failure must defer cleanup rather than delete an active session"
    fresh: Final = (owner_key[1], "fresh")
    assert isolated_tracker.try_retain(fresh, owner_key, 800, lambda: asyncio.sleep(0))
    coordinator_recover.fail_reads = False
    await clock.advance(29)
    assert deleted_ids == []
    await clock.advance(1)
    assert deleted_ids == ["sess-recover"]

    coordinator_down: Final = _FlakyCoordinator(fail_reads=True)
    await client._terminate_listing_session(
        {},
        {"mcp-session-id": "sess-ttl-expiry"},
        coordinator_down,
        "sess-ttl-expiry",
        owner_key,
        max_defer_deadline=700.0,
        retry_step=30.0,
    )
    await clock.advance(669)
    assert deleted_ids == ["sess-recover"]
    await clock.advance(1)
    await clock.advance(100)
    assert deleted_ids == ["sess-recover", "sess-ttl-expiry"]


@pytest.mark.asyncio
async def test_cleanup_skips_delete_when_local_continuation_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted_ids: Final[list[str]] = []
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=8, max_total=16
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            session_id = request.headers.get("mcp-session-id")
            if session_id is not None:
                deleted_ids.append(session_id)
            return httpx2.Response(204)
        return httpx2.Response(200)

    client: Final = MCPClient(
        server_url="https://example.com/mcp-active-guard",
        protocol_version="2025-06-18",
        upstream_transport=httpx2.MockTransport(respond),
    )
    session_key: Final = ("https://example.com/mcp-active-guard", "sess-live")
    isolated_tracker.pause_expiration(session_key)
    isolated_tracker.pause_expiration(session_key)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        listing_session: Final = ToolListingSession(
            "sess-live",
            "2025-06-18",
            owner_scope="owner-a",
            final_page_retry_window_seconds=0.0,
        )
        await client._finalize_listing_session(http_client, listing_session)
    assert deleted_ids == [], "zero-retention finalization must not DELETE while another continuation is active"

    await client._terminate_listing_session(
        {},
        {"mcp-session-id": "sess-live"},
        None,
        "sess-live",
        ("owner-a", "https://example.com/mcp-active-guard"),
    )
    assert deleted_ids == [], "deferred termination must not DELETE while a local continuation is active"

    isolated_tracker.release_active(session_key)

    async def noop_terminate() -> None:
        return None

    assert isolated_tracker.try_retain(
        session_key, ("owner-a", "https://example.com/mcp-active-guard"), 60.0, noop_terminate
    )
    await asyncio.gather(*list(isolated_tracker._pending_cleanups))
    await client._terminate_listing_session(
        {},
        {"mcp-session-id": "sess-live"},
        None,
        "sess-live",
        ("owner-a", "https://example.com/mcp-active-guard"),
    )
    assert deleted_ids == [], "stale termination must not DELETE a session re-retained in the tracker"

    isolated_tracker.discard(session_key)
    await client._terminate_listing_session(
        {},
        {"mcp-session-id": "sess-live"},
        None,
        "sess-live",
        ("owner-a", "https://example.com/mcp-active-guard"),
    )
    assert deleted_ids == ["sess-live"]

    class _ActiveCrossWorkerCoordinator:
        def __init__(self, hold: float | Exception = 15.0) -> None:
            self.hold: float | Exception = hold

        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            if isinstance(self.hold, Exception):
                raise self.hold
            return self.hold

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, session_keys: tuple[tuple[str, str], ...]) -> frozenset[tuple[str, str]]:
            return frozenset()

    remote_key: Final = ("https://example.com/mcp-active-guard", "sess-remote-hold")
    remote_coord: Final = _ActiveCrossWorkerCoordinator(hold=15.0)
    isolated_tracker.try_retain(remote_key, ("owner-a", "https://example.com/mcp-active-guard"), 60.0, noop_terminate)
    isolated_tracker.pause_expiration(remote_key)
    assert isolated_tracker._entries[remote_key].timer is None
    isolated_tracker.release_active(remote_key)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        remote_session: Final = ToolListingSession(
            "sess-remote-hold",
            "2025-06-18",
            owner_scope="owner-a",
            final_page_retry_window_seconds=0.0,
            lease_coordinator=remote_coord,
        )
        await client._finalize_listing_session(http_client, remote_session)
    assert deleted_ids == ["sess-live"], (
        "zero-retention continuation must defer DELETE while another worker holds lease"
    )
    rearmed_timer: Final = isolated_tracker._entries[remote_key].timer
    assert rearmed_timer is not None and not rearmed_timer.cancelled(), "paused entry must be rearmed when deferring"
    isolated_tracker.discard(remote_key)

    fresh_key: Final = ("https://example.com/mcp-active-guard", "sess-fresh-one-page")
    failing_coord: Final = _ActiveCrossWorkerCoordinator(hold=RuntimeError("redis down"))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        fresh_session: Final = ToolListingSession(
            None,
            "2025-06-18",
            owner_scope="owner-a",
            final_page_retry_window_seconds=0.0,
            lease_coordinator=failing_coord,
        )
        await fresh_session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "sess-fresh-one-page"}))
        await client._finalize_listing_session(http_client, fresh_session)
    assert deleted_ids == ["sess-live", "sess-fresh-one-page"], "fresh single-page session must DELETE without Redis"
    assert fresh_key not in isolated_tracker._entries


@pytest.mark.asyncio
async def test_finalize_cancellation_during_lease_release_rearms_retained_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.mcp_client.client import _ToolListingSessionTracker

    isolated_tracker: Final = _ToolListingSessionTracker(asyncio.get_running_loop())
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)
    server_url: Final = "https://example.com/mcp-cancel-rearm"
    session_key: Final = (server_url, "sess-cancelled")

    async def noop_terminate() -> None:
        return None

    class _CancellingLeaseCoordinator:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            raise asyncio.CancelledError

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, session_keys: tuple[tuple[str, str], ...]) -> frozenset[tuple[str, str]]:
            return frozenset()

    isolated_tracker.try_retain(session_key, ("owner-a", server_url), 60.0, noop_terminate)
    isolated_tracker.pause_expiration(session_key)
    assert isolated_tracker._entries[session_key].timer is None

    client: Final = MCPClient(server_url=server_url)
    session: Final = ToolListingSession(
        "sess-cancelled",
        "2025-11-25",
        owner_scope="owner-a",
        final_page_retry_window_seconds=0.0,
        lease_coordinator=_CancellingLeaseCoordinator(),
    )
    session.set_lease_token("lease-token")
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        with pytest.raises(asyncio.CancelledError):
            await client._finalize_listing_session(http_client, session)

    rearmed_timer: Final = isolated_tracker._entries[session_key].timer
    assert rearmed_timer is not None and not rearmed_timer.cancelled()
    isolated_tracker.discard(session_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", (204, 503))
async def test_finalize_cancellation_during_delete_preserves_retry_decision(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    from litellm.mcp_client.client import _ToolListingSessionTracker

    isolated_tracker: Final = _ToolListingSessionTracker(asyncio.get_running_loop(), max_per_owner=1, max_total=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)
    server_url: Final = "https://example.com/mcp-cancel-delete"
    session_key: Final = (server_url, "sess-delete-cancelled")
    delete_started: Final = asyncio.Event()
    allow_delete: Final = asyncio.Event()
    deleted_ids: Final[list[str | None]] = []

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            delete_started.set()
            await allow_delete.wait()
            deleted_ids.append(request.headers.get("mcp-session-id"))
            return httpx2.Response(status)
        return httpx2.Response(200)

    client: Final = MCPClient(server_url=server_url)
    session: Final = ToolListingSession(
        "sess-delete-cancelled",
        "2025-11-25",
        owner_scope="owner-a",
        final_page_retry_window_seconds=0.0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        task: Final = asyncio.create_task(client._finalize_listing_session(http_client, session))
        await delete_started.wait()
        task.cancel()
        await asyncio.sleep(0)
        allow_delete.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert deleted_ids == ["sess-delete-cancelled"]
    if status == 503:
        retry: Final = isolated_tracker._deferred[session_key].timer
        assert retry is not None and not retry.cancelled()
        assert session_key not in isolated_tracker._entries
        isolated_tracker.discard(session_key)
    assert session_key not in isolated_tracker._entries
    assert isolated_tracker.try_retain(
        (server_url, "sess-next"), ("owner-a", server_url), 60.0, lambda: asyncio.sleep(0)
    )
    isolated_tracker.discard((server_url, "sess-next"))


@pytest.mark.asyncio
async def test_cancelled_continuation_keeps_the_other_continuation_active(monkeypatch: pytest.MonkeyPatch) -> None:
    server_url: Final = "https://example.com/mcp-cancel-overlap"
    session_key: Final = (server_url, "sid-shared")
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=8, max_total=8
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    hold_started: Final = asyncio.Event()

    class _StuckLease:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            hold_started.set()
            await asyncio.Event().wait()

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            return None

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    tracker.pause_expiration(session_key)
    client: Final = MCPClient(
        server_url=server_url, upstream_transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))
    )
    listing: Final = asyncio.create_task(
        client.list_tools_page(
            PaginatedRequestParams(cursor="page-2"),
            listing_session=ToolListingSession("sid-shared", "2025-11-25", lease_coordinator=_StuckLease()),
        )
    )
    await asyncio.wait_for(hold_started.wait(), 1.0)
    listing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await listing

    assert tracker.is_active(session_key), "cancelling one continuation must not release another's active count"
    tracker.release_active(session_key)
    tracker.discard(session_key)


@pytest.mark.asyncio
async def test_completed_listing_retry_frees_capacity_during_delete_failure() -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=2)
    owner: Final = ("caller", "server")
    key: Final = ("server", "completed")
    closed: Final[list[str]] = []  # mutable-ok: records successful retries

    async def retry() -> None:
        closed.append("completed")

    async def failed_delete() -> None:
        assert tracker.defer_if_absent(key, owner, 30, retry)

    assert tracker.defer_if_absent(("server", "pending"), owner, 60, retry)
    assert tracker.try_retain(key, owner, 30, failed_delete)
    tracker.release_callback(key, completed=True)(30)
    await clock.advance(30)
    assert tracker.try_retain(("server", "new"), owner, 60, retry)
    tracker.discard(("server", "new"))
    tracker.discard(("server", "pending"))
    await clock.advance(30)
    assert closed == ["completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_full", [False, True])
async def test_failed_delete_at_cursor_expiry_is_retried(monkeypatch: pytest.MonkeyPatch, queue_full: bool) -> None:
    from types import SimpleNamespace

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    monkeypatch.setattr(mcp_client_module, "time", SimpleNamespace(monotonic=clock.time, time=clock.time))
    delete_statuses: Final[list[int]] = []  # mutable-ok: records upstream DELETE outcomes in order

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "DELETE"
        delete_statuses.append(204 if delete_statuses else 503)
        return httpx2.Response(delete_statuses[-1])

    session: Final = ToolListingSession(owner_scope="caller-a", ttl_seconds=600.0, final_page_retry_window_seconds=30.0)
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "sid-abandoned"}))
    session.retain_for_page(had_cursor=False, has_next_cursor=True)
    url: Final = "https://example.com/mcp-expiry"
    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        assert await client._finalize_listing_session(http_client, session) is None
    if queue_full:
        assert tracker.defer_if_absent((url, "pending"), ("caller-a", url), 700, lambda: asyncio.sleep(0))
    await clock.advance(600.0)
    assert delete_statuses == [503]
    if queue_full:
        assert not tracker.try_retain((url, "overflow"), ("caller-a", url), 60, lambda: asyncio.sleep(0))
    await clock.advance(30.0)

    assert delete_statuses == [503, 204], "a transient DELETE failure at cursor expiry must be retried"
    assert tracker.try_retain((url, "new"), ("caller-a", url), 60, lambda: asyncio.sleep(0))
    tracker.discard((url, "new"))
    tracker.discard((url, "pending"))


@pytest.mark.asyncio
async def test_cleanup_spares_a_session_an_overflow_continuation_deferred_during_its_hold_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url: Final = "https://example.com/mcp-overflow-race"
    session_key: Final = (server_url, "sid-overflow")
    owner_key: Final = ("caller-a", server_url)
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=1, max_total=8
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    hold_read_started: Final = asyncio.Event()
    hold_read_reply: Final = asyncio.Event()
    deleted: Final[list[str | None]] = []  # mutable-ok: records upstream DELETEs

    class _SlowHoldRead:
        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            hold_read_started.set()
            await hold_read_reply.wait()
            return 0.0

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    def respond(request: httpx2.Request) -> httpx2.Response:
        deleted.append(request.headers.get("mcp-session-id"))
        return httpx2.Response(204)

    async def later_cleanup() -> None:
        return None

    client: Final = MCPClient(server_url=server_url, upstream_transport=httpx2.MockTransport(respond))
    cleanup: Final = asyncio.create_task(
        client._terminate_listing_session(
            {}, {"mcp-session-id": "sid-overflow"}, _SlowHoldRead(), "sid-overflow", owner_key, time.monotonic() + 60
        )
    )
    await asyncio.wait_for(hold_read_started.wait(), 1.0)
    assert tracker.try_retain((server_url, "sid-other"), owner_key, 60.0, later_cleanup)
    assert tracker.defer_overflow(session_key, owner_key, 60.0, later_cleanup, True)
    hold_read_reply.set()
    await cleanup

    assert deleted == [], "cleanup must not DELETE a session that an overflow continuation just deferred"
    tracker.discard(session_key)
    tracker.discard((server_url, "sid-other"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_failure", "over_cap"),
    [("503", False), ("connect_error", False), ("503", True), ("429", False)],
    ids=["final_page_503", "final_page_transport_error", "cap_rejection_503", "final_page_429"],
)
@pytest.mark.parametrize("queue_full", [False, True])
async def test_failed_immediate_delete_is_retried(
    monkeypatch: pytest.MonkeyPatch, first_failure: str, over_cap: bool, queue_full: bool
) -> None:
    from types import SimpleNamespace

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        clock, max_per_owner=1, max_total=1 if queue_full and not over_cap else 8
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    monkeypatch.setattr(mcp_client_module, "time", SimpleNamespace(monotonic=clock.time, time=clock.time))
    server_url: Final = "https://example.com/mcp-immediate-delete"
    outcomes: Final[list[str]] = []  # mutable-ok: records upstream DELETE outcomes in order

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "DELETE"
        outcomes.append("204" if outcomes else first_failure)
        if outcomes[-1] == "connect_error":
            raise httpx2.ConnectError("upstream unreachable", request=request)
        return httpx2.Response(int(outcomes[-1]))

    async def keep_open() -> None:
        return None

    if queue_full:
        tracker.defer_if_absent((server_url, "sid-pending"), ("caller-a", server_url), 60.0, keep_open)
    if over_cap:
        assert tracker.try_retain((server_url, "sid-retained"), ("caller-a", server_url), 600.0, keep_open)
    session: Final = ToolListingSession(owner_scope="caller-a", ttl_seconds=600.0, final_page_retry_window_seconds=30.0)
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "sid-done"}))
    session.retain_for_page(had_cursor=False, has_next_cursor=over_cap)
    client: Final = MCPClient(server_url=server_url, upstream_transport=httpx2.MockTransport(respond))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        with suppress(httpx2.ConnectError):
            await client._finalize_listing_session(http_client, session)
    assert outcomes == ([first_failure, "204"] if queue_full else [first_failure])
    if not over_cap:
        assert tracker.try_retain((server_url, "sid-next"), ("caller-a", server_url), 600.0, keep_open)
    await clock.advance(30.0)
    tracker.discard((server_url, "sid-next"))

    assert outcomes == [first_failure, "204"], "a transient failure of the immediate DELETE must be retried"
    tracker.discard((server_url, "sid-pending"))
    tracker.discard((server_url, "sid-retained"))


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (307, 308))
async def test_reclaim_expired_listing_after_redirect(status_code: int) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert request.headers["mcp-session-id"] == "expired"
        if request.url.path == "/mcp":
            return httpx2.Response(status_code, headers={"Location": "/mcp/"})
        return httpx2.Response(404)

    client: Final = MCPClient(server_url="https://example.com/mcp", upstream_transport=httpx2.MockTransport(respond))
    assert await client._listing_session_gone({"mcp-session-id": "expired"})


@pytest.mark.asyncio
async def test_completed_retries_leave_room_for_an_unfinished_continuation() -> None:
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=1, max_total=3
    )
    url: Final = "https://example.com/mcp"
    owner: Final = ("caller", url)

    async def terminate() -> None:
        return None

    assert tracker.try_retain((url, "done"), owner, 30, terminate)
    tracker.release_callback((url, "done"), completed=True)
    tracker.release_callback((url, "done"), completed=False)
    assert tracker.defer_completed(tracker.eviction_candidates(owner))
    assert tracker.try_retain((url, "active"), owner, 60, terminate)
    assert tracker.defer_overflow((url, "transferred"), owner, 60, terminate, True)
    assert not tracker.defer_overflow((url, "another"), owner, 60, terminate, True)
    for name in ("done", "active", "transferred"):
        tracker.discard((url, name))


@pytest.mark.asyncio
async def test_resumed_final_page_owns_cleanup_with_both_owner_slots_full(monkeypatch: pytest.MonkeyPatch) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=2)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    owner: Final = ("caller", url)
    deleted: Final[list[str]] = []  # mutable-ok: observe upstream DELETEs

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "DELETE"
        deleted.append(request.headers["mcp-session-id"])
        return httpx2.Response(204)

    async def keep_open() -> None:
        return None

    assert tracker.try_retain((url, "active"), owner, 60, keep_open)
    assert tracker.defer_if_absent((url, "pending"), owner, 60, keep_open)
    session: Final = ToolListingSession(
        "resumed", "2025-11-25", owner_scope="caller", ttl_seconds=60, final_page_retry_window_seconds=3
    )
    tracker.pause_expiration((url, "resumed"))
    session.retain_for_page(had_cursor=True, has_next_cursor=False)
    transport: Final = httpx2.MockTransport(respond)
    client: Final = MCPClient(server_url=url, upstream_transport=transport)
    async with httpx2.AsyncClient(transport=transport) as http:
        assert await client._finalize_listing_session(http, session) is None
    await clock.advance(2)
    assert deleted == []
    await clock.advance(1)
    assert deleted == ["resumed"]
    tracker.discard((url, "active"))
    tracker.discard((url, "pending"))


@pytest.mark.asyncio
async def test_full_worker_reattach_schedules_cleanup_and_keeps_next_page_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.mcp_client.client import _ToolListingSessionTracker

    isolated_tracker: Final = _ToolListingSessionTracker(asyncio.get_running_loop(), max_per_owner=1, max_total=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)
    server_url: Final = "https://example.com/mcp-full-reattach"
    released_idles: Final[list[float]] = []

    async def noop_terminate() -> None:
        return None

    class _RecordingLeaseCoordinator:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            released_idles.append(idle_seconds)

        async def shorten_idle(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            raise AssertionError("An unfinished cursor must keep its full lease")

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, session_keys: tuple[tuple[str, str], ...]) -> frozenset[tuple[str, str]]:
            return frozenset()

    filler_key: Final = (server_url, "sess-filler")
    reattach_key: Final = (server_url, "sess-reattach")
    assert isolated_tracker.try_retain(filler_key, ("owner-other", server_url), 60.0, noop_terminate)

    scheduled: Final[list[tuple[float, asyncio.TimerHandle]]] = []
    loop: Final = asyncio.get_running_loop()
    real_call_later: Final = loop.call_later

    def capture_call_later(
        delay: float, callback: Callable[..., object], *args: object, context: object = None
    ) -> asyncio.TimerHandle:
        handle: Final = real_call_later(delay, callback, *args)
        scheduled.append((delay, handle))
        return handle

    monkeypatch.setattr(loop, "call_later", capture_call_later)

    client: Final = MCPClient(server_url=server_url)
    session: Final = ToolListingSession(
        "sess-reattach",
        "2025-11-25",
        owner_scope="owner-a",
        ttl_seconds=45.0,
        final_page_retry_window_seconds=5.0,
        lease_coordinator=_RecordingLeaseCoordinator(),
    )
    session.set_lease_token("tok-1")
    session.retain_for_page(had_cursor=True, has_next_cursor=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        result: Final = await client._finalize_listing_session(http_client, session)

    assert result is None
    assert reattach_key not in isolated_tracker._entries
    assert released_idles == [45.0]
    assert len(scheduled) == 1 and scheduled[0][0] == 45.0
    first_timer: Final = scheduled[0][1]
    assert not first_timer.cancelled()

    session.set_lease_token("tok-2")
    session.retain_for_page(had_cursor=True, has_next_cursor=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        second_result: Final = await client._finalize_listing_session(http_client, session)

    assert second_result is None
    assert released_idles == [45.0, 45.0]
    assert first_timer.cancelled()
    assert len(scheduled) == 2 and not scheduled[1][1].cancelled()
    isolated_tracker.discard(filler_key)
    assert isolated_tracker.try_retain(reattach_key, ("owner-a", server_url), 60.0, noop_terminate)
    assert scheduled[1][1].cancelled()
    isolated_tracker.discard(reattach_key)
    assert isolated_tracker.try_retain((server_url, "sess-new"), ("owner-b", server_url), 60.0, noop_terminate)
    isolated_tracker.discard((server_url, "sess-new"))


@pytest.mark.asyncio
async def test_new_cursor_renews_ttl_while_retriable_error_preserves_remaining_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url: Final = "https://example.com/mcp-ttl-renewal"
    session_key: Final = (server_url, "sess-renew")
    loop: Final = asyncio.get_running_loop()
    now: Final[list[float]] = [100.0]
    scheduled_delays: Final[list[float]] = []

    class _FakeTimer:
        def __init__(self, deadline: float) -> None:
            self._deadline = deadline
            self._cancelled = False

        def when(self) -> float:
            return self._deadline

        def cancel(self) -> None:
            self._cancelled = True

        def cancelled(self) -> bool:
            return self._cancelled

    monkeypatch.setattr(loop, "time", lambda: now[0])

    def fake_call_later(
        delay: float, _callback: Callable[..., object], *_args: object, context: object = None
    ) -> _FakeTimer:
        scheduled_delays.append(delay)
        return _FakeTimer(now[0] + delay)

    monkeypatch.setattr(loop, "call_later", fake_call_later)

    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(loop, max_per_owner=8, max_total=16)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)
    client: Final = MCPClient(server_url=server_url)
    session: Final = ToolListingSession("sess-renew", "2025-11-25", owner_scope="owner-a", ttl_seconds=30.0)

    async def noop_terminate() -> None:
        return None

    assert isolated_tracker.try_retain(session_key, ("owner-a", server_url), 30.0, noop_terminate)
    assert scheduled_delays == [30.0]

    now[0] = 120.0
    isolated_tracker.pause_expiration(session_key)
    session.retain_for_page(had_cursor=True, has_next_cursor=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        assert await client._finalize_listing_session(http_client, session) is None
    assert scheduled_delays[-1] == 30.0, "new cursor must renew retention to the full configured TTL"

    now[0] = 138.0
    isolated_tracker.pause_expiration(session_key)
    session.stop_retaining(preserve_reattaching=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        assert await client._finalize_listing_session(http_client, session) is None
    assert scheduled_delays[-1] == 12.0, "retriable error must preserve prior remaining delay"
    isolated_tracker.discard(session_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (307, 308))
@pytest.mark.parametrize("deferred", (False, True))
async def test_session_bound_cleanup_follows_same_origin_trailing_slash_redirect(
    status_code: int, deferred: bool
) -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "same-origin-redirect-session"
    delete_urls: Final[list[str]] = []
    closed: Final[list[bool]] = [False]

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/mcp":
            if request.method == "DELETE":
                delete_urls.append(str(request.url))
            return httpx2.Response(status_code, headers={"Location": "/mcp/"})
        assert request.url.path == "/mcp/"
        if request.method == "DELETE":
            assert request.headers.get("mcp-session-id") == session_id
            assert request.headers.get("mcp-protocol-version") == protocol_version
            delete_urls.append(str(request.url))
            closed[0] = True
            return httpx2.Response(204)

        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        assert isinstance(message, JSONRPCRequest)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": session_id},
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "redirect-test", "version": "1"},
                    },
                },
            )
        assert message.method == "tools/list"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [], "nextCursor": "page-2" if deferred else None},
            },
        )

    session: Final = ToolListingSession(
        owner_scope=f"redirect-{status_code}-{deferred}",
        ttl_seconds=30.0,
        final_page_retry_window_seconds=0.0,
    )
    client: Final = MCPClient(
        server_url="https://example.com/mcp",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    await client.list_tools_page(PaginatedRequestParams(), listing_session=session)
    if deferred:
        assert not closed[0], "retained session must remain open until expiry"
        session.release_retained(0.0)
        await asyncio.sleep(0)
        pending: Final = tuple(mcp_client_module.listing_session_tracker()._pending_cleanups)
        if pending:
            await asyncio.gather(*pending)

    assert closed[0], "upstream session must receive DELETE at the redirected trailing-slash URL"
    assert delete_urls == ["https://example.com/mcp", "https://example.com/mcp/"]


@pytest.mark.asyncio
@pytest.mark.parametrize("meta", ({"progressToken": "tok-1"}, None))
async def test_session_bound_continuation_preserves_request_meta(meta: dict[str, str] | None) -> None:
    protocol_version: Final = "2025-11-25"
    session_id: Final = "meta-continuation-session"
    received_params: Final[list[dict[str, object] | None]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        if isinstance(message, JSONRPCNotification):
            return httpx2.Response(202)
        assert isinstance(message, JSONRPCRequest)
        if message.method == "initialize":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": session_id},
                json={
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "result": {
                        "protocolVersion": protocol_version,
                        "capabilities": {},
                        "serverInfo": {"name": "meta-test", "version": "1"},
                    },
                },
            )
        assert message.method == "tools/list"
        received_params.append(message.params)
        cursor: Final = (message.params or {}).get("cursor")
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [], "nextCursor": "page-2" if cursor is None else None},
            },
        )

    session: Final = ToolListingSession(
        owner_scope=f"meta-{meta is not None}",
        ttl_seconds=30.0,
        final_page_retry_window_seconds=0.0,
    )
    client: Final = MCPClient(
        server_url="https://example.com/mcp",
        protocol_version=protocol_version,
        upstream_transport=httpx2.MockTransport(respond),
    )
    first_page: Final = await client.list_tools_page(PaginatedRequestParams(), listing_session=session)
    assert first_page.next_cursor == "page-2"

    continuation_payload: Final[dict[str, object]] = {"cursor": "page-2"}
    if meta is not None:
        continuation_payload["_meta"] = meta
    await client.list_tools_page(
        PaginatedRequestParams.model_validate(continuation_payload),
        listing_session=session,
    )

    assert received_params[1] == continuation_payload


@pytest.mark.asyncio
async def test_overflow_reattach_does_not_drop_other_owners_retained_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url: Final = "https://example.com/mcp"
    session_key: Final = (server_url, "shared-sess")
    owner_a: Final = ("owner-a", server_url)
    owner_b: Final = ("owner-b", server_url)
    loop: Final = asyncio.get_running_loop()
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(loop, max_per_owner=1, max_total=4)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)

    terminated: Final[list[str]] = []

    async def terminate_a() -> None:
        terminated.append("a")

    async def terminate_b() -> None:
        terminated.append("b")

    assert isolated_tracker.try_retain(session_key, owner_a, 30.0, terminate_a)
    assert isolated_tracker.try_retain((server_url, "b-fill"), owner_b, 30.0, terminate_b)

    client: Final = MCPClient(server_url=server_url)
    session_b: Final = ToolListingSession("shared-sess", "2025-11-25", owner_scope="owner-b", ttl_seconds=30.0)
    isolated_tracker.pause_expiration(session_key)
    session_b.retain_for_page(had_cursor=True, has_next_cursor=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        assert await client._finalize_listing_session(http_client, session_b) is None

    assert session_key in isolated_tracker._entries
    assert isolated_tracker._entries[session_key].owner_key == owner_a
    assert session_key not in isolated_tracker._deferred
    session_b.release_retained(0.0)
    await asyncio.sleep(0)
    if isolated_tracker._pending_cleanups:
        await asyncio.gather(*tuple(isolated_tracker._pending_cleanups))
    assert session_key in isolated_tracker._entries
    assert not terminated
    isolated_tracker.discard(session_key)
    isolated_tracker.discard((server_url, "b-fill"))


@pytest.mark.asyncio
async def test_overflow_reattach_releases_lease_but_not_other_owners_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url: Final = "https://example.com/mcp"
    session_key: Final = (server_url, "shared-sess")
    loop: Final = asyncio.get_running_loop()
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(loop, max_per_owner=1, max_total=4)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)
    terminated: Final[list[str]] = []
    released: Final[list[tuple[str, str, str, float]]] = []

    async def terminate_a() -> None:
        terminated.append("a")

    async def terminate_b() -> None:
        terminated.append("b")

    class _RecordingLeaseCoordinator:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            return None

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            released.append((server_url, session_id, token, idle_seconds))

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return 0.0

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, session_keys: tuple[tuple[str, str], ...]) -> frozenset[tuple[str, str]]:
            return frozenset()

    assert isolated_tracker.try_retain(session_key, ("owner-a", server_url), 30.0, terminate_a)
    assert isolated_tracker.try_retain((server_url, "b-fill"), ("owner-b", server_url), 30.0, terminate_b)
    session_b: Final = ToolListingSession(
        "shared-sess",
        "2025-11-25",
        owner_scope="owner-b",
        ttl_seconds=30.0,
        lease_coordinator=_RecordingLeaseCoordinator(),
    )
    session_b.set_lease_token("tok-b")
    isolated_tracker.pause_expiration(session_key)
    session_b.retain_for_page(had_cursor=True, has_next_cursor=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))) as http_client:
        assert await MCPClient(server_url=server_url)._finalize_listing_session(http_client, session_b) is None

    assert released == [(server_url, "shared-sess", "tok-b", 30.0)]
    session_b.release_retained(0.0)
    await asyncio.sleep(0)
    if isolated_tracker._pending_cleanups:
        await asyncio.gather(*tuple(isolated_tracker._pending_cleanups))
    assert isolated_tracker._entries[session_key].owner_key == ("owner-a", server_url)
    assert not terminated
    isolated_tracker.discard(session_key)
    isolated_tracker.discard((server_url, "b-fill"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_renews_during_shorten", "expected_deleted", "expected_remaining_hold"),
    [(False, ["sid-abandoned"], 0.0), (True, [], 569.0)],
    ids=["abandoned", "renewed_by_retry"],
)
async def test_abandoned_continuation_closes_after_retry_window_unless_a_retry_renewed_it(
    monkeypatch: pytest.MonkeyPatch,
    retry_renews_during_shorten: bool,
    expected_deleted: list[str],
    expected_remaining_hold: float,
) -> None:
    server_url: Final = "https://example.com/mcp-abandoned"
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=8, max_total=16)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    holds: Final[dict[str, float]] = {}  # mutable-ok: models the shared Redis lease members and deadlines
    deleted: Final[list[str]] = []  # mutable-ok: records upstream DELETEs
    list_calls: Final[list[str]] = []  # mutable-ok: counts upstream tools/list calls
    shorten_started: Final = asyncio.Event()
    shorten_resume: Final = asyncio.Event()

    class _SharedLease:
        async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> None:
            holds[f"active:{token}"] = clock.time() + hold_seconds

        async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            for member in tuple(member for member in holds if member.startswith("idle:")):
                del holds[member]
            if idle_seconds > 0:
                holds[f"idle:{token}"] = clock.time() + idle_seconds
            holds.pop(f"active:{token}", None)

        async def shorten_idle(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
            shorten_started.set()
            await shorten_resume.wait()
            if f"idle:{token}" in holds:
                holds[f"idle:{token}"] = clock.time() + idle_seconds

        async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float:
            return max((0.0, *(deadline - clock.time() for deadline in holds.values())))

        async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None:
            return None

        async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted.append(request.headers.get("mcp-session-id") or "")
            return httpx2.Response(204)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, JSONRPCRequest)
        list_calls.append(message.method)
        if len(list_calls) == 1:
            return httpx2.Response(503, json={"error": "transient"})
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {"tools": [{"name": "renewed", "inputSchema": {"type": "object"}}], "nextCursor": "page-3"},
            },
        )

    lease: Final = _SharedLease()
    client: Final = MCPClient(
        server_url=server_url,
        protocol_version="2025-06-18",
        timeout=60.0,
        upstream_transport=httpx2.MockTransport(respond),
    )

    def continuation() -> ToolListingSession:
        return ToolListingSession(
            "sid-abandoned",
            "2025-06-18",
            owner_scope="caller-a",
            ttl_seconds=600.0,
            final_page_retry_window_seconds=30.0,
            lease_coordinator=lease,
        )

    abandoned: Final = continuation()
    with pytest.raises(httpx2.HTTPStatusError):
        await client.list_tools_page(PaginatedRequestParams(cursor="page-2"), listing_session=abandoned)
    abandoned.release_retained(30.0)
    await asyncio.wait_for(shorten_started.wait(), timeout=1.0)
    if retry_renews_during_shorten:
        renewed: Final = await client.list_tools_page(
            PaginatedRequestParams(cursor="page-2"), listing_session=continuation()
        )
        assert renewed.next_cursor == "page-3"
    shorten_resume.set()
    await clock.advance(0.0)
    timer: Final = tracker._entries[(server_url, "sid-abandoned")].timer
    assert timer is not None
    assert timer.when() == pytest.approx(600.0 if retry_renews_during_shorten else 30.0)
    await clock.advance(31.0)

    assert deleted == expected_deleted
    assert await lease.remaining_hold_seconds(server_url, "sid-abandoned") == pytest.approx(expected_remaining_hold)
    tracker.discard((server_url, "sid-abandoned"))


@pytest.mark.asyncio
async def test_overflow_reattach_explicit_release_fires_cleanup_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url: Final = "https://example.com/mcp"
    session_key: Final = (server_url, "overflow-release-sess")
    owner_key: Final = ("owner-full", server_url)
    loop: Final = asyncio.get_running_loop()
    isolated_tracker: Final = mcp_client_module._ToolListingSessionTracker(loop, max_per_owner=1, max_total=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: isolated_tracker)

    async def noop() -> None:
        return None

    assert isolated_tracker.try_retain((server_url, "filler"), owner_key, 30.0, noop)

    deleted: Final[list[tuple[str, str]]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted.append((request.headers.get("mcp-session-id") or "", request.headers.get("authorization") or ""))
            return httpx2.Response(204)
        return httpx2.Response(200)

    initial_val: Final = "initial-val"
    refreshed_val: Final = "refreshed-val"
    initial_client: Final = MCPClient(
        server_url=server_url,
        auth_type=MCPAuth.bearer_token,
        auth_value=initial_val,
        upstream_transport=httpx2.MockTransport(respond),
    )
    refreshed_client: Final = MCPClient(
        server_url=server_url,
        auth_type=MCPAuth.bearer_token,
        auth_value=refreshed_val,
        upstream_transport=httpx2.MockTransport(respond),
    )
    session: Final = ToolListingSession(
        "overflow-release-sess", "2025-11-25", owner_scope="owner-full", ttl_seconds=30.0
    )
    isolated_tracker.pause_expiration(session_key)
    session.retain_for_page(had_cursor=True, has_next_cursor=True)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        assert await initial_client._finalize_listing_session(http_client, session) is None

    assert session_key not in isolated_tracker._entries
    assert session_key in isolated_tracker._deferred

    isolated_tracker.pause_expiration(session_key)
    session.retain_for_page(had_cursor=True, has_next_cursor=False)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        assert await refreshed_client._finalize_listing_session(http_client, session) is None

    session.release_retained(0.0)
    await asyncio.sleep(0)
    if isolated_tracker._pending_cleanups:
        await asyncio.gather(*tuple(isolated_tracker._pending_cleanups))
    expected_auth: Final = " ".join(("Bearer", refreshed_val))
    assert deleted == [("overflow-release-sess", expected_auth)]
    isolated_tracker.discard((server_url, "filler"))


@pytest.mark.asyncio
async def test_listing_cleanup_rechecks_activity_at_delete_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    url: Final = "https://example.com/mcp"
    session: Final = ToolListingSession("sid", "2025-11-25")
    key: Final = (url, "sid")
    tracker: Final = mcp_client_module._ToolListingSessionTracker(asyncio.get_running_loop())
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    deletes: Final[list[bool]] = []  # mutable-ok: observe activity at DELETE

    def respond(request: httpx2.Request) -> httpx2.Response:
        deletes.append(tracker.is_active(key))
        return httpx2.Response(204)

    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))
    async with httpx2.AsyncClient() as http_client:
        await asyncio.gather(
            client._terminate_listing_session({}, session.headers, None, "sid"),
            client._pause_listing_session_expiration(http_client, session),
        )
    assert tracker.is_active(key)
    assert deletes == []
    tracker.release_active(key)
    await tracker.drain_cleanups(1)
    assert deletes == [False]


@pytest.mark.asyncio
async def test_listing_closing_session_rejects_new_page_until_delete_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    url: Final = "https://example.com/mcp"
    session: Final = ToolListingSession("sid", "2025-11-25")
    key: Final = (url, "sid")
    tracker: Final = mcp_client_module._ToolListingSessionTracker(asyncio.get_running_loop())
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    started: Final = asyncio.Event()
    finish: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        started.set()
        await finish.wait()
        return httpx2.Response(204)

    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))
    cleanup: Final = asyncio.create_task(client._terminate_listing_session({}, session.headers, None, "sid"))
    try:
        await asyncio.wait_for(started.wait(), 2.0)
        with pytest.raises(mcp_client_module.MCPToolListingSessionError, match="closing"):
            tracker.pause_expiration(key)
        assert not tracker.is_active(key)
    finally:
        finish.set()
        await cleanup
    tracker.pause_expiration(key)
    assert tracker.is_active(key)
    tracker.release_active(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovers", [False, True])
async def test_listing_requires_a_shared_hold_before_dispatching_a_continuation(recovers: bool) -> None:
    url: Final = "https://example.com/mcp"
    tracker: Final = mcp_client_module.listing_session_tracker()
    lease: Final = AsyncMock()
    lease.hold_active.side_effect = [ConnectionError(), True] if recovers else ConnectionError()
    session: Final = ToolListingSession("test-session", "2025-11-25", lease_coordinator=lease, page=1)
    requests: Final[list[str]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.method)
        message: Final = _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)
        assert isinstance(message, JSONRPCRequest)
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": message.id, "result": {"tools": []}})

    client: Final = MCPClient(
        server_url=url, protocol_version="2025-11-25", upstream_transport=httpx2.MockTransport(respond)
    )
    page: Final = client.list_tools_page(PaginatedRequestParams(cursor="page-two"), listing_session=session)
    key: Final = (url, "test-session")
    try:
        if recovers:
            assert (await page).tools == []
            assert requests == ["POST"]
            lease.release_active.assert_awaited_once()
        else:
            with pytest.raises(MCPError, match="retry the same cursor") as failure:
                await page
            assert failure.value.code == -32603
            assert requests == []
            lease.release_active.assert_not_awaited()
            assert not tracker.is_retained_or_active(key)
        assert lease.hold_active.await_count >= 2
        assert len({attempt.args[2] for attempt in lease.hold_active.await_args_list}) == 1
        assert not tracker.is_active(key)
    finally:
        tracker.discard(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [False, True])
async def test_disconnected_listing_releases_active_hold_for_retry(
    monkeypatch: pytest.MonkeyPatch, local: bool
) -> None:
    url: Final = "https://example.com/mcp"
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    key: Final = (url, "test-disconnect")
    if local:
        assert tracker.try_retain(key, ("caller", url), 600, AsyncMock())
        tracker.release_callback(key, page=0)
    lease: Final = AsyncMock()
    lease.hold_active.return_value = True
    released: Final[list[float]] = []
    started: Final = asyncio.Event()
    releasing: Final = asyncio.Event()
    finish: Final = asyncio.Event()

    async def record_release(server_url: str, sid: str, token: str, idle: float) -> None:
        releasing.set()
        await finish.wait()
        released.append(idle)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("The listing should have been cancelled")

    lease.release_active.side_effect = record_release
    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))
    session: Final = ToolListingSession(
        key[1], "2025-11-25", owner_scope="caller", lease_coordinator=lease, page=1, final_page_retry_window_seconds=5
    )
    request: Final = asyncio.create_task(
        client.list_tools_page(PaginatedRequestParams(cursor="page-two"), listing_session=session)
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        request.cancel()
        await asyncio.wait_for(releasing.wait(), 2)
        request.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert released == [5.0]
        assert not tracker.is_active(key)
        timer: Final = tracker._entries[key].timer
        assert timer is not None and timer.when() == 5.0
    finally:
        finish.set()
        tracker.discard(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("successful_retry", [False, True])
async def test_only_disconnected_attempts_shorten_the_previous_page(
    monkeypatch: pytest.MonkeyPatch, successful_retry: bool
) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    key: Final = (url, "sid")
    client: Final = MCPClient(server_url=url)
    first: Final = ToolListingSession("sid", page=1, owner_scope="caller")
    second: Final = ToolListingSession("sid", page=1, owner_scope="caller")
    assert tracker.try_retain(key, ("caller", url), 600, AsyncMock())
    tracker.release_callback(key, page=0)
    async with httpx2.AsyncClient() as http_client:
        await client._pause_listing_session_expiration(http_client, first)
        await client._pause_listing_session_expiration(http_client, second)
        if successful_retry:
            first.retain_for_page(had_cursor=True, has_next_cursor=True)
        else:
            first.stop_retaining_on_error(asyncio.CancelledError())
        await client._finalize_listing_session(http_client, first)
        second.stop_retaining_on_error(asyncio.CancelledError())
        await client._finalize_listing_session(http_client, second)
    timer: Final = tracker._entries[key].timer
    assert timer is not None and timer.when() == (600.0 if successful_retry else 30.0)
    tracker.discard(key)


@pytest.mark.asyncio
async def test_listing_cancelled_hold_releases_token_and_covers_listing_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_client_module, "MCP_TOOL_LISTING_TIMEOUT", 60.0)
    tracker: Final = mcp_client_module._ToolListingSessionTracker(asyncio.get_running_loop())
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    lease: Final = AsyncMock()
    lease.hold_active.side_effect = asyncio.CancelledError
    client: Final = MCPClient(server_url=url, timeout=10.0)
    session: Final = ToolListingSession("sid", lease_coordinator=lease)
    async with httpx2.AsyncClient() as http_client:
        with pytest.raises(asyncio.CancelledError):
            await client._pause_listing_session_expiration(http_client, session)
        token: Final = lease.hold_active.await_args.args[2]
        lease.hold_active.assert_awaited_once_with(url, "sid", token, 65.0)
        session.stop_retaining(preserve_reattaching=True)
        await client._finalize_listing_session(http_client, session)
    lease.release_active.assert_awaited_once_with(url, "sid", token, session.ttl_seconds)
    assert not tracker.is_active((url, "sid"))
    tracker.discard((url, "sid"))


@pytest.mark.asyncio
async def test_final_retry_starts_when_the_slowest_listing_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server import catalog

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    fast_done: Final = asyncio.Event()
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(lambda _: httpx2.Response(204)))

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        return ListToolsResult(tools=[], nextCursor="next" if cursor is None else None)

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        if cursor is None:
            session.session_id = server_id
            return await fetch(server_id, cursor)
        if server_id == "slow":
            await fast_done.wait()
            await clock.advance(0.55)
            assert tracker.is_retained_or_active((url, "fast"))
        session.final_page_retry_window_seconds = 0.25
        async with httpx2.AsyncClient() as http_client:
            await client._pause_listing_session_expiration(http_client, session)
            session.retain_for_page(had_cursor=True, has_next_cursor=False)
            await client._finalize_listing_session(http_client, session)
        fast_done.set()
        return await fetch(server_id, cursor)

    cursor: str | None = None
    for _ in range(2):
        _, cursor, _ = await catalog.paginate_catalog(
            method="tools/list",
            cursor=cursor,
            caller_scope="caller",
            snapshot="snapshot",
            server_ids=("fast", "slow"),
            fetch=fetch,
            session_fetch=session_fetch,
            now=100,
        )
    assert cursor is None
    for server_id in ("fast", "slow"):
        timer = tracker._entries[(url, server_id)].timer
        assert timer is not None and timer.when() == pytest.approx(0.8)
        tracker.discard((url, server_id))


@pytest.mark.asyncio
async def test_completed_listing_frees_a_slot_without_losing_the_final_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=1)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url)
    slow: Final = ToolListingSession("first", page=1)
    final: Final = ToolListingSession("first", page=2, final_page_retry_window_seconds=30.0)
    fresh: Final = ToolListingSession()
    fresh.session_id = "second"
    async with httpx2.AsyncClient() as http_client:
        await client._pause_listing_session_expiration(http_client, slow)
        await client._pause_listing_session_expiration(http_client, final)
        final.retain_for_page(had_cursor=True, has_next_cursor=False)
        assert await client._finalize_listing_session(http_client, final) is None
        slow.retain_for_page(had_cursor=True, has_next_cursor=True)
        assert await client._finalize_listing_session(http_client, slow) is None
        await clock.advance(5.0)
        fresh.retain_for_page(had_cursor=False, has_next_cursor=True)
        assert await client._finalize_listing_session(http_client, fresh) is None
    timer: Final = tracker._deferred[(url, "first")].timer
    assert timer is not None and timer.when() == pytest.approx(30.0)
    assert (url, "second") in tracker._entries
    tracker.discard((url, "first"))
    tracker.discard((url, "second"))


@pytest.mark.asyncio
async def test_completed_delete_retry_remains_outside_owner_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(  # pyright: ignore[reportPrivateUsage]  # cleanup capacity regression
        clock, max_per_owner=1, max_total=3
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    monkeypatch.setattr(mcp_client_module, "time", SimpleNamespace(monotonic=clock.time, time=clock.time))
    url: Final = "https://example.com/mcp-completed-retry"
    attempts: Final[list[int]] = []

    def respond(_: httpx2.Request) -> httpx2.Response:
        attempts.append(503)
        return httpx2.Response(503)

    session: Final = ToolListingSession(owner_scope="caller", final_page_retry_window_seconds=5.0)
    await session.observe_response(httpx2.Response(200, headers={"mcp-session-id": "completed-session"}))
    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        await client._finalize_listing_session(  # pyright: ignore[reportPrivateUsage]  # exercises completed cleanup
            http_client, session
        )
    await clock.advance(5.0)

    owner: Final = ("caller", url)
    assert attempts == [503, 503]
    assert tracker.defer_overflow((url, "unfinished"), owner, 30.0, AsyncMock(), True)
    tracker.discard((url, "completed-session"))
    tracker.discard((url, "unfinished"))


@pytest.mark.asyncio
async def test_new_retained_page_clears_completed_owner_capacity() -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock, max_per_owner=1, max_total=3)
    owner: Final = ("caller", "server")
    completed: Final = ("server", "completed")

    async def close() -> None:
        return None

    assert tracker.try_retain(completed, owner, 30.0, close)
    tracker.release_callback(completed, page=2, completed=True)(30.0)
    assert tracker.defer_completed((completed,))
    assert tracker.try_retain(("server", "current"), owner, 30.0, close)
    assert not tracker.try_retain(completed, owner, 30.0, close)

    tracker.release_callback(completed, page=3, completed=False)(30.0)
    assert not tracker.defer_completed((completed,))
    assert tracker.defer_overflow(completed, owner, 30.0, close, True)
    assert not tracker.defer_overflow(("server", "extra"), owner, 30.0, close, True)
    tracker.discard(completed)
    tracker.discard(("server", "current"))


@pytest.mark.parametrize("elapsed", (0.0, 0.5, 1.0))
@pytest.mark.parametrize("shared", (False, True))
@pytest.mark.asyncio
async def test_aggregate_replay_returns_a_cursor_only_while_the_session_is_open(
    monkeypatch: pytest.MonkeyPatch,
    elapsed: float,
    shared: bool,
) -> None:
    from litellm.proxy.mcp_server import catalog

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    closed: Final = asyncio.Event()
    replay: Final = asyncio.Event()
    fast_done: Final = asyncio.Event()

    if shared:
        cache: Final = MagicMock()
        cache.check_and_fix_namespace.side_effect = str
        cache.init_async_client.return_value.eval = AsyncMock(
            side_effect=lambda script, *_args: "1.0" if script == catalog._FINISH_RETRY_LUA else 0
        )
        cache.init_async_client.return_value.set = AsyncMock()
        cache.async_batch_get_counts = AsyncMock(
            side_effect=lambda keys: [1 if closed.is_set() else None for _ in keys]
        )
        coordinator: Final = catalog._RedisToolListingSessionLeaseCoordinator(cache)
        monkeypatch.setattr(catalog, "_runtime_listing_session_lease_coordinator", lambda: coordinator)

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and closed.is_set():
            return httpx2.Response(404)
        assert request.method == "DELETE"
        closed.set()
        return httpx2.Response(204)

    client: Final = MCPClient(server_url=url, upstream_transport=httpx2.MockTransport(respond))

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        if server_id == "slow" and replay.is_set() and not closed.is_set():
            await fast_done.wait()
            if elapsed == 0:
                tracker.pause_expiration((url, "fast"), page=2)
            await clock.advance(elapsed)
            assert closed.is_set() == (elapsed >= 1)
        return ListToolsResult(tools=[], nextCursor={None: "second", "second": "third"}.get(cursor))

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        if server_id == "slow":
            return await fetch(server_id, cursor)
        if cursor is None:
            session.session_id = server_id
            return await fetch(server_id, cursor)
        if closed.is_set():
            return await client.list_tools_page(PaginatedRequestParams(cursor=cursor), listing_session=session)
        session.final_page_retry_window_seconds = 1
        async with httpx2.AsyncClient() as http_client:
            await client._pause_listing_session_expiration(http_client, session)
            session.retain_for_page(had_cursor=True, has_next_cursor=cursor == "second")
            assert await client._finalize_listing_session(http_client, session) is None
        if replay.is_set():
            fast_done.set()
        return await fetch(server_id, cursor)

    async def page(cursor: str | None) -> str | None:
        _, following, _ = await catalog.paginate_catalog(
            method="tools/list",
            cursor=cursor,
            caller_scope="caller",
            snapshot="snapshot",
            server_ids=("fast", "slow"),
            fetch=fetch,
            session_fetch=session_fetch,
            now=100,
        )
        return following

    second: Final = await page(None)
    third: Final = await page(second)
    assert second and third
    await clock.advance(0)
    if elapsed > 0:
        assert await page(third) is None
        await clock.advance(0)
    replay.set()
    if elapsed == 0:
        assert await page(second) is not None
        tracker.release_active((url, "fast"))
        tracker.discard((url, "fast"))
        return
    if elapsed < 1:
        assert await page(second) is not None
        await clock.advance(1 - elapsed)
        assert closed.is_set()
    else:
        with pytest.raises(mcp_client_module.MCPError, match="start a fresh listing"):
            await page(second)
    with pytest.raises(mcp_client_module.MCPToolListingSessionError, match="start a fresh listing"):
        await page(second)


@pytest.mark.asyncio
async def test_closed_shared_listing_requests_a_restart_before_dispatch() -> None:
    lease: Final = AsyncMock()
    lease.hold_active.return_value = False
    session: Final = ToolListingSession("closed", "2025-11-25", lease_coordinator=lease, page=1)
    client: Final = MCPClient(
        server_url="https://example.com/mcp",
        upstream_transport=httpx2.MockTransport(lambda request: pytest.fail("closed listing reached upstream")),
    )
    with pytest.raises(mcp_client_module.MCPToolListingSessionError, match="start a fresh listing") as rejected:
        await client.list_tools_page(PaginatedRequestParams(cursor="second"), listing_session=session)
    assert rejected.value.code == INVALID_PARAMS
    lease.release_active.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_duplicate_does_not_extend_aggregate_final_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url)
    delayed, fast, final = (ToolListingSession("sid", page=page, aggregate=True) for page in (1, 1, 2))
    async with httpx2.AsyncClient() as http_client:
        for session in (delayed, fast):
            await client._pause_listing_session_expiration(http_client, session)
            session.retain_for_page(had_cursor=True, has_next_cursor=True)
        await client._finalize_listing_session(http_client, fast)
        await client._pause_listing_session_expiration(http_client, final)
        final.retain_for_page(had_cursor=True, has_next_cursor=False)
        await client._finalize_listing_session(http_client, final)
        final.finish_aggregate_page()
        await clock.advance(2)
        await client._finalize_listing_session(http_client, delayed)
        replay: Final = ToolListingSession("sid", page=1, aggregate=True)
        await client._pause_listing_session_expiration(http_client, replay)
        await clock.advance(3)
        replay.retain_for_page(had_cursor=True, has_next_cursor=True)
        await client._finalize_listing_session(http_client, replay)
    timer: Final = tracker._entries[(url, "sid")].timer
    assert timer is not None
    assert timer.when() == pytest.approx(30.0)
    tracker.discard((url, "sid"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("page", "remaining"), [(1, 600.0), (2, 30.0)])
async def test_late_failed_duplicate_preserves_the_returned_cursor(
    monkeypatch: pytest.MonkeyPatch, page: int, remaining: float
) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url)
    success: Final = ToolListingSession("sid", ttl_seconds=600.0, page=1)
    failed: Final = ToolListingSession("sid", ttl_seconds=600.0, page=page)
    async with httpx2.AsyncClient() as http_client:
        await client._pause_listing_session_expiration(http_client, success)
        success.retain_for_page(had_cursor=True, has_next_cursor=True)
        await client._finalize_listing_session(http_client, success)
        await client._pause_listing_session_expiration(http_client, failed)
        failed.stop_retaining_on_error(TimeoutError())
        await client._finalize_listing_session(http_client, failed)
        failed.release_retained(30.0)
    timer: Final = tracker._entries[(url, "sid")].timer
    assert timer is not None
    assert timer.when() == pytest.approx(remaining)
    tracker.discard((url, "sid"))


@pytest.mark.asyncio
@pytest.mark.parametrize("renew", [False, True])
@pytest.mark.parametrize("coordinated", [False, True])
async def test_listing_overlapping_failed_pages_release_only_their_own_timer(
    monkeypatch: pytest.MonkeyPatch, renew: bool, coordinated: bool
) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url)
    lease: Final = AsyncMock() if coordinated else None
    sessions: Final = tuple(ToolListingSession("sid", ttl_seconds=600.0, lease_coordinator=lease) for _ in range(2))
    async with httpx2.AsyncClient() as http_client:
        for session in sessions:
            await client._pause_listing_session_expiration(http_client, session)
        for index, session in enumerate(sessions):
            if renew and index == 0:
                session.retain_for_page(had_cursor=True, has_next_cursor=True)
            else:
                session.stop_retaining(preserve_reattaching=True)
            await client._finalize_listing_session(http_client, session)
    sessions[1].release_retained(30.0)
    if not renew:
        sessions[0].release_retained(30.0)
    await clock.advance(0.0)
    timer: Final = tracker._entries[(url, "sid")].timer
    assert timer is not None
    assert timer.when() == pytest.approx(600.0 if renew else 30.0)
    if lease is not None:
        assert lease.shorten_idle.await_count == (1 if renew else 2)
    tracker.discard((url, "sid"))


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_peer", [True, False])
async def test_listing_early_failure_preserves_concurrent_retry_until_its_outcome(
    monkeypatch: pytest.MonkeyPatch, cancel_peer: bool
) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url)
    first: Final = ToolListingSession("sid", ttl_seconds=600.0)
    peer: Final = ToolListingSession("sid", ttl_seconds=600.0)
    async with httpx2.AsyncClient() as http_client:
        await client._pause_listing_session_expiration(http_client, first)
        await client._pause_listing_session_expiration(http_client, peer)
        first.stop_retaining(preserve_reattaching=True)
        await client._finalize_listing_session(http_client, first)
        first.release_retained(30.0)
        peer.stop_retaining(preserve_reattaching=True)
        await client._finalize_listing_session(http_client, peer)
        if not cancel_peer:
            peer.release_retained(30.0)
    timer: Final = tracker._entries[(url, "sid")].timer
    assert timer is not None
    assert timer.when() == pytest.approx(600.0 if cancel_peer else 30.0)
    tracker.discard((url, "sid"))


@pytest.mark.asyncio
@pytest.mark.parametrize("coordinated", [False, True])
@pytest.mark.parametrize("renew", [False, True])
async def test_listing_terminal_error_after_abandonment_respects_peer_deadline(
    monkeypatch: pytest.MonkeyPatch, renew: bool, coordinated: bool
) -> None:
    clock: Final = _ControlledTimerLoop(asyncio.get_running_loop())
    tracker: Final = mcp_client_module._ToolListingSessionTracker(clock)
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: tracker)
    url: Final = "https://example.com/mcp"
    client: Final = MCPClient(server_url=url)
    lease: Final = AsyncMock() if coordinated else None
    if lease is not None:
        lease.remaining_hold_seconds.return_value = 600.0 if renew else 30.0
    first, peer = (ToolListingSession("sid", ttl_seconds=600.0, lease_coordinator=lease) for _ in range(2))
    deleted: Final[list[str]] = []

    def delete(request: httpx2.Request) -> httpx2.Response:
        deleted.append(request.method)
        return httpx2.Response(204)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(delete)) as http_client:
        await client._pause_listing_session_expiration(http_client, first)
        await client._pause_listing_session_expiration(http_client, peer)
        if renew:
            first.retain_for_page(had_cursor=True, has_next_cursor=True)
        else:
            first.stop_retaining_on_error(TimeoutError())
        await client._finalize_listing_session(http_client, first)
        if not renew:
            first.release_retained(30.0)
            await clock.advance(0.0)
            if lease is not None:
                lease.shorten_idle.assert_awaited_once()
        peer.stop_retaining_on_error(MCPError(code=-32602, message="Invalid cursor"))
        await client._finalize_listing_session(http_client, peer)
    assert not deleted
    timer: Final = tracker._entries[(url, "sid")].timer
    assert timer is not None
    assert timer.when() == pytest.approx(600.0 if renew else 30.0)
    tracker.discard((url, "sid"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_total", "accepted"), [(4, True), (1, False)])
@pytest.mark.parametrize("cleanup_stage", ["queued", "in-flight", "retried", "resumed"])
async def test_completed_cleanup_does_not_consume_unfinished_overflow_capacity(
    max_total: int, accepted: bool, cleanup_stage: str
) -> None:
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=1, max_total=max_total
    )
    owner: Final = ("caller", "server")
    cleanup_started: Final = asyncio.Event()
    finish_cleanup: Final = asyncio.Event()

    async def close() -> None:
        cleanup_started.set()
        if cleanup_stage == "in-flight":
            await finish_cleanup.wait()
        elif cleanup_stage == "retried":
            assert tracker.defer_if_absent(completed, owner, 30, close)

    completed: Final = ("server", "completed")
    if cleanup_stage == "resumed":
        assert tracker.defer_if_absent(completed, owner, 30, close, completed=True)
    else:
        assert tracker.try_retain(completed, owner, 30, close)
        tracker.release_callback(completed, completed=True)(30)
        if cleanup_stage == "queued":
            assert tracker.defer_completed((completed,))
        else:
            tracker.expire_in(completed, 0)
            await asyncio.wait_for(cleanup_started.wait(), 1)
            if cleanup_stage == "retried":
                for _ in range(10):
                    if not tracker._retrying:
                        break
                    await asyncio.sleep(0)
                assert not tracker._retrying
    assert tracker.try_retain(("server", "current"), owner, 60, close)

    continuation: Final = ("server", "continuation")
    assert tracker.defer_overflow(continuation, owner, 60, close, True) is accepted
    assert len(tracker._deferred) + len(tracker._retrying) <= max_total
    finish_cleanup.set()
    await tracker.drain_cleanups(1)
    tracker.discard(completed)
    tracker.discard(("server", "current"))
    tracker.discard(continuation)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (307, 308))
async def test_listing_expiry_probe_follows_only_same_origin_redirects(status_code: int) -> None:
    visited: Final[list[str]] = []

    def same_origin(request: httpx2.Request) -> httpx2.Response:
        visited.append(str(request.url))
        if request.url.path == "/mcp":
            return httpx2.Response(status_code, headers={"Location": "/mcp/"})
        return httpx2.Response(404)

    client: Final = MCPClient(
        server_url="https://example.com/mcp", upstream_transport=httpx2.MockTransport(same_origin)
    )
    assert await client._listing_session_gone({"mcp-session-id": "expired"})
    assert visited == ["https://example.com/mcp", "https://example.com/mcp/"]

    visited.clear()

    def cross_origin(request: httpx2.Request) -> httpx2.Response:
        visited.append(str(request.url))
        return httpx2.Response(status_code, headers={"Location": "https://other.example/mcp/"})

    cross_origin_client: Final = MCPClient(
        server_url="https://example.com/mcp", upstream_transport=httpx2.MockTransport(cross_origin)
    )
    assert not await cross_origin_client._listing_session_gone({"mcp-session-id": "expired"})
    assert visited == ["https://example.com/mcp"]


@pytest.mark.asyncio
async def test_failed_final_page_retry_preserves_completed_cleanup_state() -> None:
    tracker: Final = mcp_client_module._ToolListingSessionTracker(asyncio.get_running_loop())
    key: Final = ("server", "sid")

    async def close() -> None:
        return None

    assert tracker.try_retain(key, ("caller", "server"), 30, close)
    tracker.release_callback(key, page=2, completed=True)(30)
    tracker.release_callback(key, page=2, completed=False)(30)
    assert tracker._releases[key].completed
    assert tracker.defer_completed((key,))

    tracker.release_callback(key, page=3, completed=False)(30)
    tracker.release_callback(key, page=2, completed=True)(30)
    assert not tracker._releases[key].completed
    tracker.discard(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
async def test_global_capacity_reclaims_only_confirmed_expired_listings(expired: bool) -> None:
    tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=1, max_total=1
    )
    key: Final = ("server", "previous")
    new_key: Final = ("server", "new")
    owner: Final = ("other", "server")
    probe: Final = AsyncMock(return_value=expired)
    assert tracker.try_retain(key, ("first", "server"), 600, AsyncMock())
    tracker.release_callback(key, check_closed=probe)
    client: Final = MCPClient(server_url="https://example.com/mcp")
    try:
        assert await client._prune_closed_retained_sessions(tracker, None, owner) is expired
        probe.assert_awaited_once_with()
        assert tracker.try_retain(new_key, owner, 600, AsyncMock()) is expired
        assert tracker.is_retained_or_active(key) is not expired
    finally:
        tracker.discard(key)
        tracker.discard(new_key)


@pytest.mark.asyncio
async def test_shutdown_bounds_stalled_final_hold_release() -> None:
    tracker: Final = mcp_client_module._ToolListingSessionTracker(asyncio.get_running_loop())
    key: Final = ("server", "completed")
    cancelled: Final = asyncio.Event()

    async def stall() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    assert tracker.try_retain(key, ("caller", "server"), 600, AsyncMock())
    tracker.release_callback(key, completed=True, release_final_hold=stall)
    try:
        await tracker.drain_cleanups(1.5)
        assert cancelled.is_set()
    finally:
        tracker.discard(key)
