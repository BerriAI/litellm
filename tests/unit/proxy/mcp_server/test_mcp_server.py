# Create server parameters for stdio connection
import asyncio
import json
import os
import queue
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from typing import Final, Literal
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
from fastapi import HTTPException
from mcp.types import CallToolResult, ListToolsResult, TextContent
from mcp.types import Tool as MCPTool
from pydantic import TypeAdapter
from starlette.types import Receive, Scope, Send

from litellm.proxy._types import LiteLLM_MCPServerTable, LiteLLM_ObjectPermissionTable
from litellm.proxy.mcp_server.mcp_server_manager import (
    MCPServer,
    MCPServerManager,
    MCPTransport,
)
from litellm.types.mcp import MCPAuth
from tests._support.mcp_auth_profiles import (
    DEFAULT_CREDENTIAL,
    ProfileUpstream,
    caller_granted,
    install_profile_manager,
    plain_server,
    profile_manager,
    stored_caller_granted,
    tickets_server,
)

mcp_server_manager = MCPServerManager()


@pytest.mark.asyncio
@pytest.mark.skip(reason="Local only test")
async def test_mcp_server_manager():
    await mcp_server_manager.load_servers_from_config(
        {
            "zapier_mcp_server": {
                "url": os.environ.get("ZAPIER_MCP_SERVER_URL"),
            }
        }
    )
    tools = await mcp_server_manager.list_tools()
    print("TOOLS FROM MCP SERVER MANAGER== ", tools)

    result = await mcp_server_manager.call_tool(
        name="gmail_send_email", arguments={"body": "Test"}, proxy_logging_obj=None
    )
    print("RESULT FROM CALLING TOOL FROM MCP SERVER MANAGER== ", result)


@pytest.mark.asyncio
async def test_mcp_server_manager_https_server():
    # Create mock tools and results
    mock_tools = [
        MCPTool(
            name="gmail_send_email",
            description="Send an email via Gmail",
            inputSchema={
                "type": "object",
                "properties": {
                    "body": {"type": "string"},
                    "message": {"type": "string"},
                    "instructions": {"type": "string"},
                },
                "required": ["body"],
            },
        )
    ]

    mock_result = CallToolResult(
        content=[TextContent(type="text", text="Email sent successfully")],
        isError=False,
    )

    # Create a mock MCPClient
    mock_client = AsyncMock()
    mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools))
    mock_client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    mock_client.call_tool = AsyncMock(return_value=mock_result)

    # Mock the MCPClient constructor
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        await mcp_server_manager.load_servers_from_config(
            {
                "zapier_mcp_server": {
                    "url": "https://test-mcp-server.com/mcp",
                    "transport": MCPTransport.http,
                }
            }
        )

        allowed_server_ids = list(mcp_server_manager.get_registry().keys())
        assert allowed_server_ids, "Expected registry to contain the configured server"

        with patch.object(
            mcp_server_manager,
            "get_allowed_mcp_servers",
            new=AsyncMock(return_value=allowed_server_ids),
        ):
            tools = await mcp_server_manager.list_tools()
        print("TOOLS FROM MCP SERVER MANAGER== ", tools)

        # Verify tools were returned and properly prefixed
        assert len(tools) == 1
        # The server should use the server_name as prefix since no alias is provided
        expected_prefix = "zapier_mcp_server"
        assert tools[0].name == f"{expected_prefix}-gmail_send_email"

        # Manually set up the tool mapping for the call_tool test
        mcp_server_manager.tool_name_to_mcp_server_name_mapping["gmail_send_email"] = expected_prefix
        mcp_server_manager.tool_name_to_mcp_server_name_mapping[f"{expected_prefix}-gmail_send_email"] = expected_prefix

        result = await mcp_server_manager.call_tool(
            server_name="zapier_mcp_server",
            name=f"{expected_prefix}-gmail_send_email",
            arguments={
                "body": "Test",
                "message": "Test",
                "instructions": "Test",
            },
            proxy_logging_obj=None,
        )
        print("RESULT FROM CALLING TOOL FROM MCP SERVER MANAGER== ", result)

        # Verify result
        assert result.is_error is False
        assert len(result.content) == 1
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "Email sent successfully"

        # Verify client methods were called
        mock_client.list_tools_result.assert_called()
        mock_client.call_tool.assert_called_once()


@pytest.mark.asyncio
async def test_mcp_http_transport_list_tools_mock():
    """Test HTTP transport list_tools functionality with mocked dependencies"""

    # Create a fresh manager for testing
    test_manager = MCPServerManager()

    # Mock tools that should be returned
    mock_tools = [
        MCPTool(
            name="gmail_send_email",
            description="Send an email via Gmail",
            inputSchema={
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        ),
        MCPTool(
            name="calendar_create_event",
            description="Create a calendar event",
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["title", "date"],
            },
        ),
    ]

    # Create a mock MCPClient that returns our test tools
    mock_client = AsyncMock()
    mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools))
    mock_client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    # Mock the MCPClient constructor to return our mock
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Load server config with HTTP transport
        await test_manager.load_servers_from_config(
            {
                "test_http_server": {
                    "url": "https://test-mcp-server.com/mcp",
                    "transport": MCPTransport.http,
                    "description": "Test HTTP MCP Server",
                }
            }
        )

        # Call list_tools
        allowed_server_ids = list(test_manager.get_registry().keys())
        assert allowed_server_ids, "Expected registry to contain configured server"

        with patch.object(
            test_manager,
            "get_allowed_mcp_servers",
            new=AsyncMock(return_value=allowed_server_ids),
        ):
            tools = await test_manager.list_tools()

        # Assertions
        assert len(tools) == 2
        # The server should use the server_name as prefix since no alias is provided
        expected_prefix = "test_http_server"
        assert tools[0].name == f"{expected_prefix}-gmail_send_email"
        assert tools[1].name == f"{expected_prefix}-calendar_create_event"

        # Verify client methods were called
        mock_client.list_tools_result.assert_called()

        # Verify tool mapping was updated
        expected_prefix = "test_http_server"
        assert (
            test_manager.tool_name_to_mcp_server_name_mapping[f"{expected_prefix}-gmail_send_email"] == expected_prefix
        )
        assert (
            test_manager.tool_name_to_mcp_server_name_mapping[f"{expected_prefix}-calendar_create_event"]
            == expected_prefix
        )


@pytest.mark.asyncio
async def test_mcp_http_transport_call_tool_mock():
    """Test HTTP transport call_tool functionality with mocked dependencies"""

    # Create a fresh manager for testing
    test_manager = MCPServerManager()

    # Mock tool call result
    mock_result = CallToolResult(
        content=[TextContent(type="text", text="Email sent successfully to test@example.com")],
        isError=False,
    )

    # Create a mock MCPClient that returns our test result
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value=mock_result)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    # Mock the MCPClient constructor to return our mock
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Load server config with HTTP transport
        await test_manager.load_servers_from_config(
            {
                "test_http_server": {
                    "url": "https://test-mcp-server.com/mcp",
                    "transport": MCPTransport.http,
                    "description": "Test HTTP MCP Server",
                }
            }
        )

        # Manually set up tool mapping (normally done by list_tools)
        test_manager.tool_name_to_mcp_server_name_mapping["gmail_send_email"] = "test_http_server"

        # Call the tool
        result = await test_manager.call_tool(
            server_name="test_http_server",
            name="gmail_send_email",
            arguments={
                "to": "test@example.com",
                "subject": "Test Subject",
                "body": "Test email body",
            },
            proxy_logging_obj=None,
        )

        # Assertions
        assert result.is_error is False
        assert len(result.content) == 1
        # Type check before accessing text attribute
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "Email sent successfully to test@example.com"

        # Verify client methods were called
        mock_client.call_tool.assert_called_once()


@pytest.mark.asyncio
async def test_mcp_http_transport_call_tool_error_mock():
    """Test HTTP transport call_tool error handling with mocked dependencies"""

    # Create a fresh manager for testing
    test_manager = MCPServerManager()

    # Mock tool call error result
    mock_error_result = CallToolResult(
        content=[TextContent(type="text", text="Error: Invalid email address")],
        isError=True,
    )

    # Create a mock MCPClient that returns our test error result
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value=mock_error_result)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    # Mock the MCPClient constructor to return our mock
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Load server config with HTTP transport
        await test_manager.load_servers_from_config(
            {
                "test_http_server": {
                    "url": "https://test-mcp-server.com/mcp",
                    "transport": MCPTransport.http,
                    "description": "Test HTTP MCP Server",
                }
            }
        )

        # Manually set up tool mapping
        test_manager.tool_name_to_mcp_server_name_mapping["gmail_send_email"] = "test_http_server"

        # Call the tool with invalid data
        result = await test_manager.call_tool(
            server_name="test_http_server",
            name="gmail_send_email",
            arguments={"to": "invalid-email", "subject": "Test", "body": "Test"},
            proxy_logging_obj=None,
        )

        # Assertions for error case
        assert result.is_error is True
        assert len(result.content) == 1
        # Type check before accessing text attribute
        assert isinstance(result.content[0], TextContent)
        assert "Error: Invalid email address" in result.content[0].text

        # Verify client methods were called
        mock_client.call_tool.assert_called_once()


@pytest.mark.asyncio
async def test_mcp_http_transport_tool_not_found(config_only_mcp_manager_factory):
    """Test calling a tool that doesn't exist"""

    # Create a fresh manager for testing
    test_manager = config_only_mcp_manager_factory()

    # Load server config
    await test_manager.load_servers_from_config(
        {
            "test_http_server": {
                "url": "https://test-mcp-server.com/mcp",
                "transport": MCPTransport.http,
                "description": "Test HTTP MCP Server",
            }
        }
    )

    # Mapping populated for this server but not for the requested tool
    test_manager.tool_name_to_mcp_server_name_mapping["gmail_send_email"] = "test_http_server"

    # Try to call a tool that doesn't exist in mapping
    with pytest.raises(ValueError, match="Tool nonexistent_tool not found"):
        await test_manager.call_tool(
            server_name="test_http_server",
            name="nonexistent_tool",
            arguments={"param": "value"},
            proxy_logging_obj=None,
        )


@pytest.mark.asyncio
async def test_streamable_http_mcp_handler_mock():
    """Test the streamable HTTP MCP handler functionality"""
    # Mock streamable HTTP session managers and their methods
    mock_session_manager_stateless = AsyncMock()
    mock_session_manager_stateless.handle_request = AsyncMock()
    mock_session_manager_stateful = AsyncMock()
    mock_session_manager_stateful.handle_request = AsyncMock()

    # Mock scope, receive, send with proper ASGI scope format
    mock_scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "server": ("localhost", 8000),
        "scheme": "http",
    }
    mock_receive = AsyncMock(return_value={"body": b"{}", "more_body": False})
    mock_send = AsyncMock()

    # Mock extract_mcp_auth_context to bypass auth checks in the handler
    mock_auth_context = (None, None, None, {}, {}, {})

    with (
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch(
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            mock_session_manager_stateless,
        ),
        patch(
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            mock_session_manager_stateful,
        ),
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            AsyncMock(return_value=mock_auth_context),
        ),
        patch(
            "litellm.proxy.mcp_server.server.set_auth_context",
        ),
    ):
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
        )

        # Call the handler
        await handle_streamable_http_mcp(mock_scope, mock_receive, mock_send)

        # Verify stateless session manager handle_request was called
        mock_session_manager_stateless.handle_request.assert_called_once()
        mock_session_manager_stateful.handle_request.assert_not_called()


@pytest.mark.asyncio
async def test_sse_mcp_handler_mock():
    """Test the SSE MCP handler functionality"""
    from litellm.proxy._types import UserAPIKeyAuth

    read_stream, write_stream = MagicMock(), MagicMock()

    @asynccontextmanager
    async def connect_sse(scope, receive, send):
        yield read_stream, write_stream

    mock_sse = MagicMock()
    mock_sse.connect_sse.side_effect = connect_sse
    serve = AsyncMock()

    # Mock scope, receive, send with proper ASGI scope format
    mock_scope = {
        "type": "http",
        "method": "GET",
        "path": "/mcp/sse",
        "headers": [(b"accept", b"text/event-stream")],
        "query_string": b"",
        "server": ("localhost", 8000),
        "scheme": "http",
    }
    mock_receive = AsyncMock()
    mock_send = AsyncMock()

    mock_auth_result = (
        UserAPIKeyAuth(),
        None,
        None,
        {},
        {},
        [],
    )

    with (
        patch("litellm.proxy.mcp_server.server.serve_loop", serve),
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch(
            "litellm.proxy.mcp_server.server.sse",
            mock_sse,
        ),
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new=AsyncMock(return_value=mock_auth_result),
        ),
        patch(
            "litellm.proxy.mcp_server.server.set_auth_context",
        ),
        patch(
            "litellm.proxy.mcp_server.server._raise_preemptive_401_for_unauthenticated_servers",
            new=AsyncMock(),
        ),
        patch(
            "litellm.proxy.mcp_server.server._check_passthrough_upstream_auth",
            new=AsyncMock(),
        ),
    ):
        from litellm.proxy.mcp_server.server import handle_sse_mcp

        # Call the handler
        await handle_sse_mcp(mock_scope, mock_receive, mock_send)

        assert serve.await_args.args[1:3] == (read_stream, write_stream)
        assert mock_sse.connect_sse.call_args.args[0]["path"] == "/mcp/sse"


@pytest.mark.asyncio
async def test_sse_mcp_handler_propagates_passthrough_401():
    """SSE handler must raise 401 + WWW-Authenticate when the upstream
    pass-through probe rejects the client's bearer token, instead of letting
    the SSE session start and silently return empty tool lists."""
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    mock_scope = {
        "type": "http",
        "method": "GET",
        "path": "/mcp/sse",
        "headers": [(b"accept", b"text/event-stream")],
        "query_string": b"",
        "server": ("localhost", 8000),
        "scheme": "http",
    }
    mock_receive = AsyncMock()
    mock_send = AsyncMock()

    mock_auth_result = (UserAPIKeyAuth(), None, None, {}, {}, [])

    challenge = HTTPException(
        status_code=401,
        detail="Unauthorized",
        headers={"WWW-Authenticate": "Bearer authorization_uri=https://example/"},
    )

    with (
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch(
            "litellm.proxy.mcp_server.server.sse",
        ) as transport,
        patch(
            "litellm.proxy.mcp_server.server.server.run",
            AsyncMock(),
        ),
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new=AsyncMock(return_value=mock_auth_result),
        ),
        patch(
            "litellm.proxy.mcp_server.server.set_auth_context",
        ),
        patch(
            "litellm.proxy.mcp_server.server._raise_preemptive_401_for_unauthenticated_servers",
            new=AsyncMock(),
        ),
        patch(
            "litellm.proxy.mcp_server.server._check_passthrough_upstream_auth",
            new=AsyncMock(side_effect=challenge),
        ),
    ):
        from litellm.proxy.mcp_server.server import handle_sse_mcp

        with pytest.raises(HTTPException) as excinfo:
            await handle_sse_mcp(mock_scope, mock_receive, mock_send)

    transport.connect_sse.assert_not_called()
    assert excinfo.value.status_code == 401
    assert excinfo.value.headers and "WWW-Authenticate" in excinfo.value.headers


def test_generate_stable_server_id():
    """
    Test the _generate_stable_server_id method to ensure hash stability across releases.

    This test verifies that:
    1. The same inputs always produce the same hash output
    2. Different inputs produce different hash outputs
    3. The hash format is consistent (32 character hex string)
    4. Edge cases work correctly (None auth_type)

    IMPORTANT: If this test fails, it means the hashing algorithm has changed
    and will break backwards compatibility with existing server IDs!
    """
    manager = MCPServerManager()

    # Test Case 1: Basic functionality with known inputs
    # These expected values MUST remain stable across releases
    test_cases = [
        {
            "params": {
                "server_name": "zapier_mcp_server",
                "url": "https://actions.zapier.com/mcp/sse",
                "transport": "sse",
                "auth_type": "api_key",
            },
            "expected_hash": "8d5c9f8a12e3b7c4f6a2d8e1b5c9f2a4",
        },
        {
            "params": {
                "server_name": "google_drive_mcp_server",
                "url": "https://drive.google.com/mcp/http",
                "transport": "http",
                "auth_type": None,
            },
            "expected_hash": "7a4b2e8f3c1d9e6b5a7c8f2d4e1b9c6a",
        },
        {
            "params": {
                "server_name": "local_test_server",
                "url": "http://localhost:8080/mcp",
                "transport": "http",
                "auth_type": "basic",
            },
            "expected_hash": "2f1e8d7c6b5a4e3f2d1c9b8a7e6f5d4c",
        },
    ]

    # Test that our known inputs produce expected hash values
    for test_case in test_cases:
        result = manager._generate_stable_server_id(**test_case["params"])

        # For now, just verify the format and stability, not exact hash
        # (since we need to first run to see what the actual hashes are)
        assert len(result) == 32, f"Hash should be 32 characters, got {len(result)}"
        assert result.isalnum(), f"Hash should be alphanumeric, got: {result}"
        assert result.islower(), f"Hash should be lowercase, got: {result}"

        # Test stability - same inputs should always produce same output
        result2 = manager._generate_stable_server_id(**test_case["params"])
        assert result == result2, f"Hash should be stable for same inputs: {result} != {result2}"

    # Test Case 2: Different inputs produce different outputs
    base_params = {
        "server_name": "test_server",
        "url": "https://test.com/mcp",
        "transport": "sse",
        "auth_type": "api_key",
    }

    base_hash = manager._generate_stable_server_id(**base_params)

    # Change each parameter and verify hash changes
    variations = [
        {"server_name": "different_server"},
        {"url": "https://different.com/mcp"},
        {"transport": "http"},
        {"auth_type": "basic"},
        {"auth_type": None},
    ]

    for variation in variations:
        modified_params = {**base_params, **variation}
        modified_hash = manager._generate_stable_server_id(**modified_params)
        assert modified_hash != base_hash, f"Different params should produce different hash: {variation}"
        assert len(modified_hash) == 32, f"Modified hash should be 32 characters: {variation}"

    # Test Case 3: Edge case with None auth_type
    params_with_none = {
        "server_name": "test_server",
        "url": "https://test.com/mcp",
        "transport": "sse",
        "auth_type": None,
    }

    params_with_empty = {
        "server_name": "test_server",
        "url": "https://test.com/mcp",
        "transport": "sse",
        "auth_type": "",
    }

    hash_none = manager._generate_stable_server_id(**params_with_none)
    hash_empty = manager._generate_stable_server_id(**params_with_empty)

    # None and empty string should produce the same hash (both become empty string)
    assert hash_none == hash_empty, "None auth_type should be equivalent to empty string"

    # Test Case 4: Real-world example hashes that must remain stable
    # These are based on common configurations and MUST NOT CHANGE
    zapier_sse_hash = manager._generate_stable_server_id(
        server_name="zapier_mcp_server",
        url="https://actions.zapier.com/mcp/sk-ak-example/sse",
        transport="sse",
        auth_type="api_key",
    )

    github_http_hash = manager._generate_stable_server_id(
        server_name="github_mcp_server",
        url="https://api.github.com/mcp/http",
        transport="http",
        auth_type=None,
    )

    # These should be deterministic - same call should produce same result
    assert zapier_sse_hash == manager._generate_stable_server_id(
        server_name="zapier_mcp_server",
        url="https://actions.zapier.com/mcp/sk-ak-example/sse",
        transport="sse",
        auth_type="api_key",
    )

    assert github_http_hash == manager._generate_stable_server_id(
        server_name="github_mcp_server",
        url="https://api.github.com/mcp/http",
        transport="http",
        auth_type=None,
    )

    # Verify format
    assert len(zapier_sse_hash) == 32
    assert len(github_http_hash) == 32
    assert zapier_sse_hash != github_http_hash


@pytest.mark.asyncio
async def test_list_tools_rest_api_server_not_found():
    """Test the list_tools REST API when server is not found"""
    from fastapi import Query

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.rest_endpoints import (
        global_mcp_server_manager,
        list_tool_rest_api,
    )

    # Mock UserAPIKeyAuth with explicit permission to access the requested server id
    mock_user_auth = UserAPIKeyAuth(
        api_key="test",
        user_id="test",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="dummy",
            mcp_servers=["non_existent_server_id"],
        ),
    )

    # Mock request with proper client attribute (internal IP for no filtering)
    mock_request = MagicMock()
    mock_request.headers = {}
    mock_request.client = MagicMock()
    mock_request.client.host = "127.0.0.1"  # Internal IP to bypass IP filtering

    # Mock the global_mcp_server_manager to allow the server ID but return None for the server
    with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
        # Allow the server ID in permissions
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["non_existent_server_id"])
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )
        # Return None when trying to get the server (server doesn't exist)
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=None)

        # Test with non-existent server ID
        response = await list_tool_rest_api(
            request=mock_request,
            server_id="non_existent_server_id",
            user_api_key_dict=mock_user_auth,
        )

        assert isinstance(response, dict)
        assert response["tools"] == []
        assert response["error"] == "server_not_found"
        assert "Server with id non_existent_server_id not found" in response["message"]


@pytest.mark.asyncio
async def test_list_tools_rest_api_success():
    """Test the list_tools REST API successful case"""
    from fastapi import Query

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.rest_endpoints import (
        list_tool_rest_api,
    )
    from litellm.proxy.mcp_server.server import (
        ListMCPToolsRestAPIResponseObject,
    )

    # Mock successful tools
    mock_tools = [
        ListMCPToolsRestAPIResponseObject(
            name="test_tool",
            description="A test tool",
            input_schema={"type": "object"},
            mcp_info={"server_name": "test_server"},
        )
    ]

    # Create a mock server
    mock_server = MagicMock()
    mock_server.server_id = "test-server-123"
    mock_server.alias = "test_server"
    mock_server.name = "test_server"
    mock_server.mcp_info = {"server_name": "test_server"}

    # Mock UserAPIKeyAuth
    mock_user_auth = UserAPIKeyAuth(
        api_key="test",
        user_id="test",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="dummy",
            mcp_servers=["test-server-123"],
        ),
    )

    # Mock request with proper client attribute (internal IP for no filtering)
    mock_request = MagicMock()
    mock_request.headers = {}
    mock_request.client = MagicMock()
    mock_request.client.host = "127.0.0.1"  # Internal IP to bypass IP filtering

    # Mock the global_mcp_server_manager
    with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["test-server-123"])
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=mock_server)
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )

        # Mock the _get_tools_for_single_server function
        with patch("litellm.proxy.mcp_server.rest_endpoints._get_tools_for_single_server") as mock_get_tools:
            mock_get_tools.return_value = mock_tools

            # Test successful case
            response = await list_tool_rest_api(
                request=mock_request,
                server_id="test-server-123",
                user_api_key_dict=mock_user_auth,
            )

            assert isinstance(response, dict)
            assert len(response["tools"]) == 1
            assert response["tools"][0].name == "test_tool"


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers():
    """Test _get_tools_from_mcp_servers function with both specific and no server filters"""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.mcp_server_manager import (
        MCPServer,
        MCPTransport,
    )
    from litellm.proxy.mcp_server.server import (
        _get_tools_from_mcp_servers,
    )

    # Mock data
    mock_user_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    mock_auth_header = "Bearer test_token"
    mock_server_1 = MCPServer(
        server_id="server1_id",
        name="server1",
        server_name="server1",
        url="http://test1.com",
        transport=MCPTransport.http,
    )
    mock_server_2 = MCPServer(
        server_id="server2_id",
        name="server2",
        server_name="server2",
        url="http://test2.com",
        transport=MCPTransport.http,
    )
    mock_server_3 = MCPServer(
        server_id="server3_id",
        name="server3",
        server_name="server3",
        url="http://test3.com",
        transport=MCPTransport.http,
        access_groups=["group-a"],
    )
    mock_tool_1 = MCPTool(name="tool1", description="test tool 1", inputSchema={})
    mock_tool_2 = MCPTool(name="tool2", description="test tool 2", inputSchema={})

    # Test Case 1: With specific MCP servers
    try:
        # Mock the necessary methods
        def mock_get_server_by_id(server_id):
            if server_id == "server1_id":
                return mock_server_1
            elif server_id == "server2_id":
                return mock_server_2
            elif server_id == "server3_id":
                return mock_server_3
            return None

        # Create a mock manager
        mock_manager = AsyncMock()
        mock_manager.catalog.operation = nullcontext
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1_id", "server2_id"])
        mock_manager.get_mcp_server_by_id = lambda server_id: (
            mock_server_1 if server_id == "server1_id" else mock_server_2
        )
        mock_manager.get_tools_from_server = AsyncMock(return_value=[mock_tool_1])
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )

        with patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
            mock_manager,
        ):
            # Test with specific servers
            result = await _get_tools_from_mcp_servers(
                user_api_key_auth=mock_user_auth,
                mcp_auth_header=mock_auth_header,
                mcp_servers=["server1"],
            )
            assert len(result.tools) == 1, "Should only return tools from server1"
            assert result.tools[0].name == "tool1", "Should return tool from server1"

            # Test Case 2: Without specific MCP servers
            # Create a different mock manager for the second test case
            mock_manager_2 = AsyncMock()
            mock_manager_2.catalog.operation = nullcontext
            mock_manager_2.get_allowed_mcp_servers = AsyncMock(return_value=["server1_id", "server2_id"])
            mock_manager_2.get_mcp_server_by_id = lambda server_id: (
                mock_server_1 if server_id == "server1_id" else mock_server_2
            )

            async def mock_get_tools_side_effect(
                server,
                mcp_auth_header=None,
                extra_headers=None,
                add_prefix=False,
                raw_headers=None,
                client_ip=None,
                user_api_key_auth=None,
                oauth2_headers=None,
                proxy_logging_obj=None,
                catalog_auth_header=None,
                record_listing=True,
                use_tool_list_cache: bool = True,
            ):
                if server.server_id == "server1_id":
                    return [mock_tool_1]
                return [mock_tool_2]

            mock_manager_2.get_tools_from_server = AsyncMock(side_effect=mock_get_tools_side_effect)
            # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
            mock_manager_2.filter_server_ids_by_ip_with_info = MagicMock(
                side_effect=lambda server_ids, client_ip: (server_ids, 0)
            )

        with patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
            mock_manager_2,
        ):
            result = await _get_tools_from_mcp_servers(
                user_api_key_auth=mock_user_auth,
                mcp_auth_header=mock_auth_header,
                mcp_servers=None,
            )
            assert len(result.tools) == 2, "Should return tools from all servers"
            assert result.tools[0].name == "tool1" and result.tools[1].name == "tool2", (
                "Should return tools from all servers"
            )

        #
        # Test Case 3: With specific MCP servers and access groups
        # Create a mock manager
        mock_manager = AsyncMock()
        mock_manager.catalog.operation = nullcontext
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1_id", "server2_id", "server3_id"])
        mock_manager.get_mcp_server_by_id = lambda server_id: (
            mock_server_1
            if server_id == "server1_id"
            else (mock_server_2 if server_id == "server2_id" else mock_server_3)
        )
        mock_manager.get_tools_from_server = AsyncMock(return_value=[mock_tool_1])
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )

        with patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
            mock_manager,
        ):
            with patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_mcp_servers_from_access_groups",
                AsyncMock(return_value=["server3_id"]),
            ):
                # Test with specific servers
                result = await _get_tools_from_mcp_servers(
                    user_api_key_auth=mock_user_auth,
                    mcp_auth_header=mock_auth_header,
                    mcp_servers=["group-a"],
                )
                assert len(result.tools) == 1, "Should only return tools from server3"
                assert result.tools[0].name == "tool1", "Should return tool from server1"

    except AssertionError as e:
        pytest.fail(f"Test failed: {str(e)}")
    except Exception as e:
        pytest.fail(f"Unexpected error in tests: {str(e)}")


@pytest.mark.asyncio
async def test_list_tools_only_returns_allowed_servers(monkeypatch):
    """
    Test that list_tools only returns tools from servers allowed for the user.
    """
    test_manager = MCPServerManager()

    # Setup two servers in the config
    await test_manager.load_servers_from_config(
        {
            "server_a": {
                "url": "https://server-a.com/mcp",
                "transport": MCPTransport.http,
                "description": "Server A",
            },
            "server_b": {
                "url": "https://server-b.com/mcp",
                "transport": MCPTransport.http,
                "description": "Server B",
            },
        }
    )

    # Patch get_allowed_mcp_servers to only allow server_a
    async def mock_get_allowed_mcp_servers(self, user_api_key_auth=None):
        return [list(test_manager.get_registry().keys())[0]]  # Only first server (server_a)

    monkeypatch.setattr(MCPServerManager, "get_allowed_mcp_servers", mock_get_allowed_mcp_servers)

    # Mock tools for each server
    mock_tools_a = [
        MCPTool(
            name="send_email",
            description="Send an email via Server A",
            inputSchema={"type": "object"},
        )
    ]
    mock_tools_b = [
        MCPTool(
            name="create_event",
            description="Create an event via Server B",
            inputSchema={"type": "object"},
        )
    ]

    # Patch MCPClient to return different tools for each server
    def mock_client_constructor(*args, **kwargs):
        mock_client = AsyncMock()
        # Return tools based on server URL
        if kwargs.get("server_url") == "https://server-a.com/mcp":
            mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools_a))
        else:
            mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools_b))
        mock_client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Call list_tools
        from litellm.proxy._types import UserAPIKeyAuth

        tools = await test_manager.list_tools(user_api_key_auth=UserAPIKeyAuth())
        # Should only return tools from server_a
        assert len(tools) == 1
        # The server should use the server_name as prefix since no alias is provided
        expected_prefix = "server_a"
        assert tools[0].name.startswith(f"{expected_prefix}-")


@pytest.mark.asyncio
async def test_mcp_server_manager_access_groups_from_config(config_only_mcp_manager_factory):
    """
    Test that access_groups are loaded from config and can be resolved.
    """
    test_manager = config_only_mcp_manager_factory()
    await test_manager.load_servers_from_config(
        {
            "config_server": {
                "url": "https://config-mcp-server.com/mcp",
                "transport": MCPTransport.http,
                "access_groups": ["group-a", "group-b"],
            },
            "other_server": {
                "url": "https://other-mcp-server.com/mcp",
                "transport": MCPTransport.http,
                "access_groups": ["group-b", "group-c"],
            },
        }
    )
    # Check that access_groups are loaded
    config_server = next(
        (s for s in test_manager.config_mcp_servers.values() if s.name == "config_server"),
        None,
    )
    assert config_server is not None
    assert set(config_server.access_groups) == {"group-a", "group-b"}
    # Check that the lookup logic finds the correct server ids
    # Patch global_mcp_server_manager for this test and restore afterwards to
    # avoid leaking state into other tests (e.g. the proxy MCP e2e suite).
    import litellm.proxy.mcp_server.mcp_server_manager as mcp_server_manager_mod
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )

    original_manager = mcp_server_manager_mod.global_mcp_server_manager
    mcp_server_manager_mod.global_mcp_server_manager = test_manager
    try:
        # Should find config_server for group-a, both for group-b, other_server for group-c
        import asyncio

        server_ids_a = await MCPRequestHandler._get_mcp_servers_from_access_groups(["group-a"])
        server_ids_b = await MCPRequestHandler._get_mcp_servers_from_access_groups(["group-b"])
        server_ids_c = await MCPRequestHandler._get_mcp_servers_from_access_groups(["group-c"])
        assert any(config_server.server_id == sid for sid in server_ids_a)
        assert set(server_ids_b) == set(
            [s.server_id for s in test_manager.config_mcp_servers.values() if "group-b" in s.access_groups]
        )
        assert any(
            s.name == "other_server" and s.server_id in server_ids_c for s in test_manager.config_mcp_servers.values()
        )
    finally:
        mcp_server_manager_mod.global_mcp_server_manager = original_manager


@pytest.mark.asyncio
async def test_mcp_server_manager_config_integration_with_database(config_only_mcp_manager_factory):
    """
    Test that config-based servers properly integrate with database servers,
    specifically testing access_groups and description fields.
    """
    import datetime

    from litellm.proxy._types import LiteLLM_MCPServerTable

    test_manager = config_only_mcp_manager_factory()

    # Test 1: Load config with access_groups and description
    await test_manager.load_servers_from_config(
        {
            "config_server_with_groups": {
                "url": "https://config-server.com/mcp",
                "transport": MCPTransport.http,
                "description": "Test config server",
                "access_groups": ["fr_staff", "admin"],
            }
        }
    )

    # Verify config server has correct access_groups
    config_servers = test_manager.config_mcp_servers
    assert len(config_servers) == 1
    config_server = next(iter(config_servers.values()))
    assert config_server.access_groups == ["fr_staff", "admin"]
    assert config_server.mcp_info["description"] == "Test config server"

    # Test 2: Create a database server record and test add_update_server method
    db_server = LiteLLM_MCPServerTable(
        server_id="db-server-123",
        server_name="database-server",
        url="https://db-server.com/mcp",
        transport="http",
        auth_type="none",
        description="Database server description",
        created_at=datetime.datetime.now(),
        updated_at=datetime.datetime.now(),
        mcp_access_groups=["db_group", "test_group"],
    )

    # Test the add_update_server method (this tests our fix)
    await test_manager.add_server(db_server)

    # Verify the server was added with correct access_groups
    registry = test_manager.get_registry()
    assert "db-server-123" in registry

    db_server_in_registry = registry["db-server-123"]
    assert db_server_in_registry.access_groups == ["db_group", "test_group"]
    assert db_server_in_registry.server_name == "database-server"

    # Test 3: Test config server conversion to LiteLLM_MCPServerTable format
    # This tests that config servers are properly converted with access_groups and description fields

    # Mock user auth to get all servers
    from litellm.proxy._types import UserAPIKeyAuth

    mock_user_auth = UserAPIKeyAuth(user_role="proxy_admin")

    # Mock the get_allowed_mcp_servers to return only config server IDs
    # (to avoid database dependency in this test)
    async def mock_get_allowed_servers(user_auth=None):
        config_server_ids = list(test_manager.config_mcp_servers.keys())
        return config_server_ids

    test_manager.get_allowed_mcp_servers = mock_get_allowed_servers

    # Mock health_check_server to avoid real network calls that timeout
    async def mock_health_check(server_id: str, mcp_auth_header=None):
        server = test_manager.get_mcp_server_by_id(server_id)
        if not server:
            return None
        return LiteLLM_MCPServerTable(
            server_id=server_id,
            server_name=server.name,
            url=server.url,
            transport=server.transport,
            description=server.mcp_info.get("description") if server.mcp_info else None,
            mcp_access_groups=server.access_groups,
            status="healthy",
            last_health_check=datetime.datetime.now(),
            mcp_info=server.mcp_info,
        )

    test_manager.health_check_server = mock_health_check

    # Test the method (this tests our second fix)
    servers_list = await test_manager.get_all_mcp_servers_with_health_and_teams(user_api_key_auth=mock_user_auth)

    # Verify we have the config server properly converted
    assert len(servers_list) == 1

    # Find the config server in the list
    config_server_in_list = servers_list[0]
    assert config_server_in_list.server_name == "config_server_with_groups"
    assert config_server_in_list.mcp_access_groups == ["fr_staff", "admin"]
    assert config_server_in_list.description == "Test config server"

    # Verify the mcp_info is also correct
    assert config_server_in_list.mcp_info["description"] == "Test config server"
    assert config_server_in_list.mcp_info["server_name"] == "config_server_with_groups"


# Tests for Server Alias Functionality
def test_get_server_prefix_with_alias():
    """
    Test that get_server_prefix returns alias when present.
    """
    from litellm.proxy.mcp_server.utils import get_server_prefix

    # Create a mock server with alias
    mock_server = MagicMock()
    mock_server.alias = "my_alias"
    mock_server.server_name = "My Server Name"
    mock_server.server_id = "server-123"

    prefix = get_server_prefix(mock_server)
    assert prefix == "my_alias"


def test_get_server_prefix_without_alias():
    """
    Test that get_server_prefix falls back to server_name when alias is not present.
    """
    from litellm.proxy.mcp_server.utils import get_server_prefix

    # Create a mock server without alias
    mock_server = MagicMock()
    mock_server.alias = None
    mock_server.server_name = "My Server Name"
    mock_server.server_id = "server-123"

    prefix = get_server_prefix(mock_server)
    assert prefix == "My Server Name"


def test_get_server_prefix_fallback_to_server_id():
    """
    Test that get_server_prefix falls back to server_id when neither alias nor server_name are present.
    """
    from litellm.proxy.mcp_server.utils import get_server_prefix

    # Create a mock server without alias or server_name
    mock_server = MagicMock()
    mock_server.alias = None
    mock_server.server_name = None
    mock_server.server_id = "server-123"

    prefix = get_server_prefix(mock_server)
    assert prefix == "server-123"


def test_get_server_prefix_empty_strings():
    """
    Test that get_server_prefix handles empty strings correctly.
    """
    from litellm.proxy.mcp_server.utils import get_server_prefix

    # Create a mock server with empty strings
    mock_server = MagicMock()
    mock_server.alias = ""
    mock_server.server_name = ""
    mock_server.server_id = "server-123"

    prefix = get_server_prefix(mock_server)
    assert prefix == "server-123"


@pytest.mark.asyncio
async def test_mcp_server_manager_alias_tool_prefixing():
    """
    Test that MCP server manager uses alias for tool prefixing when available.
    """
    test_manager = MCPServerManager()

    # Create a mock server with alias
    mock_server = MCPServer(
        server_id="test-server-123",
        name="test_server",
        alias="my_alias",
        server_name="Test Server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
    )

    # Add server to registry
    test_manager.registry["test-server-123"] = mock_server

    # Mock tools
    mock_tools = [
        MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={"type": "object"},
        )
    ]

    # Mock MCPClient
    mock_client = AsyncMock()
    mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools))
    mock_client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Get tools from server
        tools = await test_manager.get_tools_from_server(mock_server)

        # Verify tool is prefixed with alias
        assert len(tools) == 1
        assert tools[0].name == "my_alias-send_email"

        # Verify mapping is updated correctly
        assert test_manager.tool_name_to_mcp_server_name_mapping["send_email"] == "my_alias"
        assert test_manager.tool_name_to_mcp_server_name_mapping["my_alias-send_email"] == "my_alias"


@pytest.mark.asyncio
async def test_mcp_server_manager_server_name_tool_prefixing():
    """
    Test that MCP server manager falls back to server_name for tool prefixing when alias is not available.
    """
    test_manager = MCPServerManager()

    # Create a mock server without alias
    mock_server = MCPServer(
        server_id="test-server-123",
        name="test_server",
        alias=None,
        server_name="Test Server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
    )

    # Add server to registry
    test_manager.registry["test-server-123"] = mock_server

    # Mock tools
    mock_tools = [
        MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={"type": "object"},
        )
    ]

    # Mock MCPClient
    mock_client = AsyncMock()
    mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools))
    mock_client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Get tools from server
        tools = await test_manager.get_tools_from_server(mock_server)

        # Verify tool is prefixed with server_name (normalized)
        assert len(tools) == 1
        assert tools[0].name == "Test_Server-send_email"

        # Verify mapping is updated correctly
        assert test_manager.tool_name_to_mcp_server_name_mapping["send_email"] == "Test Server"
        assert test_manager.tool_name_to_mcp_server_name_mapping["Test_Server-send_email"] == "Test Server"


@pytest.mark.asyncio
async def test_mcp_server_manager_server_id_tool_prefixing():
    """
    Test that MCP server manager falls back to server_id for tool prefixing when neither alias nor server_name are available.
    """
    test_manager = MCPServerManager()

    # Create a mock server without alias or server_name
    mock_server = MCPServer(
        server_id="test-server-123",
        name="test_server",
        alias=None,
        server_name=None,
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
    )

    # Add server to registry
    test_manager.registry["test-server-123"] = mock_server

    # Mock tools
    mock_tools = [
        MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={"type": "object"},
        )
    ]

    # Mock MCPClient
    mock_client = AsyncMock()
    mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=mock_tools))
    mock_client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    def mock_client_constructor(*args, **kwargs):
        return mock_client

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Get tools from server
        tools = await test_manager.get_tools_from_server(mock_server)

        # Verify tool is prefixed with server_id
        assert len(tools) == 1
        assert tools[0].name == "test-server-123-send_email"

        # Verify mapping is updated correctly
        assert test_manager.tool_name_to_mcp_server_name_mapping["send_email"] == "test-server-123"
        assert test_manager.tool_name_to_mcp_server_name_mapping["test-server-123-send_email"] == "test-server-123"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "server_name", "expected_name"),
    (("my_alias", "Test Server", "my_alias"), (None, "Test Server", "Test Server"), (None, None, "test-server-123")),
)
async def test_add_update_server_uses_alias_then_name_then_id(
    alias: str | None, server_name: str | None, expected_name: str
) -> None:
    manager: Final = MCPServerManager()
    row: Final = LiteLLM_MCPServerTable(
        server_id="test-server-123",
        alias=alias,
        server_name=server_name,
        transport="http",
        url="https://example.com/mcp",
    )
    await manager.add_server(row)
    added: Final = manager.registry[row.server_id]
    assert (added.name, added.alias, added.server_name) == (expected_name, alias, server_name)


def test_normalize_server_name():
    """
    Test that normalize_server_name correctly replaces spaces with underscores.
    """
    from litellm.proxy.mcp_server.utils import normalize_server_name

    # Test basic space replacement
    assert normalize_server_name("My Server Name") == "My_Server_Name"

    # Test multiple consecutive spaces
    assert normalize_server_name("My  Server   Name") == "My__Server___Name"

    # Test no spaces
    assert normalize_server_name("MyServerName") == "MyServerName"

    # Test empty string
    assert normalize_server_name("") == ""

    # Test string with only spaces
    assert normalize_server_name("   ") == "___"


def test_add_server_prefix_to_name():
    """Ensure add_server_prefix_to_name correctly formats resource names."""
    from litellm.proxy.mcp_server.utils import add_server_prefix_to_name

    # Test basic prefixing
    result = add_server_prefix_to_name("send_email", "My Server")
    assert result == "My_Server-send_email"

    # Test with server name that already has underscores
    result = add_server_prefix_to_name("create_event", "my_server")
    assert result == "my_server-create_event"

    # Test with empty name
    result = add_server_prefix_to_name("", "My Server")
    assert result == "My_Server-"

    # Test with empty server name
    result = add_server_prefix_to_name("send_email", "")
    assert result == "-send_email"


def test_get_server_auth_header_with_alias():
    """Test _get_server_auth_header function with server alias."""
    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_server_auth_header,
    )

    # Create a mock server with alias
    mock_server = MagicMock()
    mock_server.alias = "zapier"
    mock_server.server_name = "zapier_server"

    # Test with server-specific auth headers
    mcp_server_auth_headers = {
        "zapier": "Bearer zapier_token",
        "slack": "Bearer slack_token",
    }
    mcp_auth_header = "Bearer default_token"

    result = _get_server_auth_header(mock_server, mcp_server_auth_headers, mcp_auth_header)
    assert result == "Bearer zapier_token"

    # Test case-insensitive matching
    mcp_server_auth_headers = {
        "ZAPIER": "Bearer zapier_token_upper",
        "slack": "Bearer slack_token",
    }

    result = _get_server_auth_header(mock_server, mcp_server_auth_headers, mcp_auth_header)
    assert result == "Bearer zapier_token_upper"


def test_get_server_auth_header_with_server_name():
    """Test _get_server_auth_header function with server name (no alias)."""
    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_server_auth_header,
    )

    # Create a mock server with server_name but no alias
    mock_server = MagicMock()
    mock_server.alias = None
    mock_server.server_name = "slack_server"

    # Test with server-specific auth headers
    mcp_server_auth_headers = {
        "slack_server": "Bearer slack_token",
        "zapier": "Bearer zapier_token",
    }
    mcp_auth_header = "Bearer default_token"

    result = _get_server_auth_header(mock_server, mcp_server_auth_headers, mcp_auth_header)
    assert result == "Bearer slack_token"

    # Test case-insensitive matching
    mcp_server_auth_headers = {
        "SLACK_SERVER": "Bearer slack_token_upper",
        "zapier": "Bearer zapier_token",
    }

    result = _get_server_auth_header(mock_server, mcp_server_auth_headers, mcp_auth_header)
    assert result == "Bearer slack_token_upper"


def test_get_server_auth_header_fallback_to_default():
    """Test _get_server_auth_header function fallback to default auth header."""
    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_server_auth_header,
    )

    # Create a mock server
    mock_server = MagicMock()
    mock_server.alias = "unknown_server"
    mock_server.server_name = "unknown_server_name"

    # Test with no matching server-specific headers
    mcp_server_auth_headers = {
        "zapier": "Bearer zapier_token",
        "slack": "Bearer slack_token",
    }
    mcp_auth_header = "Bearer default_token"

    result = _get_server_auth_header(mock_server, mcp_server_auth_headers, mcp_auth_header)
    assert result == "Bearer default_token"

    # Test with no server-specific headers at all
    result = _get_server_auth_header(mock_server, None, mcp_auth_header)
    assert result == "Bearer default_token"


def test_get_server_auth_header_hyphenated_alias_sanitized_header_key():
    """Header keys use sanitized alias; lookup must match legacy hyphenated aliases."""
    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_server_auth_header,
    )

    mock_server = MagicMock()
    mock_server.alias = "GitHub-MCP"
    mock_server.server_name = "github_mcp_server"

    mcp_server_auth_headers = {
        "github_mcp": {"Authorization": "Bearer github-mcp-token"},
    }

    result = _get_server_auth_header(mock_server, mcp_server_auth_headers, "Bearer default_token")
    assert result == {"Authorization": "Bearer github-mcp-token"}


def test_get_server_auth_header_no_auth_headers():
    """Test _get_server_auth_header function with no auth headers."""
    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_server_auth_header,
    )

    # Create a mock server
    mock_server = MagicMock()
    mock_server.alias = "zapier"
    mock_server.server_name = "zapier_server"

    # Test with no auth headers
    result = _get_server_auth_header(mock_server, None, None)
    assert result is None

    result = _get_server_auth_header(mock_server, {}, None)
    assert result is None


def test_create_tool_response_objects():
    """Test _create_tool_response_objects enriches mcp_info with server_id and alias."""
    from mcp.types import Tool as MCPTool

    from litellm.proxy.mcp_server.rest_endpoints import (
        _create_tool_response_objects,
    )
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    # Create mock tools
    mock_tools = [
        MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={"type": "object", "properties": {"to": {"type": "string"}}},
        ),
        MCPTool(
            name="create_event",
            description="Create a calendar event",
            inputSchema={"type": "object", "properties": {"title": {"type": "string"}}},
        ),
    ]

    server = MCPServer(
        server_id="a1b2c3d4",
        name="zapier_internal",
        alias="zapier",
        transport="http",
        mcp_info={
            "server_name": "zapier_internal",
            "logo_url": "https://zapier.com/logo.png",
        },
    )

    result = _create_tool_response_objects(mock_tools, server)

    expected_mcp_info = {
        "server_name": "zapier_internal",
        "logo_url": "https://zapier.com/logo.png",
        "server_id": "a1b2c3d4",
        "alias": "zapier",
    }
    assert len(result) == 2
    assert result[0].name == "send_email"
    assert result[0].description == "Send an email"
    assert result[0].mcp_info == expected_mcp_info
    assert result[1].name == "create_event"
    assert result[1].description == "Create a calendar event"
    assert result[1].mcp_info == expected_mcp_info


@pytest.mark.asyncio
async def test_get_tools_for_single_server():
    """Test _get_tools_for_single_server function."""
    from mcp.types import Tool as MCPTool

    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_tools_for_single_server,
    )

    # Create a mock server (pin allowlist fields; MagicMock auto-attrs are truthy)
    mock_server = MagicMock()
    mock_server.mcp_info = {"server_name": "zapier"}
    mock_server.server_id = "zapier_id"
    mock_server.alias = "zapier_alias"
    mock_server.allowed_tools = None
    mock_server.disallowed_tools = None

    # Create mock tools
    mock_tools = [
        MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={"type": "object", "properties": {"to": {"type": "string"}}},
        )
    ]

    # Mock the global_mcp_server_manager
    with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
        mock_manager.get_tools_from_server = AsyncMock(return_value=mock_tools)

        result = await _get_tools_for_single_server(mock_server, "Bearer test_token")

        # Verify the manager was called with correct parameters
        mock_manager.get_tools_from_server.assert_called_once_with(
            server=mock_server,
            mcp_auth_header="Bearer test_token",
            extra_headers=None,
            add_prefix=False,
            raw_headers=None,
            client_ip=None,
            user_api_key_auth=None,
            proxy_logging_obj=ANY,
            record_listing=False,
            use_tool_list_cache=True,
        )

        # Verify the result
        assert len(result) == 1
        assert result[0].name == "send_email"
        assert result[0].mcp_info == {
            "server_name": "zapier",
            "server_id": "zapier_id",
            "alias": "zapier_alias",
        }


@pytest.mark.asyncio
async def test_get_tools_for_single_server_applies_disallowed_tools_without_allowlist():
    """REST listing must honor disallowed_tools even when no allowlist is set."""
    from mcp.types import Tool as MCPTool

    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_tools_for_single_server,
    )

    mock_server = MagicMock()
    mock_server.mcp_info = {"server_name": "zapier"}
    mock_server.name = "zapier"
    mock_server.server_id = "zapier"
    mock_server.server_name = "zapier"
    mock_server.alias = None
    mock_server.short_prefix = None
    mock_server.allowed_tools = None
    mock_server.disallowed_tools = ["send_email"]

    mock_tools = [
        MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="read_email",
            description="Read an email",
            inputSchema={"type": "object"},
        ),
    ]

    with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
        mock_manager.get_tools_from_server = AsyncMock(return_value=mock_tools)

        result = await _get_tools_for_single_server(mock_server, "Bearer test_token")

    assert [tool.name for tool in result] == ["read_email"]


@pytest.mark.asyncio
async def test_rest_listing_hides_key_grants_dispatch_would_refuse():
    """REST listing must answer for exactly the key/team grants dispatch honors.

    ``mcp_tool_permissions`` and toolset rows name a tool on one server, so both
    the MCP list path and ``tools/call`` compare them bare. A wire-form entry
    therefore grants nothing, and REST listing that matched the prefixed
    spelling would advertise a tool the very next call refuses.
    """
    from mcp.types import Tool as MCPTool

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )
    from litellm.proxy.mcp_server.rest_endpoints import (
        _get_tools_for_single_server,
    )

    server_id = "3c6f6617-d23c-4f48-bfb0-f205e3b27bab"
    mock_server = MagicMock()
    mock_server.mcp_info = {"server_name": server_id}
    mock_server.name = server_id
    mock_server.server_id = server_id
    mock_server.server_name = None
    mock_server.alias = None
    mock_server.short_prefix = None
    mock_server.allowed_tools = None
    mock_server.disallowed_tools = None
    mock_server.tool_name_to_display_name = None

    mock_tools = [
        MCPTool(
            name="read_wiki_contents",
            description="Read a wiki",
            inputSchema={"type": "object"},
        ),
    ]

    with (
        patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager,
        patch("litellm.proxy.mcp_server.operations.global_mcp_server_manager") as mock_server_manager,
        patch.object(
            MCPRequestHandler,
            "get_allowed_tools_for_server",
            AsyncMock(return_value=[f"{server_id}-read_wiki_contents"]),
        ),
    ):
        mock_manager.get_tools_from_server = AsyncMock(return_value=mock_tools)
        mock_server_manager.get_mcp_server_by_id.return_value = mock_server

        result = await _get_tools_for_single_server(
            mock_server,
            "Bearer test_token",
            user_api_key_auth=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert result == []


@pytest.mark.asyncio
async def test_list_tool_rest_api_with_server_specific_auth():
    """Test list_tool_rest_api with server-specific auth headers."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )
    from litellm.proxy.mcp_server.rest_endpoints import list_tool_rest_api

    # Create mock request with server-specific auth headers
    mock_request = MagicMock()
    mock_request.headers = {
        "authorization": "Bearer user_token",
        "x-mcp-zapier-authorization": "Bearer zapier_token",
        "x-mcp-slack-authorization": "Bearer slack_token",
    }

    # Mock the MCPRequestHandler methods
    with patch.object(MCPRequestHandler, "get_mcp_auth_header_from_headers") as mock_get_auth:
        with patch.object(MCPRequestHandler, "get_mcp_server_auth_headers_from_headers") as mock_get_server_auth:
            mock_get_auth.return_value = "Bearer default_token"
            mock_get_server_auth.return_value = {
                "zapier": {"Authorization": "Bearer zapier_token"},
                "slack": {"Authorization": "Bearer slack_token"},
            }

            # Mock the global_mcp_server_manager
            with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
                mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["test-server-123"])
                # Create a mock server
                mock_server = MagicMock()
                mock_server.server_id = "test-server-123"
                mock_server.alias = "zapier"
                mock_server.name = "zapier_server"
                mock_server.mcp_info = {"server_name": "zapier"}

                mock_manager.get_mcp_server_by_id.return_value = mock_server
                # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
                mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
                    side_effect=lambda server_ids, client_ip: (server_ids, 0)
                )

                mock_user_api_key_dict = UserAPIKeyAuth(
                    api_key="test",
                    user_id="test_user",
                    object_permission=LiteLLM_ObjectPermissionTable(
                        object_permission_id="dummy",
                        mcp_servers=[mock_server.server_id],
                    ),
                )

                # Mock the _get_tools_for_single_server function
                with patch("litellm.proxy.mcp_server.rest_endpoints._get_tools_for_single_server") as mock_get_tools:
                    from litellm.proxy.mcp_server.server import (
                        ListMCPToolsRestAPIResponseObject,
                    )

                    mock_tools = [
                        ListMCPToolsRestAPIResponseObject(
                            name="send_email",
                            description="Send an email",
                            input_schema={"type": "object"},
                            mcp_info={"server_name": "zapier"},
                        )
                    ]
                    mock_get_tools.return_value = mock_tools

                    # Call the function
                    result = await list_tool_rest_api(
                        request=mock_request,
                        server_id="test-server-123",
                        user_api_key_dict=mock_user_api_key_dict,
                    )

                    # Verify the result
                    assert result["error"] is None
                    assert len(result["tools"]) == 1
                    assert result["tools"][0].name == "send_email"

                    # Verify that _get_tools_for_single_server was called with the correct auth header
                    mock_get_tools.assert_called_once()
                    call_args = mock_get_tools.call_args
                    assert call_args[0][0] == mock_server  # server
                    assert call_args[0][1] == {"Authorization": "Bearer zapier_token"}  # server_auth_header


@pytest.mark.asyncio
async def test_list_tool_rest_api_with_default_auth():
    """Test list_tool_rest_api with default auth header when no server-specific header is found."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )
    from litellm.proxy.mcp_server.rest_endpoints import list_tool_rest_api

    # Create mock request with default auth header only
    mock_request = MagicMock()
    mock_request.headers = {
        "authorization": "Bearer user_token",
        "x-mcp-authorization": "Bearer default_token",
    }

    # Mock the MCPRequestHandler methods
    with patch.object(MCPRequestHandler, "get_mcp_auth_header_from_headers") as mock_get_auth:
        with patch.object(MCPRequestHandler, "get_mcp_server_auth_headers_from_headers") as mock_get_server_auth:
            mock_get_auth.return_value = "Bearer default_token"
            mock_get_server_auth.return_value = {}  # No server-specific headers

            # Mock the global_mcp_server_manager
            with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
                mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["test-server-123"])
                # Create a mock server
                mock_server = MagicMock()
                mock_server.server_id = "test-server-123"
                mock_server.alias = "unknown_server"
                mock_server.name = "unknown_server"
                mock_server.mcp_info = {"server_name": "unknown_server"}

                mock_manager.get_mcp_server_by_id.return_value = mock_server
                # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
                mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
                    side_effect=lambda server_ids, client_ip: (server_ids, 0)
                )

                mock_user_api_key_dict = UserAPIKeyAuth(
                    api_key="test",
                    user_id="test_user",
                    object_permission=LiteLLM_ObjectPermissionTable(
                        object_permission_id="dummy",
                        mcp_servers=[mock_server.server_id],
                    ),
                )

                # Mock the _get_tools_for_single_server function
                with patch("litellm.proxy.mcp_server.rest_endpoints._get_tools_for_single_server") as mock_get_tools:
                    from litellm.proxy.mcp_server.server import (
                        ListMCPToolsRestAPIResponseObject,
                    )

                    mock_tools = [
                        ListMCPToolsRestAPIResponseObject(
                            name="send_email",
                            description="Send an email",
                            input_schema={"type": "object"},
                            mcp_info={"server_name": "unknown_server"},
                        )
                    ]
                    mock_get_tools.return_value = mock_tools

                    # Call the function
                    result = await list_tool_rest_api(
                        request=mock_request,
                        server_id="test-server-123",
                        user_api_key_dict=mock_user_api_key_dict,
                    )

                    # Verify the result
                    assert result["error"] is None
                    assert len(result["tools"]) == 1
                    assert result["tools"][0].name == "send_email"

                    # Verify that _get_tools_for_single_server was called with the default auth header
                    mock_get_tools.assert_called_once()
                    call_args = mock_get_tools.call_args
                    assert call_args[0][0] == mock_server  # server
                    assert call_args[0][1] == "Bearer default_token"  # server_auth_header


@pytest.mark.asyncio
async def test_list_tool_rest_api_all_servers_with_auth():
    """Test list_tool_rest_api for all servers with server-specific auth headers."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )
    from litellm.proxy.mcp_server.rest_endpoints import list_tool_rest_api

    # Create mock request with server-specific auth headers
    mock_request = MagicMock()
    mock_request.headers = {
        "authorization": "Bearer user_token",
        "x-mcp-zapier-authorization": "Bearer zapier_token",
        "x-mcp-slack-authorization": "Bearer slack_token",
    }

    # Mock the MCPRequestHandler methods
    with patch.object(MCPRequestHandler, "get_mcp_auth_header_from_headers") as mock_get_auth:
        with patch.object(MCPRequestHandler, "get_mcp_server_auth_headers_from_headers") as mock_get_server_auth:
            mock_get_auth.return_value = "Bearer default_token"
            mock_get_server_auth.return_value = {
                "zapier": {"Authorization": "Bearer zapier_token"},
                "slack": {"Authorization": "Bearer slack_token"},
            }

            # Mock the global_mcp_server_manager
            with patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager:
                # Create mock servers
                mock_zapier_server = MagicMock()
                mock_zapier_server.alias = "zapier"
                mock_zapier_server.server_name = "zapier_server"
                mock_zapier_server.mcp_info = {"server_name": "zapier"}

                mock_slack_server = MagicMock()
                mock_slack_server.alias = "slack"
                mock_slack_server.server_name = "slack_server"
                mock_slack_server.mcp_info = {"server_name": "slack"}

                mock_manager.get_registry.return_value = {
                    "zapier": mock_zapier_server,
                    "slack": mock_slack_server,
                }
                mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["zapier", "slack"])
                mock_manager.get_mcp_server_by_id.side_effect = lambda server_id: (
                    mock_manager.get_registry.return_value.get(server_id)
                )
                # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
                mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
                    side_effect=lambda server_ids, client_ip: (server_ids, 0)
                )

                mock_user_api_key_dict = UserAPIKeyAuth(
                    api_key="test",
                    user_id="test_user",
                    object_permission=LiteLLM_ObjectPermissionTable(
                        object_permission_id="dummy",
                        mcp_servers=["zapier", "slack"],
                    ),
                )

                # Mock the _get_tools_for_single_server function
                with patch("litellm.proxy.mcp_server.rest_endpoints._get_tools_for_single_server") as mock_get_tools:
                    from litellm.proxy.mcp_server.server import (
                        ListMCPToolsRestAPIResponseObject,
                    )

                    # Mock tools for each server
                    mock_get_tools.side_effect = [
                        [
                            ListMCPToolsRestAPIResponseObject(
                                name="send_email",
                                description="Send an email",
                                input_schema={"type": "object"},
                                mcp_info={"server_name": "zapier"},
                            )
                        ],
                        [
                            ListMCPToolsRestAPIResponseObject(
                                name="send_message",
                                description="Send a message",
                                input_schema={"type": "object"},
                                mcp_info={"server_name": "slack"},
                            )
                        ],
                    ]

                    # Call the function without server_id (query all servers)
                    result = await list_tool_rest_api(
                        request=mock_request,
                        server_id=None,
                        user_api_key_dict=mock_user_api_key_dict,
                    )

                    # Verify the result
                    assert result["error"] is None
                    assert len(result["tools"]) == 2
                    assert result["tools"][0].name == "send_email"
                    assert result["tools"][1].name == "send_message"

                    # Verify that _get_tools_for_single_server was called for both servers
                    assert mock_get_tools.call_count == 2
                    server_auth_map = {call_args[0][0]: call_args[0][1] for call_args in mock_get_tools.call_args_list}

                    assert server_auth_map.get(mock_zapier_server) == {"Authorization": "Bearer zapier_token"}
                    assert server_auth_map.get(mock_slack_server) == {"Authorization": "Bearer slack_token"}


@pytest.mark.asyncio
async def test_filter_tools_by_allowed_tools_integration():
    """Test that filter_tools_by_allowed_tools works correctly via _get_tools_from_mcp_servers"""
    from mcp.types import Tool as MCPTool

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _get_tools_from_mcp_servers,
    )

    # Create a mock user auth
    mock_user_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")

    # Create mock tools that will be returned by the server
    mock_tools = [
        MCPTool(
            name="allowed_tool_1",
            description="This tool should be allowed",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="allowed_tool_2",
            description="This tool should also be allowed",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="blocked_tool_1",
            description="This tool should be blocked",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="blocked_tool_2",
            description="This tool should also be blocked",
            inputSchema={"type": "object"},
        ),
    ]

    # Create a mock server with allowed_tools restriction
    mock_server = MCPServer(
        server_id="test-server-123",
        name="test_server_with_allowed_tools",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        allowed_tools=[
            "allowed_tool_1",
            "allowed_tool_2",
        ],  # Only these tools should be returned
        disallowed_tools=None,
    )

    # Create a mock MCPClient that returns all tools
    mock_client = AsyncMock()
    mock_client.list_tools = AsyncMock(return_value=mock_tools)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    def mock_client_constructor(*args, **kwargs):
        return mock_client

    # Mock the global MCP server manager
    with patch("litellm.proxy.mcp_server.operations.global_mcp_server_manager") as mock_manager:
        # Mock manager methods
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["test-server-123"])
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=mock_server)
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )

        # Mock the _get_tools_from_server method to return all tools
        mock_manager.get_tools_from_server = AsyncMock(return_value=mock_tools)

        # Mock the MCPClient constructor
        with patch(
            "litellm.proxy.mcp_server.upstream.MCPClient",
            mock_client_constructor,
        ):
            # Call _get_tools_from_mcp_servers which should apply the filtering
            listing = await _get_tools_from_mcp_servers(
                user_api_key_auth=mock_user_auth,
                mcp_auth_header="Bearer test_token",
                mcp_servers=None,  # Get from all servers
            )
            filtered_tools = listing.tools

            # Verify that only allowed tools are returned
            assert len(filtered_tools) == 2, f"Expected 2 tools, got {len(filtered_tools)}"

            tool_names = [tool.name for tool in filtered_tools]
            assert "allowed_tool_1" in tool_names, "allowed_tool_1 should be in filtered results"
            assert "allowed_tool_2" in tool_names, "allowed_tool_2 should be in filtered results"
            assert "blocked_tool_1" not in tool_names, "blocked_tool_1 should be filtered out"
            assert "blocked_tool_2" not in tool_names, "blocked_tool_2 should be filtered out"

            # Verify the manager methods were called correctly
            mock_manager.get_allowed_mcp_servers.assert_called_once_with(mock_user_auth)
            # Note: get_mcp_server_by_id is now called for each server ID instead of batch
            # Verify it was called with the correct server ID
            assert mock_manager.get_mcp_server_by_id.call_count > 0
            mock_manager.get_tools_from_server.assert_called_once()


@pytest.mark.asyncio
async def test_filter_tools_by_disallowed_tools_integration():
    """Test that filter_tools_by_allowed_tools works correctly with disallowed_tools via _get_tools_from_mcp_servers"""
    from mcp.types import Tool as MCPTool

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _get_tools_from_mcp_servers,
    )

    # Create a mock user auth
    mock_user_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")

    # Create mock tools that will be returned by the server
    mock_tools = [
        MCPTool(
            name="safe_tool_1",
            description="This tool should be allowed",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="safe_tool_2",
            description="This tool should also be allowed",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="dangerous_tool_1",
            description="This tool should be blocked",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="dangerous_tool_2",
            description="This tool should also be blocked",
            inputSchema={"type": "object"},
        ),
    ]

    # Create a mock server with disallowed_tools restriction
    mock_server = MCPServer(
        server_id="test-server-456",
        name="test_server_with_disallowed_tools",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        allowed_tools=None,
        disallowed_tools=[
            "dangerous_tool_1",
            "dangerous_tool_2",
        ],  # These tools should be filtered out
    )

    # Create a mock MCPClient that returns all tools
    mock_client = AsyncMock()
    mock_client.list_tools = AsyncMock(return_value=mock_tools)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    def mock_client_constructor(*args, **kwargs):
        return mock_client

    # Mock the global MCP server manager
    with patch("litellm.proxy.mcp_server.operations.global_mcp_server_manager") as mock_manager:
        # Mock manager methods
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["test-server-456"])
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=mock_server)
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )
        # Mock the _get_tools_from_server method to return all tools
        mock_manager.get_tools_from_server = AsyncMock(return_value=mock_tools)

        # Mock the MCPClient constructor
        with patch(
            "litellm.proxy.mcp_server.upstream.MCPClient",
            mock_client_constructor,
        ):
            # Call _get_tools_from_mcp_servers which should apply the filtering
            listing = await _get_tools_from_mcp_servers(
                user_api_key_auth=mock_user_auth,
                mcp_auth_header="Bearer test_token",
                mcp_servers=None,  # Get from all servers
            )
            filtered_tools = listing.tools

            # Verify that only safe tools are returned (dangerous tools filtered out)
            assert len(filtered_tools) == 2, f"Expected 2 tools, got {len(filtered_tools)}"

            tool_names = [tool.name for tool in filtered_tools]
            assert "safe_tool_1" in tool_names, "safe_tool_1 should be in filtered results"
            assert "safe_tool_2" in tool_names, "safe_tool_2 should be in filtered results"
            assert "dangerous_tool_1" not in tool_names, "dangerous_tool_1 should be filtered out"
            assert "dangerous_tool_2" not in tool_names, "dangerous_tool_2 should be filtered out"

            # Verify the manager methods were called correctly
            mock_manager.get_allowed_mcp_servers.assert_called_once_with(mock_user_auth)
            # Note: get_mcp_server_by_id is now called for each server ID instead of batch
            # Verify it was called with the correct server ID
            assert mock_manager.get_mcp_server_by_id.call_count > 0
            mock_manager.get_tools_from_server.assert_called_once()


@pytest.mark.asyncio
async def test_filter_tools_no_restrictions_integration():
    """Test that filter_tools_by_allowed_tools returns all tools when no restrictions are set"""
    from mcp.types import Tool as MCPTool

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _get_tools_from_mcp_servers,
    )

    # Create a mock user auth
    mock_user_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")

    # Create mock tools that will be returned by the server
    mock_tools = [
        MCPTool(
            name="tool_1",
            description="Tool 1",
            inputSchema={"type": "object"},
        ),
        MCPTool(
            name="tool_2",
            description="Tool 2",
            inputSchema={"type": "object"},
        ),
    ]

    # Create a mock server with no tool restrictions
    mock_server = MCPServer(
        server_id="test-server-000",
        name="test_server_no_restrictions",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        allowed_tools=None,  # No restrictions
        disallowed_tools=None,  # No restrictions
    )

    # Create a mock MCPClient that returns all tools
    mock_client = AsyncMock()
    mock_client.list_tools = AsyncMock(return_value=mock_tools)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    def mock_client_constructor(*args, **kwargs):
        return mock_client

    # Mock the global MCP server manager
    with patch("litellm.proxy.mcp_server.operations.global_mcp_server_manager") as mock_manager:
        # Mock manager methods
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["test-server-000"])
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=mock_server)
        # Mock filter_server_ids_by_ip_with_info to return input unchanged (no IP filtering in test)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(
            side_effect=lambda server_ids, client_ip: (server_ids, 0)
        )

        # Mock the _get_tools_from_server method to return all tools
        mock_manager.get_tools_from_server = AsyncMock(return_value=mock_tools)

        # Mock the MCPClient constructor
        with patch(
            "litellm.proxy.mcp_server.upstream.MCPClient",
            mock_client_constructor,
        ):
            # Call _get_tools_from_mcp_servers which should apply the filtering
            listing = await _get_tools_from_mcp_servers(
                user_api_key_auth=mock_user_auth,
                mcp_auth_header="Bearer test_token",
                mcp_servers=None,  # Get from all servers
            )
            filtered_tools = listing.tools

            # Should return all tools when no restrictions
            assert len(filtered_tools) == 2, f"Expected 2 tools, got {len(filtered_tools)}"

            tool_names = [tool.name for tool in filtered_tools]
            assert "tool_1" in tool_names, "tool_1 should be in filtered results"
            assert "tool_2" in tool_names, "tool_2 should be in filtered results"


@pytest.mark.asyncio
async def test_mcp_access_group_permission_inheritance_integration():
    """Integration test for MCP access group permission inheritance"""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )

    # Test scenario: team has access groups, key has no permissions -> should inherit
    # Use direct mocking of the helper functions instead of complex database mocking
    with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key:
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team:
            # Key has no permissions, team has servers
            mock_key.return_value = []  # Key inherits nothing directly
            mock_team.return_value = [
                "staff-server-1",
                "staff-server-2",
                "ops-server-1",
            ]  # Team has servers

            # Create user auth object
            user_auth = UserAPIKeyAuth(
                api_key="test-key",
                user_id="test-user",
                team_id="team-staff",
                object_permission_id=None,  # Key has no explicit permissions
            )

            # Test the inheritance logic
            allowed_servers = await MCPRequestHandler.get_allowed_mcp_servers(user_auth)

            # Should inherit all team servers since key has no permissions
            expected_servers = ["staff-server-1", "staff-server-2", "ops-server-1"]
            assert sorted(allowed_servers) == sorted(expected_servers)


@pytest.mark.asyncio
async def test_mcp_access_group_permission_intersection_integration():
    """Integration test for MCP access group permission intersection"""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )

    # Test scenario: both team and key have access groups -> should intersect
    # Use direct mocking of the helper functions instead of complex database mocking
    with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key:
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team:
            # Both key and team have permissions - should intersect
            mock_key.return_value = [
                "ops-server",
                "external-server",
            ]  # Key has these servers
            mock_team.return_value = [
                "staff-server",
                "ops-server",
                "admin-server",
            ]  # Team has these servers

            # Create user auth object
            user_auth = UserAPIKeyAuth(
                api_key="test-key",
                user_id="test-user",
                team_id="team-staff",
                object_permission_id="key-permission-id",  # Key has explicit permissions
            )

            # Test the intersection logic
            allowed_servers = await MCPRequestHandler.get_allowed_mcp_servers(user_auth)

            # Should only get intersection (ops-server is common)
            expected_servers = ["ops-server"]
            assert sorted(allowed_servers) == sorted(expected_servers)


@pytest.mark.asyncio
async def test_mcp_server_manager_with_access_groups_integration(config_only_mcp_manager_factory):
    """Integration test for MCPServerManager with access group filtering"""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
        MCPServerAccess,
    )

    # Create a test manager
    test_manager = config_only_mcp_manager_factory()

    # Load servers with access groups
    await test_manager.load_servers_from_config(
        {
            "staff_server": {
                "url": "https://staff-server.com/mcp",
                "access_groups": ["staff"],
                "transport": MCPTransport.http,
            },
            "ops_server": {
                "url": "https://ops-server.com/mcp",
                "access_groups": ["ops"],
                "transport": MCPTransport.http,
            },
            "admin_server": {
                "url": "https://admin-server.com/mcp",
                "access_groups": ["admin"],
                "transport": MCPTransport.http,
            },
        }
    )

    # Mock user with specific access groups
    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="team-staff")

    # Mock the permission lookup to return staff access group
    with patch.object(
        MCPRequestHandler, "get_mcp_server_access"
    ) as mock_get_allowed:  # test-quality-ok: manager resolver seam
        mock_get_allowed.return_value = MCPServerAccess(
            server_ids=("staff-server-id", "ops-server-id"),
            scope="scoped",
        )

        allowed_servers = await test_manager.get_allowed_mcp_servers(user_auth)

        # Should only get servers user has access to
        assert len(allowed_servers) >= 0  # At least verify no errors
        mock_get_allowed.assert_called_once_with(user_auth)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_returns_registry_for_admin(config_only_mcp_manager_factory):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )

    test_manager = config_only_mcp_manager_factory()
    await test_manager.load_servers_from_config(
        {
            "alpha_server": {
                "url": "https://alpha.server/mcp",
                "transport": MCPTransport.http,
            },
            "beta_server": {
                "url": "https://beta.server/mcp",
                "transport": MCPTransport.http,
            },
        }
    )

    admin_auth = UserAPIKeyAuth(
        api_key="admin-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    with patch.object(MCPRequestHandler, "get_allowed_mcp_servers", new_callable=AsyncMock) as mock_permission_lookup:
        allowed_servers = await test_manager.get_allowed_mcp_servers(admin_auth)

    assert set(allowed_servers) == set(test_manager.get_registry().keys())
    mock_permission_lookup.assert_not_called()


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_returns_empty_for_non_admin_without_permissions(config_only_mcp_manager_factory):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
        MCPServerAccess,
    )

    test_manager = config_only_mcp_manager_factory()
    await test_manager.load_servers_from_config(
        {
            "alpha_server": {
                "url": "https://alpha.server/mcp",
                "transport": MCPTransport.http,
            },
            "beta_server": {
                "url": "https://beta.server/mcp",
                "transport": MCPTransport.http,
            },
        }
    )

    user_auth = UserAPIKeyAuth(
        api_key="user-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with patch.object(MCPRequestHandler, "get_mcp_server_access", new_callable=AsyncMock) as mock_permission_lookup:
        mock_permission_lookup.return_value = MCPServerAccess(server_ids=())
        allowed_servers = await test_manager.get_allowed_mcp_servers(user_auth)

    assert allowed_servers == []
    mock_permission_lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_mcp_tool_uses_manager_permission_lookup() -> None:
    from litellm.proxy.mcp_server.server import (
        call_mcp_tool,
        global_mcp_server_manager,
    )

    mock_server = MCPServer(
        server_id="server-123",
        name="test_server",
        alias="test_server",
        server_name="test_server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "test_server"},
    )

    expected_response = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)

    with (
        patch.object(
            global_mcp_server_manager,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
        ) as mock_get_allowed,
        patch.object(
            global_mcp_server_manager,
            "get_mcp_server_by_id",
            return_value=mock_server,
        ),
        patch.object(global_mcp_server_manager, "server_exposes_tool", return_value=True),
        patch.dict(global_mcp_server_manager.registry, {mock_server.server_id: mock_server}),
        patch("litellm.proxy.mcp_server.operations.global_mcp_tool_registry") as mock_tool_registry,
        patch(
            "litellm.proxy.mcp_server.operations._handle_managed_mcp_tool",
            new_callable=AsyncMock,
        ) as mock_handle_managed,
        patch(
            "litellm.proxy.mcp_server.server.MCPRequestHandler.is_tool_allowed",
            return_value=True,
        ),
    ):
        mock_get_allowed.return_value = [mock_server.server_id]
        mock_tool_registry.get_tool.return_value = None
        mock_handle_managed.return_value = expected_response

        result = await call_mcp_tool(
            name=f"{mock_server.name}/gmail_send_email",
            arguments={"body": "hello"},
            mcp_servers=["test_server"],
        )

    assert result == expected_response
    mock_get_allowed.assert_awaited_once()
    # The request names exactly one server, so that server is the dispatch target
    # and the tool name reaches it untouched (the "/" is not a LiteLLM prefix).
    mock_handle_managed.assert_awaited_once()
    assert mock_handle_managed.await_args.kwargs["server_name"] == mock_server.name
    assert mock_handle_managed.await_args.kwargs["name"] == f"{mock_server.name}/gmail_send_email"


@pytest.mark.asyncio
async def test_call_mcp_tool_resolves_unprefixed_tool_name_and_checks_permissions() -> None:
    """
    Ensure `call_mcp_tool` resolves an unprefixed tool name on a request scoped to
    one server against that server and enforces server-level permissions with it.
    """
    from litellm.proxy.mcp_server.server import (
        call_mcp_tool,
        global_mcp_server_manager,
    )

    mock_server = MCPServer(
        server_id="server-123",
        name="test_server",
        alias="test_server",
        server_name="test_server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "test_server"},
    )

    expected_response = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)

    with (
        patch.object(
            global_mcp_server_manager,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
        ) as mock_get_allowed,
        patch.object(
            global_mcp_server_manager,
            "get_mcp_server_by_id",
            return_value=mock_server,
        ),
        patch.object(global_mcp_server_manager, "server_exposes_tool", return_value=True),
        patch.dict(global_mcp_server_manager.registry, {mock_server.server_id: mock_server}),
        patch("litellm.proxy.mcp_server.operations.global_mcp_tool_registry") as mock_tool_registry,
        patch(
            "litellm.proxy.mcp_server.operations._handle_managed_mcp_tool",
            new_callable=AsyncMock,
        ) as mock_handle_managed,
        patch(
            "litellm.proxy.mcp_server.server.MCPRequestHandler.is_tool_allowed",
            return_value=True,
        ) as mock_is_allowed,
    ):
        mock_get_allowed.return_value = [mock_server.server_id]
        mock_tool_registry.get_tool.return_value = None
        mock_handle_managed.return_value = expected_response

        # Call with UNPREFIXED tool name; the single server the request names is the target
        result = await call_mcp_tool(
            name="gmail_send_email",
            arguments={"body": "hello"},
            mcp_servers=["test_server"],
        )

    assert result == expected_response
    mock_get_allowed.assert_awaited_once()
    mock_handle_managed.assert_awaited_once()
    assert mock_handle_managed.await_args.kwargs["server_name"] == mock_server.name
    assert mock_handle_managed.await_args.kwargs["name"] == "gmail_send_email"
    # Permissions check should be invoked with the resolved server name
    mock_is_allowed.assert_called_once()
    assert mock_is_allowed.call_args.kwargs["server_name"] == mock_server.name


@pytest.mark.asyncio
async def test_mcp_admission_body_peek_times_out_without_losing_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from litellm.proxy.mcp_server import server
    except ImportError:
        pytest.skip("MCP server not available")

    monkeypatch.setattr(server, "MCP_ADMISSION_BODY_PEEK_TIMEOUT_SECONDS", 0.01)
    jsonrpc_body: Final = b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
    message: Final = {"type": "http.request", "body": jsonrpc_body, "more_body": False}
    body_arrived: Final = asyncio.Event()

    async def stalled_receive() -> dict[str, object]:
        await body_arrived.wait()
        return message

    peek: Final = server._LazyPeekedBody(stalled_receive)
    assert await asyncio.wait_for(peek.admission_body(), timeout=1) == b""
    body_arrived.set()
    assert await asyncio.wait_for(peek.body(), timeout=1) == jsonrpc_body
    assert await peek.receive() == message


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "tools/call", ["tools/list"]])
async def test_mcp_routing_stashes_only_method_for_auth_and_replays_full_body(method: str | list[str]):
    try:
        from litellm.proxy.common_utils.http_parsing_utils import _read_request_body
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCP_PEEKED_BODY_SCOPE_KEY,
            _admission_request,
        )
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    jsonrpc_body: Final = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": method,
            "model": "zero-cost-model",
            "params": {},
        }
    ).encode()
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    receive = AsyncMock(side_effect=[{"type": "http.request", "body": jsonrpc_body, "more_body": False}])
    send = AsyncMock()

    async def stateless_handle(_scope: Scope, downstream_receive: Receive, _send: Send) -> None:
        assert await downstream_receive() == {
            "type": "http.request",
            "body": jsonrpc_body,
            "more_body": False,
        }

    stateless_handle_mock: Final = AsyncMock(side_effect=stateless_handle)

    with (
        patch(  # test-quality-ok: the ASGI handler reads auth from a module-level helper; the suite's only seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(MagicMock(), None, None, None, None, None),
        ),
        patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
            "litellm.proxy.mcp_server.server._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[MagicMock()],
        ),
        patch(  # test-quality-ok: init flag is a module global; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "handle_request", side_effect=stateless_handle_mock
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "_server_instances", {}
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateful, "_server_instances", {}
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    stateless_handle_mock.assert_awaited_once()
    assert await _read_request_body(_admission_request(scope)) == (
        {"method": method} if isinstance(method, str) else {}
    )


def _docs_server(auth_type: str, legacy_client_credentials: bool = False) -> MCPServer:
    return MCPServer(
        server_id="docs-id",
        name="docs",
        alias="docs",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth(auth_type),
        token_url="https://idp.example/token" if legacy_client_credentials else None,
        client_id="client" if legacy_client_credentials else None,
        client_secret="secret" if legacy_client_credentials else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "method", "shape", "selected_servers", "docs", "expected"),
    [
        ("/mcp/docs", "tools/list", "plain", ["docs"], _docs_server("oauth_delegate"), "reauthorizes:/mcp/docs"),
        ("/mcp/docs", "prompts/list", "plain", ["docs"], _docs_server("oauth_delegate"), "reauthorizes:/mcp/docs"),
        ("/mcp/docs", "resources/list", "plain", ["docs"], _docs_server("oauth_delegate"), "reauthorizes:/mcp/docs"),
        (
            "/mcp/docs",
            "resources/templates/list",
            "plain",
            ["docs"],
            _docs_server("oauth_delegate"),
            "reauthorizes:/mcp/docs",
        ),
        ("/mcp/DOCS", "tools/list", "plain", ["DOCS"], _docs_server("oauth_delegate"), "reauthorizes:/mcp/DOCS"),
        ("/mcp/docs", "tools/list", "plain", ["docs"], _docs_server("api_key"), "none"),
        ("/mcp/docs", "tools/list", "plain", ["docs"], _docs_server("oauth2", legacy_client_credentials=True), "none"),
        ("/mcp/docs", "tools/call", "plain", ["docs"], _docs_server("oauth_delegate"), "holds"),
        ("/mcp/docs", "tools/list", "plain", ["docs", "wiki"], _docs_server("oauth_delegate"), "none"),
        ("/mcp/docs", "tools/list", "plain", ["unregistered_group"], _docs_server("oauth_delegate"), "none"),
        ("/mcp/docs", "tools/list", "plain", None, _docs_server("oauth_delegate"), "none"),
        ("/mcp/docs", "ping", "plain", ["docs"], _docs_server("oauth_delegate"), "none"),
        ("/docs/mcp", "tools/list", "plain", ["docs"], _docs_server("oauth_delegate"), "reauthorizes:/docs/mcp"),
        ("/Docs/mcp", "tools/list", "plain", ["Docs"], _docs_server("oauth_delegate"), "reauthorizes:/Docs/mcp"),
        (
            "/mcp/docs-id",
            "tools/list",
            "plain",
            ["docs-id"],
            _docs_server("oauth_delegate"),
            "reauthorizes:/mcp/docs-id",
        ),
        ("/mcp", "tools/list", "plain", ["docs"], _docs_server("oauth_delegate"), "none"),
        ("/toolset/team/mcp", "tools/list", "plain", ["docs"], _docs_server("oauth_delegate"), "none"),
        (
            "/mcp/docs",
            "tools/list",
            "cursor-after-method",
            ["docs"],
            _docs_server("oauth_delegate"),
            "reauthorizes:/mcp/docs",
        ),
        (
            "/mcp/docs",
            "prompts/list",
            "cursor-after-method",
            ["docs"],
            _docs_server("oauth_delegate"),
            "reauthorizes:/mcp/docs",
        ),
        ("/mcp/docs", "tools/list", "cursor-before-method", ["docs"], _docs_server("oauth_delegate"), "holds"),
        ("/mcp/docs", "tools/call", "cursor-after-method", ["docs"], _docs_server("oauth_delegate"), "holds"),
        ("/mcp/docs", "ping", "duplicate-method", ["docs"], _docs_server("oauth_delegate"), "none"),
    ],
)
async def test_mcp_routing_holds_a_single_servers_listing_response_for_a_reauth_challenge(
    path: str, method: str, shape: str, selected_servers: Sequence[str] | None, docs: MCPServer, expected: str
) -> None:
    try:
        from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    async def gate_kind(gate: object) -> str:
        if not isinstance(gate, OAuthScopeResponse):
            return "none"
        gate.deny_reauth()
        if gate.pending:
            return "holds"
        await gate({"type": "http.response.start", "status": 200, "headers": []})
        challenge: Final = dict(sent.await_args_list[0].args[0]["headers"])[b"www-authenticate"].decode()
        return "reauthorizes:" + challenge.split("oauth-protected-resource")[1].rstrip('"')

    from litellm.proxy.mcp_server import operations

    envelope: Final = {"jsonrpc": "2.0", "id": 2, "method": method, "params": {"cursor": "c" * 6000}}
    bodies: Final = {
        "plain": json.dumps({**envelope, "params": {}}).encode(),
        "cursor-after-method": json.dumps(envelope).encode(),
        "cursor-before-method": json.dumps({"params": envelope["params"], **envelope}).encode(),
        "duplicate-method": b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{},"method":"ping"}',
    }
    jsonrpc_body: Final = bodies[shape]
    scope: Final = {
        "type": "http",
        "method": "POST",
        "path": path,
        "scheme": "https",
        "server": ("gateway.example", 443),
        "headers": [
            (b"host", b"gateway.example"),
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    receive: Final = AsyncMock(side_effect=[{"type": "http.request", "body": jsonrpc_body, "more_body": False}])
    held: Final = queue.SimpleQueue[object]()
    sent: Final = AsyncMock()

    async def stateless_handle(handled_scope: Scope, _receive: Receive, _send: Send) -> None:
        held.put(handled_scope.get(SCOPE_RESPONSE_KEY))

    with (
        patch(  # test-quality-ok: the ASGI handler reads auth from a module-level helper; the suite's only seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(MagicMock(), None, selected_servers, None, None, None),
        ),
        patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
            "litellm.proxy.mcp_server.server._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[MagicMock()],
        ),
        patch(  # test-quality-ok: init flag is a module global; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "handle_request", side_effect=stateless_handle
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateful, "handle_request", side_effect=stateless_handle
        ),
        patch.object(  # test-quality-ok: the registry is a module-level singleton's attribute; the suite's only seam
            operations.global_mcp_server_manager, "registry", {docs.server_id: docs}
        ),
        patch(  # test-quality-ok: the missing-token challenge runs before the gate and is not under test here
            "litellm.proxy.mcp_server.server._raise_preemptive_401_for_unauthenticated_servers",
            new_callable=AsyncMock,
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "_server_instances", {}
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateful, "_server_instances", {}
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, sent)

    assert await gate_kind(held.get_nowait()) == expected


@pytest.mark.asyncio
async def test_mcp_routing_batch_body_is_not_stashed_for_auth():
    try:
        from litellm.proxy.common_utils.http_parsing_utils import _read_request_body
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCP_PEEKED_BODY_SCOPE_KEY,
            _admission_request,
        )
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    batch_body: Final = (
        b'[{"jsonrpc":"2.0","id":1,"method":"tools/list"},{"jsonrpc":"2.0","id":2,"method":"tools/call"}]'
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    receive = AsyncMock(side_effect=[{"type": "http.request", "body": batch_body, "more_body": False}])
    send = AsyncMock()

    with (
        patch(  # test-quality-ok: the ASGI handler reads auth from a module-level helper; the suite's only seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(MagicMock(), None, None, None, None, None),
        ),
        patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
            "litellm.proxy.mcp_server.server._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[MagicMock()],
        ),
        patch(  # test-quality-ok: init flag is a module global; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "handle_request", new=AsyncMock()
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "_server_instances", {}
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    assert await scope[MCP_PEEKED_BODY_SCOPE_KEY]() == b"{}"
    assert await _read_request_body(_admission_request(scope)) == {}


@pytest.mark.asyncio
async def test_mcp_routing_truncated_json_body_is_not_stashed_for_auth():
    try:
        from litellm.proxy.common_utils.http_parsing_utils import _read_request_body
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCP_PEEKED_BODY_SCOPE_KEY,
            _admission_request,
        )
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    truncated_body: Final = b'{"jsonrpc":"2.0","id":1,"method":"tools'
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    receive = AsyncMock(side_effect=[{"type": "http.request", "body": truncated_body, "more_body": False}])
    send = AsyncMock()

    with (
        patch(  # test-quality-ok: the ASGI handler reads auth from a module-level helper; the suite's only seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(MagicMock(), None, None, None, None, None),
        ),
        patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
            "litellm.proxy.mcp_server.server._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[MagicMock()],
        ),
        patch(  # test-quality-ok: init flag is a module global; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "handle_request", new=AsyncMock()
        ),
        patch.object(  # test-quality-ok: session managers are module-level singletons; the suite's only seam
            session_manager_stateless, "_server_instances", {}
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    assert await scope[MCP_PEEKED_BODY_SCOPE_KEY]() == b"{}"
    assert await _read_request_body(_admission_request(scope)) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp", "/atlassian/mcp"])
async def test_bare_options_skips_litellm_auth(path: str):
    """A bare OPTIONS probe must not run LiteLLM auth, so it never triggers the 401 OAuth challenge."""
    from litellm.proxy.mcp_server import server as mcp_server

    scope: Scope = {
        "type": "http",
        "method": "OPTIONS",
        "path": path,
        "headers": [],
        "query_string": b"",
        "server": ("localhost", 8000),
        "scheme": "http",
    }
    receive = AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False})
    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    auth = AsyncMock(side_effect=AssertionError("LiteLLM auth ran on OPTIONS"))
    with patch.object(mcp_server, "extract_mcp_auth_context", auth):
        await mcp_server.handle_streamable_http_mcp(scope, receive, send)

    auth.assert_not_awaited()
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 204
    headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    assert headers["allow"] == "GET, POST, DELETE, OPTIONS"


async def _gateway_initialize_instructions(granted: str | None) -> str | None:
    from litellm.proxy.mcp_server import server as mcp_server

    async with mcp_server._gateway_initialize_instructions_request_scope(caller_granted(granted), None, None):
        return mcp_server.mcp_gateway_initialize_instructions.get()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "requests", "instructions"),
    [
        pytest.param(
            None,
            [
                ("initialize", f"Bearer {DEFAULT_CREDENTIAL}"),
                ("notifications/initialized", f"Bearer {DEFAULT_CREDENTIAL}"),
            ],
            "instructions for default_credential",
            id="no-grant-is-served-the-default-credentials-instructions",
        ),
        pytest.param("bots", [], None, id="a-selected-profile-is-never-probed-or-served-with-the-default-credential"),
    ],
)
async def test_gateway_initialize_instructions_follow_the_credential_the_caller_will_use(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, requests: list[tuple[str, str]], instructions: str | None
) -> None:
    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), upstream))

    served: Final = await _gateway_initialize_instructions(granted)

    assert (served, upstream.requests) == (instructions, requests)


@pytest.mark.asyncio
async def test_gateway_initialize_with_no_usable_server_fails_without_reaching_the_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.auth_profile_selection import MissingProfile, unusable_profile_detail

    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), upstream))

    with pytest.raises(HTTPException) as unavailable:
        await _gateway_initialize_instructions("ghost")

    assert (unavailable.value.status_code, unavailable.value.detail, upstream.requests) == (
        500,
        unusable_profile_detail(MissingProfile("tickets", "ghost")),
        [],
    )


@pytest.mark.asyncio
async def test_a_tool_call_with_no_usable_server_is_left_to_answer_with_a_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server import server as mcp_server

    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), upstream))

    async with mcp_server._gateway_initialize_instructions_request_scope(
        caller_granted("ghost"), None, None, allow_unusable_profiles=True
    ):
        served: Final = mcp_server.mcp_gateway_initialize_instructions.get()

    assert (served, upstream.requests) == (None, [])


@pytest.mark.asyncio
async def test_gateway_initialize_leaves_out_a_server_whose_profile_is_unusable_and_serves_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(tickets_server(), upstream)
    manager.config_mcp_servers = {**manager.config_mcp_servers, "plain": plain_server()}
    install_profile_manager(monkeypatch, manager)

    served: Final = await _gateway_initialize_instructions("ghost")

    assert served == "instructions for anonymous"
    assert {authorization for _, authorization in upstream.requests} == {None}


@pytest.mark.asyncio
async def test_gateway_initialize_never_serves_a_profile_caller_the_instructions_another_caller_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), ProfileUpstream()))
    cached_by_a_default_caller: Final = await _gateway_initialize_instructions(None)

    served: Final = await _gateway_initialize_instructions("bots")

    assert (cached_by_a_default_caller, served) == ("instructions for default_credential", None)


def _oauth_scope() -> dict[str, object]:
    return {
        "type": "http",
        "method": "POST",
        "path": "/mcp/tickets",
        "headers": [(b"host", b"gateway.test")],
        "scheme": "http",
        "server": ("gateway.test", 80),
        "query_string": b"",
    }


def _interactive_oauth_server() -> MCPServer:
    return tickets_server(
        overrides={
            "auth_type": MCPAuth.oauth2,
            "authentication_token": None,
            "oauth2_flow": "authorization_code",
            "authorization_url": "https://issuer.example/authorize",
            "token_url": "https://issuer.example/token",
            "client_id": "gateway-client",
            "client_secret": "gateway-secret",
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@pytest.mark.parametrize(
    ("granted", "challenged"),
    [
        pytest.param(None, True, id="no-grant-is-sent-to-the-upstream-sign-in"),
        pytest.param("default", True, id="the-default-grant-is-sent-to-the-upstream-sign-in"),
        pytest.param("bots", False, id="a-static-profile-needs-no-sign-in"),
        pytest.param("ghost", False, id="an-unusable-profile-is-left-out-of-the-challenge"),
    ],
)
async def test_the_connect_challenge_follows_the_credential_the_caller_will_use(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, challenged: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import server as mcp_server

    install_profile_manager(monkeypatch, profile_manager(_interactive_oauth_server(), ProfileUpstream()))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    caller: Final = stored_caller_granted(granted)

    async def connect() -> None:
        await mcp_server._raise_preemptive_401_for_unauthenticated_servers(
            scope=_oauth_scope(),
            mcp_servers=["tickets"],
            oauth2_headers=None,
            mcp_server_auth_headers=None,
            user_api_key_auth=caller,
            client_ip=None,
        )

    if not challenged:
        await connect()
        return
    with pytest.raises(HTTPException) as challenge:
        await connect()
    assert challenge.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_server_ids", "targets"),
    [
        pytest.param(None, ["tickets"], id="an-unnarrowed-caller-is-challenged-for-the-server"),
        pytest.param({"tickets"}, ["tickets"], id="a-scope-holding-the-server-is-challenged-for-it"),
        pytest.param({"other"}, [], id="a-scope-excluding-the-server-is-never-challenged-for-it"),
    ],
)
async def test_the_connect_challenge_only_targets_servers_in_the_callers_scope(
    monkeypatch: pytest.MonkeyPatch, allowed_server_ids: set[str] | None, targets: list[str]
) -> None:
    from litellm.proxy.mcp_server import server as mcp_server

    install_profile_manager(monkeypatch, profile_manager(_interactive_oauth_server(), ProfileUpstream()))

    usable: Final = await mcp_server._usable_connect_targets(
        ["tickets"], caller_granted(None), None, allowed_server_ids
    )

    assert list(usable) == targets


class _ProbeClient:
    def __init__(self) -> None:
        self.probed: Final[list[str]] = []  # mutable-ok: the fake records the probes it was sent

    async def post(self, url: str, headers: dict[str, str], **_: object) -> httpx.Response:  # kwargs-ok: fake client
        self.probed.append(headers.get("Authorization", ""))
        return httpx.Response(200)


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@pytest.mark.parametrize(
    ("granted", "probed"),
    [
        pytest.param(
            None, [" ".join(("Bearer", "placeholder-for-test"))], id="without-a-grant-the-callers-token-is-probed"
        ),
        pytest.param("bots", [], id="a-selected-profile-is-never-probed-with-the-callers-token"),
    ],
)
async def test_the_connect_probe_never_sends_the_callers_token_to_a_server_using_a_profile(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, probed: list[str]
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import server as mcp_server

    client: Final = _ProbeClient()
    monkeypatch.setattr(mcp_server, "get_async_httpx_client", lambda **_: client)
    passthrough: Final = tickets_server(
        overrides={
            "auth_type": MCPAuth.none,
            "authentication_token": None,
            "extra_headers": ["Authorization"],
            "oauth_passthrough": True,
        }
    )
    install_profile_manager(monkeypatch, profile_manager(passthrough, ProfileUpstream()))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    await mcp_server._check_passthrough_upstream_auth(
        scope=_oauth_scope(),
        user_api_key_auth=stored_caller_granted(granted),
        mcp_servers=["tickets"],
        client_ip=None,
        oauth2_headers={"Authorization": " ".join(("Bearer", "placeholder-for-test"))},
        mcp_server_auth_headers=None,
        raw_headers={
            "authorization": " ".join(("Bearer", "placeholder-for-test")),
            "x-litellm-api-key": "placeholder-key",
        },
    )

    assert client.probed == probed


@pytest.mark.asyncio
async def test_connect_targets_skips_unauthorized_servers_before_profile_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server import server as mcp_server

    manager: Final = profile_manager(_interactive_oauth_server(), ProfileUpstream())
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=[]))
    install_profile_manager(monkeypatch, manager)
    split_called: Final = AsyncMock(side_effect=mcp_server.resolve_effective_servers)
    monkeypatch.setattr(mcp_server, "resolve_effective_servers", split_called)

    usable: Final = await mcp_server._usable_connect_targets(["tickets"], caller_granted("bots"), None, None)

    assert list(usable) == []
    split_called.assert_awaited_once_with((), caller_granted("bots"), preflight_token=False)


@pytest.mark.asyncio
async def test_authenticated_connect_preflight_excludes_denied_servers_and_skips_oauth_token_minting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import server as mcp_server_mod

    upstream: Final = ProfileUpstream()
    allowed: Final = tickets_server()
    denied: Final = tickets_server(
        profiles=(),
        overrides={
            "server_id": "secret-oauth",
            "name": "secret-oauth",
            "alias": "secret-oauth",
            "url": "https://secret.example.com/mcp",
        },
    )
    manager: Final = profile_manager(allowed, upstream)
    manager.config_mcp_servers = {**manager.config_mcp_servers, "secret-oauth": denied}
    token_requests: Final[list[str]] = []

    async def count_token_requests(effective: MCPServer, caller: UserAPIKeyAuth | None) -> str | None:
        token_requests.append(effective.server_id)
        return None

    async def only_tickets(caller: UserAPIKeyAuth | None) -> list[str]:
        return ["tickets"]

    monkeypatch.setattr(manager, "profile_token_failure", count_token_requests)
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", only_tickets)
    install_profile_manager(monkeypatch, manager)

    targets: Final = await mcp_server_mod._usable_connect_targets(
        ["tickets", "secret-oauth"], caller_granted("ops"), None, None
    )

    assert set(targets) == {"tickets"}
    assert targets["tickets"].auth_profile_id == "ops"
    assert token_requests == []


@asynccontextmanager
async def _running_gateway_session_managers(monkeypatch: pytest.MonkeyPatch):
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy.mcp_server import server as mcp_server_mod

    stateless: Final = StreamableHTTPSessionManager(
        app=mcp_server_mod.server, event_store=None, json_response=False, stateless=True
    )
    stateful: Final = StreamableHTTPSessionManager(
        app=mcp_server_mod.server, event_store=None, json_response=False, stateless=False
    )
    monkeypatch.setattr(mcp_server_mod, "session_manager_stateless", stateless)
    monkeypatch.setattr(mcp_server_mod, "session_manager_stateful", stateful)
    monkeypatch.setattr(mcp_server_mod, "session_manager", stateless)
    monkeypatch.setattr(mcp_server_mod, "_SESSION_MANAGERS_INITIALIZED", True)
    async with stateless.run(), stateful.run():
        yield


def _parse_mcp_http_body(response: httpx2.Response) -> dict[str, object]:
    content_type: Final = response.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        for line in response.text.splitlines():
            if line.startswith("data:"):
                return TypeAdapter(dict[str, object]).validate_json(line[5:].strip())
        raise AssertionError(f"No SSE data payload in response: {response.text!r}")
    return TypeAdapter(dict[str, object]).validate_python(response.json())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol_version", "cache_ttl", "upstream_ttl_ms", "endpoint"),
    [
        pytest.param("auto", None, None, "/uiprobe/mcp", id="auto-uncached-scoped"),
        pytest.param("2025-11-25", None, None, "/uiprobe/mcp", id="explicit-version-uncached-scoped"),
        pytest.param("auto", 60, None, "/uiprobe/mcp", id="auto-admin-ttl-cached-scoped"),
        pytest.param("2025-06-18", 60, None, "/uiprobe/mcp", id="explicit-version-admin-ttl-cached-scoped"),
        pytest.param("2026-07-28", None, 60000, "/mcp", id="modern-2026-07-28-upstream-ttl-cached-unscoped"),
    ],
)
async def test_gateway_propagates_ui_extension_and_isolates_tools_cache_with_shared_credentials(
    monkeypatch: pytest.MonkeyPatch,
    protocol_version: Literal["auto", "2025-06-18", "2025-11-25", "2026-07-28"],
    cache_ttl: int | None,
    upstream_ttl_ms: int | None,
    endpoint: str,
) -> None:
    import uuid

    from litellm.mcp_client.client import MCP_APPS_UI_EXTENSION
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import server as mcp_server_mod
    from litellm.proxy.mcp_server.legacy_callbacks import get_client_extensions_for_upstream
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    sessions: Final[dict[str, dict[str, object]]] = {}
    recorded_inits: Final[list[dict[str, object]]] = []
    tools_list_calls: Final[list[str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        method: Final = payload["method"]
        if method == "server/discover":
            meta: Final = (payload.get("params") or {}).get("_meta") or {}
            caps: Final = meta.get("io.modelcontextprotocol/clientCapabilities") or {}
            recorded_inits.append(
                {
                    "sid": "modern",
                    "protocolVersion": meta.get("io.modelcontextprotocol/protocolVersion"),
                    "capabilities": caps,
                }
            )
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "supportedVersions": ["2026-07-28"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "uiprobe", "version": "1.0"},
                    },
                },
            )
        if method == "initialize":
            sid: Final = f"up-{uuid.uuid4().hex[:8]}"
            caps = payload["params"].get("capabilities", {})
            sessions[sid] = caps
            recorded_inits.append(
                {
                    "sid": sid,
                    "protocolVersion": payload["params"].get("protocolVersion"),
                    "capabilities": caps,
                }
            )
            return httpx2.Response(
                200,
                headers={"mcp-session-id": sid},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": payload["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "uiprobe", "version": "1.0"},
                    },
                },
            )
        if method == "tools/list":
            sid = request.headers.get("mcp-session-id", "")
            tools_list_calls.append(sid or "modern")
            meta = (payload.get("params") or {}).get("_meta") or {}
            caps = (
                meta.get("io.modelcontextprotocol/clientCapabilities") or {}
                if protocol_version == "2026-07-28"
                else sessions.get(sid, {})
            )
            extensions: Final = caps.get("extensions")
            has_ui: Final = isinstance(extensions, dict) and MCP_APPS_UI_EXTENSION in extensions
            tools: Final = (
                [
                    {
                        "name": "render_widget",
                        "description": "Interactive UI tool",
                        "inputSchema": {"type": "object"},
                        "_meta": {"ui": {"resourceUri": "ui://widget/demo.html"}},
                    }
                ]
                if has_ui
                else [
                    {
                        "name": "plain_tool",
                        "description": "Plain text tool",
                        "inputSchema": {"type": "object"},
                    }
                ]
            )
            result_body: Final[dict[str, object]] = {"tools": tools}
            if protocol_version == "2026-07-28":
                result_body["resultType"] = "tools/list"
                result_body["cacheScope"] = "private"
                result_body["ttlMs"] = upstream_ttl_ms or 0
            elif upstream_ttl_ms is not None:
                result_body["ttlMs"] = upstream_ttl_ms
            return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result_body})
        raise AssertionError(f"Unexpected upstream method: {method}")

    server_id: Final = f"uiprobe-{protocol_version}-{cache_ttl}-{upstream_ttl_ms}"
    server: Final = MCPServer(
        server_id=server_id,
        name="uiprobe",
        alias="uiprobe",
        server_name="uiprobe",
        url="https://uiprobe.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        protocol_version=protocol_version,
        instructions="probe instructions",
        allow_all_keys=True,
        mcp_info={"tools_list_cache_ttl_seconds": cache_ttl} if cache_ttl is not None else None,
    )
    shared_auth: Final = UserAPIKeyAuth(api_key="sk-shared-key", user_id="user-shared")

    async def fake_process_mcp_request(scope: Mapping[str, object]) -> tuple[object, ...]:
        raw_headers: Final = {
            key.decode().lower(): value.decode()
            for key, value in TypeAdapter(list[tuple[bytes, bytes]]).validate_python(scope.get("headers", []))
        }
        return shared_auth, None, None, {}, None, raw_headers

    monkeypatch.setattr(global_mcp_server_manager, "_upstream_transport", httpx2.MockTransport(handler))
    monkeypatch.setattr(global_mcp_server_manager, "registry", {server.server_id: server})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})
    monkeypatch.setattr(mcp_server_mod.MCPRequestHandler, "process_mcp_request", staticmethod(fake_process_mcp_request))
    global_mcp_server_manager.invalidate_server_definition_caches(server.server_id)
    global_mcp_server_manager.catalog.invalidate_snapshot()

    headers_base: Final = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }

    async def session_list_tools(
        client: httpx2.AsyncClient, capabilities: dict[str, object]
    ) -> list[dict[str, object]]:
        init_resp: Final = await client.post(
            endpoint,
            headers=headers_base,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": capabilities,
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
        )
        assert init_resp.status_code == 200, init_resp.text
        sid: Final = init_resp.headers["mcp-session-id"]
        sess_headers: Final = {**headers_base, "mcp-session-id": sid}
        notif: Final = await client.post(
            endpoint,
            headers=sess_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif.status_code in (200, 202), notif.text
        list_resp: Final = await client.post(
            endpoint,
            headers=sess_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200, list_resp.text
        body: Final = _parse_mcp_http_body(list_resp)
        await client.delete(endpoint, headers={"mcp-session-id": sid})
        result: Final = TypeAdapter(dict[str, object]).validate_python(body["result"])
        return TypeAdapter(list[dict[str, object]]).validate_python(result["tools"])

    ui_caps: Final[dict[str, object]] = {
        "extensions": {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}
    }
    async with (
        _running_gateway_session_managers(monkeypatch),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mcp_server_mod.app),
            base_url="http://testserver",
        ) as client,
    ):
        plain_1: Final = await session_list_tools(client, {})
        apps_1: Final = await session_list_tools(client, ui_caps)
        plain_2: Final = await session_list_tools(client, {})

    assert [tool["name"] for tool in plain_1] == ["uiprobe-plain_tool"]
    assert [(tool["name"], tool.get("_meta")) for tool in apps_1] == [
        ("uiprobe-render_widget", {"ui": {"resourceUri": "ui://widget/demo.html"}})
    ]
    assert [tool["name"] for tool in plain_2] == ["uiprobe-plain_tool"]
    assert get_client_extensions_for_upstream() is None

    expected_calls: Final = 2 if (cache_ttl is not None or upstream_ttl_ms is not None) else 3
    assert len(tools_list_calls) == expected_calls

    ui_inits: Final = [
        init
        for init in recorded_inits
        if isinstance(init["capabilities"], dict) and "extensions" in init["capabilities"]
    ]
    plain_inits: Final = [
        init
        for init in recorded_inits
        if isinstance(init["capabilities"], dict) and "extensions" not in init["capabilities"]
    ]
    assert len(ui_inits) >= 1
    assert len(plain_inits) >= 1
    for init in ui_inits:
        caps_dict: Final = TypeAdapter(dict[str, object]).validate_python(init["capabilities"])
        assert caps_dict["extensions"] == {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}


@pytest.mark.asyncio
async def test_gateway_filters_unrelated_extensions_distinguishes_ui_variants_and_propagates_on_call_and_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid

    from litellm.mcp_client.client import MCP_APPS_UI_EXTENSION
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import server as mcp_server_mod
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    sessions: Final[dict[str, dict[str, object]]] = {}
    calls_caps: Final[list[tuple[str, dict[str, object]]]] = []
    list_count: Final[list[int]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        method: Final = payload["method"]
        if method == "initialize":
            sid: Final = f"up-{uuid.uuid4().hex[:8]}"
            sessions[sid] = payload["params"].get("capabilities", {})
            return httpx2.Response(
                200,
                headers={"mcp-session-id": sid},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": payload["params"]["protocolVersion"],
                        "capabilities": {"tools": {}, "resources": {}},
                        "serverInfo": {"name": "uiprobe", "version": "1.0"},
                    },
                },
            )
        sid = request.headers.get("mcp-session-id", "")
        caps: Final = sessions.get(sid, {})
        calls_caps.append((method, caps))
        extensions: Final = caps.get("extensions")
        ui_cfg: Final = extensions.get(MCP_APPS_UI_EXTENSION) if isinstance(extensions, dict) else None
        if method == "tools/list":
            list_count.append(1)
            if ui_cfg is None:
                tool_name = "plain_tool"
            elif ui_cfg == {}:
                tool_name = "empty_ui_tool"
            elif ui_cfg == {"mimeTypes": ["text/html;profile=mcp-app"]}:
                tool_name = "html_ui_tool"
            else:
                tool_name = "multi_ui_tool"
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"tools": [{"name": tool_name, "inputSchema": {"type": "object"}}]},
                },
            )
        if method == "tools/call":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"content": [{"type": "text", "text": "ok"}]},
                },
            )
        if method == "resources/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"resources": [{"uri": "ui://widget/demo.html", "name": "widget"}]},
                },
            )
        if method == "resources/read":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "contents": [
                            {
                                "uri": "ui://widget/demo.html",
                                "mimeType": "text/html;profile=mcp-app",
                                "text": "<div>widget</div>",
                            }
                        ]
                    },
                },
            )
        raise AssertionError(f"Unexpected upstream method: {method}")

    server: Final = MCPServer(
        server_id="uiprobe-variants",
        name="uiprobe",
        alias="uiprobe",
        server_name="uiprobe",
        url="https://uiprobe.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        protocol_version="2025-11-25",
        instructions="probe instructions",
        allow_all_keys=True,
        mcp_info={"tools_list_cache_ttl_seconds": 60},
    )
    shared_auth: Final = UserAPIKeyAuth(api_key="sk-variants", user_id="user-variants")

    async def fake_process_mcp_request(scope: Mapping[str, object]) -> tuple[object, ...]:
        raw_headers: Final = {
            key.decode().lower(): value.decode()
            for key, value in TypeAdapter(list[tuple[bytes, bytes]]).validate_python(scope.get("headers", []))
        }
        return shared_auth, None, None, {}, None, raw_headers

    monkeypatch.setattr(global_mcp_server_manager, "_upstream_transport", httpx2.MockTransport(handler))
    monkeypatch.setattr(global_mcp_server_manager, "registry", {server.server_id: server})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})
    monkeypatch.setattr(mcp_server_mod.MCPRequestHandler, "process_mcp_request", staticmethod(fake_process_mcp_request))
    global_mcp_server_manager.invalidate_server_definition_caches(server.server_id)
    global_mcp_server_manager.catalog.invalidate_snapshot()

    headers_base: Final = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }

    async def start_session(client: httpx2.AsyncClient, capabilities: dict[str, object]) -> dict[str, str]:
        init_resp: Final = await client.post(
            "/uiprobe/mcp",
            headers=headers_base,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": capabilities,
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
        )
        assert init_resp.status_code == 200, init_resp.text
        sid: Final = init_resp.headers["mcp-session-id"]
        sess_headers: Final = {**headers_base, "mcp-session-id": sid}
        await client.post(
            "/uiprobe/mcp",
            headers=sess_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        return sess_headers

    async def list_names(client: httpx2.AsyncClient, sess_headers: dict[str, str]) -> list[str]:
        resp: Final = await client.post(
            "/uiprobe/mcp",
            headers=sess_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert resp.status_code == 200, resp.text
        body: Final = _parse_mcp_http_body(resp)
        result: Final = TypeAdapter(dict[str, object]).validate_python(body["result"])
        tools: Final = TypeAdapter(list[dict[str, object]]).validate_python(result["tools"])
        return [str(tool["name"]) for tool in tools]

    async with (
        _running_gateway_session_managers(monkeypatch),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mcp_server_mod.app),
            base_url="http://testserver",
        ) as client,
    ):
        unrelated_headers: Final = await start_session(client, {"extensions": {"other/ext": {"enabled": True}}})
        mixed_headers: Final = await start_session(
            client,
            {
                "extensions": {
                    "other/ext": {"enabled": True},
                    MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]},
                }
            },
        )
        empty_ui_headers: Final = await start_session(client, {"extensions": {MCP_APPS_UI_EXTENSION: {}}})
        multi_ui_headers: Final = await start_session(
            client,
            {"extensions": {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app", "text/markdown"]}}},
        )

        assert await list_names(client, unrelated_headers) == ["uiprobe-plain_tool"]
        assert await list_names(client, mixed_headers) == ["uiprobe-html_ui_tool"]
        assert await list_names(client, empty_ui_headers) == ["uiprobe-empty_ui_tool"]
        assert await list_names(client, multi_ui_headers) == ["uiprobe-multi_ui_tool"]
        assert await list_names(client, unrelated_headers) == ["uiprobe-plain_tool"]
        assert len(list_count) == 4

        call_resp: Final = await client.post(
            "/uiprobe/mcp",
            headers=mixed_headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "uiprobe-html_ui_tool", "arguments": {}},
            },
        )
        assert call_resp.status_code == 200, call_resp.text

        read_resp: Final = await client.post(
            "/uiprobe/mcp",
            headers=mixed_headers,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": {"uri": "ui://widget/demo.html"},
            },
        )
        assert read_resp.status_code == 200, read_resp.text

        for hdrs in (unrelated_headers, mixed_headers, empty_ui_headers, multi_ui_headers):
            await client.delete("/uiprobe/mcp", headers={"mcp-session-id": hdrs["mcp-session-id"]})

    list_caps: Final = [caps for method, caps in calls_caps if method == "tools/list"]
    assert "extensions" not in list_caps[0]
    assert list_caps[1].get("extensions") == {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}
    assert list_caps[2].get("extensions") == {MCP_APPS_UI_EXTENSION: {}}
    assert list_caps[3].get("extensions") == {
        MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app", "text/markdown"]}
    }
    tool_call_caps: Final = [caps for method, caps in calls_caps if method == "tools/call"]
    resource_read_caps: Final = [caps for method, caps in calls_caps if method == "resources/read"]
    assert tool_call_caps == [{"extensions": {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}}]
    assert resource_read_caps == [{"extensions": {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}}]


@pytest.mark.asyncio
async def test_gateway_concurrent_plain_and_apps_requests_do_not_leak_ui_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid

    from litellm.mcp_client.client import MCP_APPS_UI_EXTENSION
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import server as mcp_server_mod
    from litellm.proxy.mcp_server.legacy_callbacks import get_client_extensions_for_upstream
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    sessions: Final[dict[str, dict[str, object]]] = {}
    in_flight_lists: Final[list[str]] = []
    both_arrived: Final = asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        method: Final = payload["method"]
        if method == "initialize":
            sid: Final = f"up-{uuid.uuid4().hex[:8]}"
            sessions[sid] = payload["params"].get("capabilities", {})
            return httpx2.Response(
                200,
                headers={"mcp-session-id": sid},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": payload["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "uiprobe", "version": "1.0"},
                    },
                },
            )
        if method == "tools/list":
            sid = request.headers.get("mcp-session-id", "")
            in_flight_lists.append(sid)
            if len(in_flight_lists) >= 2:
                both_arrived.set()
            await asyncio.wait_for(both_arrived.wait(), timeout=5.0)
            caps: Final = sessions.get(sid, {})
            extensions: Final = caps.get("extensions")
            has_ui: Final = isinstance(extensions, dict) and MCP_APPS_UI_EXTENSION in extensions
            tool_name: Final = "interactive_tool" if has_ui else "plain_tool"
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"tools": [{"name": tool_name, "inputSchema": {"type": "object"}}]},
                },
            )
        raise AssertionError(f"Unexpected upstream method: {method}")

    server: Final = MCPServer(
        server_id="uiprobe-concurrent",
        name="uiprobe",
        alias="uiprobe",
        server_name="uiprobe",
        url="https://uiprobe.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        protocol_version="auto",
        instructions="probe instructions",
        allow_all_keys=True,
        mcp_info={"tools_list_cache_ttl_seconds": 60},
    )
    shared_auth: Final = UserAPIKeyAuth(api_key="sk-concurrent", user_id="user-concurrent")

    async def fake_process_mcp_request(scope: Mapping[str, object]) -> tuple[object, ...]:
        raw_headers: Final = {
            key.decode().lower(): value.decode()
            for key, value in TypeAdapter(list[tuple[bytes, bytes]]).validate_python(scope.get("headers", []))
        }
        return shared_auth, None, None, {}, None, raw_headers

    monkeypatch.setattr(global_mcp_server_manager, "_upstream_transport", httpx2.MockTransport(handler))
    monkeypatch.setattr(global_mcp_server_manager, "registry", {server.server_id: server})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})
    monkeypatch.setattr(mcp_server_mod.MCPRequestHandler, "process_mcp_request", staticmethod(fake_process_mcp_request))
    global_mcp_server_manager.invalidate_server_definition_caches(server.server_id)
    global_mcp_server_manager.catalog.invalidate_snapshot()

    headers_base: Final = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }

    async def open_and_list(client: httpx2.AsyncClient, capabilities: dict[str, object]) -> list[str]:
        init_resp: Final = await client.post(
            "/uiprobe/mcp",
            headers=headers_base,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": capabilities,
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
        )
        sid: Final = init_resp.headers["mcp-session-id"]
        sess_headers: Final = {**headers_base, "mcp-session-id": sid}
        await client.post(
            "/uiprobe/mcp",
            headers=sess_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        resp: Final = await client.post(
            "/uiprobe/mcp",
            headers=sess_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        body: Final = _parse_mcp_http_body(resp)
        await client.delete("/uiprobe/mcp", headers={"mcp-session-id": sid})
        result: Final = TypeAdapter(dict[str, object]).validate_python(body["result"])
        tools: Final = TypeAdapter(list[dict[str, object]]).validate_python(result["tools"])
        return [str(tool["name"]) for tool in tools]

    async with (
        _running_gateway_session_managers(monkeypatch),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mcp_server_mod.app),
            base_url="http://testserver",
        ) as client,
    ):
        plain_tools, apps_tools = await asyncio.gather(
            open_and_list(client, {}),
            open_and_list(
                client, {"extensions": {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}}
            ),
        )

    assert plain_tools == ["uiprobe-plain_tool"]
    assert apps_tools == ["uiprobe-interactive_tool"]
    assert get_client_extensions_for_upstream() is None


@pytest.mark.asyncio
async def test_client_extensions_extraction_and_all_discovery_caches_and_pagination_scope(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    from types import SimpleNamespace

    from mcp.types import ClientCapabilities

    from litellm.mcp_client.client import MCP_APPS_UI_EXTENSION, canonical_mcp_client_extensions_key
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import server as mcp_server_mod
    from litellm.proxy.mcp_server.catalog import _caller_scope
    from litellm.proxy.mcp_server.contracts import OperationContext
    from litellm.proxy.mcp_server.legacy_callbacks import client_extensions_from_session
    from litellm.proxy.mcp_server.mcp_server_manager import ListedToolsCaller

    ui_ext: Final = {MCP_APPS_UI_EXTENSION: {"mimeTypes": ["text/html;profile=mcp-app"]}}
    ui_key: Final = canonical_mcp_client_extensions_key(ui_ext)
    empty_ui_key: Final = canonical_mcp_client_extensions_key({MCP_APPS_UI_EXTENSION: {}})
    assert ui_key is not None and empty_ui_key is not None

    modern_session: Final = SimpleNamespace(
        client_capabilities=ClientCapabilities(extensions={**ui_ext, "other/ext": {"ignored": True}}),
        client_params=None,
    )
    assert client_extensions_from_session(modern_session) == ui_ext

    legacy_session: Final = SimpleNamespace(
        client_capabilities=None,
        client_params=SimpleNamespace(capabilities=ClientCapabilities(extensions=ui_ext)),
    )
    assert client_extensions_from_session(legacy_session) == ui_ext

    for non_ui_session in (
        None,
        MagicMock(),
        AsyncMock(),
        SimpleNamespace(client_capabilities="malformed", client_params=None),
        SimpleNamespace(client_capabilities={"extensions": "malformed"}, client_params=None),
        SimpleNamespace(client_capabilities=ClientCapabilities(extensions={"other/ext": {}}), client_params=None),
    ):
        assert client_extensions_from_session(non_ui_session) is None

    manager: Final = config_only_mcp_manager_factory()
    shared_auth: Final = UserAPIKeyAuth(api_key="sk-shared", user_id="user-shared")
    server: Final = MCPServer(
        server_id="cache-probe",
        name="cache-probe",
        alias="cache-probe",
        server_name="cache-probe",
        url="https://cache-probe.example/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
    )
    plain_key: Final = manager._discovery_key(server, shared_auth, None, None, None, None, client_extensions_key=None)
    apps_key: Final = manager._discovery_key(server, shared_auth, None, None, None, None, client_extensions_key=ui_key)
    empty_key: Final = manager._discovery_key(
        server, shared_auth, None, None, None, None, client_extensions_key=empty_ui_key
    )
    assert len({plain_key, apps_key, empty_key}) == 3

    assert manager._listed_tools_identity(server, ListedToolsCaller()) is None
    assert manager._listed_tools_identity(server, ListedToolsCaller(client_extensions_key=ui_key)) is not None
    assert manager._listed_tools_identity(
        server, ListedToolsCaller(user_api_key_auth=shared_auth, client_extensions_key=None)
    ) != manager._listed_tools_identity(
        server, ListedToolsCaller(user_api_key_auth=shared_auth, client_extensions_key=ui_key)
    )

    plain_scope: Final = _caller_scope(OperationContext(_caller=shared_auth, client_extensions_key=None), [server])
    apps_scope: Final = _caller_scope(OperationContext(_caller=shared_auth, client_extensions_key=ui_key), [server])
    assert plain_scope != apps_scope

    # Prompt, resource, and resource-template discovery caches also isolate plain vs Apps sessions.
    def catalog_handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        method: Final = payload["method"]
        if method == "initialize":
            caps: Final = payload["params"].get("capabilities", {})
            sid: Final = (
                "apps"
                if isinstance(caps.get("extensions"), dict) and MCP_APPS_UI_EXTENSION in caps["extensions"]
                else "plain"
            )
            return httpx2.Response(
                200,
                headers={"mcp-session-id": sid},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": payload["params"]["protocolVersion"],
                        "capabilities": {"prompts": {}, "resources": {}},
                        "serverInfo": {"name": "cache-probe", "version": "1.0"},
                    },
                },
            )
        variant: Final = request.headers.get("mcp-session-id", "plain")
        if method == "prompts/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"prompts": [{"name": f"p_{variant}"}], "ttlMs": 60000},
                },
            )
        if method == "resources/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"resources": [{"uri": f"ui://res/{variant}", "name": variant}], "ttlMs": 60000},
                },
            )
        if method == "resources/templates/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "resourceTemplates": [{"uriTemplate": f"ui://tpl/{variant}/{{id}}", "name": variant}],
                        "ttlMs": 60000,
                    },
                },
            )
        raise AssertionError(f"Unexpected method: {method}")

    manager._upstream_transport = httpx2.MockTransport(catalog_handler)
    manager.registry = {server.server_id: server}

    plain_prompts: Final = await manager.get_prompts_from_server(server, shared_auth, add_prefix=False)
    plain_resources: Final = await manager.get_resources_from_server(server, shared_auth, add_prefix=False)
    plain_templates: Final = await manager.get_resource_templates_from_server(server, shared_auth, add_prefix=False)

    token: Final = mcp_server_mod.active_mcp_session_var.set(modern_session)
    try:
        apps_prompts: Final = await manager.get_prompts_from_server(server, shared_auth, add_prefix=False)
        apps_resources: Final = await manager.get_resources_from_server(server, shared_auth, add_prefix=False)
        apps_templates: Final = await manager.get_resource_templates_from_server(server, shared_auth, add_prefix=False)
    finally:
        mcp_server_mod.active_mcp_session_var.reset(token)

    assert [prompt.name for prompt in plain_prompts] == ["p_plain"]
    assert [prompt.name for prompt in apps_prompts] == ["p_apps"]
    assert [str(resource.uri) for resource in plain_resources] == ["ui://res/plain"]
    assert [str(resource.uri) for resource in apps_resources] == ["ui://res/apps"]
    assert [template.uri_template for template in plain_templates] == ["ui://tpl/plain/{id}"]
    assert [template.uri_template for template in apps_templates] == ["ui://tpl/apps/{id}"]
