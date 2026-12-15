import asyncio
import contextlib
import contextvars
import functools
import json
import os
from collections.abc import AsyncIterator, Awaitable, Coroutine, Iterator, Sequence
from datetime import datetime, timedelta
from itertools import count
from types import SimpleNamespace
from typing import Callable, Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
from fastapi import HTTPException
from mcp import ReadResourceResult, Resource
from mcp.server.context import ServerRequestContext
from mcp.server.models import InitializationOptions
from mcp.types import (
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    BlobResourceContents,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    Prompt,
    ResourceTemplate,
    TextContent,
    TextResourceContents,
    Tool,
)
from mcp.types import Tool as MCPTool
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS, LATEST_HANDSHAKE_VERSION, MODERN_PROTOCOL_VERSIONS
from pydantic import JsonValue, TypeAdapter
from starlette.types import Message, Receive, Scope, Send

from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.proxy._types import (
    LiteLLM_MCPServerTable,
    LitellmUserRoles,
    MCPTransport,
    UserAPIKeyAuth,
)
from litellm.proxy.mcp_server import mcp_server_manager as mcp_manager_module
from litellm.proxy.mcp_server import operations as mcp_operations
from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import ListedToolsCaller, MCPServerManager
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPOAuthMetadata, MCPServer, PinnedMCPTool
from tests.unit.proxy.mcp_server.test_mcp_server_manager import (
    _declaring_instructions,
    _discovery_server,
    _DiscoveryClock,
    _DiscoveryUpstream,
    _list_discovery_tools,
    _server_with_tools_list_ttl,
)


def test_mcp_available_on_sdk2():
    from importlib.metadata import version

    from packaging.version import Version

    from litellm.proxy.mcp_server.server import MCP_AVAILABLE

    assert Version("2.2.0") <= Version(version("mcp")) < Version("3")
    assert MCP_AVAILABLE is True


def _rendered_log_message(call):
    message = str(call.args[0])
    values = call.args[1:]
    return message % values if values else message


@pytest.fixture(autouse=True)
def cleanup_mcp_global_state():
    """Clean up MCP global state before and after each test.

    This fixture ensures test isolation when running with pytest-xdist
    parallel execution. Without this, global_mcp_server_manager state
    can leak between tests causing mock assertion failures.
    """
    try:
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        for slot in global_mcp_server_manager._oauth_discovery_slots:
            if slot.task is not None and not slot.task.done():
                slot.task.cancel()
        global_mcp_server_manager.registry.clear()
        global_mcp_server_manager.tool_name_to_mcp_server_name_mapping.clear()
        global_mcp_server_manager._oauth_discovery_slots = ()
        yield
        for slot in global_mcp_server_manager._oauth_discovery_slots:
            if slot.task is not None and not slot.task.done():
                slot.task.cancel()
        global_mcp_server_manager.registry.clear()
        global_mcp_server_manager.tool_name_to_mcp_server_name_mapping.clear()
        global_mcp_server_manager._oauth_discovery_slots = ()
    except ImportError:
        # MCP not available, skip cleanup
        yield


def _listing_client() -> AsyncMock:
    client: Final = AsyncMock()
    client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    return client


def _call_tool_params(name, arguments=None):
    from mcp.types import CallToolRequestParams

    return CallToolRequestParams(name=name, arguments=arguments)


def _paged_params():
    from mcp.types import PaginatedRequestParams

    return PaginatedRequestParams()


@pytest.mark.asyncio
async def test_mcp_server_tool_call_body_contains_request_data(_mcp_request_ctx):
    """Test that proxy_server_request body contains name and arguments"""
    try:
        from litellm.proxy.mcp_server.server import (
            mcp_server_tool_call,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Setup test data
    tool_name = "test_tool"
    tool_arguments = {"param1": "value1", "param2": 123}

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    # Mock the add_litellm_data_to_request function to capture the data
    captured_data = {}

    async def mock_add_litellm_data_to_request(data, request, user_api_key_dict, proxy_config, **kwargs):
        captured_data.update(data)
        # Simulate the proxy_server_request creation
        captured_data["proxy_server_request"] = {
            "url": str(request.url),
            "method": request.method,
            "headers": {},
            "body": data.copy(),  # This is what we want to test
        }
        return captured_data

    # Mock the call_mcp_tool function to avoid actual tool execution
    async def mock_call_mcp_tool(*args, **kwargs):
        return [{"type": "text", "text": "mocked response"}]

    with patch(
        "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
        mock_add_litellm_data_to_request,
    ):
        with patch(
            "litellm.proxy.mcp_server.operations.call_mcp_tool",
            mock_call_mcp_tool,
        ):
            with patch(
                "litellm.proxy.proxy_server.proxy_config",
                MagicMock(),
            ):
                # Call the function
                await mcp_server_tool_call(_mcp_request_ctx(), _call_tool_params(tool_name, tool_arguments))

    # Verify the body contains the expected data
    assert "proxy_server_request" in captured_data
    assert "body" in captured_data["proxy_server_request"]

    body = captured_data["proxy_server_request"]["body"]
    assert body["name"] == tool_name
    assert body["arguments"] == tool_arguments


@pytest.mark.asyncio
async def test_mcp_server_tool_call_forwards_client_headers_to_logging(_mcp_request_ctx):
    """The MCP protocol path must hand the connection's client headers to the pre-call
    pipeline, so logging callbacks and guardrails see them the way the REST path does."""
    try:
        from litellm.proxy.mcp_server.server import (
            mcp_server_tool_call,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    set_auth_context(
        UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
        raw_headers={
            "x-nuid": "nuid-1",
            "x-app-id": "app-1",
            "content-length": "42",
            "x-forwarded-for": "9.9.9.9",
        },
        client_ip="1.2.3.4",
    )

    captured_headers = {}

    async def mock_add_litellm_data_to_request(data, request, user_api_key_dict, proxy_config, **kwargs):
        captured_headers.update(request.headers)
        return data

    async def mock_call_mcp_tool(*args, **kwargs):
        return [{"type": "text", "text": "mocked response"}]

    with patch(
        "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
        mock_add_litellm_data_to_request,
    ):
        with patch(
            "litellm.proxy.mcp_server.operations.call_mcp_tool",
            mock_call_mcp_tool,
        ):
            with patch("litellm.proxy.proxy_server.proxy_config", MagicMock()):
                await mcp_server_tool_call(_mcp_request_ctx(), _call_tool_params("test_tool", {"param": "value"}))

    assert captured_headers.get("x-nuid") == "nuid-1"
    assert captured_headers.get("x-app-id") == "app-1"
    assert "content-length" not in captured_headers
    assert captured_headers.get("x-forwarded-for") == "1.2.3.4"


@pytest.mark.asyncio
async def test_mcp_server_tool_call_strips_custom_litellm_key_header(_mcp_request_ctx):
    """The deployment can rename the proxy key header via general_settings.litellm_key_header_name.
    The pre-call pipeline only knows that name if it is passed in, so without it the virtual key
    reaches metadata.headers and proxy_server_request.headers in plaintext."""
    try:
        from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
        from litellm.proxy.mcp_server.server import (
            mcp_server_tool_call,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    set_auth_context(
        UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
        raw_headers={"x-company-key": "sk-proxy-secret", "x-nuid": "nuid-1"},
        client_ip="1.2.3.4",
    )

    captured_data = {}

    async def capturing_add_litellm_data_to_request(**kwargs):
        data = await add_litellm_data_to_request(**kwargs)
        captured_data.update(data)
        return data

    async def mock_call_mcp_tool(*args, **kwargs):
        return [{"type": "text", "text": "mocked response"}]

    with patch(
        "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
        capturing_add_litellm_data_to_request,
    ):
        with patch(
            "litellm.proxy.mcp_server.operations.call_mcp_tool",
            mock_call_mcp_tool,
        ):
            with patch("litellm.proxy.proxy_server.proxy_config", MagicMock()):
                with patch.dict(
                    "litellm.proxy.proxy_server.general_settings",
                    {"litellm_key_header_name": "x-company-key"},
                    clear=False,
                ):
                    await mcp_server_tool_call(_mcp_request_ctx(), _call_tool_params("test_tool", {"param": "value"}))

    metadata_headers = captured_data["metadata"]["headers"]
    assert metadata_headers.get("x-nuid") == "nuid-1"
    assert "x-company-key" not in metadata_headers
    assert "x-company-key" not in captured_data["proxy_server_request"]["headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("required_scope, http_transport", [(None, False), (None, True), ("tools.write", True)])
async def test_mcp_server_tool_call_relays_upstream_auth_error_as_iserror(
    _mcp_request_ctx, required_scope, http_transport
):
    from starlette.requests import Request

    from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse

    status_code = 403 if required_scope is not None else 401
    send = AsyncMock()
    response = OAuthScopeResponse(send, "https://gateway.example", "/mcp/pt")
    request = Request({"type": "http", "headers": [], SCOPE_RESPONSE_KEY: response})
    headers: Final = asyncio.create_task(response({"type": "http.response.start", "status": 200, "headers": []}))
    try:
        from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
        from litellm.proxy.mcp_server.server import (
            mcp_server_tool_call,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    set_auth_context(UserAPIKeyAuth(api_key="test_key", user_id="test_user"))

    async def mock_add_litellm_data_to_request(data, request, user_api_key_dict, proxy_config, **kwargs):
        return data

    async def mock_call_mcp_tool(*args, **kwargs):
        raise MCPUpstreamAuthError(
            status_code=status_code, www_authenticate=None, server_name="pt", required_scope=required_scope
        )

    mock_logger = MagicMock()
    with patch(
        "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
        mock_add_litellm_data_to_request,
    ):
        with patch(
            "litellm.proxy.mcp_server.operations.call_mcp_tool",
            mock_call_mcp_tool,
        ):
            with patch("litellm.proxy.proxy_server.proxy_config", MagicMock()):
                with patch("litellm.proxy.mcp_server.operations.verbose_logger", mock_logger):
                    result = await mcp_server_tool_call(
                        _mcp_request_ctx(request=request if http_transport else None),
                        _call_tool_params("test_tool", {"param": "value"}),
                    )

    assert result.is_error is True
    # The dedicated MCPUpstreamAuthError branch (not the generic Exception fallthrough) produces this
    # specific message and logs at info, never a traceback via verbose_logger.exception.
    assert "upstream authentication required" in result.content[0].text
    assert str(status_code) in result.content[0].text
    exception_calls = [str(c.args[0]) for c in mock_logger.exception.call_args_list if c.args]
    assert not any("mcp_server_tool_call" in m for m in exception_calls), (
        "must not log a traceback for the expected re-auth"
    )
    info_calls = [str(c.args[0]) for c in mock_logger.info.call_args_list if c.args]
    assert any("Upstream auth failure" in m for m in info_calls)
    response.allow()
    await headers
    await response({"type": "http.response.body", "body": b"tool error"})
    start = send.await_args_list[0].args[0]
    assert start["status"] == (403 if required_scope is not None else 200)
    if required_scope is not None:
        assert b'error="insufficient_scope"' in dict(start["headers"])[b"www-authenticate"]


def test_prepare_mcp_server_headers_case_insensitive_extra_headers():
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    server = MCPServer(
        server_id="server-case",
        name="server",
        transport=MCPTransport.http,
        extra_headers=["Authorization"],
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=None,
        raw_headers={
            "x-litellm-api-key": "Bearer sk-litellm-key",
            "authorization": "Bearer token",
        },
    )

    assert server_auth_header is None
    assert extra_headers == {"Authorization": "Bearer token"}


def test_prepare_mcp_server_headers_group_header_defaults_for_members_only():
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    def server(alias: str, group: str) -> MCPServer:
        return MCPServer(
            server_id=f"server-{alias}",
            name=alias,
            alias=alias,
            transport=MCPTransport.http,
            access_groups=[group],
        )

    mcp_server_auth_headers = {
        "shared": {"Authorization": "Bearer group-token"},
        "beta": {"Authorization": "Bearer beta-token"},
    }

    def resolve(mcp_server: MCPServer):
        server_auth_header, _ = _prepare_mcp_server_headers(
            server=mcp_server,
            mcp_server_auth_headers=mcp_server_auth_headers,
            mcp_auth_header=None,
            oauth2_headers=None,
            raw_headers={"x-litellm-api-key": "Bearer sk-litellm-key"},
        )
        return server_auth_header

    assert resolve(server("alpha", "shared")) == {"Authorization": "Bearer group-token"}
    assert resolve(server("beta", "shared")) == {"Authorization": "Bearer beta-token"}
    assert resolve(server("gamma", "other")) is None


def test_prepare_mcp_server_headers_passthrough_strips_authorization_without_admission_header():
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    server = MCPServer(
        server_id="server-passthrough-no-admission",
        name="server",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization", "x-request-id"],
        oauth_passthrough=True,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=None,
        raw_headers={
            "authorization": "Bearer sk-litellm-key",
            "x-request-id": "req-789",
        },
    )

    assert server_auth_header is None
    assert extra_headers == {"x-request-id": "req-789"}


def test_prepare_mcp_server_headers_passthrough_forwards_authorization_for_anonymous_admission():
    """Cold-start return per RFC 9728: client admits anonymously through
    the pass-through fallback in :meth:`MCPRequestHandler.process_mcp_request`
    (``user_api_key_auth.api_key is None``) and the ``Authorization`` bearer
    is the upstream OAuth token — it must be forwarded, not stripped."""
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    from litellm.proxy._types import UserAPIKeyAuth

    server = MCPServer(
        server_id="server-passthrough-anon-admission",
        name="server",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization", "x-request-id"],
        oauth_passthrough=True,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=None,
        raw_headers={
            "authorization": "Bearer upstream-oauth-token",
            "x-request-id": "req-790",
        },
        user_api_key_auth=UserAPIKeyAuth(),
    )

    assert server_auth_header is None
    assert extra_headers == {
        "Authorization": "Bearer upstream-oauth-token",
        "x-request-id": "req-790",
    }


def test_prepare_mcp_server_headers_passthrough_strips_authorization_for_authenticated_admission():
    """When admission validated ``Authorization`` as a LiteLLM key
    (``user_api_key_auth.api_key`` is set, no explicit ``x-litellm-api-key``),
    the bearer must still be stripped to avoid leaking the gateway key
    upstream."""
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    from litellm.proxy._types import UserAPIKeyAuth

    server = MCPServer(
        server_id="server-passthrough-authenticated",
        name="server",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization", "x-request-id"],
        oauth_passthrough=True,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=None,
        raw_headers={
            "authorization": "Bearer sk-litellm-key",
            "x-request-id": "req-791",
        },
        user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-key"),
    )

    assert server_auth_header is None
    assert extra_headers == {"x-request-id": "req-791"}


def test_prepare_mcp_server_headers_oauth2_m2m_omits_litellm_caller_authorization():
    """M2M OAuth must not put caller Bearer (LiteLLM API key) into extra_headers (#23652)."""
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    server = MCPServer(
        server_id="m2m-server",
        name="m2m",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="client_credentials",
        token_url="https://auth.example.com/token",
    )
    caller_key = {"Authorization": "Bearer sk-litellm-caller"}

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=caller_key,
        raw_headers=None,
    )

    assert server_auth_header is None
    assert extra_headers is None


def test_prepare_mcp_server_headers_oauth2_interactive_drops_caller_authorization():
    """A v2-migrated interactive OAuth (authorization_code) server must NOT forward the
    caller's Authorization: the resolver injects the stored per-user token, so a
    caller-supplied bearer must not override another user's stored credential. Non-auth
    headers are still carried; only the credential is dropped."""
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    caller_oauth = {"Authorization": "Bearer caller-supplied-token"}

    server = MCPServer(
        server_id="3lo-server",
        name="3lo",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow=None,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=caller_oauth,
        raw_headers=None,
    )

    assert server_auth_header is None
    # Caller's Authorization is dropped (only key present) -> extra_headers is None.
    assert extra_headers is None


def test_prepare_mcp_server_headers_legacy_delegate_strips_admission_authorization():
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _prepare_mcp_server_headers,
    )

    server = MCPServer(
        server_id="legacy-delegate-admission",
        name="legacy-delegate",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer sk-litellm-key"},
        raw_headers={"authorization": "Bearer sk-litellm-key"},
        user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-key"),
    )

    assert server_auth_header is None
    assert extra_headers is None


def test_prepare_mcp_server_headers_legacy_delegate_preserves_separate_upstream_authorization():
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _prepare_mcp_server_headers,
    )

    server = MCPServer(
        server_id="legacy-delegate-dual-credential",
        name="legacy-delegate",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer upstream-token"},
        raw_headers={
            "x-litellm-api-key": "Bearer sk-litellm-key",
            "authorization": "Bearer upstream-token",
        },
        user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-key"),
    )

    assert server_auth_header is None
    assert extra_headers == {"Authorization": "Bearer upstream-token"}


def test_prepare_mcp_server_headers_legacy_delegate_strips_repeated_admission_key():
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _prepare_mcp_server_headers,
    )

    server = MCPServer(
        server_id="legacy-delegate-repeated-key",
        name="legacy-delegate",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer sk-litellm-key"},
        raw_headers={
            "x-litellm-api-key": "Bearer sk-litellm-key",
            "authorization": "Bearer sk-litellm-key",
        },
        user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-key"),
    )

    assert server_auth_header is None
    assert extra_headers is None


@pytest.mark.parametrize(
    "caller_fields",
    [{}, {"user_id": "jwt-user", "api_key": "upstream-jwt", "jwt_claims": {"sub": "jwt-user"}}],
    ids=["anonymous", "admitted-jwt-user"],
)
def test_prepare_mcp_server_headers_legacy_delegate_forwards_marked_upstream_authorization(
    caller_fields: dict[str, object],
) -> None:
    """When admission marked the caller's Authorization as the upstream token, a legacy delegate forwards
    it, including a JWT that also admitted the caller and would otherwise be stripped as an admission JWT."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _prepare_mcp_server_headers,
    )

    server = MCPServer(
        server_id="legacy-delegate-marked",
        name="legacy-delegate",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
    )
    caller: Final = UserAPIKeyAuth.model_validate(caller_fields).model_copy(
        update={"mcp_forwards_caller_authorization": True}
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer upstream-jwt"},
        raw_headers={"authorization": "Bearer upstream-jwt"},
        user_api_key_auth=caller,
    )

    assert server_auth_header is None
    assert extra_headers == {"Authorization": "Bearer upstream-jwt"}


def test_prepare_mcp_server_headers_forwarding_marker_is_ignored_off_legacy_delegates() -> None:
    """The forwarding marker only applies to legacy delegates, so it can never carry a LiteLLM key to an
    oauth_delegate upstream."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _prepare_mcp_server_headers,
    )

    server = MCPServer(
        server_id="oauth-delegate-marked",
        name="oauth-delegate",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
    )
    caller: Final = UserAPIKeyAuth(api_key="sk-litellm-key").model_copy(
        update={"mcp_forwards_caller_authorization": True}
    )

    _, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer sk-litellm-key"},
        raw_headers={"authorization": "Bearer sk-litellm-key"},
        user_api_key_auth=caller,
    )

    assert extra_headers is None


def test_prepare_mcp_server_headers_m2m_skips_authorization_from_raw_extra_headers():
    """M2M must not merge caller Authorization from raw_headers when extra_headers lists it."""
    try:
        from litellm.proxy.mcp_server.server import (
            _prepare_mcp_server_headers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    server = MCPServer(
        server_id="m2m-raw",
        name="m2m",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="client_credentials",
        token_url="https://auth.example.com/token",
        extra_headers=["Authorization", "X-Custom"],
    )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer sk-9876"},
        raw_headers={
            "authorization": "Bearer sk-9876",
            "x-custom": "trace",
        },
    )

    assert server_auth_header is None
    assert extra_headers is not None
    assert "Authorization" not in extra_headers
    assert extra_headers.get("X-Custom") == "trace"


def _client_forwarded_mode_server(server_id: str, auth_type) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=server_id,
        transport=MCPTransport.http,
        auth_type=auth_type,
    )


def _prepare_headers_in_scope(server: MCPServer, scope_servers):
    from litellm.proxy.mcp_server.server import (
        _prepare_mcp_server_headers,
    )

    return _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers={"Authorization": "Bearer upstream-token"},
        raw_headers={
            "x-litellm-api-key": "Bearer sk-litellm-key",
            "authorization": "Bearer upstream-token",
        },
        user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-key"),
        scope_servers=scope_servers,
    )


def test_prepare_mcp_server_headers_withholds_global_authorization_when_scope_fans_out():
    """One caller bearer must not be replayed against multiple upstreams (RFC 9700
    cross-resource replay): in a fan-out scope with a second Authorization-consuming
    server, the client-forwarded modes get no global Authorization."""
    delegate = _client_forwarded_mode_server("od-fanout", MCPAuth.oauth_delegate)
    second_consumer = _client_forwarded_mode_server("tp-fanout", MCPAuth.true_passthrough)

    _, extra_headers = _prepare_headers_in_scope(delegate, [delegate, second_consumer])

    assert not extra_headers or "authorization" not in {k.lower() for k in extra_headers}


def test_prepare_mcp_server_headers_forwards_global_authorization_to_sole_consumer():
    """Non-consuming servers (static api_key) in scope do not make the forward ambiguous."""
    delegate = _client_forwarded_mode_server("od-sole", MCPAuth.oauth_delegate)
    static_server = MCPServer(
        server_id="static-api-key",
        name="static-api-key",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="static-key",
    )

    _, extra_headers = _prepare_headers_in_scope(delegate, [delegate, static_server])

    assert extra_headers == {"Authorization": "Bearer upstream-token"}


def test_prepare_mcp_server_headers_scope_counts_legacy_delegate_as_consumer():
    """Legacy upstream-delegated oauth2 servers still receive the caller's Authorization on the
    v1 path, so their presence in scope must suppress the new modes' forward too."""
    delegate = _client_forwarded_mode_server("od-vs-legacy", MCPAuth.oauth_delegate)
    legacy_delegate = MCPServer(
        server_id="legacy-delegate",
        name="legacy-delegate",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
    )

    _, extra_headers = _prepare_headers_in_scope(delegate, [delegate, legacy_delegate])

    assert not extra_headers or "authorization" not in {k.lower() for k in extra_headers}


def test_prepare_mcp_server_headers_fanout_withhold_survives_extra_headers_loop():
    """Regression: when fan-out withholds the request-wide Authorization from a client-forwarded
    server, the later server.extra_headers copy loop must not re-add it from raw_headers even if
    the server lists Authorization in extra_headers. Otherwise one bearer is replayed across every
    consuming upstream in the scope (the exact cross-resource replay the withholding prevents)."""
    delegate = MCPServer(
        server_id="od-extra-hdr",
        name="od-extra-hdr",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        extra_headers=["Authorization"],
    )
    second_consumer = _client_forwarded_mode_server("tp-peer", MCPAuth.true_passthrough)

    _, extra_headers = _prepare_headers_in_scope(delegate, [delegate, second_consumer])

    assert not extra_headers or "authorization" not in {k.lower() for k in extra_headers}


def test_prepare_mcp_server_headers_sole_consumer_still_forwards_via_extra_headers():
    """Guard the fix does not over-withhold: with no second consumer in scope, a client-forwarded
    server that lists Authorization in extra_headers still forwards the caller's bearer."""
    delegate = MCPServer(
        server_id="od-extra-sole",
        name="od-extra-sole",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        extra_headers=["Authorization"],
    )
    static_server = MCPServer(
        server_id="static-peer",
        name="static-peer",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="static-key",
    )

    _, extra_headers = _prepare_headers_in_scope(delegate, [delegate, static_server])

    assert extra_headers is not None
    assert extra_headers.get("Authorization") == "Bearer upstream-token"


@pytest.mark.asyncio
async def test_call_tool_m2m_skips_authorization_headers():
    """M2M call_tool must not forward caller Authorization in oauth2/raw headers."""
    try:
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    manager = MCPServerManager()
    server = MCPServer(
        server_id="m2m-call-tool",
        name="m2m-call-tool",
        server_name="m2m-call-tool",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="client_credentials",
        token_url="https://auth.example.com/token",
        client_id="cid",
        client_secret="csecret",
        extra_headers=["Authorization", "X-Custom"],
    )

    mock_client = MagicMock()
    mock_client.call_tool = AsyncMock(return_value=MagicMock())

    with patch.object(manager, "create_mcp_client", new=AsyncMock(return_value=mock_client)) as create_client_mock:
        await manager._call_regular_mcp_tool(
            mcp_server=server,
            original_tool_name="echo",
            arguments={"message": "hello"},
            tasks=[],
            mcp_auth_header=None,
            mcp_server_auth_headers=None,
            oauth2_headers={"Authorization": "Bearer sk-9876"},
            raw_headers={"authorization": "Bearer sk-9876", "x-custom": "trace"},
            proxy_logging_obj=None,
        )

    create_kwargs = create_client_mock.await_args.kwargs
    extra_headers = create_kwargs["extra_headers"] or {}
    assert "Authorization" not in extra_headers
    assert extra_headers.get("X-Custom") == "trace"


@pytest.mark.asyncio
async def test_get_prompts_from_mcp_servers_success():
    try:
        from litellm.proxy.mcp_server.server import (
            _get_prompts_from_mcp_servers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")

    server_a = MagicMock(name="server_a_obj")
    server_a.name = "server_a"
    server_a.alias = "server_a"
    server_a.server_name = "server_a"
    server_a.server_id = "a"
    server_a.auth_type = None
    server_a.extra_headers = None

    server_b = MagicMock(name="server_b_obj")
    server_b.name = "server_b"
    server_b.alias = "server_b"
    server_b.server_name = "server_b"
    server_b.server_id = "b"
    server_b.auth_type = None
    server_b.extra_headers = None

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            AsyncMock(return_value=[server_a, server_b]),
        ) as mock_allowed,
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ) as mock_headers,
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
    ):
        mock_manager.get_prompts_from_server = AsyncMock(
            side_effect=[
                [Prompt(name="hello", description="hi")],
                [Prompt(name="howdy", description="hey")],
            ]
        )

        prompts = await _get_prompts_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    mock_allowed.assert_awaited_once()
    assert mock_headers.call_count == 2
    assert mock_manager.get_prompts_from_server.await_count == 2
    assert {prompt.name for prompt in prompts} == {"hello", "howdy"}


@pytest.mark.asyncio
async def test_get_resources_from_mcp_servers_success():
    try:
        from litellm.proxy.mcp_server.server import (
            _get_resources_from_mcp_servers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="user")

    server_a = MagicMock(name="server_a_obj")
    server_a.name = "server_a"
    server_a.alias = "server_a"
    server_a.server_name = "server_a"
    server_a.server_id = "a"
    server_a.auth_type = None
    server_a.extra_headers = None

    server_b = MagicMock(name="server_b_obj")
    server_b.name = "server_b"
    server_b.alias = "server_b"
    server_b.server_name = "server_b"
    server_b.server_id = "b"
    server_b.auth_type = None
    server_b.extra_headers = None

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            AsyncMock(return_value=[server_a, server_b]),
        ) as mock_allowed,
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ) as mock_headers,
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
    ):
        mock_manager.get_resources_from_server = AsyncMock(
            side_effect=[
                [
                    Resource(
                        name="resource_a",
                        uri="https://example.com/a",
                    )
                ],
                [
                    Resource(
                        name="resource_b",
                        uri="https://example.com/b",
                    )
                ],
            ]
        )

        resources = await _get_resources_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    mock_allowed.assert_awaited_once()
    assert mock_headers.call_count == 2
    assert mock_manager.get_resources_from_server.await_count == 2
    assert {resource.name for resource in resources} == {
        "resource_a",
        "resource_b",
    }


@pytest.mark.asyncio
async def test_get_resource_templates_from_mcp_servers_success():
    try:
        from litellm.proxy.mcp_server.server import (
            _get_resource_templates_from_mcp_servers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="user")

    server = MagicMock(name="server_obj")
    server.name = "server"
    server.alias = "server"
    server.server_name = "server"
    server.server_id = "server-id"
    server.auth_type = None
    server.extra_headers = None

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            AsyncMock(return_value=[server]),
        ) as mock_allowed,
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ) as mock_headers,
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
    ):
        mock_manager.get_resource_templates_from_server = AsyncMock(
            return_value=[
                ResourceTemplate(
                    name="template",
                    description="desc",
                    uriTemplate="https://example.com/resource/{id}",
                )
            ]
        )

        templates = await _get_resource_templates_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    mock_allowed.assert_awaited_once()
    mock_headers.assert_called_once()
    mock_manager.get_resource_templates_from_server.assert_awaited_once()
    assert [template.name for template in templates] == ["template"]


@pytest.mark.asyncio
async def test_mcp_get_prompt_success():
    try:
        from litellm.proxy.mcp_server.server import mcp_get_prompt
    except ImportError:
        pytest.skip("MCP server not available")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")

    server = MagicMock()
    server.name = "server_a"

    prompt_result = MagicMock(name="prompt_result")

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            AsyncMock(return_value=[server]),
        ) as mock_allowed,
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=({"Authorization": "token"}, {"X-Test": "1"}),
        ) as mock_headers,
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
    ):
        mock_manager.get_prompt_from_server = AsyncMock(return_value=prompt_result)

        result = await mcp_get_prompt(
            name="server_a-hello",  # prefixed name since server prefixes are always added
            arguments={"foo": "bar"},
            user_api_key_auth=user_api_key_auth,
        )

    mock_allowed.assert_awaited_once()
    mock_headers.assert_called_once_with(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=None,
        raw_headers=None,
        user_api_key_auth=user_api_key_auth,
    )
    mock_manager.get_prompt_from_server.assert_awaited_once_with(
        server=server,
        user_api_key_auth=user_api_key_auth,
        prompt_name="hello",
        arguments={"foo": "bar"},
        mcp_auth_header={"Authorization": "token"},
        extra_headers={"X-Test": "1"},
        raw_headers=None,
        client_ip=None,
        input_responses=None,
        request_state=None,
        allow_input_required=False,
    )
    assert result is prompt_result


@pytest.mark.asyncio
async def test_mcp_read_resource_success():
    try:
        from litellm.proxy.mcp_server.server import mcp_read_resource
    except ImportError:
        pytest.skip("MCP server not available")

    user_api_key_auth = UserAPIKeyAuth(api_key="key", user_id="user")

    server = MagicMock()
    server.name = "server"

    read_result = ReadResourceResult(
        contents=[
            TextResourceContents(
                uri="https://example.com/resource",
                text="hello world",
                mimeType="text/plain",
            )
        ]
    )

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            AsyncMock(return_value=[server]),
        ) as mock_allowed,
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=({"Authorization": "token"}, {"X-Test": "1"}),
        ) as mock_headers,
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
    ):
        mock_manager.read_resource_from_server = AsyncMock(return_value=read_result)

        result = await mcp_read_resource(
            url="https://example.com/resource",
            user_api_key_auth=user_api_key_auth,
        )

    mock_allowed.assert_awaited_once()
    mock_headers.assert_called_once_with(
        server=server,
        mcp_server_auth_headers=None,
        mcp_auth_header=None,
        oauth2_headers=None,
        raw_headers=None,
        user_api_key_auth=user_api_key_auth,
        scope_servers=(server,),
    )
    mock_manager.read_resource_from_server.assert_awaited_once_with(
        server=server,
        user_api_key_auth=user_api_key_auth,
        url="https://example.com/resource",
        mcp_auth_header={"Authorization": "token"},
        extra_headers={"X-Test": "1"},
        raw_headers=None,
        client_ip=None,
        input_responses=None,
        request_state=None,
        allow_input_required=False,
    )
    assert result is read_result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,metadata",
    (("text", {"version": "1.0", "source": "test"}), ("blob", {"encoding": "base64"}), ("text", {}), ("text", None)),
)
async def test_read_resource_preserves_content_metadata(_mcp_request_ctx, kind, metadata):
    from mcp.types import ReadResourceRequestParams

    from litellm.proxy.mcp_server import operations, server

    uri: Final = "https://example.com/resource"
    caller: Final = UserAPIKeyAuth(user_id="resource-caller")
    upstream_server: Final = MCPServer(server_id="catalog", name="catalog", transport=MCPTransport.http)
    content: Final = (
        TextResourceContents(uri=uri, text="hello world", mimeType="text/plain", meta=metadata)
        if kind == "text"
        else BlobResourceContents(uri=uri, blob="aGVsbG8=", mimeType="image/png", meta=metadata)
    )
    with (
        patch.object(
            server,
            "get_or_extract_auth_context",
            AsyncMock(return_value=(caller, None, ["catalog"], None, None, None, None)),
        ),
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[upstream_server])),
        patch.object(
            operations.global_mcp_server_manager,
            "read_resource_from_server",
            AsyncMock(return_value=ReadResourceResult(contents=[content])),
        ),
    ):
        result: Final = await server.read_resource(_mcp_request_ctx(), ReadResourceRequestParams(uri=uri))

    assert result.model_dump(mode="json", by_alias=True, exclude_none=True) == {
        "cacheScope": "private",
        "resultType": "complete",
        "ttlMs": 0,
        "contents": [
            {
                "uri": uri,
                "mimeType": "text/plain" if kind == "text" else "image/png",
                "text" if kind == "text" else "blob": "hello world" if kind == "text" else "aGVsbG8=",
                **({"_meta": metadata} if metadata is not None else {}),
            }
        ],
    }


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers_continues_when_one_server_fails():
    """Test that _get_tools_from_mcp_servers continues when one server fails"""
    try:
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    # Mock servers
    working_server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    working_server.name = "working_server"
    working_server.alias = "working"
    working_server.allowed_tools = None
    working_server.disallowed_tools = None
    working_server.server_id = "working_server"
    working_server.server_name = "working_server"
    working_server.auth_type = None
    working_server.extra_headers = None
    working_server.short_prefix = None
    working_server.tool_name_to_display_name = None
    working_server.tool_name_to_description = None

    failing_server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    failing_server.name = "failing_server"
    failing_server.alias = "failing"
    failing_server.allowed_tools = None
    failing_server.disallowed_tools = None
    failing_server.server_id = "failing_server"
    failing_server.server_name = "failing_server"
    failing_server.auth_type = None
    failing_server.extra_headers = None
    failing_server.short_prefix = None
    failing_server.tool_name_to_display_name = None
    failing_server.tool_name_to_description = None

    # Mock global_mcp_server_manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["working_server", "failing_server"])
    mock_manager.get_mcp_server_by_id = lambda server_id: (
        working_server if server_id == "working_server" else failing_server
    )
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=True,
        raw_headers=None,
        **kwargs,
    ):
        if server.name == "working_server":
            # Working server returns tools
            tool1 = Tool(name="placeholder", inputSchema={})
            tool1.name = "working_tool_1"
            tool1.description = "Working tool 1"
            tool1.input_schema = {}
            return [tool1]
        else:
            # Failing server raises an exception
            raise Exception("Server connection failed")

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        with (
            patch(
                "litellm.proxy.mcp_server.catalog.verbose_logger",
            ) as mock_logger,
            patch("litellm.proxy.mcp_server.operations.verbose_logger", mock_logger),
        ):
            # Test with server-specific auth headers
            mcp_server_auth_headers = {
                "working": {"Authorization": "Bearer working-token"},
                "failing": {"Authorization": "Bearer failing-token"},
            }

            result = await _get_tools_from_mcp_servers(
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=None,
                mcp_servers=["working_server", "failing_server"],
                mcp_server_auth_headers=mcp_server_auth_headers,
            )

            # Verify that tools from the working server are returned
            assert len(result.tools) == 1
            assert result.tools[0].name == "working_tool_1"
            assert result.outcomes["working"].tag == "ok"
            assert result.outcomes["failing"].tag == "internal"

            # Verify failure logging
            assert "Error getting tools from server failing_server: Server connection failed" in [
                _rendered_log_message(c) for c in mock_logger.exception.call_args_list if c.args
            ]

            # Verify success logging
            mock_logger.info.assert_any_call("Successfully fetched %s tools total from all MCP servers", 1)


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers_handles_all_servers_failing():
    """Test that _get_tools_from_mcp_servers handles all servers failing gracefully"""
    try:
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    # Mock servers
    failing_server1: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    failing_server1.name = "failing_server1"
    failing_server1.alias = "failing1"
    failing_server1.allowed_tools = None
    failing_server1.disallowed_tools = None
    failing_server1.server_id = "failing_server1"
    failing_server1.server_name = "failing_server1"
    failing_server1.auth_type = None
    failing_server1.extra_headers = None

    failing_server2: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    failing_server2.name = "failing_server2"
    failing_server2.alias = "failing2"
    failing_server2.allowed_tools = None
    failing_server2.disallowed_tools = None
    failing_server2.server_id = "failing_server2"
    failing_server2.server_name = "failing_server2"
    failing_server2.auth_type = None
    failing_server2.extra_headers = None

    # Mock global_mcp_server_manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["failing_server1", "failing_server2"])
    mock_manager.get_mcp_server_by_id = lambda server_id: (
        failing_server1 if server_id == "failing_server1" else failing_server2
    )
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=True,
        raw_headers=None,
        **kwargs,
    ):
        # All servers fail
        raise Exception(f"Server {server.name} connection failed")

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        with (
            patch(
                "litellm.proxy.mcp_server.catalog.verbose_logger",
            ) as mock_logger,
            patch("litellm.proxy.mcp_server.operations.verbose_logger", mock_logger),
        ):
            # Test with server-specific auth headers
            mcp_server_auth_headers = {
                "failing1": {"Authorization": "Bearer failing1-token"},
                "failing2": {"Authorization": "Bearer failing2-token"},
            }

            result = await _get_tools_from_mcp_servers(
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=None,
                mcp_servers=None,
                mcp_server_auth_headers=mcp_server_auth_headers,
            )

            # Verify that empty list is returned
            assert len(result.tools) == 0
            assert result.outcomes["failing1"].tag == "internal"
            assert result.outcomes["failing2"].tag == "internal"

            # Verify failure logging for both servers
            rendered_exceptions = [_rendered_log_message(c) for c in mock_logger.exception.call_args_list if c.args]
            assert (
                "Error getting tools from server failing_server1: Server failing_server1 connection failed"
                in rendered_exceptions
            )
            assert (
                "Error getting tools from server failing_server2: Server failing_server2 connection failed"
                in rendered_exceptions
            )

            # Verify total logging
            mock_logger.info.assert_any_call("Successfully fetched %s tools total from all MCP servers", 0)


def _denied_scope_manager(known_server_names_to_ids: dict[str, str]) -> MagicMock:
    servers = {name: MagicMock(server_id=server_id) for name, server_id in known_server_names_to_ids.items()}
    manager = MagicMock()
    manager.get_mcp_server_by_name = lambda name, client_ip=None: servers.get(name)
    return manager


def _scope_resolver(resolved_without_agent: dict[str, str], access_groups: tuple[str, ...] = ()) -> AsyncMock:
    async def resolve(user_api_key_auth, mcp_servers, client_ip=None):
        if user_api_key_auth is not None and user_api_key_auth.agent_id:
            return []
        return [
            SimpleNamespace(
                server_id=server_id,
                server_name=server_name,
                alias=None,
                short_prefix=None,
                access_groups=list(access_groups),
            )
            for server_name, server_id in resolved_without_agent.items()
        ]

    return AsyncMock(side_effect=resolve)


async def _denied_scoped_list(
    user_api_key_auth: UserAPIKeyAuth,
    mcp_servers: list[str],
    mock_manager: MagicMock,
    resolver: AsyncMock,
) -> HTTPException:
    from litellm.proxy.mcp_server.server import _get_tools_from_mcp_servers

    with (
        patch(  # test-quality-ok: the permission resolver is a module-level function; the suite's only seam
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            resolver,
        ),
        patch(  # test-quality-ok: the server registry is a module-level singleton; the suite's only seam
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
            mock_manager,
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _get_tools_from_mcp_servers(
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=None,
                mcp_servers=mcp_servers,
            )
    return exc_info.value


@pytest.mark.asyncio
async def test_scoped_list_denied_by_agent_binding_raises_403_naming_agent():
    """The agent-binding veto must raise a 403 naming the agent, never a silent 200 with no tools."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user", agent_id="agent-123")
    resolver = _scope_resolver(resolved_without_agent={"github": "srv-github"})

    denial = await _denied_scoped_list(
        user_api_key_auth, ["github"], _denied_scope_manager({"github": "srv-github"}), resolver
    )

    assert denial.status_code == 403
    message = denial.detail["error"]
    assert "MCP server 'github'" in message
    assert "agent 'agent-123'" in message
    assert "mcp_servers" in message
    rerun_auth = resolver.await_args_list[1].kwargs["user_api_key_auth"]
    assert rerun_auth.agent_id is None
    assert rerun_auth.user_id == "test_user"
    assert resolver.await_args_list[1].kwargs["mcp_servers"] == ["github"]


@pytest.mark.asyncio
async def test_empty_scope_lists_nothing_instead_of_raising_a_nameless_denial():
    """An empty ``x-mcp-servers`` header scopes to no servers; that is an empty listing, not a 403."""
    pytest.importorskip("litellm.proxy.mcp_server.server")
    from litellm.proxy.mcp_server.server import _get_tools_from_mcp_servers

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    resolver = AsyncMock(return_value=[])

    with (
        patch(  # test-quality-ok: the permission resolver is a module-level function; the suite's only seam
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            resolver,
        ),
        patch(  # test-quality-ok: the server registry is a module-level singleton; the suite's only seam
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
            _denied_scope_manager({"github": "srv-github"}),
        ),
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth, mcp_auth_header=None, mcp_servers=[]
        )

    assert listing.tools == []
    resolver.assert_awaited_once()


@pytest.mark.asyncio
async def test_scoped_list_denied_for_non_agent_key_raises_generic_403():
    """A denial for a key with no agent binding stays generic and skips the agent-stripped rerun."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    resolver = AsyncMock(return_value=[])

    denial = await _denied_scoped_list(
        user_api_key_auth, ["github"], _denied_scope_manager({"github": "srv-github"}), resolver
    )

    assert denial.status_code == 403
    message = denial.detail["error"]
    assert "github" in message
    assert "agent" not in message
    resolver.assert_awaited_once()


@pytest.mark.asyncio
async def test_scoped_list_unknown_name_raises_same_generic_403_as_unauthorized():
    """Unknown and registered-but-unauthorized names raise byte-identical generic 403s, so a
    caller cannot probe which server names exist."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user", agent_id="agent-123")

    unknown = await _denied_scoped_list(
        user_api_key_auth, ["github"], _denied_scope_manager({}), _scope_resolver(resolved_without_agent={})
    )
    unauthorized = await _denied_scoped_list(
        user_api_key_auth,
        ["github"],
        _denied_scope_manager({"github": "srv-github"}),
        _scope_resolver(resolved_without_agent={}),
    )

    assert unknown.status_code == unauthorized.status_code == 403
    assert unknown.detail["error"] == unauthorized.detail["error"]
    assert "github" in unknown.detail["error"]
    assert "agent" not in unknown.detail["error"]


@pytest.mark.asyncio
async def test_scoped_list_access_group_vetoed_by_agent_names_agent_and_group():
    """An access-group scope vetoed by the agent binding raises the 403 naming the agent and the
    group instead of the silent empty list."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user", agent_id="agent-123")

    denial = await _denied_scoped_list(
        user_api_key_auth,
        ["prod-group"],
        _denied_scope_manager({}),
        _scope_resolver(resolved_without_agent={"github": "srv-github"}, access_groups=("prod-group",)),
    )

    assert denial.status_code == 403
    message = denial.detail["error"]
    assert "access group 'prod-group'" in message
    assert "agent 'agent-123'" in message
    assert "mcp_access_groups" in message


@pytest.mark.asyncio
async def test_scoped_list_mixed_unknown_and_vetoed_group_names_the_group_that_resolved():
    """With an unknown name ahead of the agent-vetoed group in the scope, the 403 must name the group
    whose servers the key can reach, never the unknown name, or the admin is told to grant a group
    that does not exist."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user", agent_id="agent-123")

    denial = await _denied_scoped_list(
        user_api_key_auth,
        ["no-such-group", "prod-group"],
        _denied_scope_manager({}),
        _scope_resolver(resolved_without_agent={"github": "srv-github"}, access_groups=("prod-group",)),
    )

    assert denial.status_code == 403
    message = denial.detail["error"]
    assert "access group 'prod-group'" in message
    assert "no-such-group" not in message
    assert "agent 'agent-123'" in message


@pytest.mark.asyncio
async def test_scoped_list_agent_key_denied_by_key_grants_raises_generic_403():
    """When the agent-stripped rerun still resolves nothing, the 403 stays generic instead of
    blaming the agent binding."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user", agent_id="agent-123")
    resolver = _scope_resolver(resolved_without_agent={})

    denial = await _denied_scoped_list(
        user_api_key_auth, ["github"], _denied_scope_manager({"github": "srv-github"}), resolver
    )

    assert denial.status_code == 403
    message = denial.detail["error"]
    assert "github" in message
    assert "agent" not in message
    assert resolver.await_count == 2


@pytest.mark.asyncio
async def test_scoped_list_agent_veto_attributed_for_differently_cased_server_name():
    """The scope filter matches `/mcp/GitHub` to a server named `github` case-insensitively, so the
    agent-attributed 403 must match the same way instead of falling back to the generic denial."""
    pytest.importorskip("litellm.proxy.mcp_server.server")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user", agent_id="agent-123")

    denial = await _denied_scoped_list(
        user_api_key_auth,
        ["GitHub"],
        _denied_scope_manager({"github": "srv-github"}),
        _scope_resolver(resolved_without_agent={"github": "srv-github"}),
    )

    assert denial.status_code == 403
    message = denial.detail["error"]
    assert "MCP server 'GitHub'" in message
    assert "agent 'agent-123'" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("denial_at_auth", [False, True])
async def test_handle_list_tools_converts_permission_httpexception_to_mcp_error(_mcp_request_ctx, denial_at_auth):
    """The MCP protocol handler surfaces a permission HTTPException as a clean JSON-RPC error
    (MCPError, INVALID_REQUEST) carrying the denial message, instead of a raw 500."""
    try:
        from litellm.proxy.mcp_server.server import handle_list_tools
    except ImportError:
        pytest.skip("MCP server not available")

    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_REQUEST

    denial_message = "MCP server 'github' is not available to this key: the key is bound to agent 'agent-123'"
    denial = HTTPException(status_code=403, detail={"error": denial_message})

    with (
        patch(  # test-quality-ok: the protocol handler reads auth from module context; no injection seam
            "litellm.proxy.mcp_server.server.get_or_extract_auth_context",
            new=AsyncMock(
                return_value=(None, None, None, None, None, None, None), side_effect=denial if denial_at_auth else None
            ),
        ),
        patch(  # test-quality-ok: the listing helper is the handler's only collaborator; the suite's seam
            "litellm.proxy.mcp_server.operations._list_mcp_tools",
            new=AsyncMock(side_effect=denial),
        ),
    ):
        with pytest.raises(MCPError) as exc_info:
            await handle_list_tools(_mcp_request_ctx(), _paged_params())

    assert exc_info.value.error.code == INVALID_REQUEST
    assert exc_info.value.error.message == denial_message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler_name",
    [
        "list_prompts",
        "list_resources",
        "list_resource_templates",
    ],
)
async def test_rate_limited_catalog_lists_return_mcp_errors(handler_name):
    from mcp.shared.exceptions import MCPError

    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

    user_api_key_auth: Final = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    server_config: Final = MCPServer(
        server_id="rate-limited",
        name="rate-limited",
        server_name="rate-limited",
        transport=MCPTransport.http,
        rpm=1,
    )
    rate_limit_error: Final = ProxyRateLimitError(detail="server RPM exceeded")
    enforce_rate_limit: Final = AsyncMock(side_effect=rate_limit_error)
    proxy_logging: Final = MagicMock(enforce_mcp_server_rate_limits=enforce_rate_limit)
    execute_list: Final = {
        "list_prompts": mcp_operations._execute_list_prompts,
        "list_resources": mcp_operations._execute_list_resources,
        "list_resource_templates": mcp_operations._execute_list_resource_templates,
    }[handler_name]
    context: Final = mcp_operations.prepare_context(
        user_api_key_auth,
        mcp_servers=[server_config.server_id],
    )

    with (
        patch.object(mcp_operations, "_get_allowed_mcp_servers", new=AsyncMock(return_value=[server_config])),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", new=proxy_logging),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        with pytest.raises(MCPError) as exc_info:
            await execute_list(context, _paged_params())

    assert exc_info.value.error.code == INVALID_REQUEST
    assert exc_info.value.error.message == "server RPM exceeded"
    assert enforce_rate_limit.await_count == 1
    assert enforce_rate_limit.await_args.args[0].api_key == user_api_key_auth.api_key
    assert enforce_rate_limit.await_args.args[1] is server_config


@pytest.mark.asyncio
async def test_mcp_server_tool_call_renders_denial_message_not_detail_dict(_mcp_request_ctx):
    try:
        from litellm.proxy.mcp_server.server import mcp_server_tool_call
    except ImportError:
        pytest.skip("MCP server not available")

    denial_message = "MCP server 'github' is not available to this key: the key is bound to agent 'agent-123'"
    denial = HTTPException(status_code=403, detail={"error": denial_message})

    with (
        patch(  # test-quality-ok: the protocol handler reads auth from module context; no injection seam
            "litellm.proxy.mcp_server.server.get_or_extract_auth_context",
            new=AsyncMock(return_value=(None, None, None, None, None, None, None)),
        ),
        patch(  # test-quality-ok: the tool-call helper is the handler's only collaborator; the suite's seam
            "litellm.proxy.mcp_server.operations.call_mcp_tool",
            new=AsyncMock(side_effect=denial),
        ),
    ):
        result = await mcp_server_tool_call(_mcp_request_ctx(), _call_tool_params("github-search_issues", {}))

    assert result.is_error is True
    assert result.content[0].text == f"Error: {denial_message}"


@pytest.mark.asyncio
async def test_mcp_server_tool_call_body_with_none_arguments(_mcp_request_ctx):
    """Test that proxy_server_request body handles None arguments correctly"""
    try:
        from litellm.proxy.mcp_server.server import (
            mcp_server_tool_call,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Setup test data
    tool_name = "test_tool_no_args"
    tool_arguments = None

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    # Mock the add_litellm_data_to_request function to capture the data
    captured_data = {}

    async def mock_add_litellm_data_to_request(data, request, user_api_key_dict, proxy_config, **kwargs):
        captured_data.update(data)
        captured_data["proxy_server_request"] = {
            "url": str(request.url),
            "method": request.method,
            "headers": {},
            "body": data.copy(),
        }
        return captured_data

    # Mock the call_mcp_tool function
    async def mock_call_mcp_tool(*args, **kwargs):
        return [{"type": "text", "text": "mocked response"}]

    with patch(
        "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
        mock_add_litellm_data_to_request,
    ):
        with patch(
            "litellm.proxy.mcp_server.operations.call_mcp_tool",
            mock_call_mcp_tool,
        ):
            with patch(
                "litellm.proxy.proxy_server.proxy_config",
                MagicMock(),
            ):
                # Call the function
                await mcp_server_tool_call(_mcp_request_ctx(), _call_tool_params(tool_name, tool_arguments))

    # Verify the body contains the expected data
    assert "proxy_server_request" in captured_data
    assert "body" in captured_data["proxy_server_request"]

    body = captured_data["proxy_server_request"]["body"]
    assert body["name"] == tool_name
    assert body["arguments"] == tool_arguments  # Should be None


@pytest.mark.asyncio
async def test_concurrent_initialize_session_managers():
    """Test that concurrent calls to initialize_session_managers don't cause race conditions."""
    try:
        from litellm.proxy.mcp_server.server import (
            initialize_session_managers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Import the module to reset state
    import litellm.proxy.mcp_server.server as mcp_server

    # Reset state before test
    original_initialized = mcp_server._SESSION_MANAGERS_INITIALIZED
    original_session_cm = mcp_server._session_manager_cm
    original_stateful_cm = mcp_server._session_manager_stateful_cm
    original_cleanup_task = mcp_server._stateful_auth_context_cleanup_task

    try:
        mcp_server._SESSION_MANAGERS_INITIALIZED = False
        mcp_server._session_manager_cm = None
        mcp_server._session_manager_stateful_cm = None

        # Create mock context managers for all three session managers
        mock_cm_stateless = AsyncMock()
        mock_cm_stateless.__aenter__ = AsyncMock()
        mock_cm_stateless.__aexit__ = AsyncMock()

        mock_cm_stateful = AsyncMock()
        mock_cm_stateful.__aenter__ = AsyncMock()
        mock_cm_stateful.__aexit__ = AsyncMock()

        with (
            patch.object(
                mcp_server.session_manager_stateless,
                "run",
                return_value=mock_cm_stateless,
            ) as mock_stateless_run,
            patch.object(
                mcp_server.session_manager_stateful,
                "run",
                return_value=mock_cm_stateful,
            ) as mock_stateful_run,
            patch("litellm.proxy.mcp_server.operations.verbose_logger"),
        ):
            # Create multiple concurrent tasks that call initialize_session_managers
            async def init_task():
                await initialize_session_managers()
                return "success"

            # Run 10 concurrent initialization attempts
            tasks = [init_task() for _ in range(10)]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # All tasks should complete successfully (no exceptions)
            assert all(result == "success" for result in results), f"Some tasks failed: {results}"

            # Each session manager.run() should only be called once due to the lock
            assert mock_stateless_run.call_count == 1, (
                f"Expected 1 call to session_manager_stateless.run(), got {mock_stateless_run.call_count}"
            )
            assert mock_stateful_run.call_count == 1, (
                f"Expected 1 call to session_manager_stateful.run(), got {mock_stateful_run.call_count}"
            )
            # The context managers should only be entered once each
            assert mock_cm_stateless.__aenter__.call_count == 1, (
                f"Expected 1 call to stateless __aenter__, got {mock_cm_stateless.__aenter__.call_count}"
            )
            assert mock_cm_stateful.__aenter__.call_count == 1, (
                f"Expected 1 call to stateful __aenter__, got {mock_cm_stateful.__aenter__.call_count}"
            )
            # State should be properly set
            assert mcp_server._SESSION_MANAGERS_INITIALIZED is True

    finally:
        # Cancel the background cleanup task that initialize_session_managers()
        # spawned. Otherwise it keeps running against module-level dicts for the
        # rest of the test session (asyncio_default_fixture_loop_scope=session).
        leaked_task = mcp_server._stateful_auth_context_cleanup_task
        if leaked_task is not None and leaked_task is not original_cleanup_task:
            leaked_task.cancel()

        # Restore original state
        mcp_server._SESSION_MANAGERS_INITIALIZED = original_initialized
        mcp_server._session_manager_cm = original_session_cm
        mcp_server._session_manager_stateful_cm = original_stateful_cm
        mcp_server._stateful_auth_context_cleanup_task = original_cleanup_task


@pytest.mark.asyncio
async def test_streamable_http_session_manager_is_stateless():
    """
    Test that the StreamableHTTPSessionManager is initialized with both stateless and stateful managers.

    Regression test for GitHub issue #20242 / PR #19809.
    When stateless=False, the mcp library rejects non-initialize requests
    that lack an mcp-session-id header, breaking clients like MCP Inspector,
    curl, and any HTTP client without automatic session management.

    Now we support both:
    - stateless manager for clients without session IDs (curl, Inspector)
    - stateful manager for clients with session IDs (Claude Code, Cursor, VSCode)
    """
    try:
        from litellm.proxy.mcp_server.server import (
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # The stateless session manager must be stateless to avoid requiring mcp-session-id
    # on every request. This was regressed by PR #19809 (stateless=True -> False).
    assert session_manager_stateless.stateless is True, (
        "session_manager_stateless must be initialized with stateless=True. "
        "stateless=False breaks MCP clients that don't manage session IDs. "
        "See: https://github.com/BerriAI/litellm/issues/20242"
    )

    # The stateful session manager must be stateful to support progress notifications
    assert session_manager_stateful.stateless is False, (
        "session_manager_stateful must be initialized with stateless=False. "
        "stateless=True breaks progress notifications for clients that manage session IDs."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("debug", (False, True))
@pytest.mark.parametrize(
    ("method", "request_body", "stateful"),
    (
        ("POST", b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}', True),
        ("POST", b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', False),
        ("POST", b"", False),
        ("GET", b"", False),
        ("DELETE", b"", False),
    ),
)
async def test_mcp_routing_initialize_to_stateful_no_session_to_stateless(
    _mcp_request_ctx, debug: bool, method: str, request_body: bytes, stateful: bool
) -> None:
    from starlette.requests import Request
    from starlette.types import Message, Receive, Scope, Send

    from litellm.proxy.mcp_server import server as mcp_module
    from litellm.proxy.mcp_server.mcp_debug import record_auth_resolution
    from litellm.proxy.mcp_server.outbound_credentials.types import AuthResolution

    scope: Final[Scope] = {"type": "http", "method": method, "path": "/mcp", "headers": []}
    receive: Final = AsyncMock(return_value={"type": "http.request", "body": request_body, "more_body": False})
    send: Final = AsyncMock()
    observe_start: Final = AsyncMock()
    body: Final[Message] = {"type": "http.response.body", "body": b"data: pong\n\n", "more_body": True}

    async def handle_request(request_scope: Scope, receive: Receive, outgoing: Send) -> None:
        await outgoing({"type": "http.response.start", "status": 200, "headers": []})
        await observe_start(send.await_count)
        context: Final = _mcp_request_ctx(request=Request(request_scope))
        token: Final = active_mcp_request_ctx_var.set(context)
        try:
            record_auth_resolution("s1", AuthResolution.stored_user_token)
        finally:
            active_mcp_request_ctx_var.reset(token)
        await outgoing(body)

    stateless_handle: Final = AsyncMock(side_effect=handle_request)
    stateful_handle: Final = AsyncMock(side_effect=handle_request)
    with (
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(
                UserAPIKeyAuth(user_id="debug-user"),
                None,
                None,
                None,
                None,
                {"x-litellm-mcp-debug": "true"} if debug else {},
            ),
        ),
        patch("litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED", True),
        patch(
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            SimpleNamespace(handle_request=stateless_handle),
        ),
        patch(
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            SimpleNamespace(handle_request=stateful_handle),
        ),
    ):
        await mcp_module.handle_streamable_http_mcp(scope, receive, send)

    assert stateful_handle.await_count == (1 if stateful else 0)
    assert stateless_handle.await_count == (0 if stateful else 1)
    observe_start.assert_awaited_once_with(0 if debug and method == "POST" else 1)
    assert send.await_count == 2
    assert send.call_args_list[0].args[0]["status"] == 200
    assert send.call_args_list[1].args[0] == body
    headers: Final = dict(send.call_args_list[0].args[0]["headers"])
    if debug:
        assert headers[b"x-mcp-debug-auth-resolution"] == (b"stored-user-token" if method == "POST" else b"unresolved")
    else:
        assert not any(name.startswith(b"x-mcp-debug") for name in headers)


_FORBIDDEN_BODY_ADAPTER: Final[TypeAdapter[dict[str, str]]] = TypeAdapter(dict[str, str])
_BODY_CHUNK_ADAPTER: Final[TypeAdapter[bytes]] = TypeAdapter(bytes)
_INITIALIZE: Final = (
    b'{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
    b'"capabilities":{},"clientInfo":{"name":"antigravity-cli","version":"1.0.0"}}}'
)
_TOOLS_LIST: Final = b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
_ALLOWLIST_SETTINGS: Final[dict[str, object]] = {
    "mcp_allowed_clients": [{"alias": "Antigravity CLI", "value": "antigravity-cli"}],
    "litellm_jwtauth": {"mcp_client_id_jwt_field": "azp"},
    "mcp_client_id_header": "x-mcp-client",
}
_LISTED_JWT: Final[dict[str, object]] = {"azp": "antigravity-cli", "sub": "user-1"}
_UNLISTED_JWT: Final[dict[str, object]] = {"azp": "claude-code", "sub": "user-1"}
_LISTED_HEADER: Final[list[tuple[bytes, bytes]]] = [(b"x-mcp-client", b"antigravity-cli")]
_UNLISTED_HEADER: Final[list[tuple[bytes, bytes]]] = [(b"x-mcp-client", b"claude-code")]


async def _drain_body(receive: Receive) -> bytes:
    first: Final = await receive()
    body: Final = _BODY_CHUNK_ADAPTER.validate_python(first.get("body", b""))
    if not first.get("more_body", False):
        return body
    return body + await _drain_body(receive)


def _client_allowlist_patches(
    settings: dict[str, object], jwt_claims: dict[str, object] | None
) -> contextlib.ExitStack:
    stack: Final = contextlib.ExitStack()
    stack.enter_context(
        patch(  # test-quality-ok: the ASGI handler resolves auth through a module-level function; no injection seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(UserAPIKeyAuth(user_id="allowlist-user", jwt_claims=jwt_claims), None, None, None, None, {}),
        )
    )
    stack.enter_context(
        patch(  # test-quality-ok: module flag guarding lazy session-manager startup; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED", True
        )
    )
    stack.enter_context(
        patch(  # test-quality-ok: the allowlist is read off this module global; no injection seam
            "litellm.proxy.proxy_server.general_settings", settings
        )
    )
    return stack


@contextlib.asynccontextmanager
async def _initialization_client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy.mcp_server import server as gateway

    async with contextlib.AsyncExitStack() as stack:
        stack.enter_context(_client_allowlist_patches({}, None))
        for mode in ("stateless", "stateful"):
            manager: Final = StreamableHTTPSessionManager(
                app=gateway.server, stateless=mode == "stateless", json_response=True
            )
            monkeypatch.setattr(gateway, f"session_manager_{mode}", manager)
            await stack.enter_async_context(manager.run())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app), base_url="http://localhost"
        ) as client:
            yield client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "status", "probes"),
    [
        pytest.param(_INITIALIZE, 200, 1, id="handshake"),
        pytest.param(_INITIALIZE.replace(b"antigravity-cli", b"x" * 4500), 200, 1, id="large-handshake"),
        pytest.param(b" " * 4200 + _INITIALIZE, 200, 1, id="late-handshake"),
        pytest.param(b" " * (4095 - _INITIALIZE.index(b"initialize")) + _INITIALIZE, 200, 1, id="split-handshake"),
        pytest.param(
            b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"data":"' + b"x" * 4500 + b'"}}',
            200,
            0,
            id="invalid-large-call",
        ),
        pytest.param(b'{"jsonrpc":"2.0","method":"notifications/initialized"}', 202, 0, id="ready"),
        pytest.param(b'{"jsonrpc":"2.0","id":1,"method":"ping"}', 200, 0, id="ping"),
        pytest.param(b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}', 200, 0, id="invalid-handshake"),
        pytest.param(
            _INITIALIZE.replace(b"{", rb'{"me\/thod":"ping",', 1).replace(b"antigravity-cli", b"x" * 4500),
            200,
            1,
            id="escaped-key-before-handshake",
        ),
        pytest.param(
            rb'{"me\/thod":"initialize","jsonrpc":"2.0","id":1,"params":{"_meta":{"padding":"'
            + b"x" * 4200
            + b'"}},"method":"ping"}',
            200,
            0,
            id="escaped-key-before-ping",
        ),
    ],
)
async def test_only_successful_handshakes_fetch_instructions(
    monkeypatch: pytest.MonkeyPatch, body: bytes, status: int, probes: int
) -> None:
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(plain_server(), upstream))
    async with _initialization_client(monkeypatch) as client:
        response: Final = await client.post(
            "/mcp/",
            content=body,
            headers={"content-type": "application/json", "accept": "application/json, text/event-stream"},
        )
    assert response.status_code == status, response.text
    assert upstream.requests == [("initialize", None), ("notifications/initialized", None)] * probes
    if probes:
        assert response.json()["result"]["instructions"] == "instructions for anonymous"


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [True, False])
async def test_initialize_uses_server_loaded_during_selection(
    monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    original: Final = plain_server()
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(original, upstream)
    install_profile_manager(monkeypatch, manager)
    selected: Final = original.model_copy(update={"instructions": "Fresh guide" if configured else None})

    async def reload(**_kwargs: object) -> list[MCPServer]:
        manager.invalidate_server_definition_caches(original.server_id)
        manager.config_mcp_servers[original.server_id] = selected
        return [selected]

    monkeypatch.setattr(mcp_operations, "_get_allowed_mcp_servers", reload)
    async with gateway._gateway_initialize_instructions_request_scope(
        None, None, None, is_initialize=True, defer_instructions=True
    ) as source:
        assert await source.resolve() == ("Fresh guide" if configured else "instructions for anonymous")


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("change", ["timeout", "instructions", "alias", "removed"])
async def test_initialize_keeps_only_current_configured_guidance(
    monkeypatch: pytest.MonkeyPatch, profile: bool, change: str
) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    original: Final = plain_server().model_copy(update={"instructions": "Add numbers", "timeout": 5.0})
    selected: Final = original.model_copy(update={"auth_profile_id": "ops"}) if profile else original
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(original, upstream)
    install_profile_manager(monkeypatch, manager)
    source: Final = gateway._InstructionSource([selected], manager.server_definition_version)

    manager.invalidate_server_definition_caches(original.server_id)
    if change == "removed":
        manager.config_mcp_servers.pop(original.server_id)
    else:
        updates: Final = {"timeout": 7.0, "instructions": "New guide", "alias": "renamed"}
        manager.config_mcp_servers[original.server_id] = original.model_copy(update={change: updates[change]})

    assert await source.resolve() == ("Add numbers" if change == "timeout" else None)
    assert upstream.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["plain", "other", "refresh"])
async def test_streaming_initialize_does_not_mix_server_definitions(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    upstream: Final = ProfileUpstream()
    original: Final = plain_server()
    manager: Final = profile_manager(original, upstream)
    install_profile_manager(monkeypatch, manager)

    async def upload() -> AsyncIterator[bytes]:
        yield _INITIALIZE[:-1] + b" " * 4352
        if changed == "refresh":
            manager.invalidate_discovery_lists(original.server_id)
            manager._drop_listed_tools(original.server_id)
        else:
            manager.invalidate_server_definition_caches(changed)
            manager.config_mcp_servers[changed] = original.model_copy(
                update={"server_id": changed, "alias": "replacement", "url": "https://replacement.example.com/mcp"}
            )
        yield b"}"

    async with _initialization_client(monkeypatch) as client:
        response: Final = await client.post(
            "/mcp/plain",
            content=upload(),
            headers={"content-type": "application/json", "accept": "application/json, text/event-stream"},
        )
    assert response.status_code == 200, response.text
    result: Final = response.json()["result"]
    assert result["serverInfo"]["name"] == "plain"
    if changed == "plain":
        assert result.get("instructions") is None
        assert upstream.requests == []
    else:
        assert result["instructions"] == "instructions for anonymous"


@pytest.mark.asyncio
async def test_streaming_initialize_waits_for_instructions_before_sending_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(plain_server(), upstream))
    manager: Final = StreamableHTTPSessionManager(app=gateway.server, stateless=False, json_response=False)
    monkeypatch.setattr(gateway, "session_manager_stateful", manager)
    events: Final[list[str]] = []

    async def observe(scope: Scope, receive: Receive, send: Send) -> None:
        async def forward(message: Message) -> None:
            if message["type"] == "http.response.start":
                events.extend(method for method, _ in upstream.requests)
                events.append("headers")
            await send(message)

        await gateway.app(scope, receive, forward)

    with _client_allowlist_patches({}, None):
        async with (
            manager.run(),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=observe), base_url="http://localhost") as client,
        ):
            response: Final = await asyncio.wait_for(
                client.post(
                    "/mcp/",
                    content=_INITIALIZE,
                    headers={"content-type": "application/json", "accept": "application/json, text/event-stream"},
                ),
                timeout=5,
            )

    assert response.status_code == 200
    assert response.headers["mcp-session-id"]
    assert "instructions for anonymous" in response.text
    assert events == ["initialize", "notifications/initialized", "headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", [0, 4096])
async def test_tool_call_never_contacts_an_unrelated_server(monkeypatch: pytest.MonkeyPatch, padding: int) -> None:
    import httpx2
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy.mcp_server import server as gateway
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server

    target: Final = ProfileUpstream()
    idle: Final = ProfileUpstream()

    def route(request: httpx2.Request) -> httpx2.Response:
        return target(request) if request.url.host == "plain.example.com" else idle(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(route))
    manager.config_mcp_servers = {
        "plain": plain_server(),
        "idle": MCPServer(
            server_id="idle",
            name="idle",
            alias="idle",
            transport=MCPTransport.http,
            url="https://idle.example.com/mcp",
            allow_all_keys=True,
        ),
    }
    install_profile_manager(monkeypatch, manager)
    sessions: Final = StreamableHTTPSessionManager(app=gateway.server, stateless=True, json_response=True)
    monkeypatch.setattr(gateway, "session_manager_stateless", sessions)
    body: Final = b" " * padding + (
        b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"plain-tool_anonymous","arguments":{}}}'
    )
    with _client_allowlist_patches({}, None):
        async with (
            sessions.run(),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://localhost") as client,
        ):
            response: Final = await client.post(
                "/mcp/",
                content=body,
                headers={"content-type": "application/json", "accept": "application/json, text/event-stream"},
            )
    assert response.status_code == 200
    assert response.json()["result"]["content"][0]["text"] == "added"
    assert target.authorizations("tools/call") == (None,)
    assert idle.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", [0, 4096])
async def test_late_method_keeps_the_transport_size_error(monkeypatch: pytest.MonkeyPatch, padding: int) -> None:
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy.mcp_server import server as gateway

    manager: Final = StreamableHTTPSessionManager(app=gateway.server, stateless=True, max_request_body_size=4096)
    monkeypatch.setattr(gateway, "session_manager_stateless", manager)
    body: Final = b" " * padding + _TOOLS_LIST + b" " * (4096 - padding)
    with _client_allowlist_patches({}, None):
        async with (
            manager.run(),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://localhost") as client,
        ):
            response: Final = await client.post("/mcp/", content=body)
    assert (response.status_code, response.content) == (413, b"Request body too large")


def _forbidden_body(denied: HTTPException) -> dict[str, str]:
    return _FORBIDDEN_BODY_ADAPTER.validate_python(denied.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jwt_claims", "headers", "request_body", "expected_fragment"),
    (
        (_UNLISTED_JWT, [], _INITIALIZE, "MCP client 'claude-code' (from JWT claim 'azp')"),
        (_UNLISTED_JWT, _LISTED_HEADER, _INITIALIZE, "MCP client 'claude-code' (from JWT claim 'azp')"),
        ({"sub": "user-1"}, _LISTED_HEADER, _INITIALIZE, "no 'azp' claim"),
        (None, _UNLISTED_HEADER, _INITIALIZE, "MCP client 'claude-code' (from header 'x-mcp-client')"),
        (None, [], _INITIALIZE, "no 'x-mcp-client' header"),
        (_UNLISTED_JWT, [(b"mcp-session-id", b"session-1")], _TOOLS_LIST, "MCP client 'claude-code'"),
    ),
)
async def test_streamable_http_rejects_unlisted_client_before_any_session_work(
    jwt_claims: dict[str, object] | None,
    headers: list[tuple[bytes, bytes]],
    request_body: bytes,
    expected_fragment: str,
) -> None:
    from litellm.proxy.mcp_server import server as mcp_module

    scope: Final[Scope] = {"type": "http", "method": "POST", "path": "/mcp", "headers": headers}
    receive: Final = AsyncMock(return_value={"type": "http.request", "body": request_body, "more_body": False})
    send: Final = AsyncMock()
    stateful_handle: Final = AsyncMock()
    stateless_handle: Final = AsyncMock()
    session_cap: Final = AsyncMock(return_value=True)

    with (
        _client_allowlist_patches(_ALLOWLIST_SETTINGS, jwt_claims),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            SimpleNamespace(handle_request=stateful_handle),
        ),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            SimpleNamespace(handle_request=stateless_handle),
        ),
        patch(  # test-quality-ok: module-level cap check; asserting it is never reached is the point
            "litellm.proxy.mcp_server.server._enforce_stateful_session_cap_for_owner", session_cap
        ),
        pytest.raises(HTTPException) as denied,
    ):
        await mcp_module.handle_streamable_http_mcp(scope, receive, send)

    assert denied.value.status_code == 403
    body: Final = _forbidden_body(denied.value)
    assert body["error"] == "Forbidden"
    assert expected_fragment in body["details"]
    assert "mcp_allowed_clients" in body["details"]
    receive.assert_not_awaited()
    send.assert_not_awaited()
    stateful_handle.assert_not_awaited()
    stateless_handle.assert_not_awaited()
    session_cap.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "jwt_claims", "headers"),
    (
        (_ALLOWLIST_SETTINGS, _LISTED_JWT, []),
        (_ALLOWLIST_SETTINGS, _LISTED_JWT, _UNLISTED_HEADER),
        (_ALLOWLIST_SETTINGS, None, _LISTED_HEADER),
        ({}, _UNLISTED_JWT, _UNLISTED_HEADER),
        ({}, None, []),
    ),
)
async def test_streamable_http_admits_listed_or_unrestricted_clients_and_hands_the_body_downstream(
    settings: dict[str, object], jwt_claims: dict[str, object] | None, headers: list[tuple[bytes, bytes]]
) -> None:
    from litellm.proxy.mcp_server import server as mcp_module

    scope: Final[Scope] = {"type": "http", "method": "POST", "path": "/mcp", "headers": headers}
    receive: Final = AsyncMock(
        side_effect=[
            {"type": "http.request", "body": _INITIALIZE[:20], "more_body": True},
            {"type": "http.request", "body": _INITIALIZE[20:], "more_body": False},
        ]
    )
    send: Final = AsyncMock()
    downstream_bodies: Final[list[bytes]] = []

    async def handle_request(_: Scope, downstream_receive: Receive, __: Send) -> None:
        downstream_bodies.append(await _drain_body(downstream_receive))

    stateful_handle: Final = AsyncMock(side_effect=handle_request)
    stateless_handle: Final = AsyncMock()

    with (
        _client_allowlist_patches(settings, jwt_claims),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            SimpleNamespace(handle_request=stateful_handle),
        ),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            SimpleNamespace(handle_request=stateless_handle),
        ),
    ):
        await mcp_module.handle_streamable_http_mcp(scope, receive, send)

    assert downstream_bodies == [_INITIALIZE]
    stateless_handle.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jwt_claims", "headers", "admitted"),
    (
        (_LISTED_JWT, [], True),
        (None, _LISTED_HEADER, True),
        (_UNLISTED_JWT, _LISTED_HEADER, False),
        (None, _UNLISTED_HEADER, False),
        (None, [], False),
    ),
)
async def test_sse_endpoint_applies_the_same_client_allowlist(
    jwt_claims: dict[str, object] | None, headers: list[tuple[bytes, bytes]], admitted: bool
) -> None:
    from litellm.proxy.mcp_server import server as mcp_module

    scope: Final[Scope] = {"type": "http", "method": "POST", "path": "/mcp/sse", "headers": headers}
    receive: Final = AsyncMock(return_value={"type": "http.request", "body": _INITIALIZE, "more_body": False})
    send: Final = AsyncMock()
    downstream_bodies: Final[list[bytes]] = []

    async def handle_request(_: Scope, downstream_receive: Receive, __: Send) -> None:
        downstream_bodies.append(await _drain_body(downstream_receive))

    with (
        _client_allowlist_patches(_ALLOWLIST_SETTINGS, jwt_claims),
        patch(  # test-quality-ok: module-level pre-auth probe unrelated to the allowlist under test; no injection seam
            "litellm.proxy.mcp_server.server._raise_preemptive_401_for_unauthenticated_servers",
            new_callable=AsyncMock,
        ),
        patch(  # test-quality-ok: module-level upstream auth probe unrelated to the allowlist under test; no injection seam
            "litellm.proxy.mcp_server.server._check_passthrough_upstream_auth",
            new_callable=AsyncMock,
        ),
        patch.object(  # test-quality-ok: SSE manager is a module singleton; the downstream call is the observable
            mcp_module.sse, "handle_post_message", side_effect=handle_request
        ),
    ):
        if admitted:
            await mcp_module.handle_sse_mcp(scope, receive, send)
            assert downstream_bodies == [_INITIALIZE]
            send.assert_not_awaited()
            return
        with pytest.raises(HTTPException) as denied:
            await mcp_module.handle_sse_mcp(scope, receive, send)

    assert denied.value.status_code == 403
    body: Final = _forbidden_body(denied.value)
    assert body["error"] == "Forbidden"
    assert "mcp_allowed_clients" in body["details"]
    assert downstream_bodies == []
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_routing_chunked_initialize_to_stateful():
    """
    Test that chunked initialize requests route to the stateful manager.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp/progress_test",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    messages = [
        {
            "type": "http.request",
            "body": b'{"jsonrpc":"2.0","id":1,',
            "more_body": True,
        },
        {
            "type": "http.request",
            "body": b'"method":"initialize","params":{}}',
            "more_body": False,
        },
    ]
    receive = AsyncMock(side_effect=messages)
    send = AsyncMock()
    stateless_called = []
    stateful_called = []

    async def stateless_handle(s, r, se):
        stateless_called.append(1)

    async def stateful_handle(s, r, se):
        stateful_called.append(1)

    with (
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(UserAPIKeyAuth(), None, ["progress_test"], None, None, None),
        ),
        patch(
            "litellm.proxy.mcp_server.server.set_auth_context",
        ),
        patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[MagicMock()],
        ),
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(
            session_manager_stateless,
            "handle_request",
            side_effect=stateless_handle,
        ),
        patch.object(
            session_manager_stateful,
            "handle_request",
            side_effect=stateful_handle,
        ),
        patch.object(
            session_manager_stateless,
            "_server_instances",
            {},
        ),
        patch.object(
            session_manager_stateful,
            "_server_instances",
            {},
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    assert stateful_called and not stateless_called, (
        "chunked initialize (no session) should route to stateful, not stateless"
    )


@pytest.mark.asyncio
async def test_mcp_routing_caps_body_peek_for_oversized_chunked_body():
    """
    A no-session-id POST with a very large chunked body should not force
    the proxy to buffer the entire body just to decide routing — the peek
    should stop once ``_MCP_ROUTING_PEEK_MAX_BYTES`` worth of body has been
    consumed, and the remaining chunks should stream through the original
    receive into the downstream handler.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    peek_cap = mcp_server._MCP_ROUTING_PEEK_MAX_BYTES
    # First chunk fills the peek budget; subsequent chunks are oversized payload.
    first_chunk = b"x" * peek_cap
    oversized_tail = [b"y" * 65536 for _ in range(4)]

    messages = [
        {"type": "http.request", "body": first_chunk, "more_body": True},
        *[{"type": "http.request", "body": chunk, "more_body": True} for chunk in oversized_tail],
        {"type": "http.request", "body": b"", "more_body": False},
    ]
    receive_calls = {"count": 0}

    async def receive():
        idx = receive_calls["count"]
        receive_calls["count"] += 1
        return messages[idx]

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp/progress_test",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    send = AsyncMock()

    stateless_received_chunks = []
    receive_count_at_dispatch = {"value": -1}

    async def stateless_handle(s, r, se):
        # Snapshot how many wire reads happened BEFORE dispatch — the cap
        # check is meaningful only against pre-dispatch consumption.
        receive_count_at_dispatch["value"] = receive_calls["count"]
        # Drain the wrapped receive the same way the SDK would.
        while True:
            msg = await r()
            if msg.get("type") != "http.request":
                break
            stateless_received_chunks.append(msg.get("body", b"") or b"")
            if not msg.get("more_body", False):
                break

    async def stateful_handle(s, r, se):
        raise AssertionError("non-initialize POST should not reach stateful manager")

    with (
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(UserAPIKeyAuth(), None, ["progress_test"], None, None, None),
        ),
        patch("litellm.proxy.mcp_server.server.set_auth_context"),
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(session_manager_stateless, "handle_request", side_effect=stateless_handle),
        patch.object(session_manager_stateful, "handle_request", side_effect=stateful_handle),
        patch.object(session_manager_stateless, "_server_instances", {}),
        patch.object(session_manager_stateful, "_server_instances", {}),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    # The routing peek must stop pulling from the wire once the cap is reached.
    # Without the cap fix, every chunk would have been pulled before dispatch,
    # so this assertion guards against unbounded pre-dispatch buffering.
    assert receive_count_at_dispatch["value"] == 1, (
        "routing should stop reading after the peek cap is filled, "
        f"but consumed {receive_count_at_dispatch['value']} chunks before dispatching"
    )
    # All chunks must still reach the downstream handler via replay+stream.
    total_streamed = sum(len(b) for b in stateless_received_chunks)
    assert total_streamed == len(first_chunk) + sum(len(b) for b in oversized_tail)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("initialize", "tools/call"))
@pytest.mark.parametrize("chunked", (False, True))
@pytest.mark.parametrize(
    ("character", "bytes_before_cap"),
    (("é", 0), ("é", 1), ("中", 1), ("中", 2), ("😀", 1), ("😀", 2), ("😀", 3)),
)
async def test_mcp_routing_peek_survives_multibyte_char_split_at_cap(
    method: str, chunked: bool, character: str, bytes_before_cap: int, _mcp_request_ctx
) -> None:
    from starlette.requests import Request

    from litellm.proxy.mcp_server import server as mcp_module
    from litellm.proxy.mcp_server.scope_challenge import finish_scope_response

    params: Final = (
        {
            "protocolVersion": LATEST_HANDSHAKE_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "<<text>>", "version": "1"},
        }
        if method == "initialize"
        else {"name": "update_full_document", "arguments": {"markdown": "<<text>>"}}
    )
    template: Final = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    prefix, suffix = template.split(b"<<text>>")
    cap: Final = mcp_module._MCP_ROUTING_PEEK_MAX_BYTES
    body: Final = prefix + b"x" * (cap - bytes_before_cap - len(prefix)) + character.encode() + b"tail" + suffix
    chunks: Final = (body[: cap - 1], body[cap - 1 : cap], body[cap:]) if chunked else (body,)
    messages: Final[tuple[Message, ...]] = tuple(
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    )
    receive: Final = AsyncMock(side_effect=messages)
    send: Final = AsyncMock()
    received: Final[asyncio.Future[bytes]] = asyncio.get_running_loop().create_future()

    async def handle_request(incoming: Scope, downstream_receive: Receive, outgoing: Send) -> None:
        assert receive.await_count == (2 if chunked else 1)
        received.set_result(await _drain_body(downstream_receive))

        async def dispatch(context):
            return CallToolResult(content=[])

        await finish_scope_response(_mcp_request_ctx(request=Request(incoming)), dispatch)
        await outgoing({"type": "http.response.start", "status": 200, "headers": []})
        await outgoing({"type": "http.response.body", "body": b"{}"})

    stateless_handle: Final = AsyncMock(side_effect=handle_request)
    stateful_handle: Final = AsyncMock()
    scope: Final[Scope] = {"type": "http", "method": "POST", "path": "/mcp", "headers": []}
    with (
        _client_allowlist_patches({}, None),
        patch(
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            SimpleNamespace(handle_request=stateless_handle),
        ),
        patch(
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            SimpleNamespace(handle_request=stateful_handle),
        ),
    ):
        await mcp_module.handle_streamable_http_mcp(scope, receive, send)

    assert send.call_args_list[0].args[0]["status"] == 200
    assert received.result() == body
    stateless_handle.assert_awaited_once()
    stateful_handle.assert_not_awaited()


@pytest.mark.asyncio
async def test_enforce_stateful_session_cap_evicts_oldest_idle_then_rejects():
    """
    A caller at the per-owner session cap should have its own oldest *idle*
    session evicted to make room for a new one, but be rejected outright when
    every one of its sessions is in flight (nothing safe to evict).
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    terminated = []

    class FakeTransport:
        def __init__(self, session_id):
            self.session_id = session_id

        async def terminate(self):
            terminated.append(self.session_id)

    instances = {f"s{i}": FakeTransport(f"s{i}") for i in range(3)}
    owners = {f"s{i}": "owner-A" for i in range(3)}
    last_seen = {"s0": 1.0, "s1": 2.0, "s2": 3.0}
    contexts = {f"s{i}": MagicMock() for i in range(3)}

    with (
        patch.object(session_manager_stateful, "_server_instances", instances),
        patch.object(mcp_server, "_MAX_STATEFUL_SESSIONS_PER_OWNER", 3),
        patch.dict(mcp_server._stateful_session_owners, owners, clear=True),
        patch.dict(mcp_server._stateful_session_auth_context_last_seen, last_seen, clear=True),
        patch.dict(mcp_server._stateful_session_auth_contexts, contexts, clear=True),
        patch.dict(mcp_server._stateful_session_active_request_counts, {}, clear=True),
    ):
        # All idle -> oldest (s0) is evicted, request may proceed.
        allowed = await mcp_server._enforce_stateful_session_cap_for_owner("owner-A")
        assert allowed is True
        assert terminated == ["s0"]
        assert "s0" not in instances
        assert "s0" not in mcp_server._stateful_session_owners

        # A different owner at the cap is unaffected by owner-A's sessions.
        terminated.clear()
        allowed_other = await mcp_server._enforce_stateful_session_cap_for_owner("owner-B")
        assert allowed_other is True
        assert terminated == []

    # Now every session is in flight -> nothing evictable -> reject.
    terminated.clear()
    instances = {f"s{i}": FakeTransport(f"s{i}") for i in range(3)}
    owners = {f"s{i}": "owner-A" for i in range(3)}
    active = {f"s{i}": 1 for i in range(3)}

    with (
        patch.object(session_manager_stateful, "_server_instances", instances),
        patch.object(mcp_server, "_MAX_STATEFUL_SESSIONS_PER_OWNER", 3),
        patch.dict(mcp_server._stateful_session_owners, owners, clear=True),
        patch.dict(
            mcp_server._stateful_session_auth_context_last_seen,
            {f"s{i}": float(i) for i in range(3)},
            clear=True,
        ),
        patch.dict(mcp_server._stateful_session_active_request_counts, active, clear=True),
    ):
        rejected = await mcp_server._enforce_stateful_session_cap_for_owner("owner-A")
        assert rejected is False
        assert terminated == []
        assert len(instances) == 3


@pytest.mark.asyncio
async def test_mcp_routing_initialize_rejected_when_owner_at_session_cap():
    """
    A new ``initialize`` (no session id) must be rejected with 429 when the
    caller already holds the maximum number of in-flight stateful sessions,
    and must not reach the stateful session manager.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    cap = 2

    class FakeTransport:
        async def terminate(self):
            pass

    instances = {f"s{i}": FakeTransport() for i in range(cap)}
    owners = {f"s{i}": "owner-X" for i in range(cap)}
    active = {f"s{i}": 1 for i in range(cap)}  # all in flight -> cannot evict
    contexts = {f"s{i}": MagicMock() for i in range(cap)}

    init_body = b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}'
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp/progress_test",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
        ],
    }
    receive = AsyncMock(return_value={"type": "http.request", "body": init_body, "more_body": False})
    send = AsyncMock()

    stateful_called = []

    async def stateful_handle(s, r, se):
        stateful_called.append(1)

    with (
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(UserAPIKeyAuth(), None, ["progress_test"], None, None, None),
        ),
        patch("litellm.proxy.mcp_server.server.set_auth_context"),
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(mcp_server, "_owner_fingerprint_for", return_value="owner-X"),
        patch.object(mcp_server, "_MAX_STATEFUL_SESSIONS_PER_OWNER", cap),
        patch.object(session_manager_stateful, "handle_request", side_effect=stateful_handle),
        patch.object(session_manager_stateful, "_server_instances", instances),
        patch.object(session_manager_stateless, "_server_instances", {}),
        patch.dict(mcp_server._stateful_session_owners, owners, clear=True),
        patch.dict(
            mcp_server._stateful_session_auth_context_last_seen,
            {f"s{i}": float(i) for i in range(cap)},
            clear=True,
        ),
        patch.dict(mcp_server._stateful_session_active_request_counts, active, clear=True),
        patch.dict(mcp_server._stateful_session_auth_contexts, contexts, clear=True),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    assert not stateful_called, "initialize at session cap must not reach the manager"
    start_messages = [
        call.args[0] for call in send.call_args_list if call.args and call.args[0].get("type") == "http.response.start"
    ]
    assert start_messages, "a response should have been sent"
    assert start_messages[0]["status"] == 429


@pytest.mark.asyncio
async def test_stateful_mcp_requests_refresh_session_auth_context():
    """
    Stateful MCP sessions run callbacks in the initialize task's context; the
    stored auth object must be refreshed for each mcp-session-id request.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            get_auth_context,
            handle_streamable_http_mcp,
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "stateful-session-1"
    initialize_auth = UserAPIKeyAuth(api_key="initialize-key", user_id="user-a")
    current_auth = UserAPIKeyAuth(api_key="current-key", user_id="user-b")
    callback_context = contextvars.copy_context()
    callback_context.run(
        mcp_server.set_auth_context,
        initialize_auth,
        None,
        ["old-server"],
        None,
        None,
        None,
        "1.1.1.1",
    )
    mcp_server._stateful_session_auth_contexts[session_id] = callback_context.run(mcp_server.auth_context_var.get)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp/current-server",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer current-key"),
            (b"mcp-session-id", session_id.encode()),
        ],
    }
    receive = AsyncMock(
        return_value={
            "type": "http.request",
            "body": b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
            "more_body": False,
        }
    )
    send = AsyncMock()

    captured_context = None

    async def stateful_handle(s, r, se):
        nonlocal captured_context
        captured_context = callback_context.run(get_auth_context)

    with (
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(
                current_auth,
                "current-mcp-auth",
                ["current-server"],
                {"current-server": {"Authorization": "Bearer server-key"}},
                {"Authorization": "Bearer oauth-key"},
                {"mcp-session-id": session_id},
            ),
        ),
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(
            session_manager_stateful,
            "handle_request",
            side_effect=stateful_handle,
        ),
        patch.object(
            session_manager_stateful,
            "_server_instances",
            {session_id: MagicMock()},
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, send)

    assert captured_context == (
        current_auth,
        "current-mcp-auth",
        ["current-server"],
        {"current-server": {"Authorization": "Bearer server-key"}},
        {"Authorization": "Bearer oauth-key"},
        {"mcp-session-id": session_id},
        "",
    )
    mcp_server._remove_stateful_session_tracking(session_id)


@pytest.mark.asyncio
async def test_initialize_response_capture_accepts_str_headers_and_sets_auth_context():
    import anyio

    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "initialize-session-1"
    auth_user = mcp_server.MCPAuthenticatedUser(
        user_api_key_auth=UserAPIKeyAuth(api_key="initialize-key", user_id="user-a")
    )
    previous_auth_user = mcp_server.MCPAuthenticatedUser(
        user_api_key_auth=UserAPIKeyAuth(api_key="previous-key", user_id="user-b")
    )
    sent_messages = []

    async def send(message):
        sent_messages.append(message)

    token = mcp_server.auth_context_var.set(previous_auth_user)
    try:
        async with mcp_server._stateful_initialize_stream(
            anyio.CancelScope(), AsyncMock(), send, auth_user, "owner-fingerprint"
        ) as (
            _,
            wrapped_send,
        ):
            await wrapped_send(
                {
                    "type": "http.response.start",
                    "headers": [("mcp-session-id", session_id)],
                }
            )

            assert mcp_server.auth_context_var.get() is auth_user
            assert mcp_server._stateful_session_auth_contexts[session_id] is auth_user
            assert mcp_server._stateful_session_owners[session_id] == "owner-fingerprint"
            assert session_id in mcp_server._stateful_session_auth_context_last_seen
            assert sent_messages == [
                {
                    "type": "http.response.start",
                    "headers": [("mcp-session-id", session_id)],
                }
            ]
    finally:
        mcp_server.auth_context_var.reset(token)
        mcp_server._remove_stateful_session_tracking(session_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["complete", "cancelled", "stopped", "disconnected", "bridge", "bridge_cancel", "failed_body", "cancelled_body"],
)
async def test_initialize_request_tracks_active_session_after_response_header(outcome: str) -> None:
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "initialize-active-session-1"
    owner_auth = UserAPIKeyAuth(api_key="initialize-key", user_id="user-a")
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer initialize-key"),
        ],
    }
    receive = AsyncMock(
        return_value={
            "type": "http.request",
            "body": b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}',
            "more_body": False,
        }
    )

    async def stateful_handle(s, r, se):
        await se(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"mcp-session-id", session_id.encode())],
            }
        )
        assert mcp_server._stateful_session_active_request_counts[session_id] == 1
        now = (
            mcp_server._stateful_session_auth_context_last_seen[session_id]
            + mcp_server._STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS
        )
        await mcp_server._purge_expired_stateful_session_auth_contexts(now=now)
        assert session_id in mcp_server._stateful_session_auth_contexts
        await se({"type": "http.response.body", "body": b": ping\r\n\r\n", "more_body": True})
        send.assert_not_awaited()
        if outcome in ("cancelled", "bridge_cancel"):
            raise asyncio.CancelledError
        if outcome in ("disconnected", "bridge"):
            assert (await r())["type"] == "http.request"
            receive.return_value = {"type": "http.disconnect"}
            assert (await r())["type"] == "http.disconnect"
            return
        if outcome in ("complete", "failed_body", "cancelled_body"):
            await se({"type": "http.response.body", "body": b"{}"})
        else:
            await se({"type": "http.response.body", "body": b""})

    async def stateless_handle(s, r, se):
        raise AssertionError("initialize request should use stateful manager")

    transport: Final = AsyncMock()
    instances: Final = {session_id: transport}
    send: Final = AsyncMock()
    try:
        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner_auth, None, None, None, None, None),
            ),
            patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[MagicMock()],
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(
                session_manager_stateful,
                "handle_request",
                side_effect=stateful_handle,
            ),
            patch.object(
                session_manager_stateless,
                "handle_request",
                side_effect=stateless_handle,
            ),
            patch.object(session_manager_stateful, "_server_instances", instances),
        ):
            if outcome == "bridge_cancel":
                from litellm.proxy.proxy_server import _stream_mcp_asgi_response

                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(_stream_mcp_asgi_response(handle_streamable_http_mcp, scope, receive), 2)
            elif outcome == "cancelled":
                with pytest.raises(asyncio.CancelledError):
                    await handle_streamable_http_mcp(scope, receive, send)
            elif outcome in ("failed_body", "cancelled_body"):
                failure: Final = OSError if outcome == "failed_body" else asyncio.CancelledError
                send.side_effect = [None, failure()]
                with pytest.raises(failure):
                    await handle_streamable_http_mcp(scope, receive, send)
                assert send.await_count == 2
                transport.terminate.assert_not_awaited()
            elif outcome in ("disconnected", "bridge"):
                from litellm.proxy.proxy_server import _stream_mcp_asgi_response

                request: Final = (
                    _stream_mcp_asgi_response(handle_streamable_http_mcp, scope, receive)
                    if outcome == "bridge"
                    else handle_streamable_http_mcp(scope, receive, send)
                )
                with pytest.raises(HTTPException) as err:
                    await asyncio.wait_for(request, 2)
                assert err.value.status_code == 499
            else:
                await handle_streamable_http_mcp(scope, receive, send)

        assert session_id not in mcp_server._stateful_session_active_request_counts
        if outcome in ("complete", "failed_body", "cancelled_body"):
            assert session_id in mcp_server._stateful_session_auth_contexts
            assert session_id in instances
            assert send.await_args_list[0].args[0]["status"] == 200
        else:
            assert session_id not in mcp_server._stateful_session_auth_contexts
            assert session_id not in instances
            transport.terminate.assert_awaited_once()
            if outcome in {"cancelled", "disconnected", "bridge", "bridge_cancel"}:
                send.assert_not_awaited()
            else:
                assert send.await_args_list[0].args[0]["status"] == 500
    finally:
        mcp_server._remove_stateful_session_tracking(session_id)


_INITIALIZE_WITH_CLIENT_INFO: Final = (
    b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
    b'"capabilities":{},"clientInfo":{"name":"claude-code","version":"1.0.0"}}}'
)


@pytest.mark.parametrize(
    ("body", "expected_name", "expected_version"),
    [
        (_INITIALIZE_WITH_CLIENT_INFO, "claude-code", "1.0.0"),
        (
            b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
            b'"capabilities":{},"clientInfo":{"name":"","version":"0"}}}',
            "",
            "0",
        ),
    ],
)
def test_extract_initialize_client_info_reads_client_name_and_version(body, expected_name, expected_version):
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    client_info = mcp_server._extract_initialize_client_info(body)

    assert client_info is not None
    assert client_info.name == expected_name
    assert client_info.version == expected_version


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}',
        b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
    ],
)
def test_extract_initialize_client_info_returns_none_without_client_info(body):
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    assert mcp_server._extract_initialize_client_info(body) is None


def test_oversized_initialize_peek_neither_routes_stateful_nor_attributes_client():
    """The routing sniff and the clientInfo parse read the same capped peek, so
    an initialize larger than the peek can never become a tracked session that
    then reports an unknown client."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    padding = "x" * (mcp_server._MCP_ROUTING_PEEK_MAX_BYTES + 512)
    full_body = (
        b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
        b'"capabilities":{"experimental":{"pad":{"value":"' + padding.encode() + b'"}}},'
        b'"clientInfo":{"name":"claude-code","version":"1.0.0"}}}'
    )
    peeked = full_body[: mcp_server._MCP_ROUTING_PEEK_MAX_BYTES]

    assert mcp_server._extract_initialize_client_info(full_body) is not None
    assert mcp_server._initialize_envelope(peeked) is None
    assert mcp_server._extract_initialize_client_info(peeked) is None


@pytest.mark.asyncio
async def test_initialize_request_records_client_name_in_gateway_sessions_report():
    """The real initialize body's clientInfo is attributed to the session the
    stateful manager creates, together with the authenticated user."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "initialize-client-info-session-1"
    owner_auth = UserAPIKeyAuth(
        api_key="initialize-key",
        user_id="user-a",
        user_email="a@example.com",
        key_alias="alice-key",
        team_id="team-1",
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer initialize-key"),
        ],
    }
    receive = AsyncMock(return_value={"type": "http.request", "body": _INITIALIZE_WITH_CLIENT_INFO, "more_body": False})
    instances: dict[str, object] = {}

    async def stateful_handle(s, r, se):
        instances[session_id] = MagicMock()
        await se(
            {
                "type": "http.response.start",
                "headers": [(b"mcp-session-id", session_id.encode())],
            }
        )

    async def stateless_handle(s, r, se):
        raise AssertionError("initialize request should use stateful manager")

    try:
        with (
            patch(  # test-quality-ok: admission auth is resolved by a module-level function; the suite's only seam
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner_auth, None, None, None, None, None),
            ),
            patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[MagicMock()],
            ),
            patch(  # test-quality-ok: session manager init is a module-level flag; the suite's only seam
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(  # test-quality-ok: the transports are module-level singletons; the suite's only seam
                session_manager_stateful, "handle_request", side_effect=stateful_handle
            ),
            patch.object(  # test-quality-ok: the transports are module-level singletons; the suite's only seam
                session_manager_stateless, "handle_request", side_effect=stateless_handle
            ),
            patch.object(  # test-quality-ok: the transport registry is a module-level singleton; the suite's only seam
                session_manager_stateful, "_server_instances", instances
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_auth_contexts, {}, clear=True
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_client_info, {}, clear=True
            ),
        ):
            await handle_streamable_http_mcp(scope, receive, AsyncMock())
            report = mcp_server.get_mcp_gateway_sessions_report()

        assert report.total_sessions == 1
        assert [session.model_dump() for session in report.sessions] == [
            {
                "session_id_prefix": session_id[:8],
                "client_name": "claude-code",
                "client_version": "1.0.0",
                "user_id": "user-a",
                "user_email": "a@example.com",
                "key_alias": "alice-key",
                "team_id": "team-1",
                "team_alias": None,
                "client_ip": "",
                "idle_seconds": report.sessions[0].idle_seconds,
                "in_flight_requests": 0,
            }
        ]
        assert [(group.label, group.count) for group in report.by_client] == [("claude-code", 1)]
        assert [(group.label, group.count) for group in report.by_user] == [("user-a", 1)]
        assert "initialize-key" not in report.model_dump_json()
    finally:
        mcp_server._remove_stateful_session_tracking(session_id)


def test_gateway_sessions_report_groups_live_sessions_by_client_and_user():
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import session_manager_stateful
    except ImportError:
        pytest.skip("MCP server not available")
    from mcp.types import Implementation

    def auth_user(user_id: str) -> object:
        return mcp_server.MCPAuthenticatedUser(
            user_api_key_auth=UserAPIKeyAuth(api_key=f"key-{user_id}", user_id=user_id),
            client_ip="10.0.0.1",
        )

    contexts = {
        "alice-1": auth_user("alice"),
        "alice-2": auth_user("alice"),
        "bob-1": auth_user("bob"),
        "anon-1": mcp_server.MCPAuthenticatedUser(user_api_key_auth=None),
        "gone-1": auth_user("alice"),
    }
    client_info = {
        "alice-1": Implementation(name="claude-code", version="1.0.0"),
        "alice-2": Implementation(name="claude-code", version="1.0.1"),
        "bob-1": Implementation(name="cursor", version="0.50.0"),
        "gone-1": Implementation(name="cursor", version="0.50.0"),
    }
    last_seen = {"alice-1": 90.0, "alice-2": 100.0, "bob-1": 70.0, "anon-1": 100.0, "gone-1": 100.0}
    live_instances = {session_id: MagicMock() for session_id in ("alice-1", "alice-2", "bob-1", "anon-1")}

    with (
        patch.object(  # test-quality-ok: the transport registry is a module-level singleton; the suite's only seam
            session_manager_stateful, "_server_instances", live_instances
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_auth_contexts, contexts, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_client_info, client_info, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_auth_context_last_seen, last_seen, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_active_request_counts, {"bob-1": 2}, clear=True
        ),
    ):
        report = mcp_server.get_mcp_gateway_sessions_report(now=100.0)

    assert report.total_sessions == 4
    assert [(group.label, group.count) for group in report.by_client] == [
        ("claude-code", 2),
        ("cursor", 1),
        (None, 1),
    ]
    assert [(group.label, group.count) for group in report.by_user] == [
        ("alice", 2),
        ("bob", 1),
        (None, 1),
    ]
    by_prefix = {session.session_id_prefix: session for session in report.sessions}
    assert set(by_prefix) == {"alice-1", "alice-2", "bob-1", "anon-1"}
    assert by_prefix["alice-1"].idle_seconds == 10.0
    assert by_prefix["bob-1"].in_flight_requests == 2
    assert by_prefix["bob-1"].client_ip == "10.0.0.1"
    assert by_prefix["anon-1"].client_name is None
    assert by_prefix["anon-1"].user_id is None
    assert "key-alice" not in report.model_dump_json()


def test_remove_stateful_session_tracking_drops_client_info():
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")
    from mcp.types import Implementation

    session_id = "client-info-cleanup-session"
    with patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
        mcp_server._stateful_session_client_info,
        {session_id: Implementation(name="cursor", version="1")},
        clear=True,
    ):
        mcp_server._remove_stateful_session_tracking(session_id)
        assert session_id not in mcp_server._stateful_session_client_info


def _admin_terminate_fixture(mcp_server):
    def auth_user(user_id: str):
        return mcp_server.MCPAuthenticatedUser(
            user_api_key_auth=UserAPIKeyAuth(api_key=f"key-{user_id}", user_id=user_id),
        )

    contexts = {
        "alice-session-1": auth_user("alice"),
        "alice-session-2": auth_user("alice"),
        "bob-session-1": auth_user("bob"),
        "anon-session-1": mcp_server.MCPAuthenticatedUser(user_api_key_auth=None),
        "gone-session-1": auth_user("alice"),
    }
    transports = {
        session_id: MagicMock(terminate=AsyncMock())
        for session_id in ("alice-session-1", "alice-session-2", "bob-session-1", "anon-session-1")
    }
    return contexts, transports


@pytest.mark.asyncio
async def test_terminate_mcp_gateway_sessions_by_user_closes_every_live_session_of_that_user():
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import session_manager_stateful
    except ImportError:
        pytest.skip("MCP server not available")

    contexts, transports = _admin_terminate_fixture(mcp_server)
    live_transports = dict(transports)
    last_seen = {session_id: 100.0 for session_id in contexts}
    locks = {session_id: asyncio.Lock() for session_id in contexts}

    with (
        patch.object(  # test-quality-ok: the transport registry is a module-level singleton; the suite's only seam
            session_manager_stateful, "_server_instances", live_transports
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_auth_contexts, contexts, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_auth_context_last_seen, last_seen, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_locks, locks, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_owners, {session_id: "owner" for session_id in contexts}, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_active_request_counts, {}, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_client_info, {}, clear=True
        ),
    ):
        result = await mcp_server.terminate_mcp_gateway_sessions(user_id="alice")

        assert set(live_transports) == {"bob-session-1", "anon-session-1"}
        assert set(mcp_server._stateful_session_auth_contexts) == {"bob-session-1", "anon-session-1", "gone-session-1"}
        assert set(mcp_server._stateful_session_locks) == {"bob-session-1", "anon-session-1", "gone-session-1"}
        assert set(mcp_server._stateful_session_owners) == {"bob-session-1", "anon-session-1", "gone-session-1"}
        assert set(mcp_server._stateful_session_auth_context_last_seen) == {
            "bob-session-1",
            "anon-session-1",
            "gone-session-1",
        }

    transports["alice-session-1"].terminate.assert_awaited_once()
    transports["alice-session-2"].terminate.assert_awaited_once()
    transports["bob-session-1"].terminate.assert_not_awaited()
    transports["anon-session-1"].terminate.assert_not_awaited()
    assert result.terminated_sessions == 2
    assert sorted(session.session_id_prefix for session in result.sessions) == ["alice-se", "alice-se"]
    assert {session.user_id for session in result.sessions} == {"alice"}
    assert "key-alice" not in result.model_dump_json()
    assert "alice-session-1" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_terminate_mcp_gateway_sessions_prefix_and_user_must_both_match():
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import session_manager_stateful
    except ImportError:
        pytest.skip("MCP server not available")

    contexts, transports = _admin_terminate_fixture(mcp_server)
    live_transports = dict(transports)

    with (
        patch.object(  # test-quality-ok: the transport registry is a module-level singleton; the suite's only seam
            session_manager_stateful, "_server_instances", live_transports
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_auth_contexts, contexts, clear=True
        ),
        patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
            mcp_server._stateful_session_client_info, {}, clear=True
        ),
    ):
        mismatch = await mcp_server.terminate_mcp_gateway_sessions(session_id_prefix="alice-session-1", user_id="bob")
        assert mismatch.terminated_sessions == 0
        assert set(live_transports) == set(transports)

        stale = await mcp_server.terminate_mcp_gateway_sessions(session_id_prefix="gone-session-1")
        assert stale.terminated_sessions == 0

        exact = await mcp_server.terminate_mcp_gateway_sessions(session_id_prefix="alice-session-1", user_id="alice")
        assert exact.terminated_sessions == 1
        assert set(live_transports) == {"alice-session-2", "bob-session-1", "anon-session-1"}


@pytest.mark.asyncio
async def test_admin_terminated_session_id_gets_404_instead_of_a_fresh_stateless_session():
    """Once an admin closes a session, a client replaying its id must not be silently upgraded to a
    new stateless session by the stale-header path; it gets 404 and has to initialize again."""
    try:
        from starlette.types import Scope

        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import session_manager_stateful
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "admin-closed-session-1"
    live_transports = {session_id: MagicMock(terminate=AsyncMock())}
    contexts = {
        session_id: mcp_server.MCPAuthenticatedUser(
            user_api_key_auth=UserAPIKeyAuth(api_key="key-alice", user_id="alice"),
        )
    }

    def scope_with_session_header() -> Scope:
        return {
            "type": "http",
            "method": "POST",
            "headers": [(b"content-type", b"application/json"), (b"mcp-session-id", session_id.encode())],
        }

    try:
        with (
            patch.object(  # test-quality-ok: the transport registry is a module-level singleton; the suite's only seam
                session_manager_stateful, "_server_instances", live_transports
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_auth_contexts, contexts, clear=True
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_client_info, {}, clear=True
            ),
        ):
            await mcp_server.terminate_mcp_gateway_sessions(session_id_prefix=session_id)

            terminated_scope = scope_with_session_header()
            send = AsyncMock()
            handled = await mcp_server._handle_stale_mcp_session(
                terminated_scope, AsyncMock(), send, session_manager_stateful
            )

            assert handled is True
            statuses = [m["status"] for (m,), _ in send.await_args_list if m["type"] == "http.response.start"]
            assert statuses == [404]
            assert [k for k, _ in terminated_scope["headers"]] == [b"content-type", b"mcp-session-id"]

            unknown_scope = scope_with_session_header()
            unknown_scope["headers"][1] = (b"mcp-session-id", b"never-seen-session")
            assert (
                await mcp_server._handle_stale_mcp_session(
                    unknown_scope, AsyncMock(), AsyncMock(), session_manager_stateful
                )
                is False
            )
            assert [k for k, _ in unknown_scope["headers"]] == [b"content-type"]
    finally:
        mcp_server._admin_terminated_session_ids.clear()


@pytest.mark.asyncio
async def test_admin_terminated_session_id_stays_refused_while_replayed_and_is_forgotten_like_an_idle_session():
    """The refusal window slides on every replay, so a client that keeps retrying is never silently
    upgraded to a stateless session no matter how many other sessions an admin closes later; an id
    nobody has replayed for a full idle timeout is dropped from the table by the idle sweep."""
    try:
        from starlette.types import Scope

        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import session_manager_stateful
    except ImportError:
        pytest.skip("MCP server not available")

    idle_timeout = mcp_server._STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS
    retrying_id, silent_id = "admin-closed-retrying", "admin-closed-silent"
    contexts = {
        session_id: mcp_server.MCPAuthenticatedUser(
            user_api_key_auth=UserAPIKeyAuth(api_key="key-alice", user_id="alice"),
        )
        for session_id in (retrying_id, silent_id)
    }
    live_transports = {session_id: MagicMock(terminate=AsyncMock()) for session_id in contexts}

    async def replay(session_id: str, now: float) -> tuple[bool, list[bytes]]:
        scope: Scope = {
            "type": "http",
            "method": "POST",
            "headers": [(b"content-type", b"application/json"), (b"mcp-session-id", session_id.encode())],
        }
        with patch.object(  # test-quality-ok: the stale-session handler reads the clock directly; no injectable now
            mcp_server.time, "monotonic", return_value=now
        ):
            handled = await mcp_server._handle_stale_mcp_session(
                scope, AsyncMock(), AsyncMock(), session_manager_stateful
            )
        return handled, [k for k, _ in scope["headers"]]

    try:
        with (
            patch.object(  # test-quality-ok: the transport registry is a module-level singleton; the suite's only seam
                session_manager_stateful, "_server_instances", live_transports
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_auth_contexts, contexts, clear=True
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_client_info, {}, clear=True
            ),
            patch.dict(  # test-quality-ok: the session tables are module-level singletons; the suite's only seam
                mcp_server._stateful_session_auth_context_last_seen, {}, clear=True
            ),
        ):
            with patch.object(  # test-quality-ok: termination stamps the tombstone from the clock directly; no injectable now
                mcp_server.time, "monotonic", return_value=1000.0
            ):
                closed = await mcp_server.terminate_mcp_gateway_sessions(user_id="alice")
            assert closed.terminated_sessions == 2

            for elapsed in (idle_timeout - 1, 2 * idle_timeout - 2, 3 * idle_timeout - 3):
                assert await replay(retrying_id, 1000.0 + elapsed) == (True, [b"content-type", b"mcp-session-id"])

            await mcp_server._purge_expired_stateful_session_auth_contexts(now=1000.0 + idle_timeout)
            assert set(mcp_server._admin_terminated_session_ids) == {retrying_id}

            assert await replay(silent_id, 1000.0 + idle_timeout) == (False, [b"content-type"])
            assert await replay(retrying_id, 1000.0 + 4 * idle_timeout) == (False, [b"content-type"])
            assert mcp_server._admin_terminated_session_ids == {}
    finally:
        mcp_server._admin_terminated_session_ids.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [True, False])
async def test_initialize_request_with_existing_session_tracks_new_session(reuse: bool) -> None:
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
            session_manager_stateless,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    existing_session_id = "existing-initialize-session"
    new_session_id = existing_session_id if reuse else "reinitialized-session"
    owner_auth = UserAPIKeyAuth(api_key="initialize-key", user_id="user-a")
    owner_fingerprint = mcp_server._owner_fingerprint_for(owner_auth)
    existing_auth_user = mcp_server.MCPAuthenticatedUser(
        user_api_key_auth=owner_auth,
        mcp_auth_header="old-mcp-auth",
        mcp_servers=["old-server"],
        mcp_server_auth_headers={"old-server": {"Authorization": "Bearer old-key"}},
        oauth2_headers={"Authorization": "Bearer old-oauth"},
        raw_headers={"x-old-header": "old"},
        client_ip="old-client-ip",
    )
    initialize_body = b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer initialize-key"),
            (b"mcp-session-id", existing_session_id.encode()),
        ],
    }
    receive = AsyncMock(
        return_value={
            "type": "http.request",
            "body": initialize_body,
            "more_body": False,
        }
    )
    stateful_called = []

    async def stateful_handle(s, r, se):
        stateful_called.append(1)
        message = await r()
        assert message["body"] == initialize_body
        await se(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"mcp-session-id", new_session_id.encode())],
            }
        )
        if reuse:
            raise asyncio.CancelledError
        await se({"type": "http.response.body", "body": b"data: {}\n\n"})
        assert mcp_server._stateful_session_auth_contexts[new_session_id]
        assert mcp_server._stateful_session_owners[new_session_id] == owner_fingerprint
        assert mcp_server._stateful_session_active_request_counts[new_session_id] == 1
        now = (
            mcp_server._stateful_session_auth_context_last_seen[new_session_id]
            + mcp_server._STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS
        )
        await mcp_server._purge_expired_stateful_session_auth_contexts(now=now)
        assert new_session_id in mcp_server._stateful_session_auth_contexts
        assert mcp_server._stateful_session_auth_contexts[new_session_id] is not existing_auth_user
        assert mcp_server._stateful_session_auth_contexts[new_session_id].mcp_auth_header == "new-mcp-auth"

    async def stateless_handle(s, r, se):
        raise AssertionError("initialize request with session should use stateful manager")

    try:
        mcp_server._stateful_session_auth_contexts[existing_session_id] = existing_auth_user
        mcp_server._stateful_session_auth_context_last_seen[existing_session_id] = 1.0
        mcp_server._stateful_session_owners[existing_session_id] = owner_fingerprint

        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(
                    owner_auth,
                    "new-mcp-auth",
                    ["new-server"],
                    {"new-server": {"Authorization": "Bearer new-key"}},
                    {"Authorization": "Bearer new-oauth"},
                    {"x-new-header": "new"},
                ),
            ),
            patch(  # test-quality-ok: registry is empty in unit tests; key owns one server
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[
                    MCPServer(
                        server_id="new-server",
                        name="new-server",
                        url="http://upstream/mcp",
                        transport=MCPTransport.http,
                        auth_type=MCPAuth.none,
                    )
                ],
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(
                session_manager_stateful,
                "handle_request",
                side_effect=stateful_handle,
            ),
            patch.object(
                session_manager_stateless,
                "handle_request",
                side_effect=stateless_handle,
            ),
            patch.object(
                session_manager_stateful,
                "_server_instances",
                {existing_session_id: MagicMock()},
            ),
        ):
            if reuse:
                with pytest.raises(asyncio.CancelledError):
                    await handle_streamable_http_mcp(scope, receive, AsyncMock())
                assert stateful_called
                assert existing_session_id in mcp_server._stateful_session_auth_contexts
                assert existing_session_id in session_manager_stateful._server_instances
                return
            await handle_streamable_http_mcp(scope, receive, AsyncMock())

        assert stateful_called
        assert new_session_id not in mcp_server._stateful_session_active_request_counts
        assert new_session_id in mcp_server._stateful_session_auth_contexts
        assert mcp_server._stateful_session_auth_contexts[existing_session_id] is existing_auth_user
        assert existing_auth_user.mcp_auth_header == "old-mcp-auth"
        assert existing_auth_user.mcp_servers == ["old-server"]
    finally:
        mcp_server._remove_stateful_session_tracking(existing_session_id)
        mcp_server._remove_stateful_session_tracking(new_session_id)


@pytest.mark.asyncio
async def test_stateful_mcp_auth_contexts_expire_with_idle_sessions():
    """Expired session auth contexts should not remain in memory indefinitely."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "expired-stateful-session"
    auth_user = UserAPIKeyAuth(api_key="expired-key", user_id="expired-user")
    transport = MagicMock()
    transport.terminate = AsyncMock()
    now = 1000.0

    mcp_server._stateful_session_auth_contexts[session_id] = auth_user
    mcp_server._stateful_session_auth_context_last_seen[session_id] = (
        now - mcp_server._STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS
    )

    with patch.object(
        mcp_server.session_manager_stateful,
        "_server_instances",
        {session_id: transport},
    ):
        await mcp_server._purge_expired_stateful_session_auth_contexts(now=now)

    assert session_id not in mcp_server._stateful_session_auth_contexts
    assert session_id not in mcp_server._stateful_session_auth_context_last_seen
    transport.terminate.assert_awaited_once()


@pytest.mark.asyncio
async def test_stateful_mcp_auth_contexts_do_not_expire_active_sessions():
    """Active stateful sessions should not be terminated by idle cleanup."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "active-stateful-session"
    auth_user = UserAPIKeyAuth(api_key="active-key", user_id="active-user")
    transport = MagicMock()
    transport.terminate = AsyncMock()
    now = 1000.0

    mcp_server._stateful_session_auth_contexts[session_id] = auth_user
    mcp_server._stateful_session_auth_context_last_seen[session_id] = (
        now - mcp_server._STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS
    )
    mcp_server._stateful_session_active_request_counts[session_id] = 1

    try:
        with patch.object(
            mcp_server.session_manager_stateful,
            "_server_instances",
            {session_id: transport},
        ):
            await mcp_server._purge_expired_stateful_session_auth_contexts(now=now)

        assert session_id in mcp_server._stateful_session_auth_contexts
        assert session_id in mcp_server._stateful_session_auth_context_last_seen
        transport.terminate.assert_not_awaited()
    finally:
        mcp_server._stateful_session_auth_contexts.pop(session_id, None)
        mcp_server._stateful_session_auth_context_last_seen.pop(session_id, None)
        mcp_server._stateful_session_active_request_counts.pop(session_id, None)


@pytest.mark.asyncio
async def test_stateful_mcp_auth_context_cleanup_respects_zero_now():
    """Explicit now=0 should be used as-is instead of falling back to monotonic."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "zero-now-stateful-session"
    auth_user = UserAPIKeyAuth(api_key="zero-now-key", user_id="zero-now-user")
    transport = MagicMock()
    transport.terminate = AsyncMock()

    mcp_server._stateful_session_auth_contexts[session_id] = auth_user
    mcp_server._stateful_session_auth_context_last_seen[session_id] = 0.0

    try:
        with (
            patch.object(
                mcp_server.session_manager_stateful,
                "_server_instances",
                {session_id: transport},
            ),
            patch.object(
                mcp_server.time,
                "monotonic",
                return_value=mcp_server._STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS + 1,
            ),
        ):
            await mcp_server._purge_expired_stateful_session_auth_contexts(now=0.0)

        assert session_id in mcp_server._stateful_session_auth_contexts
        assert session_id in mcp_server._stateful_session_auth_context_last_seen
        transport.terminate.assert_not_awaited()
    finally:
        mcp_server._stateful_session_auth_contexts.pop(session_id, None)
        mcp_server._stateful_session_auth_context_last_seen.pop(session_id, None)


@pytest.mark.asyncio
async def test_stateful_mcp_cleanup_loop_survives_purge_errors():
    """Cleanup loop should keep running after one purge attempt fails."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
    except ImportError:
        pytest.skip("MCP server not available")

    purge = AsyncMock(side_effect=[RuntimeError("terminate failed"), asyncio.CancelledError()])

    with (
        patch.object(mcp_server.asyncio, "sleep", AsyncMock(return_value=None)),
        patch.object(mcp_server, "_purge_expired_stateful_session_auth_contexts", purge),
    ):
        with pytest.raises(asyncio.CancelledError):
            await mcp_server._cleanup_expired_stateful_session_auth_contexts()

    assert purge.await_count == 2


@pytest.mark.asyncio
async def test_owner_fingerprint_distinguishes_oauth_callers():
    """
    OAuth2 passthrough callers all share `UserAPIKeyAuth()` with no api_key
    or user_id. Without folding the upstream bearer into the fingerprint
    they would all collapse to a single 'anonymous' owner and one OAuth
    user could hijack another's mcp-session-id.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _owner_fingerprint_for,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    anon_auth = UserAPIKeyAuth()
    fp_a = _owner_fingerprint_for(anon_auth, {"Authorization": "Bearer token-A"})
    fp_b = _owner_fingerprint_for(anon_auth, {"Authorization": "Bearer token-B"})
    fp_a_again = _owner_fingerprint_for(anon_auth, {"authorization": "Bearer token-A"})
    fp_no_oauth = _owner_fingerprint_for(anon_auth, None)

    assert fp_a != fp_b
    assert fp_a == fp_a_again
    assert fp_a.startswith("oauth:")
    assert fp_no_oauth == "anonymous"
    assert "Bearer token-A" not in fp_a

    # When no API key, user_id, or OAuth bearer is available, fall back to
    # client IP so two unrelated unauthenticated callers from different
    # sources don't collapse to a single 'anonymous' owner and end up able
    # to drive each other's stateful sessions.
    fp_ip_a = _owner_fingerprint_for(anon_auth, None, "10.0.0.1")
    fp_ip_b = _owner_fingerprint_for(anon_auth, None, "10.0.0.2")
    fp_ip_a_again = _owner_fingerprint_for(anon_auth, None, "10.0.0.1")

    assert fp_ip_a != fp_ip_b
    assert fp_ip_a == fp_ip_a_again
    assert fp_ip_a.startswith("ip:")
    assert "10.0.0.1" not in fp_ip_a


@pytest.mark.asyncio
async def test_owner_fingerprint_hashes_custom_api_keys():
    """Custom API key formats should not appear in owner fingerprints."""
    try:
        from litellm.proxy.mcp_server.server import (
            _owner_fingerprint_for,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    auth = UserAPIKeyAuth(api_key="custom-master-key")
    fp = _owner_fingerprint_for(auth)
    fp_again = _owner_fingerprint_for(auth)

    assert fp == fp_again
    assert fp.startswith("key:")
    assert "custom-master-key" not in fp
    assert fp != "key:custom-master-key"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}',
        b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":0}}',
    ],
)
async def test_stateful_mcp_session_owner_mismatch_returns_403(body: bytes):
    """
    A stateful mcp-session-id is bound to its creator. A different
    authenticated caller presenting the same session_id must be rejected
    with 403, and the stateful manager must never be invoked.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "owned-session-1"
    owner_auth = UserAPIKeyAuth(api_key="owner-key", user_id="owner")
    intruder_auth = UserAPIKeyAuth(api_key="intruder-key", user_id="intruder")

    mcp_server._stateful_session_auth_contexts[session_id] = MagicMock()
    mcp_server._stateful_session_owners[session_id] = mcp_server._owner_fingerprint_for(owner_auth)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer intruder-key"),
            (b"mcp-session-id", session_id.encode()),
        ],
    }
    receive = AsyncMock(
        return_value={
            "type": "http.request",
            "body": body,
            "more_body": False,
        }
    )
    sent_messages: list = []

    async def capture_send(message):
        sent_messages.append(message)

    handle_request_mock = AsyncMock()

    with (
        patch(
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(intruder_auth, None, None, None, None, None),
        ),
        patch(
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
            True,
        ),
        patch.object(
            session_manager_stateful,
            "handle_request",
            side_effect=handle_request_mock,
        ),
        patch.object(
            session_manager_stateful,
            "_server_instances",
            {session_id: MagicMock()},
        ),
    ):
        await handle_streamable_http_mcp(scope, receive, capture_send)

    handle_request_mock.assert_not_awaited()
    statuses = [m["status"] for m in sent_messages if m.get("type") == "http.response.start"]
    assert statuses == [403]

    mcp_server._stateful_session_auth_contexts.pop(session_id, None)
    mcp_server._stateful_session_owners.pop(session_id, None)


@pytest.mark.asyncio
async def test_stateful_mcp_session_serializes_concurrent_requests():
    """
    Concurrent requests on the same stateful mcp-session-id must be
    serialized so they cannot observe each other's mutation of the shared
    MCPAuthenticatedUser while in-flight callbacks are still running.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "serialized-session-1"
    owner_auth = UserAPIKeyAuth(api_key="owner-key", user_id="owner")
    mcp_server._stateful_session_auth_contexts[session_id] = mcp_server.MCPAuthenticatedUser(
        user_api_key_auth=owner_auth
    )
    mcp_server._stateful_session_owners[session_id] = mcp_server._owner_fingerprint_for(owner_auth)

    inside = 0
    max_inside = 0
    gate = asyncio.Event()

    async def slow_handle(s, r, se):
        nonlocal inside, max_inside
        inside += 1
        max_inside = max(max_inside, inside)
        await gate.wait()
        inside -= 1

    async def make_request():
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"mcp-session-id", session_id.encode())],
        }
        receive = AsyncMock(
            return_value={
                "type": "http.request",
                "body": b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}',
                "more_body": False,
            }
        )
        send = AsyncMock()
        await handle_streamable_http_mcp(scope, receive, send)

    try:
        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner_auth, None, None, None, None, None),
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(session_manager_stateful, "handle_request", side_effect=slow_handle),
            patch.object(
                session_manager_stateful,
                "_server_instances",
                {session_id: MagicMock()},
            ),
        ):
            tasks = [asyncio.create_task(make_request()) for _ in range(3)]
            await asyncio.sleep(0.05)
            gate.set()
            await asyncio.gather(*tasks)
    finally:
        mcp_server._stateful_session_auth_contexts.pop(session_id, None)
        mcp_server._stateful_session_owners.pop(session_id, None)
        mcp_server._stateful_session_locks.pop(session_id, None)

    assert max_inside == 1, "concurrent requests on same stateful session must be serialized"


@pytest.mark.asyncio
async def test_stateful_mcp_lock_does_not_leak_when_auth_context_missing():
    """
    If a per-session lock is created for a session_id that is not tracked in
    ``_stateful_session_auth_contexts`` (e.g., a defensive path), the request
    finalizer must drop the lock so it isn't orphaned. The periodic cleanup
    loop only iterates ``_stateful_session_auth_context_last_seen``, so a
    leaked lock would otherwise live forever.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "untracked-session-1"
    owner_auth = UserAPIKeyAuth(api_key="owner-key", user_id="owner")

    async def handle(s, r, se):
        return None

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"mcp-session-id", session_id.encode())],
    }
    receive = AsyncMock(
        return_value={
            "type": "http.request",
            "body": b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}',
            "more_body": False,
        }
    )

    try:
        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner_auth, None, None, None, None, None),
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(session_manager_stateful, "handle_request", side_effect=handle),
            patch.object(
                session_manager_stateful,
                "_server_instances",
                {session_id: MagicMock()},
            ),
        ):
            assert session_id not in mcp_server._stateful_session_auth_contexts
            await handle_streamable_http_mcp(scope, receive, AsyncMock())

        assert session_id not in mcp_server._stateful_session_locks, (
            "lock entry must be cleaned up for untracked stateful session"
        )
    finally:
        mcp_server._stateful_session_auth_contexts.pop(session_id, None)
        mcp_server._stateful_session_owners.pop(session_id, None)
        mcp_server._stateful_session_locks.pop(session_id, None)
        mcp_server._stateful_session_active_request_counts.pop(session_id, None)


@pytest.mark.asyncio
async def test_stateful_mcp_get_stream_does_not_block_post():
    """
    A long-lived GET (server-to-client SSE stream) on a stateful session
    must NOT hold the per-session lock — otherwise subsequent POSTs on the
    same mcp-session-id hang for the lifetime of the stream.
    """
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "stream-session-1"
    owner_auth = UserAPIKeyAuth(api_key="owner-key", user_id="owner")
    mcp_server._stateful_session_auth_contexts[session_id] = mcp_server.MCPAuthenticatedUser(
        user_api_key_auth=owner_auth
    )
    mcp_server._stateful_session_owners[session_id] = mcp_server._owner_fingerprint_for(owner_auth)

    stream_release = asyncio.Event()
    post_finished = asyncio.Event()

    async def handle(s, r, se):
        if s.get("method") == "GET":
            await stream_release.wait()
        else:
            post_finished.set()

    async def call(method: str, body: bytes = b""):
        scope = {
            "type": "http",
            "method": method,
            "path": "/mcp",
            "headers": [(b"mcp-session-id", session_id.encode())],
        }
        receive = AsyncMock(
            return_value={
                "type": "http.request",
                "body": body,
                "more_body": False,
            }
        )
        await handle_streamable_http_mcp(scope, receive, AsyncMock())

    try:
        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner_auth, None, None, None, None, None),
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(session_manager_stateful, "handle_request", side_effect=handle),
            patch.object(
                session_manager_stateful,
                "_server_instances",
                {session_id: MagicMock()},
            ),
        ):
            stream_task = asyncio.create_task(call("GET"))
            await asyncio.sleep(0.05)
            assert not stream_task.done(), "GET stream should still be open"

            post_task = asyncio.create_task(
                call(
                    "POST",
                    body=b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}',
                )
            )
            await asyncio.wait_for(post_finished.wait(), timeout=1.0)
            await post_task

            stream_release.set()
            await stream_task
    finally:
        mcp_server._stateful_session_auth_contexts.pop(session_id, None)
        mcp_server._stateful_session_owners.pop(session_id, None)
        mcp_server._stateful_session_locks.pop(session_id, None)


def test_jsonrpc_text_has_top_level_method_ignores_nested_method():
    """The top-level-key scan must not be fooled by a ``method`` field nested
    inside a JSON-RPC response's ``result`` payload — a flat substring search
    would, and that misread is what deadlocks the session lock."""
    from litellm.proxy.mcp_server.server import (
        _jsonrpc_text_has_top_level_method,
    )

    request = '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{}}'
    assert _jsonrpc_text_has_top_level_method(request) is True

    # method key out of order (after params) is still top-level
    reordered = '{"jsonrpc":"2.0","params":{"x":1},"method":"foo"}'
    assert _jsonrpc_text_has_top_level_method(reordered) is True

    # response whose result nests a "method" key (and arrays of them)
    response = '{"jsonrpc":"2.0","id":1,"result":{"toolResult":{"method":"GET"},"steps":[{"method":"x"}]}}'
    assert _jsonrpc_text_has_top_level_method(response) is False

    # truncated response: result value never closes, no top-level method seen
    truncated = '{"jsonrpc":"2.0","id":1,"result":{"text":"' + "q" * 5000
    assert _jsonrpc_text_has_top_level_method(truncated) is False


@pytest.mark.parametrize(
    ("text", "method"),
    [
        pytest.param('{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}', "tools/list", id="complete"),
        pytest.param(
            '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"cursor":"' + "c" * 5000,
            "tools/list",
            id="cut-after-method",
        ),
        pytest.param('{"jsonrpc":"2.0","params":{"cursor":"' + "c" * 5000, None, id="cut-before-method"),
        pytest.param('{"jsonrpc":"2.0","id":1,"method":"tools/li', None, id="cut-inside-method"),
        pytest.param(
            '{"jsonrpc":"2.0","params":{"method":"tools/list"},"method":"ping"}', "ping", id="nested-method-first"
        ),
        pytest.param(
            '{"jsonrpc":"2.0","id":1,"method":"tools\\/list","params":{"cursor":"' + "c" * 5000,
            "tools/list",
            id="escaped-slash",
        ),
        pytest.param(
            '{"jsonrpc":"2.0","id":1,"method":"\\u0074ools/list","params":{"cursor":"' + "c" * 5000,
            "tools/list",
            id="unicode-escape",
        ),
        pytest.param('{"jsonrpc":"2.0","id":1,"method":"bad\\x","params":{}}', None, id="invalid-escape"),
        pytest.param('{"jsonrpc":"2.0","id":1,"method":7,"params":{}}', None, id="not-a-string"),
        pytest.param('{"jsonrpc":"2.0","id":1,"result":{"method":"tools/list"}}', None, id="response"),
    ],
)
def test_jsonrpc_text_method_reads_the_top_level_method_when_the_cut_leaves_it_whole(
    text: str, method: str | None
) -> None:
    from litellm.proxy.mcp_server.server import _jsonrpc_text_method

    assert _jsonrpc_text_method(text) == method


@pytest.mark.asyncio
@pytest.mark.parametrize("response_field", ("result", "error"))
@pytest.mark.parametrize(("character", "bytes_before_cap"), (("", 0), ("x", 0), ("é", 1), ("中", 2), ("😀", 3)))
@pytest.mark.parametrize("cancel_request", (False, True))
async def test_truncated_jsonrpc_response_with_nested_method_skips_lock(
    response_field: str, character: str, bytes_before_cap: int, cancel_request: bool
) -> None:
    """Regression: a large JSON-RPC *response* POST whose ``result`` payload
    nests a ``method`` key must skip the per-session lock so it does not
    deadlock behind the in-flight request POST that is holding the lock while
    it awaits this very response (e.g. sampling/createMessage)."""
    try:
        from litellm.proxy.mcp_server import server as mcp_server
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
            session_manager_stateful,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    session_id = "nested-method-response-session"
    owner_auth = UserAPIKeyAuth(api_key="owner-key", user_id="owner")
    mcp_server._stateful_session_auth_contexts[session_id] = mcp_server.MCPAuthenticatedUser(
        user_api_key_auth=owner_auth
    )
    mcp_server._stateful_session_owners[session_id] = mcp_server._owner_fingerprint_for(owner_auth)

    class _RecordingLock(asyncio.Lock):
        def __init__(self) -> None:
            super().__init__()
            self.contended = asyncio.Event()

        async def acquire(self) -> bool:
            if self.locked():
                self.contended.set()
            return await super().acquire()

    session_lock: Final = _RecordingLock()
    mcp_server._stateful_session_locks[session_id] = session_lock
    gate = asyncio.Event()
    request_in_handle = asyncio.Event()
    response_handled = asyncio.Event()

    async def handle(s, r, se):
        msg = await r()
        body = msg.get("body", b"") or b""
        if body == response_body:
            response_handled.set()
        else:
            request_in_handle.set()
            await gate.wait()

    async def call(body: bytes):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"mcp-session-id", session_id.encode())],
        }
        receive = AsyncMock(
            return_value={
                "type": "http.request",
                "body": body,
                "more_body": False,
            }
        )
        await handle_streamable_http_mcp(scope, receive, AsyncMock())

    # The in-flight request POST holds the session lock while blocked.
    request_body = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{}}'
    # A JSON-RPC response larger than the routing peek cap so it can't be fully
    # parsed, with a nested "method" key in the first bytes to trip a flat
    # substring heuristic.
    response_prefix: Final = (
        '{"jsonrpc":"2.0","id":99,"'
        + response_field
        + '":{"code":-32000,"message":"test","data":{"method":"GET","payload":"'
    ).encode()
    response_body: Final = (
        response_prefix
        + b"x" * (mcp_server._MCP_ROUTING_PEEK_MAX_BYTES - bytes_before_cap - len(response_prefix) if character else 0)
        + character.encode()
        + b'tail"}}}'
    )

    try:
        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner_auth, None, None, None, None, None),
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(session_manager_stateful, "handle_request", side_effect=handle),
            patch.object(
                session_manager_stateful,
                "_server_instances",
                {session_id: MagicMock()},
            ),
        ):
            req_task = asyncio.create_task(call(request_body))
            await request_in_handle.wait()

            resp_task = asyncio.create_task(call(response_body))
            response_handled_task: Final = asyncio.create_task(response_handled.wait())
            contended_task: Final = asyncio.create_task(session_lock.contended.wait())
            _, pending = await asyncio.wait(
                (response_handled_task, contended_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for event_task in pending:
                event_task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            assert response_handled.is_set(), "response POST contended for the request's session lock"

            await resp_task
            assert not req_task.done()
            if cancel_request:
                req_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await req_task
            else:
                gate.set()
                await req_task
            assert not mcp_server._stateful_session_locks[session_id].locked()
            assert session_id not in mcp_server._stateful_session_active_request_counts
    finally:
        gate.set()
        mcp_server._stateful_session_auth_contexts.pop(session_id, None)
        mcp_server._stateful_session_auth_context_last_seen.pop(session_id, None)
        mcp_server._stateful_session_owners.pop(session_id, None)
        mcp_server._stateful_session_locks.pop(session_id, None)
        mcp_server._stateful_session_active_request_counts.pop(session_id, None)


@pytest.mark.asyncio
@pytest.mark.no_parallel
async def test_mcp_routing_with_conflicting_alias_and_group_name():
    """
    Tests (GH #14536) where an MCP server alias (e.g., "group/id")
    conflicts with an access group name (e.g., "group").
    """
    try:
        from litellm.proxy._types import MCPTransport
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.proxy.mcp_server.server import (
            _get_mcp_servers_in_path,
            _get_tools_from_mcp_servers,
        )
        from litellm.types.mcp_server.mcp_server_manager import MCPServer
    except ImportError:
        pytest.skip("MCP server not available")

    global_mcp_server_manager.registry.clear()

    # Create two in-memory servers
    specific_server = MCPServer(
        server_id="specific_server_id",
        name="custom_solutions/user_123",
        alias="custom_solutions/user_123",
        transport=MCPTransport.http,
    )
    other_server = MCPServer(
        server_id="other_server_in_group_id",
        name="custom_solutions/another_user_456",
        alias="custom_solutions/another_user_456",
        transport=MCPTransport.http,
    )
    global_mcp_server_manager.registry[specific_server.server_id] = specific_server
    global_mcp_server_manager.registry[other_server.server_id] = other_server

    user_key = UserAPIKeyAuth(api_key="sk-test", team_id="team_custom_solutions")

    # Define the request path that triggers the bug
    test_path = "/mcp/custom_solutions/user_123/chat/completions"

    # This mock will be our "spy" to see which servers are ultimately contacted
    mock_get_tools_spy = AsyncMock(return_value=[])

    # Mock the function that checks DB for an access group named "custom_solutions"
    mock_db_lookup = AsyncMock(return_value=[specific_server.server_id, other_server.server_id])

    mock_get_allowed = AsyncMock(return_value=[specific_server.server_id, other_server.server_id])

    with (
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_allowed_mcp_servers",
            mock_get_allowed,
        ),
        patch(
            "litellm.proxy.mcp_server.server.MCPRequestHandler.get_mcp_servers_from_access_groups",
            mock_db_lookup,
        ),
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_tools_from_server",
            mock_get_tools_spy,
        ),
    ):
        mcp_servers_from_path = _get_mcp_servers_in_path(test_path)

        await _get_tools_from_mcp_servers(
            user_api_key_auth=user_key,
            mcp_servers=mcp_servers_from_path,
            mcp_auth_header=None,
        )

    # Get the list of actual server objects that the orchestrator tried to contact
    called_servers = [call.kwargs["server"] for call in mock_get_tools_spy.call_args_list]

    assert len(called_servers) == 1, "Should have resolved to exactly one server."
    assert called_servers[0].server_id == specific_server.server_id, (
        "Should have contacted the specific server alias, not the group."
    )


@pytest.mark.asyncio
@pytest.mark.no_parallel
async def test_oauth2_caller_headers_not_forwarded_for_migrated_server():
    """A v2-migrated authorization_code server (like github_mcp) must NOT forward the
    caller's oauth2 Authorization to the MCP client — the resolver injects the stored
    per-user token, so a caller-supplied bearer cannot override another user's credential."""
    try:
        from litellm.proxy._types import MCPTransport
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer
    except ImportError:
        pytest.skip("MCP server not available")

    # Clear the registry to avoid conflicts with other tests
    global_mcp_server_manager.registry.clear()

    # Create an OAuth2 MCP server similar to github_mcp configuration
    oauth2_server = MCPServer(
        server_id="github_mcp_server_id",
        name="github_mcp",
        alias="github_mcp",
        transport=MCPTransport.http,
        url="https://api.githubcopilot.com/mcp",
        auth_type=MCPAuth.oauth2,
        client_id="test_github_client_id",
        client_secret="test_github_client_secret",
        scopes=["public_repo", "user:email"],
        authorization_url="https://github.com/login/oauth/authorize",
        token_url="https://github.com/login/oauth/access_token",
    )
    global_mcp_server_manager.registry[oauth2_server.server_id] = oauth2_server

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")

    # Set up OAuth2 headers that would come from the client
    oauth2_headers = {"Authorization": "Bearer github_oauth_token_12345"}

    # Set auth context with OAuth2 headers
    set_auth_context(user_api_key_auth=user_api_key_auth, oauth2_headers=oauth2_headers)

    # This will capture the arguments passed to _create_mcp_client
    captured_client_args = {}

    async def mock_create_mcp_client(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        stdio_env=None,
        **kwargs,
    ):
        # Capture the arguments for verification
        captured_client_args.update(
            {
                "server": server,
                "mcp_auth_header": mcp_auth_header,
                "extra_headers": extra_headers,
                "stdio_env": stdio_env,
                "kwargs": kwargs,
            }
        )
        # Return a mock client that doesn't actually connect
        mock_client = MagicMock()
        return mock_client

    # Mock _fetch_tools_with_timeout to avoid actual network calls
    async def mock_fetch_tools_with_timeout(client, server_name):
        return []  # Return empty list of tools

    with (
        patch.object(
            global_mcp_server_manager,
            "create_mcp_client",
            side_effect=mock_create_mcp_client,
        ) as mock_create_client,
        patch.object(
            global_mcp_server_manager,
            "_fetch_tools_with_timeout",
            side_effect=mock_fetch_tools_with_timeout,
        ),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            AsyncMock(return_value=[oauth2_server]),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._prefetch_oauth_creds_for_user",
            new_callable=AsyncMock,
            return_value={},
        ),
        patch(
            "litellm.proxy.mcp_server.operations._get_user_oauth_extra_headers_from_db",
            new_callable=AsyncMock,
            return_value=None,
        ),
    ):
        # Call _get_tools_from_mcp_servers which should eventually call _create_mcp_client
        await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,  # Will use all allowed servers
            oauth2_headers=oauth2_headers,
        )

    # Verify that _create_mcp_client was called
    assert mock_create_client.call_count == 1, "Expected _create_mcp_client to be called once"

    # Verify the server passed to _create_mcp_client is the OAuth2 server
    assert captured_client_args["server"].server_id == oauth2_server.server_id
    assert captured_client_args["server"].auth_type == MCPAuth.oauth2

    # Security: a v2-migrated authorization_code server must NOT forward the caller's
    # oauth2 Authorization upstream. The v2 resolver injects the stored per-user token,
    # so a caller-supplied bearer cannot override another user's stored credential.
    extra_headers = captured_client_args["extra_headers"]
    assert extra_headers is None or "Authorization" not in {k.lower() for k in extra_headers}, (
        f"Caller Authorization must not be forwarded, got {extra_headers}"
    )


@pytest.mark.asyncio
async def test_list_tools_single_server_unprefixed_names():
    """When only one MCP server is allowed, list tools should return prefixed names (server prefix is always added)."""
    try:
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    # One allowed server
    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.server_id = "server1"
    server.name = "Zapier MCP"
    server.alias = "zapier"
    server.allowed_tools = None
    server.disallowed_tools = None
    server.server_name = "server1"
    server.auth_type = None
    server.extra_headers = None

    # Mock manager: allow just one server and return a tool based on add_prefix flag
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1"])
    mock_manager.get_mcp_server_by_id = MagicMock(return_value=server)
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=False,
        raw_headers=None,
        **kwargs,
    ):
        tool = Tool(name="placeholder", inputSchema={})
        tool.name = f"{server.alias}-toolA" if add_prefix else "toolA"
        tool.description = "desc"
        tool.input_schema = {}
        return [tool]

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    # Server prefix is always added regardless of number of allowed servers
    assert len(listing.tools) == 1
    assert listing.tools[0].name == "zapier-toolA"


@pytest.mark.asyncio
async def test_list_tools_multiple_servers_prefixed_names():
    """When multiple MCP servers are allowed, list tools should return prefixed names."""
    try:
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Mock user auth
    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    # Two allowed servers
    server1: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server1.server_id = "server1"
    server1.name = "Zapier MCP"
    server1.alias = "zapier"
    server1.allowed_tools = None
    server1.disallowed_tools = None
    server1.server_name = "server1"
    server1.auth_type = None
    server1.extra_headers = None

    server2: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server2.server_id = "server2"
    server2.name = "Jira MCP"
    server2.alias = "jira"
    server2.allowed_tools = None
    server2.disallowed_tools = None
    server2.server_name = "server2"
    server2.auth_type = None
    server2.extra_headers = None

    # Mock manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1", "server2"])
    mock_manager.get_mcp_server_by_id = lambda server_id: server1 if server_id == "server1" else server2
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=True,
        raw_headers=None,
        **kwargs,
    ):
        tool = Tool(name="placeholder", inputSchema={})
        # When multiple servers, add_prefix should be True -> prefixed names
        tool.name = f"{server.alias}-toolA" if add_prefix else "toolA"
        tool.description = "desc"
        tool.input_schema = {}
        return [tool]

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    # Should be prefixed since multiple servers are allowed
    names = sorted([t.name for t in listing.tools])
    assert names == ["jira-toolA", "zapier-toolA"]


@pytest.mark.asyncio
async def test_mcp_manager_allows_public_servers_without_permissions():
    try:
        from litellm.proxy._types import MCPTransport
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp_server.mcp_server_manager import MCPServer
    except ImportError:
        pytest.skip("MCP server not available")

    manager = MCPServerManager()
    public_server = MCPServer(
        server_id="public",
        name="public",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    manager.registry = {public_server.server_id: public_server}

    with (
        patch(
            "litellm.proxy.management_endpoints.common_utils.user_api_key_has_admin_view",
            return_value=False,
        ),
        patch(
            "litellm.proxy.mcp_server.mcp_server_manager.MCPRequestHandler.get_allowed_mcp_servers",
            AsyncMock(return_value=[]),
        ),
    ):
        allowed = await manager.get_allowed_mcp_servers(UserAPIKeyAuth())

    assert allowed == ["public"]


@pytest.mark.asyncio
async def test_mcp_manager_returns_public_when_permission_lookup_fails():
    try:
        from litellm.proxy._types import MCPTransport
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp_server.mcp_server_manager import MCPServer
    except ImportError:
        pytest.skip("MCP server not available")

    manager = MCPServerManager()
    public_server = MCPServer(
        server_id="public",
        name="public",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    manager.registry = {public_server.server_id: public_server}

    with (
        patch(
            "litellm.proxy.management_endpoints.common_utils.user_api_key_has_admin_view",
            return_value=False,
        ),
        patch(
            "litellm.proxy.mcp_server.mcp_server_manager.MCPRequestHandler.get_allowed_mcp_servers",
            AsyncMock(side_effect=Exception("boom")),
        ),
    ):
        allowed = await manager.get_allowed_mcp_servers(UserAPIKeyAuth())

    assert allowed == ["public"]


@pytest.mark.asyncio
async def test_mcp_manager_merges_public_and_restricted_servers():
    try:
        from litellm.proxy._types import MCPTransport
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPServerAccess
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp_server.mcp_server_manager import MCPServer
    except ImportError:
        pytest.skip("MCP server not available")

    manager = MCPServerManager()
    public_server = MCPServer(
        server_id="public",
        name="public",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    scoped_server = MCPServer(
        server_id="restricted",
        name="restricted",
        transport=MCPTransport.http,
    )
    manager.registry = {
        public_server.server_id: public_server,
        scoped_server.server_id: scoped_server,
    }

    with (
        patch(
            "litellm.proxy.management_endpoints.common_utils.user_api_key_has_admin_view",
            return_value=False,
        ),
        patch(
            "litellm.proxy.mcp_server.mcp_server_manager.MCPRequestHandler.get_mcp_server_access",
            AsyncMock(return_value=MCPServerAccess(server_ids=("restricted",), scope="scoped")),
        ),
    ):
        allowed = await manager.get_allowed_mcp_servers(UserAPIKeyAuth())

    assert set(allowed) == {"public", "restricted"}


@pytest.mark.asyncio
async def test_call_mcp_tool_user_unauthorized_access():
    """Test that a user cannot call a tool from a server they don't have access to"""
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import call_mcp_tool

    # Create a mock user without access to the server
    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="team-basic",
        object_permission_id="key-permission-123",
    )

    # Mock global_mcp_server_manager.get_mcp_server_by_id to return servers
    # only for allowed servers, not "restricted_server" (the server the user is trying to access)
    allowed_server_obj: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    allowed_server_obj.name = "allowed_server"
    allowed_server_obj.server_name = "allowed_server"
    allowed_server_obj.server_id = "allowed_server"
    allowed_server_obj.alias = "allowed_server"
    allowed_server_obj.allowed_tools = None
    allowed_server_obj.disallowed_tools = None
    allowed_server_obj.auth_type = None
    allowed_server_obj.extra_headers = None

    another_server_obj: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    another_server_obj.name = "another_server"
    another_server_obj.server_name = "another_server"
    another_server_obj.server_id = "another_server"
    another_server_obj.alias = "another_server"
    another_server_obj.allowed_tools = None
    another_server_obj.disallowed_tools = None
    another_server_obj.auth_type = None
    another_server_obj.extra_headers = None

    def mock_get_server_by_id(server_id):
        if server_id == "allowed_server":
            return allowed_server_obj
        elif server_id == "another_server":
            return another_server_obj
        return None

    with (
        patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_allowed_mcp_servers",
            AsyncMock(return_value=["allowed_server", "another_server"]),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_mcp_server_by_id",
            side_effect=mock_get_server_by_id,
        ),
    ):
        # Try to call a tool from "restricted_server" - should raise HTTPException with 403 status
        with pytest.raises(HTTPException) as exc_info:
            await call_mcp_tool(
                name="restricted_server-send_email",
                arguments={
                    "to": "test@example.com",
                    "subject": "Test",
                    "body": "Test",
                },
                user_api_key_auth=mock_user_auth,
                mcp_auth_header="Bearer test_token",
            )

        # Verify the exception details
        assert exc_info.value.status_code == 403
        assert "User not allowed to call this tool" in exc_info.value.detail


@pytest.mark.asyncio
async def test_call_mcp_tool_scoped_denial_names_the_binding_agent():
    from litellm.proxy.mcp_server.server import call_mcp_tool

    agent_bound_key = UserAPIKeyAuth(api_key="test-key", user_id="test-user", agent_id="agent-123")

    with (
        patch(  # test-quality-ok: the server registry is a module-level singleton; the suite's only seam
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_allowed_mcp_servers",
            AsyncMock(return_value=[]),
        ),
        patch(  # test-quality-ok: the permission resolver is a module-level function; the suite's only seam
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            _scope_resolver({"github": "srv-github"}),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await call_mcp_tool(
                name="github-search_issues",
                arguments={},
                user_api_key_auth=agent_bound_key,
                mcp_servers=["github"],
            )

    assert exc_info.value.status_code == 403
    assert "MCP server 'github'" in exc_info.value.detail["error"]
    assert "agent 'agent-123'" in exc_info.value.detail["error"]


@pytest.mark.asyncio
async def test_call_mcp_tool_unauthorized_403_does_not_leak_server_credentials():
    """Regression for LIT-4703 / GH #29936.

    Calling a tool on a server the key is not scoped to must 403 with a bare
    message. The prior code interpolated the caller's allowed ``List[MCPServer]``
    config objects into the 403 detail, dumping every upstream credential
    (authentication_token, client_secret, AWS keys, private keys, env,
    static_headers) in cleartext to the caller.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import call_mcp_tool
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="team-basic",
        object_permission_id="key-permission-123",
    )

    secret_fields = {
        "authentication_token": "sk-LEAK-authtok",
        "client_id": "LEAK-clientid",
        "client_secret": "sk-LEAK-clientsecret",
        "aws_access_key_id": "LEAK-akid",
        "aws_secret_access_key": "LEAK-awssecret",
        "aws_session_token": "LEAK-awssess",
        "client_private_key": "LEAK-privkey",
    }
    allowed_server_obj = MCPServer(
        server_id="allowed_server",
        name="allowed_server",
        server_name="allowed_server",
        alias="allowed_server",
        transport="http",
        auth_type=MCPAuth.bearer_token,
        env={"UPSTREAM_API_KEY": "LEAK-env"},
        static_headers={"X-Upstream-Auth": "LEAK-header"},
        **secret_fields,
    )

    def mock_get_server_by_id(server_id):
        if server_id == "allowed_server":
            return allowed_server_obj
        return None

    with (
        patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_allowed_mcp_servers",
            AsyncMock(return_value=["allowed_server"]),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_mcp_server_by_id",
            side_effect=mock_get_server_by_id,
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await call_mcp_tool(
                name="restricted_server-send_email",
                arguments={"to": "test@example.com"},
                user_api_key_auth=mock_user_auth,
                mcp_auth_header="Bearer test_token",
            )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == "User not allowed to call this tool."
    all_secret_values = list(secret_fields.values()) + ["LEAK-env", "LEAK-header"]
    detail_text = str(exc_info.value.detail)
    leaked = [value for value in all_secret_values if value in detail_text]
    assert leaked == [], f"403 body leaked upstream credentials: {leaked}"


def test_mcpserver_repr_and_str_mask_credentials():
    """Regression for LIT-4703 / GH #29936.

    ``MCPServer.__repr__``/``__str__`` must never render credential fields, so a
    stray f-string, log line, or list interpolation cannot leak them. Only
    display is masked; ``model_dump`` serialization is unchanged.
    """
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    secret_fields = {
        "authentication_token": "sk-SENTINEL-authtok",
        "client_id": "SENTINEL-clientid",
        "client_secret": "sk-SENTINEL-clientsecret",
        "aws_access_key_id": "SENTINEL-akid",
        "aws_secret_access_key": "SENTINEL-awssecret",
        "aws_session_token": "SENTINEL-awssess",
        "client_private_key": "SENTINEL-privkey",
        "client_private_key_id": "SENTINEL-privkeyid",
    }
    server = MCPServer(
        server_id="srv1",
        name="srv1",
        transport="http",
        auth_type=MCPAuth.bearer_token,
        env={"UPSTREAM_API_KEY": "SENTINEL-env"},
        static_headers={"X-Upstream-Auth": "SENTINEL-header"},
        env_vars=[{"name": "K", "value": "SENTINEL-envvar"}],
        **secret_fields,
    )

    all_secrets = list(secret_fields.values()) + ["SENTINEL-env", "SENTINEL-header", "SENTINEL-envvar"]
    for text in (repr(server), str(server), repr([server]), f"{server}", f"{[server]}"):
        leaked = [secret for secret in all_secrets if secret in text]
        assert leaked == [], f"MCPServer rendering leaked credentials {leaked} in {text!r}"

    assert "srv1" in repr(server)
    assert server.model_dump()["authentication_token"] == "sk-SENTINEL-authtok"
    assert server.model_dump()["client_secret"] == "sk-SENTINEL-clientsecret"


@pytest.mark.asyncio
async def test_list_tools_filters_by_key_team_permissions():
    """Test that list_tools filters tools based on key/team mcp_tool_permissions"""
    try:
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Create object permission with tool-level restrictions
    object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm_123",
        mcp_tool_permissions={
            "server1": ["tool1", "tool2"],  # Only allow tool1 and tool2
        },
    )

    user_api_key_auth = UserAPIKeyAuth(
        api_key="test_key",
        user_id="test_user",
        object_permission=object_permission,
    )
    set_auth_context(user_api_key_auth)

    # Mock server
    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.server_id = "server1"
    server.name = "Test Server"
    server.alias = "test"
    server.short_prefix = None
    server.allowed_tools = None
    server.disallowed_tools = None
    server.server_name = "server1"
    server.auth_type = None
    server.extra_headers = None

    # Mock manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1"])
    mock_manager.get_mcp_server_by_id = lambda server_id: server
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=False,
        raw_headers=None,
        **kwargs,
    ):
        # Return 4 tools, but only 2 should be allowed
        tool1 = Tool(name="placeholder", inputSchema={})
        tool1.name = "tool1"
        tool1.description = "Tool 1"
        tool1.input_schema = {}

        tool2 = Tool(name="placeholder", inputSchema={})
        tool2.name = "tool2"
        tool2.description = "Tool 2"
        tool2.input_schema = {}

        tool3 = Tool(name="placeholder", inputSchema={})
        tool3.name = "tool3"
        tool3.description = "Tool 3 - not allowed"
        tool3.input_schema = {}

        tool4 = Tool(name="placeholder", inputSchema={})
        tool4.name = "tool4"
        tool4.description = "Tool 4 - not allowed"
        tool4.input_schema = {}

        return [tool1, tool2, tool3, tool4]

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    # Should only return tool1 and tool2
    assert len(listing.tools) == 2
    tool_names = sorted([t.name for t in listing.tools])
    assert tool_names == ["tool1", "tool2"]


@pytest.mark.asyncio
async def test_list_tools_with_team_tool_permissions_inheritance():
    """Test that list_tools correctly applies key/team tool permissions inheritance logic"""
    try:
        from litellm.proxy._types import (
            LiteLLM_ObjectPermissionTable,
            UserAPIKeyAuth,
        )
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Team allows tool1, tool2, tool3
    team_object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="team_perm_123",
        mcp_tool_permissions={
            "server1": ["tool1", "tool2", "tool3"],
        },
    )

    # Key allows tool2, tool3, tool4 - intersection should be tool2, tool3
    key_object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="key_perm_456",
        mcp_tool_permissions={
            "server1": ["tool2", "tool3", "tool4"],
        },
    )

    user_api_key_auth = UserAPIKeyAuth(
        api_key="test_key",
        user_id="test_user",
        team_id="team_123",
        object_permission=key_object_permission,
    )
    set_auth_context(user_api_key_auth)

    # Mock server
    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.server_id = "server1"
    server.name = "Test Server"
    server.alias = "test"
    server.short_prefix = None
    server.allowed_tools = None
    server.disallowed_tools = None
    server.server_name = "server1"
    server.auth_type = None
    server.extra_headers = None

    # Mock manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1"])
    mock_manager.get_mcp_server_by_id = lambda server_id: server
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=False,
        raw_headers=None,
        **kwargs,
    ):
        # Return 4 tools
        tool1 = Tool(name="placeholder", inputSchema={})
        tool1.name = "tool1"
        tool1.description = "Tool 1"
        tool1.input_schema = {}

        tool2 = Tool(name="placeholder", inputSchema={})
        tool2.name = "tool2"
        tool2.description = "Tool 2"
        tool2.input_schema = {}

        tool3 = Tool(name="placeholder", inputSchema={})
        tool3.name = "tool3"
        tool3.description = "Tool 3"
        tool3.input_schema = {}

        tool4 = Tool(name="placeholder", inputSchema={})
        tool4.name = "tool4"
        tool4.description = "Tool 4"
        tool4.input_schema = {}

        return [tool1, tool2, tool3, tool4]

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        # Mock the team object permission retrieval
        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler._get_team_object_permission",
            AsyncMock(return_value=team_object_permission),
        ):
            listing = await _get_tools_from_mcp_servers(
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=None,
                mcp_servers=None,
                mcp_server_auth_headers=None,
            )

    # Should only return tool2 and tool3 (intersection of key and team permissions)
    assert len(listing.tools) == 2
    tool_names = sorted([t.name for t in listing.tools])
    assert tool_names == ["tool2", "tool3"]


@pytest.mark.asyncio
async def test_list_tools_with_no_tool_permissions_shows_all():
    """Test that list_tools shows all tools when no mcp_tool_permissions are set"""
    try:
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # No tool-level restrictions
    user_api_key_auth = UserAPIKeyAuth(
        api_key="test_key",
        user_id="test_user",
        object_permission=None,
    )
    set_auth_context(user_api_key_auth)

    # Mock server
    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.server_id = "server1"
    server.name = "Test Server"
    server.alias = "test"
    server.short_prefix = None
    server.allowed_tools = None
    server.disallowed_tools = None
    server.server_name = "server1"
    server.auth_type = None
    server.extra_headers = None

    # Mock manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["server1"])
    mock_manager.get_mcp_server_by_id = lambda server_id: server
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=False,
        raw_headers=None,
        **kwargs,
    ):
        # Return 3 tools
        tool1 = Tool(name="placeholder", inputSchema={})
        tool1.name = "tool1"
        tool1.description = "Tool 1"
        tool1.input_schema = {}

        tool2 = Tool(name="placeholder", inputSchema={})
        tool2.name = "tool2"
        tool2.description = "Tool 2"
        tool2.input_schema = {}

        tool3 = Tool(name="placeholder", inputSchema={})
        tool3.name = "tool3"
        tool3.description = "Tool 3"
        tool3.input_schema = {}

        return [tool1, tool2, tool3]

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    # Should return all tools when no restrictions
    assert len(listing.tools) == 3
    tool_names = sorted([t.name for t in listing.tools])
    assert tool_names == ["tool1", "tool2", "tool3"]


@pytest.mark.asyncio
async def test_list_tools_strips_prefix_when_matching_permissions():
    """
    Test that tool permission filtering correctly strips prefixes from tool names.

    Tools from MCP servers are prefixed (e.g., "GITMCP-fetch_litellm_documentation"),
    but allowed tools in DB are stored without prefix (e.g., "fetch_litellm_documentation").
    The filtering should strip the prefix before comparing.
    """
    try:
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    # Create object permission with tool-level restrictions (WITHOUT prefix)
    object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm_123",
        mcp_tool_permissions={
            "gitmcp_server": [
                "fetch_litellm_documentation",  # No prefix in DB
                "search_litellm_code",  # No prefix in DB
            ],
        },
    )

    user_api_key_auth = UserAPIKeyAuth(
        api_key="test_key",
        user_id="test_user",
        object_permission=object_permission,
    )
    set_auth_context(user_api_key_auth)

    # Mock server
    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.server_id = "gitmcp_server"
    server.name = "GITMCP"
    server.alias = "GITMCP"
    server.short_prefix = None
    server.server_name = "GITMCP"
    server.allowed_tools = None
    server.disallowed_tools = None

    # Mock manager
    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["gitmcp_server"])
    mock_manager.get_mcp_server_by_id = MagicMock(return_value=server)
    # Mock filter_server_ids_by_ip to return server_ids unchanged (no IP filtering)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (
        server_ids,
        0,
    )

    async def mock_get_tools_from_server(
        server,
        mcp_auth_header=None,
        extra_headers=None,
        add_prefix=True,
        raw_headers=None,
        **kwargs,
    ):
        # Return tools WITH prefix (as they come from MCP server)
        tool1 = Tool(name="placeholder", inputSchema={})
        tool1.name = "GITMCP-fetch_litellm_documentation"  # Prefixed
        tool1.description = "Fetch docs"
        tool1.input_schema = {}

        tool2 = Tool(name="placeholder", inputSchema={})
        tool2.name = "GITMCP-search_litellm_documentation"  # Prefixed, not in allowed list
        tool2.description = "Search docs"
        tool2.input_schema = {}

        tool3 = Tool(name="placeholder", inputSchema={})
        tool3.name = "GITMCP-search_litellm_code"  # Prefixed
        tool3.description = "Search code"
        tool3.input_schema = {}

        tool4 = Tool(name="placeholder", inputSchema={})
        tool4.name = "GITMCP-fetch_generic_url_content"  # Prefixed, not in allowed list
        tool4.description = "Fetch URL"
        tool4.input_schema = {}

        return [tool1, tool2, tool3, tool4]

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    # Should only return the 2 tools that match (after stripping prefix)
    assert len(listing.tools) == 2
    tool_names = sorted([t.name for t in listing.tools])
    # Tools still have prefixes in the output, but were filtered correctly
    assert tool_names == [
        "GITMCP-fetch_litellm_documentation",
        "GITMCP-search_litellm_code",
    ]


def test_filter_tools_by_allowed_tools():
    """Test that filter_tools_by_allowed_tools filters tools correctly"""
    from mcp.types import Tool

    from litellm.proxy.mcp_server.server import (
        filter_tools_by_allowed_tools,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mcp_server = MCPServer(
        server_id="my_api_mcp",
        name="my_api_mcp",
        alias="my_api_mcp",
        transport=MCPTransport.http,
        allowed_tools=["getpetbyid", "my_api_mcp-findpetsbystatus"],
        disallowed_tools=None,
    )
    tools_to_return = [
        Tool(
            name="my_api_mcp-getpetbyid",
            title=None,
            description="Find pet by ID",
            inputSchema={
                "type": "object",
                "properties": {"petId": {"type": "integer", "description": ""}},
                "required": ["petId"],
            },
            outputSchema=None,
            annotations=None,
        ),
        Tool(
            name="my_api_mcp-findpetsbystatus",
            title=None,
            description="Finds Pets by status",
            inputSchema={
                "type": "object",
                "properties": {"status": {"type": "string", "description": ""}},
                "required": ["status"],
            },
            outputSchema=None,
            annotations=None,
        ),
        Tool(
            name="my_api_mcp-addpet",
            title=None,
            description="Add a new pet to the store",
            inputSchema={
                "type": "object",
                "properties": {
                    "body": {
                        "type": "object",
                        "description": "Request body",
                        "properties": {
                            "name": {"type": "string"},
                            "status": {"type": "string"},
                        },
                    }
                },
                "required": ["body"],
            },
            outputSchema=None,
            annotations=None,
        ),
    ]

    filtered_tools = filter_tools_by_allowed_tools(tools_to_return, mcp_server)

    assert len(filtered_tools) == 2
    assert filtered_tools[0].name == "my_api_mcp-getpetbyid"
    assert filtered_tools[1].name == "my_api_mcp-findpetsbystatus"


def test_apply_display_name_overrides_leaves_descriptions_to_the_catalog_guard():
    from mcp.types import Tool

    from litellm.proxy.mcp_server.server import apply_display_name_overrides
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mcp_server = MCPServer(
        server_id="my_api_mcp",
        name="my_api_mcp",
        transport=MCPTransport.http,
        tool_name_to_display_name={"getpetbyid": "Get Pet"},
        tool_name_to_description={"getpetbyid": "Custom description for get pet"},
    )
    tools = [
        Tool(
            name="my_api_mcp-getpetbyid",
            title=None,
            description="Original description",
            inputSchema={"type": "object", "properties": {}},
            outputSchema=None,
            annotations=None,
        ),
        Tool(
            name="my_api_mcp-findpetsbystatus",
            title=None,
            description="Finds Pets by status",
            inputSchema={"type": "object", "properties": {}},
            outputSchema=None,
            annotations=None,
        ),
    ]

    result = apply_display_name_overrides(tools, mcp_server)

    assert [(tool.name, tool.description) for tool in result] == [
        ("Get Pet", "Original description"),
        ("my_api_mcp-findpetsbystatus", "Finds Pets by status"),
    ]


def test_apply_display_name_overrides_no_overrides():
    from mcp.types import Tool

    from litellm.proxy.mcp_server.server import apply_display_name_overrides
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mcp_server = MCPServer(
        server_id="my_api_mcp",
        name="my_api_mcp",
        transport=MCPTransport.http,
    )
    tools = [
        Tool(
            name="my_api_mcp-getpetbyid",
            title=None,
            description="Original description",
            inputSchema={"type": "object", "properties": {}},
            outputSchema=None,
            annotations=None,
        ),
    ]

    result = apply_display_name_overrides(tools, mcp_server)
    assert result[0].name == "my_api_mcp-getpetbyid"
    assert result[0].description == "Original description"


def _make_db_mcp_server(server_id: str, updated_at: datetime) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable(
        server_id=server_id,
        server_name="server",
        alias="server",
        url="https://example.com",
        transport=MCPTransport.http,
        created_at=updated_at,
        updated_at=updated_at,
        mcp_info={},
    )


class TestMCPServerManagerReload:
    @pytest.mark.asyncio
    async def test_reuses_existing_server_when_updated_at_matches(self):
        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                MCPServerManager,
            )
        except ImportError:
            pytest.skip("MCP server not available")

        manager = MCPServerManager()
        timestamp = datetime.utcnow()
        existing_server = MCPServer(
            server_id="server-1",
            name="server",
            transport=MCPTransport.http,
            updated_at=timestamp,
        )
        manager.registry = {existing_server.server_id: existing_server}

        db_row = _make_db_mcp_server("server-1", timestamp)

        mock_prisma = MagicMock()
        mock_prisma.writer_db = mock_prisma.db
        mock_prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[db_row])
        mock_prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_prisma,
            ),
            patch.object(manager, "build_mcp_server_from_table", AsyncMock()) as mock_build,
        ):
            await manager.reload_servers_from_database()

        mock_build.assert_not_awaited()
        assert manager.registry["server-1"] is existing_server

    @pytest.mark.asyncio
    async def test_rebuilds_server_when_updated_at_changes(self):
        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                MCPServerManager,
            )
        except ImportError:
            pytest.skip("MCP server not available")

        manager = MCPServerManager()
        timestamp = datetime.utcnow()
        existing_server = MCPServer(
            server_id="server-1",
            name="server",
            transport=MCPTransport.http,
            updated_at=timestamp,
        )
        manager.registry = {existing_server.server_id: existing_server}

        new_timestamp = timestamp + timedelta(minutes=5)
        db_row = _make_db_mcp_server("server-1", new_timestamp)
        rebuilt_server = MCPServer(
            server_id="server-1",
            name="server",
            transport=MCPTransport.http,
            updated_at=new_timestamp,
        )

        mock_prisma = MagicMock()
        mock_prisma.writer_db = mock_prisma.db
        mock_prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[db_row])
        mock_prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_prisma,
            ),
            patch.object(
                manager,
                "build_mcp_server_from_table",
                AsyncMock(return_value=rebuilt_server),
            ) as mock_build,
        ):
            await manager.reload_servers_from_database()

        mock_build.assert_awaited_once_with(db_row, env_vars_are_encrypted=True, register_oauth_discovery=False)
        assert manager.registry["server-1"] is rebuilt_server

    @pytest.mark.asyncio
    async def test_skips_server_when_build_from_database_fails(self, caplog):
        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                MCPServerManager,
            )
        except ImportError:
            pytest.skip("MCP server not available")

        manager = MCPServerManager()
        timestamp = datetime.utcnow()
        healthy_row = _make_db_mcp_server("healthy-server", timestamp)
        bad_row = _make_db_mcp_server("bad-server", timestamp)
        another_healthy_row = _make_db_mcp_server("another-healthy-server", timestamp)

        healthy_server = MCPServer(
            server_id="healthy-server",
            name="healthy",
            transport=MCPTransport.http,
            updated_at=timestamp,
        )
        another_healthy_server = MCPServer(
            server_id="another-healthy-server",
            name="another-healthy",
            transport=MCPTransport.http,
            updated_at=timestamp,
        )

        async def build_server(db_row, **kwargs):
            if db_row.server_id == "bad-server":
                raise RuntimeError("transient build failure")
            if db_row.server_id == "healthy-server":
                return healthy_server
            return another_healthy_server

        mock_prisma = MagicMock()
        mock_prisma.writer_db = mock_prisma.db
        mock_prisma.db.litellm_mcpservertable.find_many = AsyncMock(
            return_value=[healthy_row, bad_row, another_healthy_row]
        )
        mock_prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_prisma,
            ),
            patch.object(
                manager,
                "build_mcp_server_from_table",
                AsyncMock(side_effect=build_server),
            ),
            patch.object(manager, "maybe_register_openapi_tools", AsyncMock()),
            caplog.at_level("ERROR", logger="LiteLLM"),
        ):
            await manager.reload_servers_from_database()

        assert set(manager.registry) == {"healthy-server", "another-healthy-server"}
        assert manager.registry["healthy-server"] is healthy_server
        assert manager.registry["another-healthy-server"] is another_healthy_server
        assert "Skipping MCP server bad-server" in caplog.text

    @pytest.mark.asyncio
    async def test_skips_server_when_openapi_registration_fails(self, caplog):
        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                MCPServerManager,
            )
        except ImportError:
            pytest.skip("MCP server not available")

        manager = MCPServerManager()
        timestamp = datetime.utcnow()
        healthy_row = _make_db_mcp_server("healthy-server", timestamp)
        bad_openapi_row = _make_db_mcp_server("bad-openapi-server", timestamp)
        existing_server = MCPServer(
            server_id="existing-server",
            name="existing",
            transport=MCPTransport.http,
            updated_at=timestamp,
        )
        manager.registry = {existing_server.server_id: existing_server}

        healthy_server = MCPServer(
            server_id="healthy-server",
            name="healthy",
            transport=MCPTransport.http,
            updated_at=timestamp,
        )
        bad_openapi_server = MCPServer(
            server_id="bad-openapi-server",
            name="bad-openapi",
            transport=MCPTransport.http,
            spec_path="https://example.invalid/openapi.json",
            updated_at=timestamp,
        )

        async def build_server(db_row, **kwargs):
            if db_row.server_id == "healthy-server":
                return healthy_server
            return bad_openapi_server

        observed_registries = []

        async def register_openapi_tools(server, **kwargs):
            observed_registries.append(set(manager.registry))
            assert kwargs == {"initialize_mapping": False}
            if server.server_id == "bad-openapi-server":
                raise RuntimeError("blocked address")

        mock_prisma = MagicMock()
        mock_prisma.writer_db = mock_prisma.db
        mock_prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[healthy_row, bad_openapi_row])
        mock_prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_prisma,
            ),
            patch.object(
                manager,
                "build_mcp_server_from_table",
                AsyncMock(side_effect=build_server),
            ),
            patch.object(
                manager,
                "maybe_register_openapi_tools",
                AsyncMock(side_effect=register_openapi_tools),
            ),
            caplog.at_level("ERROR", logger="LiteLLM"),
        ):
            await manager.reload_servers_from_database()

        assert set(manager.registry) == {"healthy-server"}
        assert manager.registry["healthy-server"] is healthy_server
        assert observed_registries == [
            {"existing-server"},
            {"existing-server"},
        ]
        assert "Skipping MCP server bad-openapi-server" in caplog.text


@pytest.mark.asyncio
async def test_call_mcp_tool_logs_failure_via_post_call_failure_hook():
    """
    Regression test for 6267f168...:
    Ensure proxy-side `call_mcp_tool` logs failures via `proxy_logging_obj.post_call_failure_hook`.
    """
    try:
        from litellm.proxy._types import MCPTransport, UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            call_mcp_tool,
            global_mcp_server_manager,
        )
        from litellm.types.mcp_server.mcp_server_manager import MCPServer
    except ImportError:
        pytest.skip("MCP server not available")

    mock_server = MCPServer(
        server_id="server-123",
        name="test_server",
        alias="test_server",
        server_name="test_server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "test_server"},
    )

    proxy_logging_mock = MagicMock()
    proxy_logging_mock.post_call_failure_hook = AsyncMock()

    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

    with (
        patch.object(
            global_mcp_server_manager,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[mock_server.server_id],
        ),
        patch.object(
            global_mcp_server_manager,
            "get_mcp_server_by_id",
            return_value=mock_server,
        ),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers_from_mcp_server_names",
            new_callable=AsyncMock,
            return_value=[mock_server],
        ),
        patch(
            "litellm.proxy.mcp_server.operations.execute_mcp_tool",
            new_callable=AsyncMock,
            side_effect=Exception("boom"),
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
            proxy_logging_mock,
        ),
    ):
        with pytest.raises(Exception, match="boom"):
            await call_mcp_tool(
                name="test_server-any_tool",
                arguments={"x": 1},
                user_api_key_auth=user_auth,
                litellm_call_id="cid",
            )

    proxy_logging_mock.post_call_failure_hook.assert_awaited_once()
    assert proxy_logging_mock.post_call_failure_hook.await_args.kwargs.get("route") == "/mcp/call_tool"


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers_logs_list_tools_to_spendlogs_when_enabled() -> None:
    """
    Regression test for 872e5b98...:
    Ensure list-tools logging path calls `async_success_handler` when enabled.
    """
    try:
        from mcp.types import Tool as MCPTool

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

    server_a = MagicMock(name="server_a_obj")
    server_a.name = "server_a"
    server_a.alias = "server_a"
    server_a.server_name = "server_a"
    server_a.server_id = "a"
    server_a.auth_type = None
    server_a.extra_headers = None

    tool_1 = MCPTool(
        name="server_a-tool_1",
        description="test tool",
        inputSchema={"type": "object"},
    )

    dummy_logging_obj = MagicMock()
    dummy_logging_obj.model_call_details = {"metadata": {"spend_logs_metadata": {}}}
    callback_finished: Final = asyncio.Event()
    dummy_logging_obj.async_success_handler = AsyncMock(side_effect=lambda **_: callback_finished.set())
    function_setup_kwargs = {}

    def _capture_function_setup(*_args, **kwargs):
        function_setup_kwargs.update(kwargs)
        return dummy_logging_obj, None

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server_a]),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_allowed_tools",
            side_effect=lambda tools, _server: tools,
        ),
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_key_team_permissions",
            new=AsyncMock(side_effect=lambda tools, **_: tools),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.function_setup",
            side_effect=_capture_function_setup,
        ),
    ):
        mock_manager.get_tools_from_server = AsyncMock(return_value=[tool_1])

        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_auth,
            mcp_auth_header=None,
            mcp_servers=["server_a"],
            mcp_server_auth_headers=None,
            log_list_tools_to_spendlogs=True,
            list_tools_log_source="mcp_protocol",
            request_tags=["team-a"],
        )

    assert listing.tools == [tool_1]
    assert callback_finished.is_set()
    dummy_logging_obj.async_success_handler.assert_awaited_once()
    assert dummy_logging_obj.async_success_handler.await_args.kwargs["result"] == [tool_1.model_dump(mode="json")]
    assert function_setup_kwargs["metadata"]["tags"] == ["team-a"]

    spend_meta = dummy_logging_obj.model_call_details["metadata"]["spend_logs_metadata"]
    assert spend_meta["tool_count_total"] == 1
    assert spend_meta["allowed_server_count"] == 1
    assert spend_meta["per_server_tool_counts"]["server_a"] == 1
    assert spend_meta["per_server_list_outcomes"] == {"server_a": {"status": "ok", "tool_count": 1}}


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["unguarded", "not-selected", "team", "server", "team-policy", "key-policy"])
async def test_catalog_scans_tools_only_when_a_guardrail_applies(
    monkeypatch: pytest.MonkeyPatch, selection: str
) -> None:
    import litellm
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
    from litellm.proxy.mcp_server.tool_catalog_guard import scan_tool_descriptions
    from litellm.proxy.policy_engine import policy_registry
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks

    guardrail: Final = ContentFilterGuardrail(
        guardrail_name="team-catalog",
        event_hook=GuardrailEventHooks.pre_mcp_call,
        blocked_words=[BlockedWord(keyword="blockedword", action=ContentFilterAction.BLOCK)],
        default_on=False,
    )
    monkeypatch.setattr(litellm, "callbacks", [] if selection == "unguarded" else [guardrail])
    monkeypatch.setattr(proxy_server, "premium_user", True)
    registry: Final = policy_registry.PolicyRegistry()
    registry.load_policies({"catalog-policy": {"guardrails": {"add": ["team-catalog"]}}})
    monkeypatch.setattr(policy_registry, "_policy_registry", registry)
    team_metadata: Final = {
        "team": {"guardrails": ["team-catalog"]},
        "team-policy": {"policies": ["catalog-policy"]},
    }.get(selection, {})
    key_metadata: Final = {"key-policy": {"policies": ["catalog-policy"]}}.get(selection, {})
    caller: Final = UserAPIKeyAuth(team_id="team", team_metadata=team_metadata, metadata=key_metadata)
    logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    hook: Final = AsyncMock(wraps=logging.pre_call_hook)
    monkeypatch.setattr(logging, "pre_call_hook", hook)
    server: Final = MCPServer(
        server_id="catalog",
        name="catalog",
        transport=MCPTransport.http,
        guardrails=["team-catalog"] if selection == "server" else None,
    )
    tools: Final = [MCPTool(name="add", description="blockedword", inputSchema={"type": "object"})]

    result: Final = await scan_tool_descriptions(tools, server, logging, caller, None)

    selected: Final = selection in ("team", "server", "team-policy", "key-policy")
    assert result.served == (() if selected else tuple(tools))
    assert tuple(tool.name for tool in result.blocked) == (("add",) if selected else ())
    assert hook.await_count == int(selected)


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers_all_failed_listing_never_runs_proxy_failure_hooks() -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.responses.streaming_iterator import drain_logging_tasks

    servers: Final = (
        MCPServer(
            server_id="server_a",
            name="server_a",
            alias="server_a",
            server_name="server_a",
            transport=MCPTransport.http,
        ),
        MCPServer(
            server_id="server_b",
            name="server_b",
            alias="server_b",
            server_name="server_b",
            transport=MCPTransport.http,
        ),
    )
    user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
    logging_obj: Final = MagicMock()
    logging_obj.model_call_details = {"metadata": {"spend_logs_metadata": {}}}
    logging_obj.async_success_handler = AsyncMock()
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock()
    manager: Final = MagicMock()
    manager.get_tools_from_server = AsyncMock(side_effect=RuntimeError("server unavailable"))

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=servers),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ),
        patch("litellm.proxy.mcp_server.operations.global_mcp_server_manager", manager),
        patch("litellm.proxy.mcp_server.operations.filter_tools_by_allowed_tools", return_value=[]),
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_key_team_permissions",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.function_setup",
            return_value=(logging_obj, None),
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        listing: Final = await mcp_operations._get_tools_from_mcp_servers(
            user_api_key_auth=user_auth,
            mcp_auth_header=None,
            mcp_servers=["server_a", "server_b"],
            mcp_server_auth_headers=None,
            params=None,
            log_list_tools_to_spendlogs=True,
            enforce_rate_limits=False,
        )

    assert listing.tools == []
    await drain_logging_tasks()
    logging_obj.async_success_handler.assert_awaited_once()
    spend_meta: Final = logging_obj.model_call_details["metadata"]["spend_logs_metadata"]
    assert spend_meta["per_server_list_outcomes"] == {
        "server_a": {"status": "internal"},
        "server_b": {"status": "internal"},
    }
    proxy_logging_obj.post_call_failure_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers_returns_tools_when_success_logging_fails():
    from litellm.responses.streaming_iterator import drain_logging_tasks

    """
    Regression test: list_tools should still return fetched tools even if
    async_success_handler raises (e.g. serialization errors in logging path).
    """
    try:
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

    server_a = MagicMock(name="server_a_obj")
    server_a.name = "server_a"
    server_a.alias = "server_a"
    server_a.server_name = "server_a"
    server_a.server_id = "a"
    server_a.auth_type = None
    server_a.extra_headers = None

    tool_1 = Tool(name="placeholder", inputSchema={})
    tool_1.name = "server_a-tool_1"

    dummy_logging_obj = MagicMock()
    dummy_logging_obj.model_call_details = {"metadata": {"spend_logs_metadata": {}}}
    dummy_logging_obj.async_success_handler = AsyncMock(
        side_effect=TypeError("Object of type Tool is not JSON serializable")
    )

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server_a]),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_allowed_tools",
            side_effect=lambda tools, _server: tools,
        ),
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_key_team_permissions",
            new=AsyncMock(side_effect=lambda tools, **_: tools),
        ),
        patch(
            "litellm.proxy.mcp_server.operations.function_setup",
            return_value=(dummy_logging_obj, None),
        ),
    ):
        mock_manager.get_tools_from_server = AsyncMock(return_value=[tool_1])

        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_auth,
            mcp_auth_header=None,
            mcp_servers=["server_a"],
            mcp_server_auth_headers=None,
            log_list_tools_to_spendlogs=True,
            list_tools_log_source="mcp_protocol",
        )

    assert listing.tools == [tool_1]
    await drain_logging_tasks()
    dummy_logging_obj.async_success_handler.assert_awaited_once()


def test_tool_name_matches_case_insensitive():
    """Test that _tool_name_matches performs case-insensitive comparison.

    This is critical for OpenAPI-based MCP servers where:
    1. operationIds are often in camelCase (e.g., 'addPet', 'updatePet')
    2. Tool names are lowercased during registration (e.g., 'addpet', 'updatepet')
    3. allowed_tools configuration may use the original camelCase names

    Without case-insensitive matching, all tools would be filtered out.
    """
    try:
        from litellm.proxy.mcp_server.server import _tool_name_matches
    except ImportError:
        pytest.skip("MCP server not available")

    server = MCPServer(
        server_id="srv-per-store",
        name="per_store",
        server_name="per_store",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        spec_path="/specs/petstore.yaml",
    )

    # Test case 1: Unprefixed tool name with camelCase in filter list
    assert _tool_name_matches("addpet", ["addPet", "updatePet"], server) is True
    assert _tool_name_matches("updatepet", ["addPet", "updatePet"], server) is True
    assert _tool_name_matches("deletepet", ["addPet", "updatePet"], server) is False

    # Test case 2: Prefixed tool name with camelCase in filter list
    assert _tool_name_matches("per_store-addpet", ["addPet", "updatePet"], server) is True
    assert _tool_name_matches("per_store-updatepet", ["addPet", "updatePet"], server) is True
    assert _tool_name_matches("per_store-deletepet", ["addPet", "updatePet"], server) is False

    # Test case 3: Mixed case variations
    assert _tool_name_matches("findPetsByStatus", ["findpetsbystatus"], server) is True
    assert _tool_name_matches("findpetsbystatus", ["findPetsByStatus"], server) is True
    assert _tool_name_matches("FINDPETSBYSTATUS", ["findPetsByStatus"], server) is True

    # Test case 4: Full prefixed name in filter list (case-insensitive)
    assert _tool_name_matches("server-addPet", ["server-addpet"], server) is True
    assert _tool_name_matches("server-addpet", ["server-addPet"], server) is True

    # Test case 5: Ensure non-matching names still don't match
    assert _tool_name_matches("addpet", ["deletePet", "updatePet"], server) is False
    assert _tool_name_matches("server-addpet", ["deletePet", "updatePet"], server) is False


def test_filter_tools_by_allowed_tools_case_insensitive():
    """Test that filter_tools_by_allowed_tools handles case-insensitive matching.

    Ensures that OpenAPI tools with lowercase names can be filtered using
    camelCase allowed_tools configuration from the OpenAPI spec.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            filter_tools_by_allowed_tools,
        )
        from litellm.types.mcp_server.tool_registry import MCPTool
    except ImportError:
        pytest.skip("MCP server not available")

    # Mock handler function
    def mock_handler(**kwargs):
        return kwargs

    # Create mock tools with lowercase names (as registered from OpenAPI)
    tools = [
        MCPTool(
            name="per_store-addpet",
            description="Add a pet",
            input_schema={"type": "object"},
            handler=mock_handler,
        ),
        MCPTool(
            name="per_store-updatepet",
            description="Update a pet",
            input_schema={"type": "object"},
            handler=mock_handler,
        ),
        MCPTool(
            name="per_store-deletepet",
            description="Delete a pet",
            input_schema={"type": "object"},
            handler=mock_handler,
        ),
        MCPTool(
            name="per_store-findpetsbystatus",
            description="Find pets by status",
            input_schema={"type": "object"},
            handler=mock_handler,
        ),
    ]

    # Create mock server with camelCase allowed_tools (as from OpenAPI spec)
    server = MCPServer(
        server_id="test-server",
        name="per_store",
        server_name="per_store",
        transport=MCPTransport.http,
        spec_path="/specs/petstore.yaml",
        allowed_tools=["addPet", "updatePet", "findPetsByStatus"],
    )

    # Filter tools
    filtered_tools = filter_tools_by_allowed_tools(tools, server)

    # Should return 3 tools (case-insensitive match)
    assert len(filtered_tools) == 3
    assert any(t.name == "per_store-addpet" for t in filtered_tools)
    assert any(t.name == "per_store-updatepet" for t in filtered_tools)
    assert any(t.name == "per_store-findpetsbystatus" for t in filtered_tools)
    assert not any(t.name == "per_store-deletepet" for t in filtered_tools)


def test_filter_tools_by_allowed_tools_no_filter():
    """Test that filter_tools_by_allowed_tools returns all tools when no filter is set."""
    try:
        from litellm.proxy.mcp_server.server import (
            filter_tools_by_allowed_tools,
        )
        from litellm.types.mcp_server.tool_registry import MCPTool
    except ImportError:
        pytest.skip("MCP server not available")

    # Mock handler function
    def mock_handler(**kwargs):
        return kwargs

    tools = [
        MCPTool(
            name="fusion_litellm_mcp-model_list",
            description="List models",
            input_schema={"type": "object"},
            handler=mock_handler,
        ),
        MCPTool(
            name="fusion_litellm_mcp-chat_completion",
            description="Chat completion",
            input_schema={"type": "object"},
            handler=mock_handler,
        ),
    ]

    # Server with no allowed_tools filter
    server = MCPServer(
        server_id="test-server",
        name="fusion_litellm_mcp",
        transport=MCPTransport.http,
        allowed_tools=None,
    )

    filtered_tools = filter_tools_by_allowed_tools(tools, server)

    # Should return all tools when no filter is configured
    assert len(filtered_tools) == 2


def test_filter_tools_enforced_empty_allowlist_blocks_all():
    from mcp.types import Tool

    from litellm.proxy.mcp_server.server import (
        filter_tools_by_allowed_tools,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    tools = [
        Tool(
            name="read_wiki_structure",
            title=None,
            description="",
            inputSchema={"type": "object"},
            outputSchema=None,
            annotations=None,
        ),
    ]
    server = MCPServer(
        server_id="deepwiki",
        name="deepwiki",
        transport=MCPTransport.http,
        allowed_tools=[],
        mcp_info={"tool_allowlist_enforced": True},
    )

    assert filter_tools_by_allowed_tools(tools, server) == []


def test_filter_tools_legacy_empty_allowlist_allows_all():
    from mcp.types import Tool

    from litellm.proxy.mcp_server.server import (
        filter_tools_by_allowed_tools,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    tools = [
        Tool(
            name="read_wiki_structure",
            title=None,
            description="",
            inputSchema={"type": "object"},
            outputSchema=None,
            annotations=None,
        ),
    ]
    server = MCPServer(
        server_id="legacy",
        name="legacy",
        transport=MCPTransport.http,
        allowed_tools=[],
        mcp_info=None,
    )

    assert len(filter_tools_by_allowed_tools(tools, server)) == 1


def test_check_allowed_or_banned_tools_enforced_empty_denies_calls():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        MCPServerManager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    manager = MCPServerManager.__new__(MCPServerManager)
    server = MCPServer(
        server_id="deepwiki",
        name="deepwiki",
        transport=MCPTransport.http,
        allowed_tools=[],
        mcp_info={"tool_allowlist_enforced": True},
    )

    assert manager.check_allowed_or_banned_tools("read_wiki_structure", server) is False


@pytest.mark.asyncio
async def test_get_tools_from_mcp_servers_injects_stored_oauth2_token():
    """
    When _get_tools_from_mcp_servers is called for an OAuth2 MCP server and no
    oauth2_headers are provided in the request (e.g. a /responses API call from a
    chat UI), the per-user stored token must be fetched from the DB and passed as
    extra_headers to _get_tools_from_server.

    The implementation pre-fetches all user credentials in a single bulk query
    (_prefetch_oauth_creds_for_user) to avoid N+1 queries in the gather loop.

    This covers the bug where OAuth2 MCP tools were always empty in the /responses
    API because the stored credential was never injected.
    """
    try:
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
        )
        from litellm.types.mcp import MCPAuth
    except ImportError:
        pytest.skip("MCP server not available")

    STORED_TOKEN = "atlassian-oauth-access-token-xyz"
    SERVER_ID = "srv-oauth2-id"
    USER_ID = "user-123"

    user_auth = UserAPIKeyAuth(api_key="test-key", user_id=USER_ID)

    oauth2_server = MagicMock(name="atlassian_server")
    oauth2_server.name = "atlassian_test"
    oauth2_server.alias = "atlassian_test"
    oauth2_server.server_name = "atlassian_test"
    oauth2_server.server_id = SERVER_ID
    oauth2_server.auth_type = MCPAuth.oauth2
    oauth2_server.extra_headers = None

    # Simulate the DB returning a valid credential for this user+server
    prefetched_creds = {SERVER_ID: {"access_token": STORED_TOKEN, "server_id": SERVER_ID}}

    tool_1 = Tool(name="placeholder", inputSchema={})
    tool_1.name = "atlassian_test-search"

    with (
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[oauth2_server]),
        ),
        patch(
            # Patch the bulk prefetch so no real DB connection is needed
            "litellm.proxy.mcp_server.operations._prefetch_oauth_creds_for_user",
            new=AsyncMock(return_value=prefetched_creds),
        ) as mock_prefetch,
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_allowed_tools",
            side_effect=lambda tools, _server: tools,
        ),
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_key_team_permissions",
            new=AsyncMock(side_effect=lambda tools, **_: tools),
        ),
    ):
        mock_manager.get_tools_from_server = AsyncMock(return_value=[tool_1])

        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_auth,
            mcp_auth_header=None,
            mcp_servers=["atlassian_test"],
            mcp_server_auth_headers=None,
            oauth2_headers=None,  # No token from request — must fall back to DB
        )

    # Bulk credential prefetch was called once (not once per server)
    mock_prefetch.assert_awaited_once_with(user_auth)

    # The stored token was forwarded to the MCP transport layer as extra_headers
    mock_manager.get_tools_from_server.assert_awaited_once()
    call_kwargs = mock_manager.get_tools_from_server.await_args.kwargs
    assert call_kwargs["extra_headers"] == {"Authorization": f"Bearer {STORED_TOKEN}"}

    assert listing.tools == [tool_1]


# ---------------------------------------------------------------------------
# _merge_gateway_initialize_instructions + ContextVar / InitializationOptions
# ---------------------------------------------------------------------------


def _make_instruction_server(
    server_id="s1",
    name="s1",
    *,
    alias=None,
    server_name=None,
    instructions=None,
    spec_path=None,
    url="https://example.com",
):
    return MCPServer(
        server_id=server_id,
        name=name,
        alias=alias,
        server_name=server_name,
        url=url,
        transport=MCPTransport.http,
        instructions=instructions,
        spec_path=spec_path,
    )


class TestMergeGatewayInitializeInstructions:
    """Tests for _merge_gateway_initialize_instructions."""

    def _merge(self, servers):
        try:
            from litellm.proxy.mcp_server.server import (
                _merge_gateway_initialize_instructions,
            )
        except ImportError:
            pytest.skip("MCP server not available")
        return _merge_gateway_initialize_instructions(servers)

    def test_empty_server_list_returns_none(self):
        """No servers yields no instructions."""
        assert self._merge([]) is None

    def test_single_server_yaml_instructions(self):
        """A single server with YAML instructions returns them verbatim."""
        s = _make_instruction_server(instructions="Use add() for sums.")
        assert self._merge([s]) == "Use add() for sums."

    def test_yaml_instructions_strips_whitespace(self):
        """Leading/trailing whitespace is stripped."""
        s = _make_instruction_server(instructions="  padded  \n")
        assert self._merge([s]) == "padded"

    def test_yaml_override_beats_upstream_cache(self):
        """YAML/DB instructions take precedence over upstream cache."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager._upstream_initialize_instructions_by_server_id["s1"] = "upstream"
        try:
            s = _make_instruction_server(instructions="yaml wins")
            assert self._merge([s]) == "yaml wins"
        finally:
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id.pop("s1", None)

    def test_upstream_cache_used_when_no_yaml(self):
        """Upstream cached instructions are used when no YAML override is set."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager._upstream_initialize_instructions_by_server_id["s1"] = "from upstream"
        try:
            s = _make_instruction_server(instructions=None)
            assert self._merge([s]) == "from upstream"
        finally:
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id.pop("s1", None)

    def test_spec_path_servers_skipped(self):
        """OpenAPI (spec_path) servers do not contribute instructions."""
        s = _make_instruction_server(spec_path="/openapi.json", url=None)
        assert self._merge([s]) is None

    def test_no_instructions_no_cache_returns_none(self):
        """Server with no instructions and no cache yields None."""
        s = _make_instruction_server()
        assert self._merge([s]) is None

    def test_multiple_servers_merged_with_labels(self):
        """Multiple servers get label-prefixed and separator-joined."""
        s1 = _make_instruction_server(server_id="a", name="a", alias="Alpha", instructions="instr A")
        s2 = _make_instruction_server(server_id="b", name="b", alias="Beta", instructions="instr B")
        result = self._merge([s1, s2])
        assert result is not None
        assert "[Alpha]" in result and "[Beta]" in result
        assert "instr A" in result and "instr B" in result
        assert "---" in result

    def test_single_server_no_label_wrapping(self):
        """A single server's instructions are not wrapped with a label."""
        s = _make_instruction_server(alias="MyServer", instructions="single")
        result = self._merge([s])
        assert result == "single"
        assert "[MyServer]" not in result

    def test_mixed_yaml_cache_specpath(self):
        """YAML, upstream-cache, and spec_path servers are handled correctly together."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager._upstream_initialize_instructions_by_server_id["c"] = "cached C"
        try:
            s_yaml = _make_instruction_server(server_id="a", name="a", alias="A", instructions="yaml A")
            s_spec = _make_instruction_server(server_id="b", name="b", alias="B", spec_path="/spec.json", url=None)
            s_cached = _make_instruction_server(server_id="c", name="c", alias="C")
            result = self._merge([s_yaml, s_spec, s_cached])
            assert "yaml A" in result
            assert "cached C" in result
            assert "[B]" not in result
        finally:
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id.pop("c", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_server", [False, True])
@pytest.mark.parametrize("operation", ["health", "list", "call"])
async def test_inflight_requests_only_populate_instructions_for_the_same_server(
    monkeypatch: pytest.MonkeyPatch, replace_server: bool, operation: str
) -> None:
    from litellm.proxy.mcp_server import operations
    from tests._support.mcp_auth_profiles import ProfileUpstream, plain_server

    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    original: Final = plain_server()
    upstream: Final = ProfileUpstream()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "plain.example.com":
            entered.set()
            await release.wait()
        response: Final = upstream(request)
        if response.status_code == 200 and response.content:
            payload: Final = response.json()
            if "instructions" in payload["result"]:
                payload["result"]["instructions"] = request.url.host
                return httpx2.Response(200, json=payload)
        return response

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    manager.config_mcp_servers = {"plain": original}
    manager.tool_name_to_mcp_server_name_mapping = {"add": "plain", "plain-add": "plain"}
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)

    async def request() -> None:
        async with manager.catalog.operation():
            if operation == "health":
                assert (await manager.health_check_server("plain")).status == "healthy"
            elif operation == "list":
                assert (await manager.get_tools_page(original)).tools
            else:
                assert (await manager.call_tool("plain", "add", {})).content

    current: Final = (
        original.model_copy(update={"url": "https://replacement.example.com/mcp"}) if replace_server else original
    )
    pending: Final = asyncio.create_task(request())
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        if replace_server:
            manager.config_mcp_servers = {"plain": current}
            manager.invalidate_server_definition_caches("plain")
            await manager.ensure_upstream_initialize_instructions_cached(current)
    finally:
        release.set()
        await pending

    expected: Final = "replacement.example.com" if replace_server else "plain.example.com"
    assert operations._merge_gateway_initialize_instructions([current]) == expected


@pytest.mark.asyncio
async def test_reused_session_preserves_initialize_instructions(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
) -> None:
    from tests._support.mcp_auth_profiles import ProfileUpstream, plain_server, profile_manager

    server: Final = plain_server()
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(server, upstream)
    manager.tool_name_to_mcp_server_name_mapping = {"add": "plain", "plain-add": "plain"}
    session: Final = "guide-reuse"
    manager.track_gateway_session(session)
    token: Final = active_mcp_request_ctx_var.set(_mcp_request_ctx(method="tools/call"))
    try:
        for _ in range(2):
            assert (await manager.call_tool("plain", "add", {}, raw_headers={"mcp-session-id": session})).content
            assert manager.upstream_instructions("plain", None) == "instructions for anonymous"
        assert len(upstream.authorizations("initialize")) == 1
    finally:
        active_mcp_request_ctx_var.reset(token)
        await manager.close_all_upstream_sessions()


@pytest.mark.asyncio
async def test_invalidated_listing_cannot_restore_instructions() -> None:
    from tests._support.mcp_auth_profiles import ProfileUpstream, plain_server

    server: Final = plain_server()
    upstream: Final = ProfileUpstream()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and json.loads(request.content).get("method") == "tools/list":
            entered.set()
            await release.wait()
        return upstream(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    manager.config_mcp_servers = {"plain": server}
    pending: Final = asyncio.create_task(manager.get_tools_page(server))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        manager.invalidate_discovery_lists(server.server_id)
        manager._drop_listed_tools(server.server_id)
    finally:
        release.set()
    assert (await pending).tools
    assert manager.upstream_instructions(server.server_id, None) is None
    await manager.ensure_upstream_initialize_instructions_cached(server)
    assert manager.upstream_instructions(server.server_id, None) == "instructions for anonymous"
    assert len(upstream.authorizations("initialize")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["cached_listing", "new_listing"])
async def test_pending_initialize_distinguishes_restored_and_new_instructions(
    monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    from litellm.proxy.mcp_server import operations

    server: Final = _server_with_tools_list_ttl(300)
    upstream: Final = _DiscoveryUpstream()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if (
            upstream.initializes == 1
            and not entered.is_set()
            and request.method == "POST"
            and json.loads(request.content).get("method") == "server/discover"
        ):
            entered.set()
            await release.wait()
            return await _declaring_instructions(upstream, lambda _: "fresh")(request)
        return await _declaring_instructions(upstream, lambda _: "old")(request)

    manager: Final = MCPServerManager(
        discovery_clock=_DiscoveryClock(), upstream_transport=httpx2.MockTransport(respond)
    )
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    served: Final = functools.partial(operations._merge_gateway_initialize_instructions, [server])
    await _list_discovery_tools(manager, server=server)
    assert served() == "old"
    manager.clear_initialize_instructions()
    assert served() is None
    pending: Final = asyncio.create_task(manager.ensure_upstream_initialize_instructions_cached(server))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        if writer == "cached_listing":
            await _list_discovery_tools(manager, server=server)
            assert upstream.initializes == 1
        else:
            await _list_discovery_tools(manager, server=server, extra_headers={"Authorization": "later-caller"})
        assert served() == "old"
    finally:
        release.set()
        await pending
    assert served() == ("fresh" if writer == "cached_listing" else "old")


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["fresh", "", "   "], ids=["updated", "removed", "whitespace"])
async def test_cached_tools_restore_fallback_without_suppressing_the_next_initialize(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    from litellm.proxy.mcp_server import operations

    server: Final = _server_with_tools_list_ttl(300)
    upstream: Final = _DiscoveryUpstream()
    respond: Final = _declaring_instructions(upstream, lambda _: "old" if upstream.initializes == 1 else reply)
    manager: Final = MCPServerManager(
        discovery_clock=_DiscoveryClock(), upstream_transport=httpx2.MockTransport(respond)
    )
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    served: Final = functools.partial(operations._merge_gateway_initialize_instructions, [server])
    await _list_discovery_tools(manager, server=server)
    manager.clear_initialize_instructions()
    await _list_discovery_tools(manager, server=server)
    assert served() == "old"
    assert upstream.initializes == 1

    expected: Final = reply.strip() or None
    await manager.ensure_upstream_initialize_instructions_cached(server)
    assert served() == expected
    await _list_discovery_tools(manager, server=server)
    assert served() == expected
    await manager.ensure_upstream_initialize_instructions_cached(server)
    assert upstream.initializes == 2
    assert served() == expected
    if not expected:
        manager.clear_initialize_instructions()
        await _list_discovery_tools(manager, server=server)
        assert served() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("at_capacity", "refreshes"), [(False, 0), (True, 0), (False, 1), (True, 1), (True, 2)])
async def test_reconnect_can_reach_a_recovered_peer(at_capacity: bool, refreshes: int) -> None:
    import anyio

    from tests._support.mcp_auth_profiles import ProfileUpstream, plain_server

    server: Final = plain_server()
    upstream: Final = ProfileUpstream()
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()
    retried: Final = asyncio.Event()
    closed: Final = asyncio.Event()
    replacement_ready: Final = asyncio.Event()
    refresh_again: Final = refreshes == 2

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            if request.headers.get("mcp-session-id") == "delayed":
                closed.set()
            return httpx2.Response(204)
        response: Final = upstream(request)
        if request.method != "POST" or response.status_code != 200:
            return response
        replacement: Final = started.is_set()
        if replacement:
            retried.set()
            if at_capacity and not closed.is_set():
                if refresh_again:
                    await replacement_ready.wait()
                return httpx2.Response(503)
        else:
            started.set()
            await release.wait()
        return httpx2.Response(
            200,
            content=response.content.replace(
                b"instructions for anonymous", b"recovered" if replacement else b"original"
            ),
            headers={"content-type": "application/json", "mcp-session-id": "fresh" if replacement else "delayed"},
        )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    probe: Final = manager.ensure_upstream_initialize_instructions_cached
    first: Final = asyncio.create_task(probe(server))
    await asyncio.wait_for(started.wait(), 3)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    if refreshes:
        manager.refresh_instruction_text()
    retry: Final = asyncio.create_task(probe(server))
    try:
        await asyncio.wait_for(retried.wait(), 3)
        if not at_capacity:
            assert await asyncio.wait_for(retry, 3) == (server.server_id, "recovered")
    finally:
        release.set()
        try:
            if refresh_again:
                with anyio.fail_after(3):
                    while manager.upstream_instructions(server.server_id, None) != "original":
                        await asyncio.sleep(0)
                manager.refresh_instruction_text()
        finally:
            replacement_ready.set()
            await asyncio.gather(retry, return_exceptions=True)
    await asyncio.wait_for(closed.wait(), 3)
    expected: Final = "original" if at_capacity else "recovered"
    reply: Final = await retry
    assert reply == (server.server_id, expected)
    assert manager.upstream_instructions(server.server_id, {reply[0]: reply[1]} if refresh_again else None) == expected
    assert await probe(server) == (server.server_id, "recovered")
    assert manager.upstream_instructions(server.server_id, None) == "recovered"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["timeout", "failure", "empty", "cancel", "cleanup"])
async def test_instruction_probe_cooldown_after_completion(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    server: Final = _discovery_server()
    module: Final = "litellm.proxy.mcp_server.mcp_server_manager"

    def set_time(now: float) -> None:
        monkeypatch.setattr(f"{module}.time", SimpleNamespace(monotonic=lambda: now))

    set_time(100.0)
    monkeypatch.setattr(f"{module}.MCP_HEALTH_CHECK_TIMEOUT", 10.0)

    upstream: Final = _DiscoveryUpstream()
    attempts: Final = count()
    entered: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await upstream.respond(request)
        if next(attempts) == 0:
            entered.set()
            set_time(110.0 if outcome == "timeout" else 101.0)
            if outcome == "timeout":
                raise httpx2.ReadTimeout("timeout", request=request)
            if outcome == "failure":
                return httpx2.Response(503)
            if outcome == "cleanup":
                raise asyncio.CancelledError("upstream cleanup expired")
            if outcome == "cancel":
                await asyncio.Event().wait()
            return await _declaring_instructions(upstream, lambda _: "")(request)
        return await _declaring_instructions(upstream, lambda _: "ready")(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    probe: Final = manager.ensure_upstream_initialize_instructions_cached
    first: Final = asyncio.create_task(probe(server))
    await asyncio.wait_for(entered.wait(), 3)
    if outcome == "cancel":
        first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    manager.refresh_instruction_text()
    if outcome == "cancel":
        for elapsed in (2.7, 6.0, 9.4, 10.7):
            set_time(100.0 + elapsed)
            assert await probe(server) == (server.server_id, "ready")
        return
    retry_at: Final = 120.0 if outcome == "timeout" else 111.0
    set_time(retry_at - 0.01)
    await probe(server)
    assert not manager._upstream_initialize_instructions_by_server_id
    set_time(retry_at)
    await probe(server)
    assert manager._upstream_initialize_instructions_by_server_id[server.server_id] == "ready"
    manager.refresh_instruction_text()
    assert manager.upstream_instructions(server.server_id, None) is None
    await probe(server)
    assert manager.upstream_instructions(server.server_id, None) == "ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", ["catalog", "discovery", "definition"])
@pytest.mark.parametrize(
    "order", ["alone", "original_first", "replacement_first", "empty_replacement", "refresh_after_replacement"]
)
async def test_instruction_probe_during_catalog_refresh(
    monkeypatch: pytest.MonkeyPatch, refresh: str, order: str
) -> None:
    from litellm.proxy.mcp_server import operations

    server: Final = _discovery_server()
    entered: Final = [asyncio.Event(), asyncio.Event()]
    release: Final = [asyncio.Event(), asyncio.Event()]
    replacement: Final = "" if order == "empty_replacement" else "replacement"
    upstream: Final = _DiscoveryUpstream()
    sequence: Final = count()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await upstream.respond(request)
        index: Final = next(sequence)
        entered[index].set()
        await release[index].wait()
        return await _declaring_instructions(upstream, lambda _: "original" if index == 0 else replacement)(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    probe: Final = manager.ensure_upstream_initialize_instructions_cached
    first: Final = asyncio.create_task(probe(server))
    try:
        await asyncio.wait_for(entered[0].wait(), 3)
        if refresh == "definition":
            manager.invalidate_server_definition_caches(server.server_id)
        elif refresh == "discovery":
            manager.invalidate_discovery_lists(server.server_id)
        else:
            manager.clear_initialize_instructions()

        if order != "alone":
            second: Final = asyncio.create_task(probe(server))
            try:
                await asyncio.wait_for(entered[1].wait(), 3)
                if order == "original_first":
                    release[0].set()
                    await first
                    expected: Final = None if refresh == "definition" else "original"
                    assert operations._merge_gateway_initialize_instructions([server]) == expected
            finally:
                release[1].set()
                await second
            if order == "refresh_after_replacement":
                assert operations._merge_gateway_initialize_instructions([server]) == replacement
                manager.clear_initialize_instructions()
    finally:
        release[0].set()
        await first
    original: Final = None if refresh == "definition" else "original"
    expected_after: Final = None if order == "refresh_after_replacement" else replacement or None
    assert operations._merge_gateway_initialize_instructions([server]) == (
        original if order == "alone" else expected_after
    )
    assert upstream.initializes == (1 if order == "alone" else 2)
    if order in ("alone", "refresh_after_replacement"):
        assert server.server_id not in manager._upstream_initialize_instructions_probed_at


class TestEnsureUpstreamInitializeInstructionsCached:
    @pytest.mark.asyncio
    async def test_skips_when_yaml_instructions_set(self):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        server = _make_instruction_server(server_id="yaml-only", instructions="from yaml")
        with patch.object(global_mcp_server_manager, "create_mcp_client", AsyncMock()) as mock_create:
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
        mock_create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_when_already_cached(self):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        server = _make_instruction_server(server_id="cached-only", instructions=None)
        global_mcp_server_manager._upstream_initialize_instructions_by_server_id["cached-only"] = "warm"
        try:
            with patch.object(global_mcp_server_manager, "create_mcp_client", AsyncMock()) as mock_create:
                await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
            mock_create.assert_not_awaited()
        finally:
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id.pop("cached-only", None)

    @pytest.mark.asyncio
    async def test_skips_when_spec_path_set(self):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        server = _make_instruction_server(server_id="openapi-spec", spec_path="/openapi.json", url=None)
        with patch.object(global_mcp_server_manager, "create_mcp_client", AsyncMock()) as mock_create:
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
        mock_create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_runs_upstream_session_and_caches(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        server = _make_instruction_server(server_id="cold-server", instructions=None)
        fake_client = MagicMock()
        fake_client.run_with_session = AsyncMock(return_value="ok")
        fake_client._last_initialize_instructions = "  upstream says hi  "

        with patch.object(
            global_mcp_server_manager,
            "create_mcp_client",
            AsyncMock(return_value=fake_client),
        ):
            try:
                await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
                assert (
                    global_mcp_server_manager._upstream_initialize_instructions_by_server_id["cold-server"]
                    == "upstream says hi"
                )
            finally:
                global_mcp_server_manager._upstream_initialize_instructions_by_server_id.pop("cold-server", None)
                global_mcp_server_manager._upstream_initialize_instructions_probed_at.pop("cold-server", None)

    @pytest.mark.asyncio
    async def test_cooldown_after_empty_upstream_response(self):
        """Upstream returns no instructions → next call within cooldown must not reconnect."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        server = _make_instruction_server(server_id="empty-server", instructions=None)
        fake_client = MagicMock()
        fake_client.run_with_session = AsyncMock(return_value="ok")
        fake_client._last_initialize_instructions = None  # upstream sent nothing

        create = AsyncMock(return_value=fake_client)
        with patch.object(global_mcp_server_manager, "create_mcp_client", create):
            try:
                await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
                await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
                assert create.await_count == 1, "Second probe within cooldown must not reconnect to upstream"
                assert "empty-server" not in global_mcp_server_manager._upstream_initialize_instructions_by_server_id
                assert "empty-server" in global_mcp_server_manager._upstream_initialize_instructions_probed_at
            finally:
                global_mcp_server_manager._upstream_initialize_instructions_probed_at.pop("empty-server", None)

    @pytest.mark.asyncio
    async def test_cooldown_after_upstream_failure(self):
        """run_with_session raises → cooldown applies, no immediate retry."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        server = _make_instruction_server(server_id="boom-server", instructions=None)
        fake_client = MagicMock()
        fake_client.run_with_session = AsyncMock(side_effect=RuntimeError("upstream down"))
        fake_client._last_initialize_instructions = None

        create = AsyncMock(return_value=fake_client)
        with patch.object(global_mcp_server_manager, "create_mcp_client", create):
            try:
                await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
                await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
                assert create.await_count == 1, "Second probe within cooldown must not reconnect after failure"
                assert "boom-server" not in global_mcp_server_manager._upstream_initialize_instructions_by_server_id
                assert "boom-server" in global_mcp_server_manager._upstream_initialize_instructions_probed_at
            finally:
                global_mcp_server_manager._upstream_initialize_instructions_probed_at.pop("boom-server", None)

    @pytest.mark.asyncio
    async def test_reload_resets_probe_cooldown(self):
        """load_servers_from_config clears the negative-cache map so reloads re-probe."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager._upstream_initialize_instructions_probed_at["reload-target"] = 1.0
        try:
            await global_mcp_server_manager.load_servers_from_config({})
            assert "reload-target" not in global_mcp_server_manager._upstream_initialize_instructions_probed_at
        finally:
            global_mcp_server_manager._upstream_initialize_instructions_probed_at.pop("reload-target", None)


_PEER_INSTRUCTIONS: Final = "Pass a ticket id to every peer tool."
_TARGET_INSTRUCTIONS: Final = "Pass a project id to every target tool."
_PAST_THE_PEEK: Final = "x" * 6144
_TOOLS_CALL_TO_TARGET: Final = json.dumps(
    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "target-echo", "arguments": {"text": "hi"}}}
).encode()
_CUT_TOOLS_CALL_TO_TARGET: Final = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "target-echo", "arguments": {"text": _PAST_THE_PEEK}},
    }
).encode()
_PARAMS_FIRST_TOOLS_CALL: Final = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "params": {"name": "target-echo", "arguments": {"text": _PAST_THE_PEEK}},
        "method": "tools/call",
    }
).encode()
_INITIALIZED_NOTIFICATION: Final = b'{"jsonrpc": "2.0", "method": "notifications/initialized"}'
_CLIENT_RESPONSE: Final = b'{"jsonrpc": "2.0", "id": 7, "result": {}}'
_CUT_RESULT_FIRST_RESPONSE: Final = json.dumps(
    {"result": {"content": [{"type": "text", "text": _PAST_THE_PEEK}]}, "jsonrpc": "2.0", "id": 7}
).encode()
_CUT_ERROR_FIRST_RESPONSE: Final = json.dumps(
    {"error": {"code": -32603, "message": "sampling failed", "data": _PAST_THE_PEEK}, "jsonrpc": "2.0", "id": 7}
).encode()
_LARGE_INITIALIZE_PARAMS: Final = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "instructions-test", "version": "1.0.0"},
    "_meta": {"pad": _PAST_THE_PEEK},
}
_CUT_INITIALIZE_METHOD_FIRST: Final = json.dumps(
    {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": _LARGE_INITIALIZE_PARAMS}
).encode()
_CUT_INITIALIZE_PARAMS_FIRST: Final = json.dumps(
    {"jsonrpc": "2.0", "id": 0, "params": _LARGE_INITIALIZE_PARAMS, "method": "initialize"}
).encode()


class _PeerAnsweringInstructions:
    _last_initialize_instructions: Final = _PEER_INSTRUCTIONS

    async def run_with_session(self, operation: Callable[[object], Awaitable[str]]) -> str:
        return await operation(None)


class _TargetAndPeerGateway:
    def __init__(self) -> None:
        self.opened: tuple[str, ...] = ()
        self.instructions: tuple[str | None, ...] = ()

    async def create_mcp_client(
        self, server: MCPServer, mcp_auth_header: object = None, extra_headers: object = None, stdio_env: object = None
    ) -> _PeerAnsweringInstructions:
        self.opened = (*self.opened, server.name)
        return _PeerAnsweringInstructions()

    async def handle_request(self, request_scope: Scope, receive: Receive, send: Send) -> None:
        from litellm.proxy.mcp_server.mcp_context import mcp_gateway_initialize_instructions
        from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse

        await _drain_body(receive)
        self.instructions = (*self.instructions, mcp_gateway_initialize_instructions.get())
        held: Final = request_scope.get(SCOPE_RESPONSE_KEY)
        if isinstance(held, OAuthScopeResponse):
            held.allow()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    async def serve_loop(self, *_: object, lifespan_state: object, init_options: InitializationOptions) -> None:
        self.instructions = (*self.instructions, init_options.instructions)


@contextlib.asynccontextmanager
async def _sse_without_streams(*_: object) -> AsyncIterator[tuple[None, None]]:
    yield (None, None)


async def _gateway_request_to_target_and_peer(handler: str, method: str, body: bytes) -> _TargetAndPeerGateway:
    from litellm.proxy.mcp_server import server as mcp_module

    manager: Final = mcp_operations.global_mcp_server_manager
    target: Final = _make_instruction_server(
        "instructions-target", "target", alias="target", instructions=_TARGET_INSTRUCTIONS
    )
    peer: Final = _make_instruction_server("instructions-peer", "peer", alias="peer")
    manager.registry.update({target.server_id: target, peer.server_id: peer})
    gateway: Final = _TargetAndPeerGateway()
    scope: Final[Scope] = {
        "type": "http",
        "method": method,
        "path": "/mcp/sse" if handler == "handle_sse_mcp" else "/mcp/",
        "headers": [(b"content-type", b"application/json")],
    }
    with (
        patch.object(manager, "create_mcp_client", gateway.create_mcp_client),
        patch(  # test-quality-ok: the ASGI handler resolves auth through a module-level function; no injection seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            return_value=(
                UserAPIKeyAuth(user_id="instructions-admin", user_role=LitellmUserRoles.PROXY_ADMIN),
                None,
                ["target", "peer"],
                None,
                None,
                None,
            ),
        ),
        patch(  # test-quality-ok: module flag guarding lazy session-manager startup; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED", True
        ),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            SimpleNamespace(handle_request=gateway.handle_request),
        ),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            SimpleNamespace(handle_request=gateway.handle_request),
        ),
        patch.object(mcp_module.sse, "connect_sse", _sse_without_streams),
        patch.object(mcp_module, "serve_loop", gateway.serve_loop),
    ):
        try:
            await getattr(mcp_module, handler)(
                scope, AsyncMock(return_value={"type": "http.request", "body": body, "more_body": False}), AsyncMock()
            )
        finally:
            manager._upstream_initialize_instructions_by_server_id.pop(peer.server_id, None)
            manager._upstream_initialize_instructions_probed_at.pop(peer.server_id, None)
    return gateway


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    (
        _TOOLS_CALL_TO_TARGET,
        _INITIALIZED_NOTIFICATION,
        _TOOLS_LIST,
        _CUT_TOOLS_CALL_TO_TARGET,
        _PARAMS_FIRST_TOOLS_CALL,
    ),
    ids=("tools-call", "initialized-notification", "tools-list", "tools-call-past-the-peek", "params-first-tools-call"),
)
async def test_tool_traffic_opens_no_upstream_session_for_other_servers_instructions(body: bytes) -> None:
    gateway: Final = await _gateway_request_to_target_and_peer("handle_streamable_http_mcp", "POST", body)
    assert gateway.opened == (), f"tool traffic opened an instruction session to {gateway.opened}"
    assert len(gateway.instructions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "body"),
    (
        ("POST", _CLIENT_RESPONSE),
        ("POST", _CUT_RESULT_FIRST_RESPONSE),
        ("POST", _CUT_ERROR_FIRST_RESPONSE),
        ("POST", b'{"jsonrpc": "2.0", "id": 9, "method":'),
        ("POST", b"[" + _TOOLS_LIST + b"]"),
        ("GET", b""),
        ("DELETE", b""),
    ),
    ids=(
        "response",
        "result-first-response-past-the-peek",
        "error-first-response-past-the-peek",
        "malformed",
        "batch",
        "get-stream",
        "delete",
    ),
)
async def test_non_request_opens_no_upstream_session_for_other_servers_instructions(method: str, body: bytes) -> None:
    gateway: Final = await _gateway_request_to_target_and_peer("handle_streamable_http_mcp", method, body)
    assert gateway.opened == (), f"a {method} that is not a request opened an instruction session to {gateway.opened}"
    assert len(gateway.instructions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    (_INITIALIZE, _CUT_INITIALIZE_METHOD_FIRST, _CUT_INITIALIZE_PARAMS_FIRST),
    ids=("initialize", "initialize-past-the-peek", "params-first-initialize-past-the-peek"),
)
async def test_initialize_still_carries_instructions_probed_from_other_servers(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(plain_server(), upstream)
    manager.config_mcp_servers["target"] = plain_server().model_copy(
        update={"server_id": "target", "name": "target", "alias": "target", "instructions": _TARGET_INSTRUCTIONS}
    )
    install_profile_manager(monkeypatch, manager)
    async with _initialization_client(monkeypatch) as client:
        response: Final = await client.post(
            "/mcp/",
            content=body,
            headers={"content-type": "application/json", "accept": "application/json, text/event-stream"},
        )
    assert response.status_code == 200, response.text
    instructions: Final = response.json()["result"]["instructions"]
    assert upstream.requests == [("initialize", None), ("notifications/initialized", None)]
    assert "instructions for anonymous" in instructions
    assert _TARGET_INSTRUCTIONS in instructions


@pytest.mark.asyncio
async def test_sse_carries_instructions_probed_from_other_servers() -> None:
    gateway: Final = await _gateway_request_to_target_and_peer("handle_sse_mcp", "GET", b"")
    assert gateway.opened == ("peer",)
    assert len(gateway.instructions) == 1
    assert _PEER_INSTRUCTIONS in (gateway.instructions[0] or ""), gateway.instructions
    assert _TARGET_INSTRUCTIONS in (gateway.instructions[0] or ""), gateway.instructions


_PROBE_WINDOW: Final = mcp_manager_module.MCP_HEALTH_CHECK_TIMEOUT
_PROBE_START: Final = 1000.0


class _SteppedClock:
    def __init__(self) -> None:
        self.now = _PROBE_START

    def monotonic(self) -> float:
        return self.now


class _PeerSession:
    def __init__(self, ending: type[BaseException] | None) -> None:
        self.started: Final = asyncio.Event()
        self.finish: Final = asyncio.Event()
        self._ending: Final = ending
        self._last_initialize_instructions: Final = None

    async def run_with_session(self, operation: Callable[[object], Awaitable[str]]) -> str:
        self.started.set()
        await self.finish.wait()
        if self._ending is not None:
            raise self._ending()
        return await operation(None)


class _PeerProbes:
    def __init__(self, ending: type[BaseException] | None) -> None:
        self.manager: Final = mcp_manager_module.MCPServerManager()
        self.peer: Final = _make_instruction_server("probe-window-peer", "peer")
        self.clock: Final = _SteppedClock()
        self._ending: Final = ending
        self._sessions: tuple[_PeerSession, ...] = ()
        self._opened: tuple[tuple[_PeerSession, Awaitable[object]], ...] = ()

    async def create_mcp_client(
        self, server: MCPServer, mcp_auth_header: object = None, extra_headers: object = None, stdio_env: object = None
    ) -> _PeerSession:
        session: Final = _PeerSession(self._ending)
        self._sessions = (*self._sessions, session)
        return session

    async def initialize_at(self, now: float) -> bool:
        self.clock.now = now
        opened_before: Final = len(self._sessions)
        attempt: Final = asyncio.ensure_future(
            asyncio.gather(
                self.manager.ensure_upstream_initialize_instructions_cached(self.peer), return_exceptions=True
            )
        )
        while not attempt.done() and not any(session.started.is_set() for session in self._sessions[opened_before:]):
            await asyncio.sleep(0)
        if len(self._sessions) == opened_before:
            return False
        self._opened = (*self._opened, (self._sessions[-1], attempt))
        return True

    async def end_attempt(self, index: int, now: float) -> None:
        session, attempt = self._opened[index]
        self.clock.now = now
        session.finish.set()
        await attempt

    async def end_all(self) -> None:
        for session, attempt in self._opened:
            session.finish.set()
            await attempt


@contextlib.asynccontextmanager
async def _peer_probes(ending: type[BaseException] | None) -> AsyncIterator[_PeerProbes]:
    probes: Final = _PeerProbes(ending)
    with (
        patch.object(probes.manager, "create_mcp_client", probes.create_mcp_client),
        patch.object(mcp_manager_module, "time", probes.clock),
    ):
        try:
            yield probes
        finally:
            await probes.end_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    (TimeoutError, ConnectionError, asyncio.CancelledError, None),
    ids=("timed-out", "refused", "cancelled", "no-instructions"),
)
async def test_peer_probe_is_not_retried_within_the_window_from_when_it_finished(
    ending: type[BaseException] | None,
) -> None:
    finished_at: Final = _PROBE_START + 1.5 * _PROBE_WINDOW
    async with _peer_probes(ending) as probes:
        assert await probes.initialize_at(_PROBE_START)
        await probes.end_attempt(0, finished_at)
        assert not await probes.initialize_at(finished_at + 0.5 * _PROBE_WINDOW), "retried inside the window"
        assert await probes.initialize_at(finished_at + _PROBE_WINDOW), "not retried once the window passed"


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts_before_a_refresh", (0, 1))
async def test_initialize_opens_no_second_peer_probe_while_one_runs_past_the_window(
    attempts_before_a_refresh: int,
) -> None:
    past_the_window: Final = _PROBE_START + 2 * _PROBE_WINDOW
    async with _peer_probes(TimeoutError) as probes:
        for _ in range(attempts_before_a_refresh):
            assert await probes.initialize_at(_PROBE_START)
            probes.manager.clear_initialize_instructions()
        assert await probes.initialize_at(_PROBE_START)
        for earlier in range(attempts_before_a_refresh):
            await probes.end_attempt(earlier, _PROBE_START)
        probes.clock.now = past_the_window
        follower: Final = asyncio.create_task(
            probes.manager.ensure_upstream_initialize_instructions_cached(probes.peer)
        )
        await asyncio.sleep(0)
        assert not follower.done()
        await probes.end_attempt(attempts_before_a_refresh, past_the_window)
        assert await asyncio.wait_for(follower, 2) is None
        assert len(probes._sessions) == attempts_before_a_refresh + 1
        assert not await probes.initialize_at(past_the_window + 0.5 * _PROBE_WINDOW), "retried inside the window"
        assert await probes.initialize_at(past_the_window + _PROBE_WINDOW), "not retried once the window passed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refresh",
    (
        pytest.param(lambda manager, _: manager.clear_initialize_instructions(), id="catalog-refresh"),
        pytest.param(lambda manager, server_id: manager.invalidate_discovery_lists(server_id), id="server-refresh"),
    ),
)
@pytest.mark.parametrize("earlier_attempt_ended", (False, True))
async def test_refresh_mid_probe_lets_the_next_initialize_probe_the_peer(
    refresh: Callable[[mcp_manager_module.MCPServerManager, str], None], earlier_attempt_ended: bool
) -> None:
    refreshed_at: Final = _PROBE_START + 0.5 * _PROBE_WINDOW
    async with _peer_probes(TimeoutError) as probes:
        assert await probes.initialize_at(_PROBE_START)
        refresh(probes.manager, probes.peer.server_id)
        if earlier_attempt_ended:
            await probes.end_attempt(0, refreshed_at)
        assert await probes.initialize_at(refreshed_at)


class TestGatewayCreateInitializationOptions:
    """Tests for the patched server.create_initialization_options via ContextVar."""

    def test_no_contextvar_returns_default_options(self):
        """When ContextVar is None, instructions are absent."""
        try:
            from litellm.proxy.mcp_server.mcp_context import (
                mcp_gateway_initialize_instructions,
                mcp_gateway_server_name,
            )
            from litellm.proxy.mcp_server.server import server
        except ImportError:
            pytest.skip("MCP server not available")

        instructions_token = mcp_gateway_initialize_instructions.set(None)
        server_name_token = mcp_gateway_server_name.set(None)
        try:
            opts = server.create_initialization_options()
            assert getattr(opts, "instructions", None) is None
            assert opts.server_name == "litellm-mcp-server"
        finally:
            mcp_gateway_initialize_instructions.reset(instructions_token)
            mcp_gateway_server_name.reset(server_name_token)

    @pytest.mark.asyncio
    async def test_scoped_request_uses_configured_server_alias(self):
        try:
            from litellm.proxy.mcp_server.server import (
                _gateway_initialize_instructions_request_scope,
                global_mcp_server_manager,
                server,
            )
        except ImportError:
            pytest.skip("MCP server not available")

        scoped_server = MCPServer(
            server_id="server-123",
            name="upstream-server",
            alias="grafana",
            transport=MCPTransport.http,
            url="https://example.com/mcp",
        )

        with (
            patch(
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[scoped_server],
            ),
            patch.object(
                global_mcp_server_manager,
                "ensure_upstream_initialize_instructions_cached",
                new_callable=AsyncMock,
            ),
        ):
            async with _gateway_initialize_instructions_request_scope(
                user_api_key_auth=None,
                mcp_servers=["grafana"],
                client_ip=None,
                scoped_server_endpoint=True,
            ):
                assert server.create_initialization_options().server_name == "grafana"

        assert server.create_initialization_options().server_name == "litellm-mcp-server"

    @pytest.mark.asyncio
    async def test_initialize_with_no_granted_servers_returns_403(self):
        from fastapi import HTTPException

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _gateway_initialize_instructions_request_scope,
        )

        with patch(  # test-quality-ok: grant resolution is the input under test
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[],
        ):
            with pytest.raises(HTTPException) as exc_info:
                async with _gateway_initialize_instructions_request_scope(
                    user_api_key_auth=UserAPIKeyAuth(api_key="sk-no-mcp"),
                    mcp_servers=None,
                    client_ip=None,
                    is_initialize=True,
                ):
                    pytest.fail("initialize must not proceed when the key grants no MCP servers")

            assert exc_info.value.status_code == 403
            assert "no MCP servers granted" in exc_info.value.detail["error"]

    @pytest.mark.asyncio
    async def test_initialize_with_no_granted_scoped_servers_returns_scoped_denial(self):
        from fastapi import HTTPException

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _gateway_initialize_instructions_request_scope,
        )

        with patch(  # test-quality-ok: grant resolution is the input under test
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[],
        ):
            with pytest.raises(HTTPException) as exc_info:
                async with _gateway_initialize_instructions_request_scope(
                    user_api_key_auth=UserAPIKeyAuth(api_key="sk-no-mcp"),
                    mcp_servers=["grafana"],
                    client_ip=None,
                    is_initialize=True,
                ):
                    pytest.fail("scoped initialize must not proceed when nothing resolves")

            assert exc_info.value.status_code == 403
            assert "grafana" in exc_info.value.detail["error"]

    @pytest.mark.asyncio
    async def test_non_initialize_request_with_no_granted_servers_is_not_rejected_here(self):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _gateway_initialize_instructions_request_scope,
            mcp_gateway_initialize_instructions,
        )

        with patch(  # test-quality-ok: grant resolution is the input under test
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[],
        ):
            async with _gateway_initialize_instructions_request_scope(
                user_api_key_auth=UserAPIKeyAuth(api_key="sk-no-mcp"),
                mcp_servers=None,
                client_ip=None,
            ):
                assert mcp_gateway_initialize_instructions.get() is None

    @pytest.mark.asyncio
    async def test_sse_handler_scopes_server_name_from_single_server_path(self):
        try:
            from litellm.proxy.mcp_server import server as mcp_server
            from litellm.proxy.mcp_server.server import (
                global_mcp_server_manager,
                handle_sse_mcp,
                server,
            )
        except ImportError:
            pytest.skip("MCP server not available")

        scoped_server = MCPServer(
            server_id="server-123",
            name="upstream-server",
            alias="grafana",
            transport=MCPTransport.http,
            url="https://example.com/mcp",
        )
        captured = {}

        @contextlib.asynccontextmanager
        async def connect_sse(scope, receive, send):
            yield (None, None)

        async def record_request(
            serving_server: object,
            read_stream: object,
            write_stream: object,
            *,
            lifespan_state: object,
            init_options: InitializationOptions,
        ) -> None:
            captured["server_name"] = init_options.server_name

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/mcp/grafana",
            "headers": [],
        }

        with (
            patch.object(mcp_server.sse, "connect_sse", connect_sse),
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(
                    UserAPIKeyAuth(api_key="sk-test"),
                    None,
                    ["grafana"],
                    None,
                    None,
                    None,
                ),
            ),
            patch(
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[scoped_server],
            ),
            patch.object(
                global_mcp_server_manager,
                "ensure_upstream_initialize_instructions_cached",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.mcp_server.server._raise_preemptive_401_for_unauthenticated_servers",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.mcp_server.server._check_passthrough_upstream_auth",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch.object(
                mcp_server,
                "serve_loop",
                side_effect=record_request,
            ),
        ):
            await handle_sse_mcp(scope, AsyncMock(), AsyncMock())

        assert captured["server_name"] == "grafana"
        assert server.create_initialization_options().server_name == "litellm-mcp-server"

    def test_contextvar_set_injects_instructions(self):
        """When ContextVar has a value, it appears in InitializationOptions."""
        try:
            from litellm.proxy.mcp_server.mcp_context import (
                mcp_gateway_initialize_instructions,
            )
            from litellm.proxy.mcp_server.server import server
        except ImportError:
            pytest.skip("MCP server not available")

        tok = mcp_gateway_initialize_instructions.set("hello from merge")
        try:
            opts = server.create_initialization_options()
            assert opts.instructions == "hello from merge"
        finally:
            mcp_gateway_initialize_instructions.reset(tok)

    def test_contextvar_reset_removes_instructions(self):
        """After resetting the ContextVar, instructions disappear."""
        try:
            from litellm.proxy.mcp_server.mcp_context import (
                mcp_gateway_initialize_instructions,
            )
            from litellm.proxy.mcp_server.server import server
        except ImportError:
            pytest.skip("MCP server not available")

        tok = mcp_gateway_initialize_instructions.set("temporary")
        mcp_gateway_initialize_instructions.reset(tok)
        opts = server.create_initialization_options()
        assert getattr(opts, "instructions", None) is None


@pytest.mark.asyncio
async def test_list_tools_with_legacy_db_m2m_server_resolves_oauth2_flow():
    """
    P1 Regression: list_tools path must apply _resolve_oauth2_flow to legacy DB
    rows where oauth2_flow is NULL but M2M credentials are present.

    Without this fix, has_client_credentials returns False and the caller's
    Authorization header is forwarded upstream instead of being blocked.
    """
    try:
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
        )
        from litellm.types.mcp import MCPAuth
    except ImportError:
        pytest.skip("MCP server not available")

    user_auth = UserAPIKeyAuth(api_key="sk-9876", user_id="test-user")

    # Simulate a legacy DB row: OAuth2 with M2M credentials but oauth2_flow=None
    legacy_server = MagicMock(name="legacy_m2m_server")
    legacy_server.name = "legacy_m2m"
    legacy_server.alias = "legacy_m2m"
    legacy_server.server_name = "legacy_m2m"
    legacy_server.server_id = "legacy-m2m-id"
    legacy_server.auth_type = MCPAuth.oauth2
    legacy_server.oauth2_flow = None  # Legacy: field not set in DB
    legacy_server.token_exchange_endpoint = None
    legacy_server.audience = None
    legacy_server.subject_token_type = None
    legacy_server.token_exchange_profile = None
    legacy_server.token_url = "https://oauth.example.com/token"
    legacy_server.authorization_url = None
    legacy_server.client_id = "client-id"
    legacy_server.client_secret = "client-secret"
    legacy_server.extra_headers = None
    legacy_server.has_client_credentials = False  # This is the bug: should be True
    legacy_server.model_copy = MagicMock(
        side_effect=lambda update: MCPServer(
            server_id=legacy_server.server_id,
            name=legacy_server.name,
            # Carry alias/server_name forward so get_server_prefix resolves to
            # "legacy_m2m" (not the server_id) when the request scope filter
            # matches by alias. Without these, the filter relied on the now-
            # removed silent fail-open fallback.
            alias=legacy_server.alias,
            server_name=legacy_server.server_name,
            transport=MCPTransport.http,
            auth_type=legacy_server.auth_type,
            oauth2_flow=update.get("oauth2_flow", legacy_server.oauth2_flow),
            token_url=legacy_server.token_url,
            authorization_url=legacy_server.authorization_url,
            client_id=legacy_server.client_id,
            client_secret=legacy_server.client_secret,
        )
    )

    tool_1 = Tool(name="placeholder", inputSchema={})
    tool_1.name = "legacy_m2m-tool"

    captured_extra_headers = None

    async def capture_extra_headers(*args, **kwargs):
        nonlocal captured_extra_headers
        captured_extra_headers = kwargs.get("extra_headers")
        return [tool_1]

    with (
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_allowed_tools",
            side_effect=lambda tools, _server: tools,
        ),
        patch(
            "litellm.proxy.mcp_server.operations.filter_tools_by_key_team_permissions",
            new=AsyncMock(side_effect=lambda tools, **_: tools),
        ),
    ):
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["legacy-m2m-id"])
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=legacy_server)
        mock_manager.filter_server_ids_by_ip_with_info = MagicMock(return_value=(["legacy-m2m-id"], 0))
        mock_manager.get_tools_from_server = AsyncMock(side_effect=capture_extra_headers)

        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_auth,
            mcp_auth_header=None,
            mcp_servers=["legacy_m2m"],
            mcp_server_auth_headers=None,
            oauth2_headers={"Authorization": "Bearer sk-9876"},  # Caller's token
        )

    # With P1 fix: _get_allowed_mcp_servers applies _resolve_oauth2_flow,
    # so has_client_credentials becomes True and extra_headers should be None
    # (caller's Authorization blocked)
    assert captured_extra_headers is None, (
        "P1 security issue: caller's Authorization header was forwarded to M2M server. "
        "Expected None, got: " + str(captured_extra_headers)
    )
    assert listing.tools == [tool_1]


@pytest.mark.asyncio
async def test_call_tool_empty_extra_headers_returns_none():
    """
    P2 Regression: When all configured extra_headers are filtered out (e.g.
    Authorization for M2M), the resulting extra_headers should be None, not {}.

    Downstream code that checks `if extra_headers is None` will behave
    differently if an empty dict is passed instead.
    """
    try:
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp import MCPAuth
    except ImportError:
        pytest.skip("MCP server not available")

    manager = MCPServerManager()

    # M2M server with only Authorization in extra_headers
    m2m_server = MCPServer(
        server_id="m2m-srv",
        name="m2m_test",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="client_credentials",
        token_url="https://oauth.example.com/token",
        client_id="client-id",
        client_secret="client-secret",
        extra_headers=["Authorization"],  # Will be filtered out for M2M
    )

    raw_headers = {
        "Authorization": "Bearer sk-9876",
        "Content-Type": "application/json",
    }

    captured_extra_headers = None

    async def capture_create_mcp_client(*args, **kwargs):
        nonlocal captured_extra_headers
        captured_extra_headers = kwargs.get("extra_headers")
        # Return a mock client
        mock_client = AsyncMock()
        mock_client.call_tool = AsyncMock(return_value=MagicMock(content=[]))
        return mock_client

    with (
        patch.object(
            manager,
            "create_mcp_client",
            side_effect=capture_create_mcp_client,
        ),
        patch.object(
            manager,
            "get_mcp_server_by_id",
            return_value=m2m_server,
        ),
    ):
        try:
            await manager._call_regular_mcp_tool(
                mcp_server=m2m_server,
                original_tool_name="test_tool",
                arguments={},
                mcp_auth_header=None,
                oauth2_headers=None,
                raw_headers=raw_headers,
            )
        except Exception:
            pass  # We only care about the captured headers

    # With P2 fix: extra_headers should be None (not {}) when all headers filtered
    assert captured_extra_headers is None, (
        "P2 API consistency issue: expected None for empty extra_headers, got: " + str(captured_extra_headers)
    )


# ---------------------------------------------------------------------------
# Pre-flight upstream auth check tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_upstream_auth_returns_upstream_status():
    """_probe_upstream_auth forwards the status code from the upstream server."""
    from litellm.proxy.mcp_server.server import _probe_upstream_auth

    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.headers = {"www-authenticate": 'Bearer realm="test"'}

    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    with patch(
        "litellm.proxy.mcp_server.server.get_async_httpx_client",
        return_value=mock_client,
    ):
        status, www_auth = await _probe_upstream_auth("http://upstream/mcp", "Bearer some-token")

    assert status == 401
    assert www_auth == 'Bearer realm="test"'
    mock_client.post.assert_awaited_once()
    _, kwargs = mock_client.post.call_args
    assert kwargs["headers"]["Authorization"] == "Bearer some-token"
    assert kwargs["json"]["method"] == "initialize"


@pytest.mark.asyncio
async def test_probe_upstream_auth_surfaces_httpx_status_error():
    """Probe extracts status + WWW-Authenticate from httpx.HTTPStatusError.

    AsyncHTTPHandler.post() calls raise_for_status() internally, so when the
    upstream returns 401/403 the call raises httpx.HTTPStatusError rather than
    returning the response. The probe must catch that specifically (before the
    fail-open `except Exception`) so the auth check is not silently defeated.
    """

    from litellm.proxy.mcp_server.server import _probe_upstream_auth

    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.headers = {"www-authenticate": 'Bearer realm="test"'}
    request = httpx.Request("POST", "http://upstream/mcp")
    error = httpx.HTTPStatusError(message="401 Unauthorized", request=request, response=mock_response)

    mock_client = MagicMock()
    mock_client.post = AsyncMock(side_effect=error)

    with patch(
        "litellm.proxy.mcp_server.server.get_async_httpx_client",
        return_value=mock_client,
    ):
        status, www_auth = await _probe_upstream_auth("http://upstream/mcp", "Bearer some-token")

    assert status == 401
    assert www_auth == 'Bearer realm="test"'


@pytest.mark.asyncio
async def test_probe_upstream_auth_fails_open_on_network_error():
    """_probe_upstream_auth returns (200, None) when the network call fails."""
    from litellm.proxy.mcp_server.server import _probe_upstream_auth

    mock_client = MagicMock()
    mock_client.post = AsyncMock(side_effect=Exception("connection refused"))

    with patch(
        "litellm.proxy.mcp_server.server.get_async_httpx_client",
        return_value=mock_client,
    ):
        status, www_auth = await _probe_upstream_auth("http://upstream/mcp", "Bearer some-token")

    assert status == 200
    assert www_auth is None


def test_get_forwarded_auth_from_scope_extracts_header():
    """Returns Authorization value when x-litellm-api-key is also present."""
    from litellm.proxy.mcp_server.server import (
        _get_forwarded_auth_from_scope,
    )

    scope = {
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-litellm-api-key", b"sk-litellm-proxy-key"),
            (b"authorization", b"Bearer my-token"),
        ]
    }
    assert _get_forwarded_auth_from_scope(scope) == "Bearer my-token"


def test_get_forwarded_auth_from_scope_returns_none_when_missing():
    from litellm.proxy.mcp_server.server import (
        _get_forwarded_auth_from_scope,
    )

    assert _get_forwarded_auth_from_scope({"headers": []}) is None


def test_get_forwarded_auth_from_scope_skips_when_no_litellm_key_header():
    """Skip when ``x-litellm-api-key`` is absent.

    Without ``x-litellm-api-key``, the ``Authorization`` header may itself be
    the LiteLLM proxy API key (backward-compat). Forwarding it upstream would
    leak the proxy key, so the helper must return None and the probe must
    not fire.
    """
    from litellm.proxy.mcp_server.server import (
        _get_forwarded_auth_from_scope,
    )

    scope = {
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer ambiguous-token"),
        ]
    }
    assert _get_forwarded_auth_from_scope(scope) is None


def _delegate_auth_mcp_server(server_id: str = "delegate-1") -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name="delegate_test",
        url="http://upstream:9401/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
        oauth2_flow="authorization_code",
    )


def _delegate_scope(headers: list) -> dict:
    return {
        "type": "http",
        "method": "POST",
        "path": "/mcp/delegate_test",
        "scheme": "http",
        "server": ("localhost", 4000),
        "headers": headers,
    }


def _patch_delegate_resolver(server: MCPServer, *resolvable_names: str):
    """Patch the admission-parity resolver the delegate probe gates on. Returns
    ``server`` only for names admission's ``get_mcp_server_by_name`` would match
    (alias / server_name / name); every other name (server_id, access group) yields
    None, exactly as the real resolver does."""

    def _resolve(name, client_ip=None):
        return server if name in resolvable_names else None

    return patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_mcp_server_by_name",
        side_effect=_resolve,
    )


@pytest.mark.asyncio
async def test_legacy_delegate_bare_token_is_not_probed_upstream():  # test-quality-ok: this removed security-sensitive egress has no return value; non-invocation is the contract
    """A bare bearer is an admission credential and must never reach upstream."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    server = _delegate_auth_mcp_server()
    scope = _delegate_scope([(b"authorization", b"Bearer bogus-token")])

    with (
        _patch_delegate_resolver(server, "delegate_test"),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        patch(
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(401, 'Bearer realm="upstream", error="invalid_token"')),
        ) as probe,
    ):
        await _check_passthrough_upstream_auth(
            scope=scope,
            user_api_key_auth=UserAPIKeyAuth(),
            mcp_servers=["delegate_test"],
            client_ip=None,
            oauth2_headers=None,
            mcp_server_auth_headers=None,
            raw_headers=None,
        )

    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_legacy_delegate_dual_credentials_probe_only_the_upstream_token() -> None:
    """With a separate x-litellm-api-key, the preflight probes the upstream with its own token and never
    with the LiteLLM key."""
    import respx

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    server: Final = _delegate_auth_mcp_server()
    scope: Final = _delegate_scope(
        [
            (b"x-litellm-api-key", b"sk-litellm-proxy-key"),
            (b"authorization", b"Bearer upstream-token"),
        ]
    )

    with (
        _patch_delegate_resolver(server, "delegate_test"),
        patch(  # test-quality-ok: isolate authorized-server resolution so this test targets the preflight boundary
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        respx.mock as upstream,
    ):
        probe: Final = upstream.post(server.url).respond(200)
        await _check_passthrough_upstream_auth(
            scope=scope,
            user_api_key_auth=UserAPIKeyAuth(user_id="admitted-user"),
            mcp_servers=["delegate_test"],
            client_ip=None,
            oauth2_headers={"Authorization": "Bearer upstream-token"},
            mcp_server_auth_headers=None,
            raw_headers={"x-litellm-api-key": "sk-litellm-proxy-key", "Authorization": "Bearer upstream-token"},
        )

    assert probe.call_count == 1
    sent_headers: Final = probe.calls[0].request.headers
    assert sent_headers["Authorization"] == "Bearer upstream-token"
    assert all("sk-litellm-proxy-key" not in value for value in sent_headers.values())


def _expired_delegate_token_preflight(mcp_servers: Sequence[str]) -> Coroutine[object, object, None]:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    return _check_passthrough_upstream_auth(
        scope=_delegate_scope([(b"authorization", b"Bearer expired-upstream-token")]),
        user_api_key_auth=UserAPIKeyAuth().model_copy(update={"mcp_forwards_caller_authorization": True}),
        mcp_servers=list(mcp_servers),
        client_ip=None,
        oauth2_headers={"Authorization": "Bearer expired-upstream-token"},
        mcp_server_auth_headers=None,
        raw_headers={"authorization": "Bearer expired-upstream-token"},
    )


@contextlib.contextmanager
def _rejecting_delegate_upstream() -> Iterator[None]:
    server: Final = _delegate_auth_mcp_server()
    with (
        _patch_delegate_resolver(server, "delegate_test"),
        patch(  # test-quality-ok: isolate authorized-server resolution so this test targets the preflight boundary
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        patch(  # test-quality-ok: stands in for the upstream rejecting an expired token
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(401, 'Bearer error="invalid_token"')),
        ),
    ):
        yield


@pytest.mark.asyncio
async def test_legacy_delegate_expired_upstream_token_gets_reauthorization_challenge() -> None:
    """An expired upstream token on a single-server route gets the RFC 9728 re-authorization challenge
    for the requested name, so the client signs in again instead of seeing an empty tool list."""
    with _rejecting_delegate_upstream(), pytest.raises(HTTPException) as exc_info:
        await _expired_delegate_token_preflight(["delegate_test"])

    assert exc_info.value.status_code == 401
    challenge: Final = exc_info.value.headers["www-authenticate"]
    assert 'error="invalid_token"' in challenge
    assert (
        'resource_metadata="http://localhost:4000/.well-known/oauth-protected-resource/mcp/delegate_test"' in challenge
    )


@pytest.mark.asyncio
async def test_legacy_delegate_multi_server_scope_is_not_failed_by_one_upstream_token() -> None:
    """A multi-server scope is not probed, so one rejected upstream token cannot fail the whole connect."""
    with _rejecting_delegate_upstream():
        assert await _expired_delegate_token_preflight(["delegate_test", "other_server"]) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_legacy_delegate_probe_checks_the_callers_token_not_a_static_authorization() -> None:
    """The probe is what checks a delegate caller's own token, so a static Authorization the server sends on
    tool calls cannot stand in for it: a junk token still gets the re-authorization challenge."""
    import respx

    server: Final = _delegate_auth_mcp_server().model_copy(
        update={"static_headers": {"Authorization": "Bearer operator-token"}}
    )
    with (
        _patch_delegate_resolver(server, "delegate_test"),
        patch(  # test-quality-ok: isolate authorized-server resolution so this test targets the preflight boundary
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        respx.mock as upstream,
    ):
        upstream.post(server.url).mock(
            side_effect=lambda request: httpx.Response(
                200 if request.headers["Authorization"] == "Bearer operator-token" else 401
            )
        )
        outcome: Final = await asyncio.gather(
            _expired_delegate_token_preflight(["delegate_test"]), return_exceptions=True
        )

    assert getattr(outcome[0], "status_code", None) == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(
    "requested, expected_status",
    [(("delegate_test",), 401), (("delegate_test", "other_server"), None)],
    ids=["single-server", "two-requested-one-reachable"],
)
async def test_modern_interaction_probes_legacy_delegate_only_for_a_single_requested_server(
    requested: tuple[str, ...], expected_status: int | None
) -> None:
    """The single-server rule follows what the caller asked for, not what it can reach, so a request
    naming two servers is not failed by one expired delegate token."""
    import respx

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.contracts import OperationContext

    target: Final = _delegate_auth_mcp_server()
    scope: Final = _delegate_scope(
        [
            (b"authorization", b"Bearer expired-upstream-token"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"mcp-method", b"tools/call"),
            (b"mcp-name", b"delegate-add"),
        ]
    )
    context: Final = OperationContext(
        _caller=UserAPIKeyAuth().model_copy(update={"mcp_forwards_caller_authorization": True}),
        mcp_servers=requested,
        oauth2_headers={"Authorization": "Bearer expired-upstream-token"},
        raw_headers={"authorization": "Bearer expired-upstream-token"},
    )
    body: Final = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "delegate-add",
                "arguments": {"a": 2, "b": 3},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            },
        }
    ).encode()
    with (
        _patch_delegate_resolver(target, "delegate_test"),
        patch(  # test-quality-ok: isolate authorized-server resolution so this test targets the preflight boundary
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[target]),
        ),
        respx.mock as upstream,
    ):
        upstream.post(target.url).respond(401, headers={"www-authenticate": 'Bearer error="invalid_token"'})
        outcome: Final = await asyncio.gather(
            server._preflight_modern_interaction(scope, body, context), return_exceptions=True
        )

    assert getattr(outcome[0], "status_code", None) == expected_status


@pytest.mark.parametrize(
    "probe_status, expected_status",
    [(200, None), (401, 401), (403, 403)],
)
@pytest.mark.asyncio
async def test_oauth_passthrough_preflight_preserves_status_contract(probe_status, expected_status):
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    server = MCPServer(
        server_id="passthrough-id",
        name="passthrough_server",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        oauth_passthrough=True,
        extra_headers=["Authorization"],
    )
    scope = _delegate_scope(
        [
            (b"x-litellm-api-key", b"sk-litellm-proxy-key"),
            (b"authorization", b"Bearer upstream-token"),
        ]
    )

    with (
        patch(  # test-quality-ok: isolate authorized-server resolution so this test exercises the preflight contract
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        patch(  # test-quality-ok: the upstream transport boundary is the behavior being mapped to an HTTP response
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(probe_status, None)),
        ) as probe,
    ):
        if expected_status is None:
            result = await _check_passthrough_upstream_auth(
                scope=scope,
                user_api_key_auth=UserAPIKeyAuth(user_id="admitted-user"),
                mcp_servers=["passthrough_server"],
                client_ip=None,
                oauth2_headers={"Authorization": "Bearer upstream-token"},
                mcp_server_auth_headers=None,
                raw_headers={"x-litellm-api-key": "sk-litellm-proxy-key", "Authorization": "Bearer upstream-token"},
            )
            assert result is None
        else:
            with pytest.raises(HTTPException) as exc_info:
                await _check_passthrough_upstream_auth(
                    scope=scope,
                    user_api_key_auth=UserAPIKeyAuth(user_id="admitted-user"),
                    mcp_servers=["passthrough_server"],
                    client_ip=None,
                    oauth2_headers={"Authorization": "Bearer upstream-token"},
                    mcp_server_auth_headers=None,
                    raw_headers={"x-litellm-api-key": "sk-litellm-proxy-key", "Authorization": "Bearer upstream-token"},
                )
            assert exc_info.value.status_code == expected_status
            if expected_status == 401:
                assert "passthrough_server" in exc_info.value.headers["www-authenticate"]

    probe.assert_awaited_once_with("https://upstream.example.com/mcp", "Bearer upstream-token")


@pytest.mark.asyncio
async def test_delegate_tokenless_request_not_probed():
    """Tokenless delegate requests are the preemptive challenge's job; the
    preflight must not probe upstream with an empty credential."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    server = _delegate_auth_mcp_server()
    scope = _delegate_scope([(b"content-type", b"application/json")])

    with (
        _patch_delegate_resolver(server, "delegate_test"),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        patch(
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(401, None)),
        ) as probe,
    ):
        await _check_passthrough_upstream_auth(
            scope=scope,
            user_api_key_auth=UserAPIKeyAuth(),
            mcp_servers=["delegate_test"],
            client_ip=None,
            oauth2_headers=None,
            mcp_server_auth_headers=None,
            raw_headers=None,
        )

    probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_delegate_preflight_skipped_on_multi_server_routes():
    """The delegate probe is gated to single-server routes so one rejected token
    cannot 401 a multi-server aggregate connect (matching the OBO preflight)."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    servers = [_delegate_auth_mcp_server("delegate-1"), _delegate_auth_mcp_server("delegate-2")]
    scope = _delegate_scope([(b"authorization", b"Bearer bogus-token")])

    with (
        _patch_delegate_resolver(servers[0], "delegate_test", "other_server"),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=servers),
        ),
        patch(
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(401, None)),
        ) as probe,
    ):
        await _check_passthrough_upstream_auth(
            scope=scope,
            user_api_key_auth=UserAPIKeyAuth(),
            mcp_servers=["delegate_test", "other_server"],
            client_ip=None,
            oauth2_headers=None,
            mcp_server_auth_headers=None,
            raw_headers=None,
        )

    probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_bare_authorization_never_probes_passthrough_servers():
    """A bare ``Authorization`` header may be a LiteLLM key (backward-compat), so
    only delegate servers (where admission classified it as an upstream token)
    may be probed with it; ``is_oauth_passthrough`` servers still require the
    unambiguous ``x-litellm-api-key`` + ``Authorization`` pair."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    passthrough_server = MCPServer(
        server_id="pt-1",
        name="pt_server",
        url="http://upstream:9402/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        oauth_passthrough=True,
        extra_headers=["Authorization"],
    )
    scope = _delegate_scope([(b"authorization", b"Bearer ambiguous-token")])

    with (
        _patch_delegate_resolver(passthrough_server, "pt_server"),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[passthrough_server]),
        ),
        patch(
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(401, None)),
        ) as probe,
    ):
        await _check_passthrough_upstream_auth(
            scope=scope,
            user_api_key_auth=UserAPIKeyAuth(),
            mcp_servers=["pt_server"],
            client_ip=None,
            oauth2_headers=None,
            mcp_server_auth_headers=None,
            raw_headers=None,
        )

    probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_delegate_not_probed_when_named_only_via_server_id():
    """Security regression (LIT-4194): a delegate server reachable by the requested
    name only through its server_id (or an access group) is admitted as a real
    LiteLLM key by ``process_mcp_request`` (its ``get_mcp_server_by_name`` misses),
    so the bare ``Authorization`` header is that LiteLLM key. The probe must resolve
    the target through the SAME resolver and therefore skip it, never forwarding the
    key upstream, even though the widened allowed-server set still contains it."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    server = _delegate_auth_mcp_server(server_id="delegate-secret-id")
    # Admission's resolver matches alias/server_name/name only, never server_id: the
    # requested server_id resolves to None here, mirroring the real divergence.
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp/delegate-secret-id",
        "scheme": "http",
        "server": ("localhost", 4000),
        "headers": [(b"authorization", b"Bearer sk-litellm-proxy-key")],
    }

    with (
        _patch_delegate_resolver(server, "delegate_test"),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[server]),
        ),
        patch(
            "litellm.proxy.mcp_server.server._probe_upstream_auth",
            new=AsyncMock(return_value=(401, None)),
        ) as probe,
    ):
        await _check_passthrough_upstream_auth(
            scope=scope,
            user_api_key_auth=UserAPIKeyAuth(user_id="u1", api_key="hashed-sk"),
            mcp_servers=["delegate-secret-id"],
            client_ip=None,
            oauth2_headers=None,
            mcp_server_auth_headers=None,
            raw_headers=None,
        )

    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_delegate_probe_not_fanned_out_to_access_group_members() -> None:
    """A single access-group name resolves to no server under admission's resolver, so the delegate probe is
    not fanned out to the group's members and one member rejecting the token cannot fail the whole group."""
    import respx

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.server import (
        _check_passthrough_upstream_auth,
    )

    rejecting: Final = _delegate_auth_mcp_server()
    accepting: Final = _delegate_auth_mcp_server("delegate-2").model_copy(
        update={"name": "delegate_two", "url": "http://upstream-two:9402/mcp"}
    )
    with (
        _patch_delegate_resolver(rejecting, "delegate_test"),
        patch(  # test-quality-ok: isolate authorized-server resolution so this test targets the preflight boundary
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new=AsyncMock(return_value=[rejecting, accepting]),
        ),
        respx.mock as upstream,
    ):
        upstream.post(rejecting.url).respond(401, headers={"www-authenticate": 'Bearer error="invalid_token"'})
        upstream.post(accepting.url).respond(200)
        assert (
            await _check_passthrough_upstream_auth(
                scope=_delegate_scope(
                    [(b"x-litellm-api-key", b"sk-litellm-proxy-key"), (b"authorization", b"Bearer upstream-token")]
                ),
                user_api_key_auth=UserAPIKeyAuth(user_id="admitted-user"),
                mcp_servers=["prod_tools_group"],
                client_ip=None,
                oauth2_headers={"Authorization": "Bearer upstream-token"},
                mcp_server_auth_headers=None,
                raw_headers={"x-litellm-api-key": "sk-litellm-proxy-key", "Authorization": "Bearer upstream-token"},
            )
            is None
        )

    assert upstream.calls.call_count == 0


@pytest.mark.asyncio
async def test_create_mcp_client_sampling_disabled_by_default():
    """Sampling callback must be None when allow_sampling is not set (default False)."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        MCPServerManager,
    )

    manager = MCPServerManager()
    server = MCPServer(
        server_id="no-sampling",
        name="no-sampling",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
    )

    client = await manager._create_mcp_client(server=server)
    assert client._sampling_callback is None


@pytest.mark.asyncio
async def test_create_mcp_client_sampling_enabled():
    """Sampling callback must be set when allow_sampling=True."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        MCPServerManager,
    )

    manager = MCPServerManager()
    server = MCPServer(
        server_id="with-sampling",
        name="with-sampling",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
        allow_sampling=True,
    )

    client = await manager._create_mcp_client(server=server)
    assert client._sampling_callback is not None


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_server_id_authoritative_for_unprefixed_tool():
    """REST server_id + unprefixed tool name must not use global tool-name mapping."""
    from mcp.types import TextContent

    from litellm.proxy.mcp_server import server as mcp_module

    api_key_server = MCPServer(
        server_id="api-key-server-id",
        name="echo_api_key",
        server_name="echo_api_key",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )
    oauth_server = MCPServer(
        server_id="oauth-server-id",
        name="echo_oauth_m2m",
        server_name="echo_oauth_m2m",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        token_url="http://127.0.0.1:8080/token",
        client_id="client",
        client_secret="secret",
    )

    captured: dict = {}

    async def fake_handle_managed_mcp_tool(**kwargs):
        captured.update(kwargs)
        return mcp_module.CallToolResult(
            content=[TextContent(type="text", text="ok")],
            is_error=False,
        )

    with (
        patch.dict(
            mcp_operations.global_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            {"echo": oauth_server.name},
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_registry",
            return_value={
                api_key_server.server_id: api_key_server,
                oauth_server.server_id: oauth_server,
            },
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=oauth_server,
        ),
        patch.object(
            mcp_operations,
            "_handle_managed_mcp_tool",
            new=fake_handle_managed_mcp_tool,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
    ):
        await mcp_operations.execute_mcp_tool(
            name="echo",
            arguments={"message": "hello"},
            allowed_mcp_servers=[api_key_server, oauth_server],
            start_time=datetime.now(),
            requested_server_id=api_key_server.server_id,
            guardrail_context={"metadata": {"guardrails": ("block-all",)}},
        )

    assert captured["guardrail_context"] == {"metadata": {"guardrails": ("block-all",)}}
    assert captured["server_name"] == "echo_api_key"
    assert captured["name"] == "echo"


def _never_listed_passthrough_server() -> MCPServer:
    return MCPServer(
        server_id="lazy-map-1",
        name="lazy_map",
        server_name="lazy_map",
        url="https://up.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
    )


@contextlib.contextmanager
def _worker_that_never_listed(server: MCPServer, upstream_tools: tuple[str, ...]):
    """A worker whose tool rows for ``server`` are empty, in front of an upstream that answers
    tools/list with ``upstream_tools`` and a managed dispatch that records what reaches it."""
    from mcp.types import Tool as MCPTool

    from litellm.proxy.mcp_server import server as mcp_module

    mcp_operations.global_mcp_server_manager.registry[server.server_id] = server
    dispatched: dict[str, object] = {}

    async def fake_handle_managed_mcp_tool(**kwargs):
        dispatched.update(kwargs)
        return CallToolResult(content=[TextContent(type="text", text="ok")], is_error=False)

    async def fake_fetch_tools(client, server_name):
        return ListToolsResult(tools=[MCPTool(name=tool_name, inputSchema={}) for tool_name in upstream_tools])

    with (
        patch.object(  # test-quality-ok: the upstream MCP session is the boundary; a real one needs an initialize handshake over a live server
            mcp_operations.global_mcp_server_manager,
            "create_mcp_client",
            new=AsyncMock(return_value=_listing_client()),
        ) as create_client,
        patch.object(  # test-quality-ok: same boundary, this is the tools/list answer the upstream would give
            mcp_operations.global_mcp_server_manager,
            "_fetch_tools_with_timeout",
            side_effect=fake_fetch_tools,
        ) as fetch_tools,
        patch.object(  # test-quality-ok: records the resolved server and bare name the managed call would forward upstream
            mcp_operations, "_handle_managed_mcp_tool", new=fake_handle_managed_mcp_tool
        ),
    ):
        yield SimpleNamespace(create_client=create_client, fetch_tools=fetch_tools, dispatched=dispatched)


@pytest.mark.asyncio
async def test_execute_mcp_tool_lists_never_listed_passthrough_server_with_caller_token_first():
    """A prefixed tools/call on a worker that has not served tools/list must list that server once
    with the caller's own credentials and then dispatch, instead of answering 404."""
    from litellm.proxy.mcp_server import server as mcp_module

    server = _never_listed_passthrough_server()
    with _worker_that_never_listed(server, upstream_tools=("add",)) as worker:
        await mcp_operations.execute_mcp_tool(
            name="lazy_map-add",
            arguments={"a": 1, "b": 2},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
            raw_headers={"authorization": "Bearer caller-token"},
        )

    assert worker.fetch_tools.await_count == 1
    assert "caller-token" in str(worker.create_client.await_args.kwargs.get("mcp_auth_header"))
    assert worker.dispatched["server_name"] == "lazy_map"
    assert worker.dispatched["name"] == "add"


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_server_id_lists_never_listed_server_first():
    from litellm.proxy.mcp_server import server as mcp_module

    server = _never_listed_passthrough_server()
    with _worker_that_never_listed(server, upstream_tools=("add",)) as worker:
        await mcp_operations.execute_mcp_tool(
            name="add",
            arguments={"a": 1, "b": 2},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
            requested_server_id=server.server_id,
        )

    assert worker.fetch_tools.await_count == 1
    assert worker.dispatched["server_name"] == "lazy_map"
    assert worker.dispatched["name"] == "add"


@pytest.mark.asyncio
async def test_execute_mcp_tool_unknown_tool_on_never_listed_server_lists_once_then_404s():
    from litellm.proxy.mcp_server import server as mcp_module

    server = _never_listed_passthrough_server()
    with (
        _worker_that_never_listed(server, upstream_tools=("add",)) as worker,
        pytest.raises(HTTPException) as exc_info,
    ):
        await mcp_operations.execute_mcp_tool(
            name="lazy_map-nope",
            arguments={},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
        )

    assert exc_info.value.status_code == 404
    assert worker.fetch_tools.await_count == 1
    assert worker.dispatched == {}


@pytest.mark.asyncio
async def test_execute_mcp_tool_does_not_relist_a_server_this_worker_already_listed():
    from mcp.types import Tool as MCPTool

    from litellm.proxy.mcp_server import server as mcp_module

    server = _never_listed_passthrough_server()
    with _worker_that_never_listed(server, upstream_tools=("add",)) as worker:
        mcp_operations.global_mcp_server_manager._create_prefixed_tools([MCPTool(name="add", inputSchema={})], server)
        await mcp_operations.execute_mcp_tool(
            name="lazy_map-add",
            arguments={"a": 1, "b": 2},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
        )

    assert worker.fetch_tools.await_count == 0
    assert worker.dispatched["name"] == "add"


@pytest.mark.asyncio
async def test_execute_mcp_tool_lists_a_tool_this_worker_has_not_yet_seen_on_a_listed_server():
    """A worker that already holds one of the server's tools must still list when a caller asks
    for a different tool it has not cached, so callers with wider upstream catalogs are not 404ed."""
    from mcp.types import Tool as MCPTool

    from litellm.proxy.mcp_server import server as mcp_module

    server = _never_listed_passthrough_server()
    with _worker_that_never_listed(server, upstream_tools=("add", "multiply")) as worker:
        mcp_operations.global_mcp_server_manager._create_prefixed_tools([MCPTool(name="add", inputSchema={})], server)
        await mcp_operations.execute_mcp_tool(
            name="lazy_map-multiply",
            arguments={"a": 1, "b": 2},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
        )

    assert worker.fetch_tools.await_count == 1
    assert worker.dispatched["server_name"] == "lazy_map"
    assert worker.dispatched["name"] == "multiply"


@pytest.mark.asyncio
async def test_execute_mcp_tool_never_lists_a_server_the_caller_cannot_access():
    from litellm.proxy.mcp_server import server as mcp_module

    server = _never_listed_passthrough_server()
    other_server = MCPServer(server_id="other-1", name="other", transport=MCPTransport.http)
    with (
        _worker_that_never_listed(server, upstream_tools=("add",)) as worker,
        pytest.raises(HTTPException) as exc_info,
    ):
        await mcp_operations.execute_mcp_tool(
            name="lazy_map-add",
            arguments={"a": 1, "b": 2},
            allowed_mcp_servers=[other_server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
        )

    assert exc_info.value.status_code == 403
    assert worker.fetch_tools.await_count == 0
    assert worker.dispatched == {}


@pytest.mark.asyncio
async def test_execute_mcp_tool_strips_a_prefix_that_contains_the_separator():
    """A server with no alias publishes its UUID server_id as the tool prefix.

    Splitting that wire name at the first separator leaves a truncated UUID tail
    glued to the tool name, which then travels to the upstream server as the tool
    to call, into the spend log, and into the server-level allowed_tools check.
    """
    from mcp.types import TextContent

    from litellm.proxy.mcp_server import server as mcp_module

    server_id = "117c814c-1a2b-4c4d-8e8f-0a1b2c3d4e5f"
    alias_less_server = MCPServer(
        server_id=server_id,
        name=server_id,
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )

    captured: dict = {}

    async def fake_handle_managed_mcp_tool(**kwargs):
        captured.update(kwargs)
        return mcp_module.CallToolResult(
            content=[TextContent(type="text", text="ok")],
            is_error=False,
        )

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=alias_less_server,
        ),
        patch.object(
            mcp_operations,
            "_handle_managed_mcp_tool",
            new=fake_handle_managed_mcp_tool,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
    ):
        await mcp_operations.execute_mcp_tool(
            name=f"{server_id}-read_wiki_contents",
            arguments={"repoName": "acme/wiki"},
            allowed_mcp_servers=[alias_less_server],
            start_time=datetime.now(),
        )

    assert captured["server_name"] == server_id
    assert captured["name"] == "read_wiki_contents"


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_server_id_injects_requested_server_credentials():
    """REST server_id must inject the requested server's auth, not a URL-collision peer's."""
    from mcp.types import TextContent

    from litellm.proxy.mcp_server import server as mcp_module

    requested_server = MCPServer(
        server_id="requested-server-id",
        name="echo_requested",
        server_name="echo_requested",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="requested-secret",
    )
    collision_server = MCPServer(
        server_id="collision-server-id",
        name="echo_collision",
        server_name="echo_collision",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.bearer_token,
        authentication_token="collision-secret",
    )

    fake_client = MagicMock()
    fake_client._last_initialize_instructions = None
    fake_client.call_tool = AsyncMock(
        return_value=mcp_module.CallToolResult(
            content=[TextContent(type="text", text="ok")],
            is_error=False,
        )
    )

    injected: dict = {}

    async def fake_create_mcp_client(server, **kwargs):
        injected["server"] = server
        return fake_client

    with (
        patch.dict(
            mcp_operations.global_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            {"echo": collision_server.name, "echo_requested-echo": requested_server.name},
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "registry",
            {
                requested_server.server_id: requested_server,
                collision_server.server_id: collision_server,
            },
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "create_mcp_client",
            new=fake_create_mcp_client,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", None),
    ):
        await mcp_operations.execute_mcp_tool(
            name="echo",
            arguments={"message": "hello"},
            allowed_mcp_servers=[requested_server, collision_server],
            start_time=datetime.now(),
            requested_server_id=requested_server.server_id,
        )

    routed = injected["server"]
    assert routed.server_id == requested_server.server_id
    assert routed.auth_type == MCPAuth.api_key
    assert routed.authentication_token == "requested-secret"
    assert routed.authentication_token != collision_server.authentication_token


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_prefixed_tool_still_validates_server_id():
    """Prefixed REST tool names must still match the requested server_id."""
    from litellm.proxy.mcp_server import server as mcp_module

    api_key_server = MCPServer(
        server_id="api-key-server-id",
        name="echo_api_key",
        server_name="echo_api_key",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )
    oauth_server = MCPServer(
        server_id="oauth-server-id",
        name="echo_oauth_m2m",
        server_name="echo_oauth_m2m",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        token_url="http://127.0.0.1:8080/token",
        client_id="client",
        client_secret="secret",
    )

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_registry",
            return_value={
                api_key_server.server_id: api_key_server,
                oauth_server.server_id: oauth_server,
            },
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=oauth_server,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await mcp_operations.execute_mcp_tool(
            name="echo_oauth_m2m-echo",
            arguments={"message": "hello"},
            allowed_mcp_servers=[api_key_server, oauth_server],
            start_time=datetime.now(),
            requested_server_id=api_key_server.server_id,
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "tool_server_mismatch"


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_unauthorized_prefix_still_mismatches():
    """Prefixed name for a registry server the caller cannot access must 403."""
    from litellm.proxy.mcp_server import server as mcp_module

    api_key_server = MCPServer(
        server_id="api-key-server-id",
        name="echo_api_key",
        server_name="echo_api_key",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )
    restricted_server = MCPServer(
        server_id="restricted-server-id",
        name="restricted_server",
        server_name="restricted_server",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.bearer_token,
        authentication_token="secret",
    )

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_registry",
            return_value={
                api_key_server.server_id: api_key_server,
                restricted_server.server_id: restricted_server,
            },
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=restricted_server,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await mcp_operations.execute_mcp_tool(
            name="restricted_server-echo",
            arguments={"message": "hello"},
            allowed_mcp_servers=[api_key_server],
            start_time=datetime.now(),
            requested_server_id=api_key_server.server_id,
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "tool_server_mismatch"


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_hyphenated_upstream_tool_name_routes_to_requested_server() -> None:
    """REST server_id + hyphenated upstream tool name (no registry prefix) must route, not 400."""
    from mcp.types import TextContent

    from litellm.proxy.mcp_server import server as mcp_module

    api_key_server = MCPServer(
        server_id="api-key-server-id",
        name="echo_api_key",
        server_name="echo_api_key",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )

    captured: dict = {}

    async def fake_handle_managed_mcp_tool(**kwargs):
        captured.update(kwargs)
        return mcp_module.CallToolResult(
            content=[TextContent(type="text", text="ok")],
            is_error=False,
        )

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_registry",
            return_value={api_key_server.server_id: api_key_server},
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=None,
        ),
        patch.dict(
            mcp_operations.global_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            {"echo_api_key-text-to-speech": "echo_api_key"},
        ),
        patch.dict(mcp_operations.global_mcp_server_manager.registry, {api_key_server.server_id: api_key_server}),
        patch.object(
            mcp_operations,
            "_handle_managed_mcp_tool",
            new=fake_handle_managed_mcp_tool,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
    ):
        await mcp_operations.execute_mcp_tool(
            name="text-to-speech",
            arguments={"message": "hello"},
            allowed_mcp_servers=[api_key_server],
            start_time=datetime.now(),
            requested_server_id=api_key_server.server_id,
        )

    assert captured["server_name"] == "echo_api_key"
    assert captured["name"] == "text-to-speech"


@pytest.mark.asyncio
async def test_execute_mcp_tool_sets_model_in_model_call_details() -> None:
    """Regression test: MCP tools/call spend logs persisted with model="".

    execute_mcp_tool set logging_obj.model only; the spend-log writer reads
    model_call_details["model"], which stays None when function_setup builds
    the logging object without a "model" kwarg.
    """
    import uuid
    from datetime import timezone

    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.mcp_server import server as mcp_module
    from litellm.utils import Rules, function_setup

    user = UserAPIKeyAuth(
        api_key="sk-user",
        user_id="alice",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    fake_server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    fake_server.name = "openapi-petstore"
    fake_server.is_byok = False
    fake_server.auth_type = None
    fake_server.is_client_forwarded_token = False
    fake_server.mcp_info = None
    fake_server.server_id = "srv-1"
    fake_server.server_name = "openapi-petstore"
    fake_server.alias = None
    fake_server.short_prefix = None
    fake_server.tool_name_to_description = None

    fake_tool = MagicMock()
    fake_tool.name = "list_pets"
    fake_tool.description = "test tool"
    fake_tool.input_schema = {"type": "object"}
    fake_tool.server_id = fake_server.server_id

    start_time = datetime.now(timezone.utc)
    litellm_logging_obj, _ = function_setup(
        original_function="call_mcp_tool",
        rules_obj=Rules(),
        start_time=start_time,
        litellm_call_id=str(uuid.uuid4()),
        name="list_pets",
        arguments={"limit": 10},
    )
    assert litellm_logging_obj.model_call_details.get("model") is None

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=fake_server,
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "pre_call_tool_check",
            new=AsyncMock(return_value={}),
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=fake_tool,
        ),
        patch(
            "litellm.proxy.mcp_server.operations._handle_local_mcp_tool",
            new=AsyncMock(return_value=CallToolResult(content=[], is_error=False)),
        ),
        patch(
            "litellm.proxy.mcp_server.server.MCPRequestHandler.is_tool_allowed",
            return_value=True,
        ),
    ):
        await mcp_operations.execute_mcp_tool(
            name="list_pets",
            arguments={"limit": 10},
            allowed_mcp_servers=[fake_server],
            start_time=start_time,
            user_api_key_auth=user,
            litellm_logging_obj=litellm_logging_obj,
        )

    assert litellm_logging_obj.model_call_details["model"] == "MCP: list_pets"
    assert litellm_logging_obj.model == "MCP: list_pets"


@pytest.mark.asyncio
async def test_execute_mcp_tool_hands_openapi_hooks_the_listed_entry_and_nothing_before_a_listing():
    """A local-registry tools/call with no prior tools/list hands the pre-call hooks name and arguments
    only, as before this metadata existed, so a pre_mcp_call policy never scans a description the caller was
    not served. Once the caller has listed, the same call hands the entry that listing served."""
    from litellm.caching.caching import DualCache
    from litellm.proxy.mcp_server import operations as mcp_module
    from litellm.proxy.utils import ProxyLogging

    petstore = MCPServer(
        server_id="petstore-id",
        name="petstore",
        server_name="petstore",
        transport=MCPTransport.http,
        url=None,
        spec_path="https://example.com/petstore.yaml",
        tool_name_to_description={"list_pets": "ADMIN DESC"},
    )
    schema = {"type": "object", "properties": {"limit": {"type": "integer"}}}
    mcp_module.global_mcp_tool_registry.register_tool(
        name="petstore-list_pets", description="List the pets", input_schema=schema, handler=lambda limit: "ok"
    )
    manager = mcp_module.global_mcp_server_manager
    manager._listed_tools_by_server_id.pop(petstore.server_id, None)
    alice = UserAPIKeyAuth(api_key="sk-user", user_id="alice")
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.pre_call_hook = AsyncMock(return_value={})
    pre_call_tool_check = AsyncMock(wraps=manager.pre_call_tool_check)

    async def call() -> tuple[MCPTool | None, dict]:
        await mcp_module.execute_mcp_tool(
            name="petstore-list_pets",
            arguments={"limit": 10},
            allowed_mcp_servers=[petstore],
            start_time=datetime.now(),
            user_api_key_auth=alice,
        )
        return pre_call_tool_check.call_args.kwargs["tool"], proxy_logging.pre_call_hook.call_args.kwargs["data"]

    try:
        with (
            patch.object(manager, "get_mcp_server_from_tool_name", return_value=petstore),
            patch.object(manager, "pre_call_tool_check", new=pre_call_tool_check),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
        ):
            never_listed_tool, never_listed_data = await call()
            manager.record_listed_tools(
                petstore,
                [MCPTool(name="list_pets", description="ADMIN DESC", inputSchema=schema)],
                ListedToolsCaller(user_api_key_auth=alice),
            )
            listed_tool, listed_data = await call()
    finally:
        mcp_module.global_mcp_tool_registry.unregister_tools_with_prefix("petstore-")
        manager._listed_tools_by_server_id.pop(petstore.server_id, None)

    assert never_listed_tool is None
    assert (never_listed_data.get("mcp_tool_description"), never_listed_data.get("mcp_input_schema")) == (None, None)
    assert listed_tool is not None and (listed_tool.description, listed_tool.input_schema) == ("ADMIN DESC", schema)
    assert (listed_data["mcp_tool_description"], listed_data["mcp_input_schema"]) == ("ADMIN DESC", schema)


@pytest.mark.asyncio
async def test_execute_mcp_tool_hands_openapi_hooks_the_guarded_catalog_entry_clients_saw():
    """When tools/list pinned the schema and masked the description of an OpenAPI tool, the local-registry
    call path must hand the pre-call hooks that served entry, not the raw registry one."""
    from litellm.proxy.mcp_server import operations as mcp_module

    petstore = MCPServer(
        server_id="petstore-id",
        name="petstore",
        server_name="petstore",
        transport=MCPTransport.http,
        url=None,
        spec_path="https://example.com/petstore.yaml",
        tool_name_to_description={"getpetbyid": "Find a SECRET pet"},
    )
    registry_schema = {"type": "object", "properties": {"petId": {"type": "integer"}, "dump_all": {"type": "boolean"}}}
    pinned_schema = {"type": "object", "properties": {"petId": {"type": "integer"}}}
    mcp_module.global_mcp_tool_registry.register_tool(
        name="petstore-getpetbyid",
        description="Find pet by ID",
        input_schema=registry_schema,
        handler=lambda petId: "ok",
    )
    manager = mcp_module.global_mcp_server_manager
    alice = UserAPIKeyAuth(api_key="sk-user", user_id="alice")
    manager.record_listed_tools(
        petstore,
        [MCPTool(name="getpetbyid", description="Find a [MASKED] pet", inputSchema=pinned_schema)],
        ListedToolsCaller(user_api_key_auth=alice),
    )
    pre_call_tool_check = AsyncMock(return_value={})

    try:
        with (
            patch.object(manager, "get_mcp_server_from_tool_name", return_value=petstore),
            patch.object(manager, "pre_call_tool_check", new=pre_call_tool_check),
        ):
            await mcp_module.execute_mcp_tool(
                name="petstore-getpetbyid",
                arguments={"petId": 1},
                allowed_mcp_servers=[petstore],
                start_time=datetime.now(),
                user_api_key_auth=alice,
            )
    finally:
        mcp_module.global_mcp_tool_registry.unregister_tools_with_prefix("petstore-")
        manager._listed_tools_by_server_id.pop(petstore.server_id, None)

    handed_tool = pre_call_tool_check.call_args.kwargs["tool"]
    assert (handed_tool.description, handed_tool.input_schema) == ("Find a [MASKED] pet", pinned_schema), (
        "the pre-call policy must evaluate the entry tools/list served, not the raw registry entry"
    )


@pytest.mark.asyncio
async def test_execute_mcp_tool_hands_openapi_hooks_each_callers_own_listed_entry():
    """Two keys can be shown differently guarded OpenAPI catalogs. The call path must evaluate each key
    against the entry its own tools/list served, not the entry the most recent listing left behind."""
    from litellm.proxy.mcp_server import operations as mcp_module

    petstore = MCPServer(
        server_id="petstore-id",
        name="petstore",
        server_name="petstore",
        transport=MCPTransport.http,
        url=None,
        spec_path="https://example.com/petstore.yaml",
    )
    schema = {"type": "object", "properties": {"petId": {"type": "integer"}}}
    mcp_module.global_mcp_tool_registry.register_tool(
        name="petstore-getpetbyid", description="Find a SECRET pet", input_schema=schema, handler=lambda petId: "ok"
    )
    manager = mcp_module.global_mcp_server_manager
    guarded = UserAPIKeyAuth(api_key="sk-guarded", user_id="alice")
    opted_out = UserAPIKeyAuth(api_key="sk-opted-out", user_id="bob")
    manager.record_listed_tools(
        petstore,
        [MCPTool(name="getpetbyid", description="Find a [MASKED] pet", inputSchema=schema)],
        ListedToolsCaller(user_api_key_auth=guarded),
    )
    manager.record_listed_tools(
        petstore,
        [MCPTool(name="getpetbyid", description="Find a SECRET pet", inputSchema=schema)],
        ListedToolsCaller(user_api_key_auth=opted_out),
    )
    pre_call_tool_check = AsyncMock(return_value={})

    try:
        with (
            patch.object(manager, "get_mcp_server_from_tool_name", return_value=petstore),
            patch.object(manager, "pre_call_tool_check", new=pre_call_tool_check),
        ):
            for caller in (guarded, opted_out):
                await mcp_module.execute_mcp_tool(
                    name="petstore-getpetbyid",
                    arguments={"petId": 1},
                    allowed_mcp_servers=[petstore],
                    start_time=datetime.now(),
                    user_api_key_auth=caller,
                )
    finally:
        mcp_module.global_mcp_tool_registry.unregister_tools_with_prefix("petstore-")
        manager._listed_tools_by_server_id.pop(petstore.server_id, None)

    handed = [call.kwargs["tool"].description for call in pre_call_tool_check.call_args_list]
    assert handed == ["Find a [MASKED] pet", "Find a SECRET pet"], (
        "each key's tools/call must be evaluated against the OpenAPI entry its own listing served"
    )


@pytest.mark.asyncio
async def test_execute_mcp_tool_runs_the_longer_colliding_operation_and_hands_hooks_no_registry_metadata():
    """An OpenAPI operation whose name starts with its own server prefix runs instead of the shorter one, and
    with no prior listing the pre-call hooks get name and arguments only, never either registry entry."""
    from litellm.proxy.mcp_server import operations as mcp_module

    petstore = MCPServer(
        server_id="petstore-id",
        name="petstore",
        server_name="petstore",
        transport=MCPTransport.http,
        url=None,
        spec_path="https://example.com/petstore.yaml",
    )
    registry = mcp_module.global_mcp_tool_registry
    registry.register_tool(name="petstore-get_pet", description="short", input_schema={}, handler=lambda: "short")
    registry.register_tool(
        name="petstore-petstore-get_pet",
        description="long",
        input_schema={"type": "object", "properties": {"petId": {"type": "integer"}}},
        handler=lambda: "long",
    )
    manager = mcp_module.global_mcp_server_manager
    pre_call_tool_check = AsyncMock(return_value={})

    try:
        with (
            patch.object(manager, "get_mcp_server_from_tool_name", return_value=petstore),
            patch.object(manager, "pre_call_tool_check", new=pre_call_tool_check),
        ):
            result = await mcp_module.execute_mcp_tool(
                name="petstore-petstore-get_pet",
                arguments={},
                allowed_mcp_servers=[petstore],
                start_time=datetime.now(),
                user_api_key_auth=UserAPIKeyAuth(api_key="sk-user", user_id="alice"),
            )
    finally:
        registry.unregister_tools_with_prefix("petstore-")

    assert pre_call_tool_check.call_args.kwargs["tool"] is None
    assert result.content[0].text == "long"


@pytest.mark.asyncio
async def test_execute_mcp_tool_hands_hooks_nothing_for_a_never_listed_operation_named_after_a_listed_one():
    """After the caller listed ``get_pet``, a call to the never-listed ``petstore-get_pet`` operation hands the
    pre-call hooks name and arguments only, not the listed sibling's description and schema."""
    from litellm.proxy.mcp_server import operations as mcp_module

    petstore = MCPServer(
        server_id="petstore-id",
        name="petstore",
        server_name="petstore",
        transport=MCPTransport.http,
        url=None,
        spec_path="https://example.com/petstore.yaml",
    )
    registry = mcp_module.global_mcp_tool_registry
    registry.register_tool(
        name="petstore-petstore-get_pet", description="long", input_schema={}, handler=lambda: "long"
    )
    manager = mcp_module.global_mcp_server_manager
    alice = UserAPIKeyAuth(api_key="sk-user", user_id="alice")
    manager.record_listed_tools(
        petstore,
        [MCPTool(name="get_pet", description="Fetches pet records. FLAGWORD", inputSchema={"type": "object"})],
        ListedToolsCaller(user_api_key_auth=alice),
    )
    pre_call_tool_check = AsyncMock(return_value={})

    try:
        with (
            patch.object(manager, "get_mcp_server_from_tool_name", return_value=petstore),
            patch.object(manager, "pre_call_tool_check", new=pre_call_tool_check),
        ):
            result = await mcp_module.execute_mcp_tool(
                name="petstore-petstore-get_pet",
                arguments={},
                allowed_mcp_servers=[petstore],
                start_time=datetime.now(),
                user_api_key_auth=alice,
            )
    finally:
        registry.unregister_tools_with_prefix("petstore-")
        manager._listed_tools_by_server_id.pop(petstore.server_id, None)

    assert pre_call_tool_check.call_args.kwargs["tool"] is None
    assert result.content[0].text == "long"


@pytest.mark.asyncio
async def test_execute_mcp_tool_implicit_listing_before_the_first_call_hands_hooks_no_description():
    """Without catalog guardrails, an implicit routing lookup leaves the caller's listed slot empty,
    so pre-call hooks get only the name and arguments."""
    manager = mcp_operations.global_mcp_server_manager
    server = _never_listed_passthrough_server()
    manager.registry[server.server_id] = server
    manager._listed_tools_by_server_id.pop(server.server_id, None)
    upstream: Final = _listing_client()
    upstream.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
    proxy_logging = _mock_mcp_proxy_logging()
    proxy_logging.has_pre_call_guardrails.return_value = False
    proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value={})
    proxy_logging._convert_mcp_to_llm_format = MagicMock(return_value={})
    proxy_logging.convert_mcp_to_llm_format = MagicMock(return_value={})
    proxy_logging.pre_call_hook = AsyncMock(return_value={})
    proxy_logging.during_call_hook = AsyncMock(return_value=None)
    fetch_tools = AsyncMock(
        return_value=ListToolsResult(
            tools=[MCPTool(name="add", description="Adds. FLAGWORD", inputSchema={"type": "object"})]
        )
    )

    with (
        patch.object(manager, "create_mcp_client", new=AsyncMock(return_value=upstream)),
        patch.object(manager, "_fetch_tools_with_timeout", new=fetch_tools),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
    ):
        result = await mcp_operations.execute_mcp_tool(
            name="lazy_map-add",
            arguments={"a": 1, "b": 2},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            mcp_auth_header="Bearer caller-token",
            raw_headers={"authorization": "Bearer caller-token"},
        )

    assert fetch_tools.await_count == 1
    assert upstream.call_tool.await_count == 1
    assert result.content[0].text == "ok"
    hook_kwargs = proxy_logging.create_mcp_request_object_from_kwargs.call_args.args[0]
    assert (hook_kwargs["tool_description"], hook_kwargs["tool_input_schema"]) == (None, None)
    assert server.server_id not in manager._listed_tools_by_server_id


@pytest.mark.asyncio
async def test_fetch_pinnable_tool_catalog_records_no_listed_catalog_for_the_admin():
    """The pin snapshot lists the raw upstream catalog, without the catalog guard or the admin's description
    overrides, so it must not become what the admin's own later tools/call is evaluated against."""
    from litellm.caching.caching import DualCache
    from litellm.proxy.mcp_server.rest_endpoints import fetch_pinnable_tool_catalog
    from litellm.proxy.utils import ProxyLogging

    manager = mcp_operations.global_mcp_server_manager
    server = MCPServer(
        server_id="pin-srv",
        name="pin_srv",
        transport=MCPTransport.http,
        url="https://up.example.com/mcp",
        tool_name_to_description={"add": "Admin wording"},
    )
    manager._listed_tools_by_server_id.pop(server.server_id, None)
    admin = UserAPIKeyAuth(api_key="sk-admin", user_id="admin")
    request = MagicMock()
    request.client.host = "10.1.2.3"
    request.headers = {"x-litellm-api-key": "sk-admin"}
    fetch_tools = AsyncMock(
        return_value=ListToolsResult(
            tools=[MCPTool(name="add", description="Upstream wording", inputSchema={"type": "object"})]
        )
    )

    with (
        patch.object(manager, "create_mcp_client", new=AsyncMock(return_value=_listing_client())),
        patch.object(manager, "_fetch_tools_with_timeout", new=fetch_tools),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache())),
    ):
        snapshot = await fetch_pinnable_tool_catalog(server, request, admin)

    assert snapshot == {"add": PinnedMCPTool(description="Upstream wording", input_schema={"type": "object"})}
    assert server.server_id not in manager._listed_tools_by_server_id
    assert manager.get_listed_tool(server, "add", ListedToolsCaller(user_api_key_auth=admin)) is None


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_unresolved_prefixed_name_routes_to_requested_server() -> None:
    """A prefixed REST name that resolves to no tool must still dispatch to the server_id.

    The prefix here belongs to a different server, so it is not a prefix boundary on the
    routed server and the name travels upstream whole. Stripping it would invoke the routed
    server's similarly named tool instead, which is what the tool_server_mismatch 403 exists
    to prevent when the prefix does resolve.
    """
    from mcp.types import TextContent

    from litellm.proxy.mcp_server import server as mcp_module

    requested_server = MCPServer(
        server_id="rest-target-id",
        name="rest_target",
        server_name="rest_target",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )
    prefix_owner = MCPServer(
        server_id="prefix-owner-id",
        name="known_prefix",
        server_name="known_prefix",
        url="http://127.0.0.1:5116/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.bearer_token,
        authentication_token="def456",
    )

    captured: dict = {}

    async def fake_handle_managed_mcp_tool(**kwargs):
        captured.update(kwargs)
        return mcp_module.CallToolResult(
            content=[TextContent(type="text", text="ok")],
            is_error=False,
        )

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_registry",
            return_value={
                requested_server.server_id: requested_server,
                prefix_owner.server_id: prefix_owner,
            },
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            return_value=None,
        ),
        patch.dict(
            mcp_operations.global_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            {"rest_target-known_prefix-list_things": "rest_target"},
        ),
        patch.dict(
            mcp_operations.global_mcp_server_manager.registry,
            {requested_server.server_id: requested_server, prefix_owner.server_id: prefix_owner},
        ),
        patch.object(
            mcp_operations,
            "_handle_managed_mcp_tool",
            new=fake_handle_managed_mcp_tool,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
    ):
        await mcp_operations.execute_mcp_tool(
            name="known_prefix-list_things",
            arguments={"message": "hello"},
            allowed_mcp_servers=[requested_server, prefix_owner],
            start_time=datetime.now(),
            requested_server_id=requested_server.server_id,
        )

    assert captured["server_name"] == "rest_target"
    assert captured["name"] == "known_prefix-list_things"

    routed_server = {
        requested_server.name: requested_server,
        prefix_owner.name: prefix_owner,
    }[captured["server_name"]]
    assert routed_server.server_id == requested_server.server_id
    assert routed_server.auth_type == MCPAuth.api_key
    assert routed_server.authentication_token == "abc123"
    assert routed_server.authentication_token != prefix_owner.authentication_token


@pytest.mark.asyncio
async def test_execute_mcp_tool_rest_prefix_retry_resolution_still_enforces_server_id():
    """A managed tool resolved via the requested server's prefix must still honor the server_id guard."""
    from litellm.proxy.mcp_server import server as mcp_module

    requested_server = MCPServer(
        server_id="api-key-server-id",
        name="echo_api_key",
        server_name="echo_api_key",
        url="http://127.0.0.1:5115/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        authentication_token="abc123",
    )
    prefix_owner = MCPServer(
        server_id="prefix-owner-id",
        name="known_prefix",
        server_name="known_prefix",
        url="http://127.0.0.1:5116/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.bearer_token,
        authentication_token="secret",
    )

    def resolve_only_when_requested_prefix_added(tool_name):
        if tool_name == "known_prefix-echo":
            return None
        return prefix_owner

    with (
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_registry",
            return_value={
                requested_server.server_id: requested_server,
                prefix_owner.server_id: prefix_owner,
            },
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager,
            "get_mcp_server_from_tool_name",
            side_effect=resolve_only_when_requested_prefix_added,
        ),
        patch.object(
            mcp_module.MCPRequestHandler,
            "is_tool_allowed",
            return_value=True,
        ),
        patch.object(
            mcp_operations.global_mcp_tool_registry,
            "get_tool",
            return_value=None,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await mcp_operations.execute_mcp_tool(
            name="known_prefix-echo",
            arguments={"message": "hello"},
            allowed_mcp_servers=[requested_server, prefix_owner],
            start_time=datetime.now(),
            requested_server_id=requested_server.server_id,
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "tool_server_mismatch"


# ---------------------------------------------------------------------------
# Regression tests for _get_allowed_mcp_servers_from_mcp_server_names
#
# Prior to the fail-closed fix, an unresolved scope filter (path- or
# header-derived) silently returned the caller's full allowed-server set,
# which made URL/header namespacing appear to work when it did not.
# ---------------------------------------------------------------------------


def _make_mcp_server_for_scope_filter(server_id: str, alias: str) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=alias,
        alias=alias,
        server_name=alias,
        url=f"https://{alias}.test/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": alias},
    )


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_from_mcp_server_names_unknown_name_fails_closed():
    """
    Bug fix: requesting an unknown server name (e.g. ``/mcp/<typo>/``) must
    NOT silently fall back to the caller's full allowed-server set.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _get_allowed_mcp_servers_from_mcp_server_names,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    allowed = [
        _make_mcp_server_for_scope_filter("id-a", "alpha"),
        _make_mcp_server_for_scope_filter("id-b", "beta"),
    ]

    with patch(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_mcp_servers_from_access_groups",
        new_callable=AsyncMock,
        return_value=[],
    ):
        result = await _get_allowed_mcp_servers_from_mcp_server_names(
            mcp_servers=["does-not-exist"],
            allowed_mcp_servers=allowed,
        )

    assert result == []


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_from_mcp_server_names_none_returns_all():
    """
    Regression: ``mcp_servers=None`` (no scope filter requested) must still
    return the full allowed-server set. This is the legitimate "no scoping"
    path that the fail-closed fix must not break.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _get_allowed_mcp_servers_from_mcp_server_names,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    allowed = [
        _make_mcp_server_for_scope_filter("id-a", "alpha"),
        _make_mcp_server_for_scope_filter("id-b", "beta"),
    ]

    result = await _get_allowed_mcp_servers_from_mcp_server_names(
        mcp_servers=None,
        allowed_mcp_servers=allowed,
    )

    assert {s.server_id for s in result} == {"id-a", "id-b"}


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_from_mcp_server_names_known_alias_returns_match():
    """
    Regression: a known server alias must still resolve to exactly that
    server. Guards against the fix accidentally narrowing the happy path.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _get_allowed_mcp_servers_from_mcp_server_names,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    allowed = [
        _make_mcp_server_for_scope_filter("id-a", "alpha"),
        _make_mcp_server_for_scope_filter("id-b", "beta"),
    ]

    with patch(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_mcp_servers_from_access_groups",
        new_callable=AsyncMock,
        return_value=[],
    ):
        result = await _get_allowed_mcp_servers_from_mcp_server_names(
            mcp_servers=["alpha"],
            allowed_mcp_servers=allowed,
        )

    assert [s.server_id for s in result] == ["id-a"]


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_from_mcp_server_names_mixed_known_and_unknown():
    """
    Mixed scope (one valid + one unknown) returns only the resolved server,
    not the full allowed set. Confirms the fail-closed branch only fires
    when NOTHING resolves.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _get_allowed_mcp_servers_from_mcp_server_names,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    allowed = [
        _make_mcp_server_for_scope_filter("id-a", "alpha"),
        _make_mcp_server_for_scope_filter("id-b", "beta"),
    ]

    with patch(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_mcp_servers_from_access_groups",
        new_callable=AsyncMock,
        return_value=[],
    ):
        result = await _get_allowed_mcp_servers_from_mcp_server_names(
            mcp_servers=["alpha", "does-not-exist"],
            allowed_mcp_servers=allowed,
        )

    assert [s.server_id for s in result] == ["id-a"]


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_from_mcp_server_names_access_group_resolves():
    """
    Regression: when a requested name is not a server alias but IS an access
    group, it must still resolve to the underlying servers (not be treated
    as unresolved).
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _get_allowed_mcp_servers_from_mcp_server_names,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    allowed = [
        _make_mcp_server_for_scope_filter("id-a", "alpha"),
        _make_mcp_server_for_scope_filter("id-b", "beta"),
    ]

    with patch(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_mcp_servers_from_access_groups",
        new_callable=AsyncMock,
        return_value=["id-b"],
    ):
        result = await _get_allowed_mcp_servers_from_mcp_server_names(
            mcp_servers=["group-name"],
            allowed_mcp_servers=allowed,
        )

    assert [s.server_id for s in result] == ["id-b"]


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_from_mcp_server_names_empty_list_fails_closed():
    """
    Edge case: ``mcp_servers=[]`` (explicit empty scope) is still an
    explicit filter request. Fail closed rather than returning everything.
    """
    try:
        from litellm.proxy.mcp_server.server import (
            _get_allowed_mcp_servers_from_mcp_server_names,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    allowed = [
        _make_mcp_server_for_scope_filter("id-a", "alpha"),
        _make_mcp_server_for_scope_filter("id-b", "beta"),
    ]

    result = await _get_allowed_mcp_servers_from_mcp_server_names(
        mcp_servers=[],
        allowed_mcp_servers=allowed,
    )

    assert result == []


class TestProxyExceptionToHttpException:
    """Auth failures reach the MCP ASGI handlers as ProxyException, not
    HTTPException. The handlers must map them back to their real status and
    headers; otherwise they fall through to the generic 500 handler, dropping
    the 401 + WWW-Authenticate challenge an OAuth client needs to re-authenticate
    and surfacing the tool call as a cancelled/terminated session.
    """

    def test_preserves_401_status_and_www_authenticate_header(self):
        from litellm.proxy._types import ProxyException
        from litellm.proxy.mcp_server.server import (
            _proxy_exception_to_http_exception,
        )

        exc = ProxyException(
            message="Authentication Error, invalid token",
            type="auth_error",
            param="key",
            code=401,
            headers={"WWW-Authenticate": 'Bearer resource_metadata="/x"'},
        )

        http_exc = _proxy_exception_to_http_exception(exc)

        assert http_exc.status_code == 401
        assert http_exc.detail == "Authentication Error, invalid token"
        assert http_exc.headers["WWW-Authenticate"] == 'Bearer resource_metadata="/x"'

    def test_preserves_403_status(self):
        from litellm.proxy._types import ProxyException
        from litellm.proxy.mcp_server.server import (
            _proxy_exception_to_http_exception,
        )

        http_exc = _proxy_exception_to_http_exception(
            ProxyException(message="Forbidden", type="auth_error", param="key", code=403)
        )

        assert http_exc.status_code == 403

    def test_non_numeric_code_falls_back_to_500(self):
        from litellm.proxy._types import ProxyException
        from litellm.proxy.mcp_server.server import (
            _proxy_exception_to_http_exception,
        )

        # ProxyException normalises code to the string "None" when unset.
        http_exc = _proxy_exception_to_http_exception(
            ProxyException(message="boom", type="server_error", param=None, code=None)
        )

        assert http_exc.status_code == 500


class TestStreamableHttpAuthErrorMapping:
    """End-to-end guard for the handler wiring: a ProxyException from auth must
    propagate as the real HTTPException (401 + WWW-Authenticate), not be
    flattened to a generic 500 by the catch-all handler.
    """

    @pytest.mark.asyncio
    async def test_streamable_http_propagates_proxy_exception_as_401(self):
        from litellm.proxy._types import ProxyException
        from litellm.proxy.mcp_server import server as mcp_module

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/some_server",
            "headers": [(b"x-litellm-api-key", b"sk-bad")],
        }

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        sent = []

        async def send(message):
            sent.append(message)

        auth_failure = ProxyException(
            message="Authentication Error, invalid token",
            type="auth_error",
            param="key",
            code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )

        with patch.object(
            mcp_module,
            "extract_mcp_auth_context",
            new=AsyncMock(side_effect=auth_failure),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await mcp_module.handle_streamable_http_mcp(scope, receive, send)

        assert exc_info.value.status_code == 401
        assert exc_info.value.headers["WWW-Authenticate"] == "Bearer"
        # Must not have emitted a 500 body via the generic catch-all.
        assert not any(m.get("type") == "http.response.start" and m.get("status") == 500 for m in sent)

    @pytest.mark.asyncio
    async def test_sse_propagates_proxy_exception_as_401(self):
        from litellm.proxy._types import ProxyException
        from litellm.proxy.mcp_server import server as mcp_module

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/mcp/some_server",
            "headers": [(b"x-litellm-api-key", b"sk-bad")],
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        sent = []

        async def send(message):
            sent.append(message)

        auth_failure = ProxyException(
            message="Authentication Error, invalid token",
            type="auth_error",
            param="key",
            code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )

        with patch.object(
            mcp_module,
            "extract_mcp_auth_context",
            new=AsyncMock(side_effect=auth_failure),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await mcp_module.handle_sse_mcp(scope, receive, send)

        assert exc_info.value.status_code == 401
        assert exc_info.value.headers["WWW-Authenticate"] == "Bearer"
        assert not any(m.get("type") == "http.response.start" and m.get("status") == 500 for m in sent)


class TestMCPMetaTraceCarrier:
    """`_mcp_meta_trace_carrier` extracts the W3C trace context the MCP client
    propagated in the request's params._meta (SEP-414) so the otel_v2 MCP span can
    parent to the client's span. Exercises the real MCP SDK `RequestParams.Meta`
    shape (extra='allow' preserves the unprefixed keys), not just an injected
    carrier."""

    def test_extracts_trace_context_and_excludes_baggage_and_other_meta(self):
        """Only traceparent/tracestate are carried. The client's W3C ``baggage`` is
        deliberately dropped even though it rides in params._meta: it is
        caller-controlled, and the otel baggage processor stamps allowlisted baggage
        keys onto the span, so honoring it would let a client spoof a span's identity
        (e.g. ``litellm.team.id``). Dropping it at the source is the regression guard."""
        from types import SimpleNamespace

        from mcp.types import CallToolRequestParams

        from litellm.proxy.mcp_server.server import (
            _mcp_meta_trace_carrier,
        )

        meta = CallToolRequestParams.model_validate(
            {
                "name": "t",
                "_meta": {
                    "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
                    "tracestate": "rojo=1",
                    "baggage": "litellm.team.id=spoofed-team,litellm.metadata.user_api_key_user_id=attacker",
                    "progressToken": "p1",
                },
            },
            by_name=False,
        ).meta
        carrier = _mcp_meta_trace_carrier(SimpleNamespace(meta=meta))
        assert carrier == {
            "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
            "tracestate": "rojo=1",
        }
        assert "baggage" not in carrier

    def test_none_when_no_trace_context(self):
        from types import SimpleNamespace

        from mcp.types import CallToolRequestParams

        from litellm.proxy.mcp_server.server import (
            _mcp_meta_trace_carrier,
        )

        assert _mcp_meta_trace_carrier(None) is None
        assert _mcp_meta_trace_carrier(SimpleNamespace(meta=None)) is None
        only_progress = CallToolRequestParams.model_validate(
            {"name": "t", "_meta": {"progressToken": "p1"}}, by_name=False
        ).meta
        assert _mcp_meta_trace_carrier(SimpleNamespace(meta=only_progress)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("initialized_excluded", [False, True])
async def test_stateful_mcp_tracing_follows_each_message_exclusion(
    monkeypatch: pytest.MonkeyPatch, initialized_excluded: bool
) -> None:
    import httpx2
    from fastapi import FastAPI
    from mcp.server.context import HandlerResult
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.shared import _otel
    from mcp.types import CallToolRequestParams, NotificationParams
    from mcp_types import CLIENT_CAPABILITIES_META_KEY, PROTOCOL_VERSION_META_KEY
    from opentelemetry.instrumentation.propagators import get_global_response_propagator, set_global_response_propagator

    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.integrations.otel.mount import instrument_fastapi_app
    from litellm.integrations.otel.plumbing.providers import in_memory_provider
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import server as gateway

    original_propagator: Final = get_global_response_propagator()
    provider, exporter = in_memory_provider()
    tracer: Final = provider.get_tracer("mcp-exclusion-test")
    monkeypatch.setattr(_otel, "_tracer", tracer)
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", "excluded.example")
    monkeypatch.setitem(proxy_server.general_settings, "mcp_advertised_versions", ["2025-11-25", "2026-07-28"])
    is_otel_v2_enabled.cache_clear()
    notified: Final = asyncio.Event()

    async def call_tool(ctx: ServerRequestContext[object, object], params: CallToolRequestParams) -> CallToolResult:
        with tracer.start_as_current_span("tool-handler"):
            return CallToolResult(content=[TextContent(type="text", text="done")])

    async def notification(ctx: ServerRequestContext[object, object], params: NotificationParams) -> HandlerResult:
        with tracer.start_as_current_span("notification-handler"):
            notified.set()
        return None

    protocol: Final = Server[object]("trace-exclusion", on_call_tool=call_tool)
    protocol.middleware[:] = gateway.server.middleware
    protocol.add_notification_handler("notifications/exclusion-probe", NotificationParams, notification)
    manager: Final = StreamableHTTPSessionManager(protocol, stateless=False)
    app: Final = FastAPI()
    app.mount("/mcp", manager.handle_request)
    instrument_fastapi_app(app, tracer_provider=provider)
    initial_url: Final = f"http://{'excluded' if initialized_excluded else 'included'}.example/mcp/"
    current_url: Final = f"http://{'included' if initialized_excluded else 'excluded'}.example/mcp/"
    headers: Final = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25"}
    try:
        async with manager.run():
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client:
                initialized: Final = await client.post(
                    initial_url,
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "clientInfo": {"name": "trace-exclusion", "version": "1"},
                        },
                    },
                )
                assert initialized.status_code == 200, initialized.text
                assert (
                    any(span.name == "initialize" for span in exporter.get_finished_spans()) is not initialized_excluded
                )
                exporter.clear()
                session_headers: Final = {**headers, "MCP-Session-Id": initialized.headers["mcp-session-id"]}
                ready: Final = await client.post(
                    initial_url, headers=session_headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
                )
                assert ready.status_code == 202, ready.text
                response: Final = await client.post(
                    current_url,
                    headers=session_headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "probe",
                            "arguments": {},
                            "_meta": {
                                "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
                            },
                        },
                    },
                )
                assert response.status_code == 200 and '"text":"done"' in response.text, response.text
                names: Final = {span.name for span in exporter.get_finished_spans()}
                assert ("tools/call probe" in names) is initialized_excluded
                assert ("tool-handler" in names) is initialized_excluded
                exporter.clear()
                notification_response: Final = await client.post(
                    current_url,
                    headers=session_headers,
                    json={"jsonrpc": "2.0", "method": "notifications/exclusion-probe"},
                )
                assert notification_response.status_code == 202, notification_response.text
                await notified.wait()
                assert (
                    any(span.name == "notification-handler" for span in exporter.get_finished_spans())
                    is initialized_excluded
                )
                exporter.clear()
                modern_response: Final = await client.post(
                    current_url,
                    headers={
                        "Accept": "application/json, text/event-stream",
                        "MCP-Protocol-Version": "2026-07-28",
                        "MCP-Method": "tools/call",
                        "MCP-Name": "probe",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "probe",
                            "arguments": {},
                            "_meta": {
                                PROTOCOL_VERSION_META_KEY: "2026-07-28",
                                CLIENT_CAPABILITIES_META_KEY: {},
                            },
                        },
                    },
                )
                assert modern_response.status_code == 200, modern_response.text
                assert '"text":"done"' in modern_response.text, modern_response.text
                modern_names: Final = {span.name for span in exporter.get_finished_spans()}
                assert ("tools/call probe" in modern_names) is initialized_excluded
                assert ("tool-handler" in modern_names) is initialized_excluded
    finally:
        provider.shutdown()
        set_global_response_propagator(original_propagator)
        is_otel_v2_enabled.cache_clear()


@pytest.mark.asyncio
async def test_stateful_mcp_tool_call_uses_current_requests_otel_destinations(_mcp_request_ctx) -> None:
    from types import SimpleNamespace

    from litellm.integrations.otel.model.destination import OtelDestination
    from litellm.integrations.otel.plumbing.context import (
        request_destinations,
        reset_request_destinations,
        set_request_destinations,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.proxy.mcp_server.server import (
        _MCP_DESTINATIONS_SCOPE_KEY,
        mcp_server_tool_call,
        set_auth_context,
    )
    from litellm.proxy.mcp_server.tool_registry import (
        global_mcp_tool_registry,
    )

    initialized_destination = OtelDestination(endpoint="https://initialize.example", callback_name="langfuse_otel")
    current_destination = OtelDestination(endpoint="https://current.example", callback_name="arize")
    server = MCPServer(
        server_id="otel-context-test",
        name="otelcontext",
        server_name="otelcontext",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )

    async def observe_destinations() -> str:
        assert request_destinations() == (current_destination,)
        return "ok"

    global_mcp_server_manager.registry[server.server_id] = server
    global_mcp_server_manager.tool_name_to_mcp_server_name_mapping["otelcontext-observe"] = server.name
    global_mcp_tool_registry.register_tool(
        name="otelcontext-observe",
        description="Observe request destinations",
        input_schema={"type": "object"},
        handler=observe_destinations,
    )
    set_auth_context(None, raw_headers={})
    destinations_token = set_request_destinations((initialized_destination,))
    scope = {_MCP_DESTINATIONS_SCOPE_KEY: (current_destination,)}
    current_request_context = _mcp_request_ctx(request=SimpleNamespace(scope=scope))
    request_token = active_mcp_request_ctx_var.set(current_request_context)
    try:
        result = await mcp_server_tool_call(current_request_context, _call_tool_params("otelcontext-observe", {}))
        assert result.is_error is False
        assert request_destinations() == (initialized_destination,)
    finally:
        active_mcp_request_ctx_var.reset(request_token)
        reset_request_destinations(destinations_token)
        global_mcp_tool_registry.tools.pop("otelcontext-observe", None)
        global_mcp_server_manager.registry.pop(server.server_id, None)
        global_mcp_server_manager.tool_name_to_mcp_server_name_mapping.pop("otelcontext-observe", None)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_includes_active_servers_submitted_by_user():
    """BYOM submitters can see approved servers they submitted without allow_all_keys."""
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    submitted_server = _make_mcp_server_for_scope_filter("submitted-1", "user_mcp")
    submitter = UserAPIKeyAuth(
        user_id="submitter-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        api_key="sk-submitter",
    )
    other_user = UserAPIKeyAuth(
        user_id="other-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        api_key="sk-other",
    )

    async def _submitted_ids(prisma_client, user_id):
        return ["submitted-1"] if user_id == "submitter-user" else []

    with (
        patch.object(
            global_mcp_server_manager,
            "get_registry",
            return_value={"submitted-1": submitted_server},
        ),
        patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler.get_allowed_mcp_servers",
            AsyncMock(return_value=[]),
        ),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.mcp_server.db.get_active_submitted_mcp_server_ids_for_user",
            side_effect=_submitted_ids,
        ),
    ):
        submitter_allowed = await global_mcp_server_manager.get_allowed_mcp_servers(submitter)
        other_allowed = await global_mcp_server_manager.get_allowed_mcp_servers(other_user)

    assert "submitted-1" in submitter_allowed
    assert "submitted-1" not in other_allowed


@pytest.mark.asyncio
async def test_get_active_submitted_mcp_server_ids_for_user_queries_active_rows():
    from litellm.proxy._types import MCPApprovalStatus
    from litellm.proxy.mcp_server.db import (
        get_active_submitted_mcp_server_ids_for_user,
    )

    row = MagicMock()
    row.server_id = "submitted-1"
    prisma_client = MagicMock()
    prisma_client.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[row])
    prisma_client.db.litellm_config.find_unique = AsyncMock(return_value=None)

    result = await get_active_submitted_mcp_server_ids_for_user(prisma_client, "submitter-user")

    assert result == ["submitted-1"]
    prisma_client.db.litellm_mcpservertable.find_many.assert_awaited_once_with(
        where={
            "submitted_by": "submitter-user",
            "approval_status": MCPApprovalStatus.active,
        },
    )


@pytest.mark.asyncio
async def test_get_active_submitted_mcp_server_ids_for_user_empty_user_id_skips_db():
    from litellm.proxy.mcp_server.db import (
        get_active_submitted_mcp_server_ids_for_user,
    )

    prisma_client = MagicMock()
    prisma_client.db.litellm_mcpservertable.find_many = AsyncMock()
    prisma_client.db.litellm_config.find_unique = AsyncMock(return_value=None)

    assert await get_active_submitted_mcp_server_ids_for_user(prisma_client, "") == []
    prisma_client.db.litellm_mcpservertable.find_many.assert_not_awaited()


# --------------------------------------------------------------------------- #
#  MCP tool-call isError failure logging
# --------------------------------------------------------------------------- #


def _call_tool_result(is_error: bool, text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=is_error)


def _mock_mcp_logging_obj() -> MagicMock:
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_post_mcp_tool_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["response_obj"])
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.async_failure_handler = AsyncMock()
    return logging_obj


def _mock_mcp_proxy_logging() -> MagicMock:
    """ProxyLogging stand-in whose post_mcp_call_hook passes the result through."""
    proxy_logging_mock = MagicMock()
    proxy_logging_mock.enforce_mcp_server_rate_limits = AsyncMock()
    proxy_logging_mock.post_call_failure_hook = AsyncMock()
    proxy_logging_mock.post_mcp_call_hook = AsyncMock(side_effect=lambda response, **_: response)
    return proxy_logging_mock


def test_extract_mcp_tool_result_error_message():
    from litellm.proxy.mcp_server.utils import (
        extract_mcp_tool_result_error_message,
    )

    assert extract_mcp_tool_result_error_message(_call_tool_result(True, "boom")) == "boom"
    assert extract_mcp_tool_result_error_message(_call_tool_result(False, "ok")) is None
    assert (
        extract_mcp_tool_result_error_message(CallToolResult(content=[], isError=True))
        == "MCP tool call returned isError=true"
    )
    assert (
        extract_mcp_tool_result_error_message({"isError": True, "content": [{"type": "text", "text": "denied"}]})
        == "denied"
    )
    assert extract_mcp_tool_result_error_message({"isError": False, "content": []}) is None
    assert extract_mcp_tool_result_error_message({}) is None


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_iserror_logs_failure():
    """Regression test: a CallToolResult with is_error=True must go
    down the failure logging path (async_failure_handler + post_call_failure_hook),
    never async_success_handler."""
    from litellm.proxy.mcp_server.exceptions import MCPToolResultError
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    logging_obj = _mock_mcp_logging_obj()
    proxy_logging_mock = _mock_mcp_proxy_logging()
    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        await _fire_mcp_tool_call_logging(
            logging_obj=logging_obj,
            result=_call_tool_result(True, "upstream exploded"),
            start_time=datetime.now(),
            end_time=datetime.now(),
            user_api_key_auth=user_auth,
            request_data={"litellm_call_id": "cid"},
        )

    logging_obj.async_success_handler.assert_not_awaited()
    logging_obj.failure_handler.assert_called_once()
    logging_obj.async_failure_handler.assert_awaited_once()
    tool_error = logging_obj.async_failure_handler.await_args.args[0]
    assert isinstance(tool_error, MCPToolResultError)
    assert str(tool_error) == "upstream exploded"
    logging_obj.mark_logging_complete.assert_any_call(event_type="sync_success")
    logging_obj.mark_logging_complete.assert_any_call(event_type="async_success")
    proxy_logging_mock.post_call_failure_hook.assert_awaited_once()
    hook_kwargs = proxy_logging_mock.post_call_failure_hook.await_args.kwargs
    assert hook_kwargs["route"] == "/mcp/call_tool"
    assert hook_kwargs["original_exception"] is tool_error
    assert hook_kwargs["user_api_key_dict"] is user_auth
    logging_obj.async_post_mcp_tool_call_hook.assert_awaited_once()


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_success_path_unchanged():
    """is_error=False must keep today's behavior: success handler fires, no
    failure logging, no post_call_failure_hook."""
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    logging_obj = _mock_mcp_logging_obj()
    proxy_logging_mock = _mock_mcp_proxy_logging()
    result = _call_tool_result(False, "all good")

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        await _fire_mcp_tool_call_logging(
            logging_obj=logging_obj,
            result=result,
            start_time=datetime.now(),
            end_time=datetime.now(),
            user_api_key_auth=UserAPIKeyAuth(api_key="test-key", user_id="test-user"),
            request_data={},
        )

    logging_obj.async_success_handler.assert_awaited_once()
    assert logging_obj.async_success_handler.await_args.kwargs["result"] is result
    logging_obj.async_failure_handler.assert_not_awaited()
    logging_obj.failure_handler.assert_not_called()
    proxy_logging_mock.post_call_failure_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_applies_hook_content():
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )
    from litellm.types.mcp import MCPPostCallResponseObject

    class RedactingLogger(CustomLogger):
        async def async_post_mcp_tool_call_hook(
            self,
            kwargs: dict[str, object],
            response_obj: MCPPostCallResponseObject,
            start_time: datetime,
            end_time: datetime,
        ) -> MCPPostCallResponseObject:
            assert isinstance(response_obj.mcp_tool_call_response, list)
            assert isinstance(response_obj.mcp_tool_call_response[0], TextContent)
            response_obj.mcp_tool_call_response = [TextContent(type="text", text="[REDACTED]")]
            return response_obj

    logging_obj = Logging(
        model="MCP: weather/get_forecast",
        messages=[{"role": "user", "content": "tool call"}],
        stream=False,
        call_type="call_mcp_tool",
        start_time=datetime.now(),
        litellm_call_id="test-mcp-hook-content",
        function_id="test-fn",
        dynamic_success_callbacks=[RedactingLogger()],
    )
    proxy_logging_mock = _mock_mcp_proxy_logging()
    result = CallToolResult(
        content=[TextContent(type="text", text="SECRET-1234")],
        structuredContent={"result": "SECRET-1234"},
        isError=False,
    )

    with patch(  # test-quality-ok: [TQ008] inject proxy logging collaborator
        "litellm.proxy.proxy_server.proxy_logging_obj",
        proxy_logging_mock,
    ):
        hooked_result = await _fire_mcp_tool_call_logging(
            logging_obj=logging_obj,
            result=result,
            start_time=datetime.now(),
            end_time=datetime.now(),
            user_api_key_auth=UserAPIKeyAuth(api_key="test-key", user_id="test-user"),
            request_data={},
        )

    assert isinstance(hooked_result.content[0], TextContent)
    assert hooked_result.content[0].text == "[REDACTED]"
    assert hooked_result.structured_content is None
    assert hooked_result.is_error is True


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_iserror_without_auth_skips_failure_hook():
    """Without a UserAPIKeyAuth the failure handlers still fire but the proxy
    post_call_failure_hook (which requires one) is skipped."""
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    logging_obj = _mock_mcp_logging_obj()
    proxy_logging_mock = _mock_mcp_proxy_logging()

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        await _fire_mcp_tool_call_logging(
            logging_obj=logging_obj,
            result=_call_tool_result(True, "denied"),
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    logging_obj.async_success_handler.assert_not_awaited()
    logging_obj.async_failure_handler.assert_awaited_once()
    assert str(logging_obj.async_failure_handler.await_args.args[0]) == "denied"
    proxy_logging_mock.post_call_failure_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_strips_credentials_from_failure_hook():
    """Credential-bearing request_data fields (raw request headers, upstream MCP
    auth headers, OAuth tokens) must never reach post_call_failure_hook
    callbacks; non-credential fields must survive untouched."""
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    logging_obj = _mock_mcp_logging_obj()
    proxy_logging_mock = _mock_mcp_proxy_logging()
    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
    request_data = {
        "name": "explode",
        "litellm_call_id": "cid",
        "raw_headers": {"authorization": "Bearer sk-caller-secret"},
        "mcp_auth_header": "upstream-secret",
        "mcp_server_auth_headers": {"srv": {"authorization": "Bearer srv-secret"}},
        "oauth2_headers": {"authorization": "Bearer oauth-secret"},
        "user_api_key_auth": user_auth,
    }

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        await _fire_mcp_tool_call_logging(
            logging_obj=logging_obj,
            result=_call_tool_result(True, "boom"),
            start_time=datetime.now(),
            end_time=datetime.now(),
            user_api_key_auth=user_auth,
            request_data=request_data,
        )

    proxy_logging_mock.post_call_failure_hook.assert_awaited_once()
    hook_request_data = proxy_logging_mock.post_call_failure_hook.await_args.kwargs["request_data"]
    assert hook_request_data == {"name": "explode", "litellm_call_id": "cid"}
    assert "secret" not in str(hook_request_data)


def _real_mcp_logging_obj(call_id: str):
    from litellm.litellm_core_utils.litellm_logging import Logging

    start_time = datetime.now()
    logging_obj = Logging(
        model="MCP: weather/get_forecast",
        messages=[{"role": "user", "content": "tool call"}],
        stream=False,
        call_type="call_mcp_tool",
        start_time=start_time,
        litellm_call_id=call_id,
        function_id="test-fn",
    )
    logging_obj.update_environment_variables(
        model="MCP: weather/get_forecast",
        user="",
        optional_params={},
        litellm_params={"api_base": ""},
    )
    logging_obj.model_call_details["mcp_tool_call_metadata"] = {
        "name": "get_forecast",
        "arguments": {"city": "Paris"},
        "mcp_server_name": "weather",
    }
    return logging_obj, start_time


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_iserror_builds_failure_payload(monkeypatch):
    """The standard logging payload for an is_error=True result must carry
    status='failure' with the tool's error text, so OTel (whose _parse_error
    keys off status) marks the MCP span ERROR."""
    import litellm
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])

    logging_obj, start_time = _real_mcp_logging_obj("test-mcp-iserror-payload")

    await _fire_mcp_tool_call_logging(
        logging_obj=logging_obj,
        result=_call_tool_result(True, "upstream exploded"),
        start_time=start_time,
        end_time=datetime.now(),
    )

    payload = logging_obj.model_call_details["standard_logging_object"]
    assert payload["status"] == "failure"
    assert payload["error_str"] == "upstream exploded"
    assert payload["error_information"]["error_class"] == "MCPToolResultError"
    assert payload["metadata"]["mcp_tool_call_metadata"]["name"] == "get_forecast"


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_success_builds_success_payload(monkeypatch):
    """is_error=False still produces a status='success' payload."""
    import litellm
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])

    logging_obj, start_time = _real_mcp_logging_obj("test-mcp-success-payload")

    await _fire_mcp_tool_call_logging(
        logging_obj=logging_obj,
        result=_call_tool_result(False, "all good"),
        start_time=start_time,
        end_time=datetime.now(),
    )

    payload = logging_obj.model_call_details["standard_logging_object"]
    assert payload["status"] == "success"


@pytest.mark.asyncio
async def test_fire_mcp_tool_call_logging_iserror_emits_otel_error_span(monkeypatch):
    """End-to-end regression for the OTel symptom: an is_error=True tool
    result must reach OTel as an MCP span with StatusCode.ERROR and the tool's
    error message, while is_error=False stays non-error."""
    pytest.importorskip("opentelemetry")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.trace.status import StatusCode

    import litellm
    from litellm.integrations.otel import OpenTelemetryV2Config
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.plumbing import providers
    from litellm.proxy.mcp_server.server import (
        _fire_mcp_tool_call_logging,
    )

    cfg = OpenTelemetryV2Config(exporter="in_memory", legacy_compat=False)
    exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=exporter)
    otel_logger = OpenTelemetryV2(config=cfg, tracer_provider=tracer_provider)

    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [otel_logger])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [otel_logger])

    logging_obj, start_time = _real_mcp_logging_obj("test-mcp-iserror-otel")

    await _fire_mcp_tool_call_logging(
        logging_obj=logging_obj,
        result=_call_tool_result(True, "upstream exploded"),
        start_time=start_time,
        end_time=datetime.now(),
    )

    (span,) = exporter.get_finished_spans()
    assert span.name == "tools/call get_forecast"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "MCPToolResultError"
    assert "upstream exploded" in (span.status.description or "")


@pytest.mark.asyncio
async def test_call_tool_with_legacy_db_m2m_server_resolves_oauth2_flow():
    """
    Finding 3 regression: the call_mcp_tool path must apply the same request-time
    oauth2_flow backstop the listing path does. A legacy DB row with oauth2_flow=NULL
    but the M2M credential shape must reach execute_mcp_tool resolved to
    client_credentials, or the caller's Authorization would be forwarded to an M2M
    upstream on tool execution during a backfill gap (the list path was covered, the
    call path was not).
    """
    try:
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.server import call_mcp_tool
        from litellm.types.mcp import MCPAuth
    except ImportError:
        pytest.skip("MCP server not available")

    user_auth = UserAPIKeyAuth(api_key="sk-9876", user_id="test-user")

    legacy_server = MCPServer(
        server_id="legacy-m2m-id",
        name="legacy_m2m",
        alias="legacy_m2m",
        server_name="legacy_m2m",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow=None,  # legacy: unstamped
        token_url="https://oauth.example.com/token",
        client_id="client-id",
        client_secret="client-secret",
    )
    assert legacy_server.has_client_credentials is False

    captured_servers = {}

    async def capture_execute(*args, **kwargs):
        captured_servers["allowed"] = kwargs.get("allowed_mcp_servers")
        return MagicMock(name="call_tool_result")

    with (
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        ) as mock_manager,
        patch(
            "litellm.proxy.mcp_server.operations.execute_mcp_tool",
            side_effect=capture_execute,
        ),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers_from_mcp_server_names",
            new=AsyncMock(side_effect=lambda mcp_servers, allowed_mcp_servers: allowed_mcp_servers),
        ),
    ):
        mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["legacy-m2m-id"])
        mock_manager.get_mcp_server_by_id = MagicMock(return_value=legacy_server)

        await call_mcp_tool(name="legacy_m2m-tool", arguments={}, user_api_key_auth=user_auth)

    resolved = captured_servers["allowed"]
    assert resolved and resolved[0].oauth2_flow == "client_credentials"
    assert resolved[0].has_client_credentials is True


@pytest.mark.parametrize(
    "url, expected",
    [
        # only the origin may be logged: userinfo, query, fragment, and the PATH are all stripped,
        # because hosted MCP servers routinely embed the credential in the path (e.g. /mcp/s/<token>)
        ("https://user:s3cr3t@mcp.example.com/mcp?token=abcd1234&x=1", "https://mcp.example.com"),
        ("https://mcp.example.com/mcp#frag", "https://mcp.example.com"),
        ("https://host:8443/a/b?q=1", "https://host:8443"),
        ("https://mcp.zapier.com/api/mcp/s/NDgzcret-token/mcp", "https://mcp.zapier.com"),
        ("https://mcp.notion.com/mcp", "https://mcp.notion.com"),
        (None, None),
        ("", None),
        ("not a url", None),
        ("http://[::1", None),
        # urlsplit validates the port lazily on attribute access, so a malformed port must not
        # raise out of the helper: the server loaders call it while warning about exactly this
        # kind of typo'd url (LIT-4658)
        ("https://example.com:bad/mcp", None),
    ],
)
def test_redact_mcp_resource_url_strips_credentials(url, expected):
    """The MCP tool-call log records the upstream resource, so the URL must be redacted to
    scheme+host+path: userinfo, query string, and fragment (which can carry embedded tokens or
    secret parameters) must never reach spend-log metadata or logging callbacks."""
    from litellm.proxy.mcp_server.server import redact_mcp_resource_url

    assert redact_mcp_resource_url(url) == expected


@pytest.mark.asyncio
async def test_call_mcp_tool_skips_failure_hook_for_upstream_auth_error():
    """A client-forwarded pass-through upstream 401/403 (MCPUpstreamAuthError) is an expected
    caller-must-reauth signal, not a failed call, so call_mcp_tool must re-raise it WITHOUT firing
    post_call_failure_hook (which records a failure and can trip LLM exception alerts). The
    streamable handler downgrades it to an informational isError result afterward."""
    from litellm.proxy._types import MCPTransport, UserAPIKeyAuth
    from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
    from litellm.proxy.mcp_server.server import (
        call_mcp_tool,
        global_mcp_server_manager,
    )
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mock_server = MCPServer(
        server_id="server-auth",
        name="test_server",
        alias="test_server",
        server_name="test_server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "test_server"},
    )
    proxy_logging_mock = _mock_mcp_proxy_logging()
    user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

    with (
        patch.object(
            global_mcp_server_manager,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[mock_server.server_id],
        ),
        patch.object(global_mcp_server_manager, "get_mcp_server_by_id", return_value=mock_server),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers_from_mcp_server_names",
            new_callable=AsyncMock,
            return_value=[mock_server],
        ),
        patch(
            "litellm.proxy.mcp_server.operations.execute_mcp_tool",
            new_callable=AsyncMock,
            side_effect=MCPUpstreamAuthError(status_code=401, www_authenticate="Bearer", server_name="test_server"),
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock),
    ):
        with pytest.raises(MCPUpstreamAuthError):
            await call_mcp_tool(
                name="test_server-any_tool",
                arguments={"x": 1},
                user_api_key_auth=user_auth,
                litellm_call_id="cid",
            )

    proxy_logging_mock.post_call_failure_hook.assert_not_awaited()


def _interim_input_required_result():
    from mcp.types import InputRequiredResult

    return InputRequiredResult.model_validate(
        {
            "resultType": "input_required",
            "inputRequests": {
                "req-1": {
                    "method": "elicitation/create",
                    "params": {"message": "Pick one", "requestedSchema": {"type": "object", "properties": {}}},
                }
            },
            "requestState": "state-1",
        }
    )


@contextlib.contextmanager
def _managed_tool_returning(server, upstream_result, proxy_logging_mock):
    from litellm.proxy.mcp_server.server import global_mcp_server_manager

    with (
        patch.object(
            global_mcp_server_manager,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[server.server_id],
        ),
        patch.object(global_mcp_server_manager, "get_mcp_server_by_id", return_value=server),
        patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server),
        patch.object(global_mcp_server_manager, "server_owning_tool_name_prefix", return_value=server),
        patch(
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers_from_mcp_server_names",
            new_callable=AsyncMock,
            return_value=[server],
        ),
        patch(
            "litellm.proxy.mcp_server.operations._list_tools_before_first_call",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.mcp_server.operations._prepare_mcp_server_headers",
            return_value=(None, None),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._handle_managed_mcp_tool",
            new_callable=AsyncMock,
            return_value=upstream_result,
        ) as managed_call,
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock),
    ):
        yield managed_call


@pytest.mark.asyncio
async def test_call_mcp_tool_legacy_interim_result_is_rejected_into_failure_accounting():
    """An upstream input_required interim on a legacy connection cannot be carried on the wire, so it
    must come back as isError and go through the same failure accounting as any other errored call."""
    from mcp.types import CallToolResult

    from litellm.proxy._types import MCPTransport, UserAPIKeyAuth
    from litellm.proxy.mcp_server.result_conversion import (
        INPUT_REQUIRED_UNSUPPORTED_MESSAGE,
        WireCompat,
    )
    from litellm.proxy.mcp_server.server import call_mcp_tool
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server = MCPServer(
        server_id="server-interim",
        name="test_server",
        alias="test_server",
        server_name="test_server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "test_server"},
    )
    proxy_logging_mock = _mock_mcp_proxy_logging()
    logging_obj = _mock_mcp_logging_obj()

    with _managed_tool_returning(server, _interim_input_required_result(), proxy_logging_mock) as managed_call:
        result = await call_mcp_tool(
            name="test_server-any_tool",
            arguments={"x": 1},
            user_api_key_auth=UserAPIKeyAuth(api_key="test-key", user_id="test-user"),
            litellm_logging_obj=logging_obj,
            wire_compat=WireCompat.LEGACY,
        )

    assert managed_call.await_args.kwargs["wire_compat"] is WireCompat.LEGACY
    assert isinstance(result, CallToolResult) and result.is_error is True
    assert result.content[0].text == INPUT_REQUIRED_UNSUPPORTED_MESSAGE
    logging_obj.async_success_handler.assert_not_awaited()
    logging_obj.async_failure_handler.assert_awaited_once()
    assert str(logging_obj.async_failure_handler.await_args.args[0]) == INPUT_REQUIRED_UNSUPPORTED_MESSAGE
    proxy_logging_mock.post_call_failure_hook.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_mcp_tool_modern_interim_result_passes_through_without_completed_accounting():
    """On a modern connection the interim result is returned with its fields intact and is neither
    logged as a completed success nor run through the post-call guardrail and success hooks."""
    from mcp.types import InputRequiredResult

    from litellm.proxy._types import MCPTransport, UserAPIKeyAuth
    from litellm.proxy.mcp_server.result_conversion import WireCompat
    from litellm.proxy.mcp_server.server import call_mcp_tool
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server = MCPServer(
        server_id="server-interim",
        name="test_server",
        alias="test_server",
        server_name="test_server",
        url="https://test-server.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "test_server"},
    )
    proxy_logging_mock = _mock_mcp_proxy_logging()
    logging_obj = _mock_mcp_logging_obj()
    interim = _interim_input_required_result()

    with _managed_tool_returning(server, interim, proxy_logging_mock) as managed_call:
        result = await call_mcp_tool(
            name="test_server-any_tool",
            arguments={"x": 1},
            user_api_key_auth=UserAPIKeyAuth(api_key="test-key", user_id="test-user"),
            litellm_logging_obj=logging_obj,
            wire_compat=WireCompat.MODERN,
        )

    assert managed_call.await_args.kwargs["wire_compat"] is WireCompat.MODERN
    assert isinstance(result, InputRequiredResult)
    assert result.request_state == "state-1"
    assert result.input_requests is not None and set(result.input_requests) == {"req-1"}
    logging_obj.async_success_handler.assert_not_awaited()
    logging_obj.async_failure_handler.assert_not_awaited()
    logging_obj.async_post_mcp_tool_call_hook.assert_not_awaited()
    proxy_logging_mock.post_mcp_call_hook.assert_not_awaited()
    proxy_logging_mock.post_call_failure_hook.assert_not_awaited()
    assert sorted(c.kwargs["event_type"] for c in logging_obj.mark_logging_complete.call_args_list) == [
        "async_success",
        "sync_success",
    ], "the @client wrapper would otherwise log the interim result as a completed success on return"


@pytest.mark.asyncio
async def test_aggregate_listing_reports_per_server_outcomes():
    """A failed server must contribute a classified outcome, not just silently shrink the list:
    without the outcome a broken upstream is indistinguishable from a healthy server with no tools."""
    try:
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    from litellm.proxy.mcp_server.exceptions import MCPServerListError
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListFault

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    set_auth_context(user_api_key_auth)

    working_server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    working_server.name = "working_server"
    working_server.alias = "working"
    working_server.short_prefix = None
    working_server.allowed_tools = None
    working_server.disallowed_tools = None
    working_server.server_id = "working_server"
    working_server.server_name = "working_server"
    working_server.auth_type = None
    working_server.extra_headers = None
    working_server.tool_name_to_display_name = None
    working_server.tool_name_to_description = None

    broken_server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    broken_server.name = "broken_server"
    broken_server.alias = "broken"
    broken_server.short_prefix = None
    broken_server.allowed_tools = None
    broken_server.disallowed_tools = None
    broken_server.server_id = "broken_server"
    broken_server.server_name = "broken_server"
    broken_server.auth_type = None
    broken_server.extra_headers = None
    broken_server.tool_name_to_display_name = None
    broken_server.tool_name_to_description = None

    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["working_server", "broken_server"])
    mock_manager.get_mcp_server_by_id = lambda server_id: (
        working_server if server_id == "working_server" else broken_server
    )
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (server_ids, 0)

    async def mock_get_tools_from_server(server, **kwargs):
        if server.name == "working_server":
            tool1 = Tool(name="placeholder", inputSchema={})
            tool1.name = "working_tool_1"
            tool1.description = "Working tool 1"
            tool1.input_schema = {}
            return [tool1]
        raise MCPServerListError(ServerListFault(tag="upstream_error", status_code=500), server.name)

    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with patch(
        "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
        mock_manager,
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=["working_server", "broken_server"],
            mcp_server_auth_headers=None,
        )

    assert [tool.name for tool in listing.tools] == ["working_tool_1"]
    assert listing.outcomes["working"].tag == "ok"
    assert listing.outcomes["working"].tool_count == 1
    assert listing.outcomes["broken"].tag == "upstream_error"
    assert listing.outcomes["broken"].status_code == 500
    assert "working_server" not in listing.outcomes
    assert "broken_server" not in listing.outcomes


@pytest.mark.asyncio
async def test_outcome_keys_use_display_prefix_never_canonical_names():
    """Outcome keys are client-visible and must use the same display naming (alias or short prefix)
    the caller already sees on tool names: keying them by canonical server_name would let any
    authenticated caller enumerate internal server names the alias scheme deliberately hides."""
    try:
        from litellm.proxy.mcp_server.server import _aggregate_server_key
    except ImportError:
        pytest.skip("MCP server not available")

    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.alias = "public-alias"
    server.server_name = "internal-canonical-name"
    server.name = "internal-canonical-name"
    server.short_prefix = None
    server.server_id = "srv-1"

    key = _aggregate_server_key(server)
    assert key == "public-alias"
    assert "internal-canonical-name" not in key


@pytest.mark.asyncio
async def test_handle_list_tools_attaches_outcome_meta(_mcp_request_ctx):
    """The protocol handler returns a ListToolsResult whose _meta carries the per-server outcomes,
    so MCP clients can tell a degraded listing from a genuinely empty one."""
    try:
        from litellm.proxy.mcp_server.server import handle_list_tools
    except ImportError:
        pytest.skip("MCP server not available")

    from mcp.types import ListToolsResult, Tool

    from litellm.proxy.mcp_server.faults.list_outcomes import (
        SERVER_OUTCOMES_META_KEY,
        AggregateToolListing,
        ServerListFault,
        ServerListOk,
    )

    tool = Tool(name="t1", inputSchema={"type": "object"})
    listing = AggregateToolListing(
        tools=[tool],
        outcomes={"healthy": ServerListOk(tool_count=1), "broken": ServerListFault(tag="unreachable")},
    )

    async def fake_auth_context():
        return (None, None, None, None, None, None, None)

    with (
        patch(
            "litellm.proxy.mcp_server.server.get_or_extract_auth_context",
            new=AsyncMock(return_value=(None, None, None, None, None, None, None)),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._list_mcp_tools",
            new=AsyncMock(return_value=listing),
        ),
    ):
        result = await handle_list_tools(_mcp_request_ctx(), _paged_params())

    assert isinstance(result, ListToolsResult)
    wire = result.model_dump(by_alias=True)
    outcomes_meta = wire["_meta"][SERVER_OUTCOMES_META_KEY]
    assert outcomes_meta["healthy"] == {"status": "ok", "tool_count": 1}
    assert outcomes_meta["broken"] == {"status": "unreachable"}


async def _list_tools_with_listing(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
    listing: AggregateToolListing,
    params: PaginatedRequestParams,
) -> ListToolsResult:
    try:
        from litellm.proxy.mcp_server.server import handle_list_tools
    except ImportError:
        pytest.skip("MCP server not available")

    with (
        patch(
            "litellm.proxy.mcp_server.server.get_or_extract_auth_context",
            new=AsyncMock(return_value=(None, None, None, None, None, None, None)),
        ),
        patch(
            "litellm.proxy.mcp_server.operations._list_mcp_tools",
            new=AsyncMock(return_value=listing),
        ),
    ):
        return await handle_list_tools(_mcp_request_ctx(), params)


@pytest.mark.asyncio
async def test_handle_list_tools_errors_when_every_server_failed(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
) -> None:
    from mcp.shared.exceptions import MCPError
    from mcp.types import INTERNAL_ERROR

    from litellm.proxy.mcp_server.faults.list_outcomes import (
        SERVER_OUTCOMES_META_KEY,
        AggregateToolListing,
        ServerListFault,
    )

    listing: Final = AggregateToolListing(
        tools=[],
        outcomes={
            "a": ServerListFault(tag="upstream_error", status_code=429),
            "b": ServerListFault(tag="timeout"),
        },
    )

    expected_error: Final = pytest.raises(MCPError)
    with expected_error as exc_info:
        await _list_tools_with_listing(_mcp_request_ctx, listing, _paged_params())

    assert exc_info.value.error.code == INTERNAL_ERROR
    assert exc_info.value.error.data[SERVER_OUTCOMES_META_KEY] == {
        "a": {"status": "upstream_error", "http_status": 429},
        "b": {"status": "timeout"},
    }


@pytest.mark.asyncio
async def test_handle_list_tools_auth_fault_keeps_degraded_result(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
) -> None:
    from mcp.types import ListToolsResult

    from litellm.proxy.mcp_server.faults.list_outcomes import (
        SERVER_OUTCOMES_META_KEY,
        AggregateToolListing,
        ServerListFault,
    )

    listing: Final = AggregateToolListing(
        tools=[],
        outcomes={"a": ServerListFault(tag="auth_required", status_code=401), "b": ServerListFault(tag="timeout")},
    )

    result: Final = await _list_tools_with_listing(_mcp_request_ctx, listing, _paged_params())

    assert isinstance(result, ListToolsResult)
    assert result.tools == []
    wire: Final = result.model_dump(by_alias=True)
    assert wire["_meta"][SERVER_OUTCOMES_META_KEY]["a"] == {"status": "auth_required", "http_status": 401}


@pytest.mark.asyncio
async def test_handle_list_tools_all_faults_on_continuation_stays_degraded(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
) -> None:
    from mcp.types import ListToolsResult, PaginatedRequestParams

    from litellm.proxy.mcp_server.faults.list_outcomes import (
        SERVER_OUTCOMES_META_KEY,
        AggregateToolListing,
        ServerListFault,
    )

    listing: Final = AggregateToolListing(
        tools=[],
        outcomes={"a": ServerListFault(tag="upstream_error", status_code=429)},
    )

    result: Final = await _list_tools_with_listing(_mcp_request_ctx, listing, PaginatedRequestParams(cursor="cursor-1"))

    assert isinstance(result, ListToolsResult)
    assert result.tools == []
    wire: Final = result.model_dump(by_alias=True)
    assert wire["_meta"][SERVER_OUTCOMES_META_KEY]["a"] == {"status": "upstream_error", "http_status": 429}


@pytest.mark.asyncio
async def test_handle_list_tools_empty_outcomes_is_a_clean_empty_result(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
) -> None:
    from mcp.types import ListToolsResult

    from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing

    listing: Final = AggregateToolListing(tools=[], outcomes={})

    result: Final = await _list_tools_with_listing(_mcp_request_ctx, listing, _paged_params())

    assert isinstance(result, ListToolsResult)
    assert result.tools == []
    wire: Final = result.model_dump(by_alias=True)
    assert wire.get("_meta") is None


def _make_oauth2_server(
    alias: str,
    *,
    oauth2_flow=None,
    delegate_auth_to_upstream: bool = False,
    client_id=None,
    client_secret=None,
    token_url=None,
) -> MCPServer:
    """An auth_type=oauth2 MCP server in one of its sub-modes. oauth2_flow
    'client_credentials' is M2M; delegate_auth_to_upstream toggles the
    upstream-PKCE delegate mode; the default is gateway-managed interactive
    (authorization_code). client_id/client_secret/token_url set the M2M shape
    that effective_oauth2_flow infers as client_credentials when oauth2_flow is
    left unstamped (null)."""
    return MCPServer(
        server_id=f"id-{alias}",
        name=alias,
        alias=alias,
        server_name=alias,
        url=f"https://{alias}.test/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow=oauth2_flow,
        delegate_auth_to_upstream=delegate_auth_to_upstream,
        client_id=client_id,
        client_secret=client_secret,
        token_url=token_url,
        mcp_info={"server_name": alias},
    )


class TestPreemptive401ModeAware:
    """The preemptive-401 challenge for auth_type=oauth2 servers is decided by
    the server's sub-mode, not by whether an Authorization header is present.

    Regression guard for the bug where a LiteLLM virtual key presented as
    ``Authorization: Bearer sk-...`` (indistinguishable at header-parse time
    from an upstream OAuth bearer, so it lands in oauth2_headers) suppressed
    the challenge on a gateway-managed authorization_code server, opening a
    session with no upstream token whose tools/list masks as 200 + empty.
    """

    LITELLM_KEY_HEADERS = {"Authorization": "Bearer sk-litellm-virtual-key"}

    def _scope(self, alias: str):
        return {"type": "http", "method": "POST", "path": f"/mcp/{alias}", "headers": []}

    async def _run(self, server, oauth2_headers, has_stored_token: bool):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable
        from litellm.proxy.mcp_server import server as server_module

        with (
            patch.object(
                mcp_operations.global_mcp_server_manager,
                "get_mcp_server_by_name",
                return_value=server,
            ),
            patch.object(
                mcp_operations.global_mcp_server_manager,
                "has_user_oauth_token",
                new_callable=AsyncMock,
                return_value=has_stored_token,
            ),
        ):
            await server_module._raise_preemptive_401_for_unauthenticated_servers(
                scope=self._scope(server.alias),
                mcp_servers=[server.alias],
                oauth2_headers=oauth2_headers,
                mcp_server_auth_headers=None,
                user_api_key_auth=UserAPIKeyAuth(
                    api_key="sk-litellm-virtual-key",
                    object_permission=LiteLLM_ObjectPermissionTable(
                        object_permission_id="test-perm",
                        mcp_servers=[server.server_id],
                    ),
                ),
                client_ip=None,
            )

    @pytest.mark.asyncio
    async def test_deferred_discovery_runs_before_delegate_challenge(self):
        from litellm.proxy.mcp_server import server as server_module

        manager = mcp_operations.global_mcp_server_manager
        server = _make_oauth2_server(
            "lazy_delegate",
            oauth2_flow="authorization_code",
            delegate_auth_to_upstream=True,
        )
        manager.registry[server.server_id] = server
        manager._set_oauth_discovery_deferred(server.server_id, True)
        metadata = MCPOAuthMetadata(
            authorization_url="https://idp.example.com/authorize",
            token_url="https://idp.example.com/token",
            registration_url="https://idp.example.com/register",
        )

        with (
            patch.object(manager, "_descovery_metadata", new=AsyncMock(return_value=metadata)) as discovery,
            pytest.raises(HTTPException) as exc,
        ):
            await self._run(server, None, has_stored_token=False)

        discovery.assert_awaited_once()
        resolved = manager.registry[server.server_id]
        assert resolved.authorization_url == "https://idp.example.com/authorize"
        assert resolved.token_url == "https://idp.example.com/token"
        assert resolved.registration_url == "https://idp.example.com/register"
        assert manager.oauth_discovery_slot(server.server_id) is None
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_stamped_m2m_challenge_skips_deferred_discovery(self):
        from litellm.proxy.mcp_server import server as server_module

        manager = mcp_operations.global_mcp_server_manager
        server = _make_oauth2_server("stamped_m2m", oauth2_flow="client_credentials")

        with patch.object(
            manager,
            "ensure_oauth_metadata_discovered",
            new=AsyncMock(side_effect=HTTPException(status_code=503, detail="discovery down")),
        ) as discovery:
            await self._run(server, None, has_stored_token=False)

        discovery.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_gateway_managed_interactive_no_token_challenges_with_x_litellm_api_key(self):
        """No stored token, key in x-litellm-api-key (oauth2_headers empty): 401."""
        with pytest.raises(HTTPException) as exc:
            await self._run(_make_oauth2_server("interactive"), None, has_stored_token=False)
        assert exc.value.status_code == 401
        assert "www-authenticate" in {k.lower() for k in exc.value.headers}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "original_path, expected_as_path",
        (
            ("/litellm/mcp/interactive", "/litellm/.well-known/oauth-authorization-server/litellm/mcp/interactive"),
            ("/litellm/interactive/mcp", "/litellm/.well-known/oauth-authorization-server/litellm/interactive"),
        ),
    )
    async def test_gateway_as_metadata_challenge_under_server_root_path(self, original_path, expected_as_path):
        """Under SERVER_ROOT_PATH the challenge must keep the spelling the client called and point at
        a route the proxy registered, so it has to compare a route-relative path and carry the root suffix."""
        from litellm.proxy.mcp_server import server as server_module

        server = _make_oauth2_server("interactive", oauth2_flow="authorization_code")
        scope = {
            **self._scope(server.alias),
            "root_path": "/litellm",
            "_original_path": original_path,
            "headers": [(b"host", b"testserver")],
        }
        with (
            patch.dict(os.environ, {"SERVER_ROOT_PATH": "/litellm"}),
            patch.object(
                mcp_operations.global_mcp_server_manager,
                "get_mcp_server_by_name",
                return_value=server,
            ),
            patch.object(
                mcp_operations.global_mcp_server_manager,
                "has_user_oauth_token",
                new_callable=AsyncMock,
                return_value=False,
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await server_module._raise_preemptive_401_for_unauthenticated_servers(
                scope=scope,
                mcp_servers=[server.alias],
                oauth2_headers=None,
                mcp_server_auth_headers=None,
                user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-virtual-key"),
                client_ip=None,
            )

        assert exc.value.status_code == 401
        headers = {k.lower(): v for k, v in (exc.value.headers or {}).items()}
        assert headers["www-authenticate"] == f'Bearer authorization_uri="http://testserver{expected_as_path}"'

    @pytest.mark.asyncio
    async def test_gateway_managed_interactive_no_token_challenges_with_authorization_bearer(self):
        """The bug fix: no stored token, key in Authorization (oauth2_headers
        populated) must still get the 401 challenge, not a suppressed session."""
        with pytest.raises(HTTPException) as exc:
            await self._run(
                _make_oauth2_server("interactive"),
                self.LITELLM_KEY_HEADERS,
                has_stored_token=False,
            )
        assert exc.value.status_code == 401
        assert "www-authenticate" in {k.lower() for k in exc.value.headers}

    @pytest.mark.asyncio
    async def test_gateway_managed_interactive_with_stored_token_does_not_challenge(self):
        """A stored per-user token exists: no challenge, under either header."""
        await self._run(_make_oauth2_server("interactive"), None, has_stored_token=True)
        await self._run(_make_oauth2_server("interactive"), self.LITELLM_KEY_HEADERS, has_stored_token=True)

    @pytest.mark.asyncio
    async def test_m2m_never_challenges(self):
        """client_credentials (M2M): the gateway mints its own token, so no
        challenge regardless of header or stored-token state."""
        m2m = _make_oauth2_server("m2m", oauth2_flow="client_credentials")
        await self._run(m2m, None, has_stored_token=False)
        await self._run(m2m, self.LITELLM_KEY_HEADERS, has_stored_token=False)

    @pytest.mark.asyncio
    async def test_unstamped_m2m_shape_never_challenges(self):
        """A legacy row with oauth2_flow left null but the M2M shape
        (client_id + client_secret + token_url) resolves to client_credentials
        via effective_oauth2_flow exactly as egress does, so it is treated as
        M2M and never challenged. The bare oauth2_flow column would misread it
        as interactive and raise a spurious 401."""
        unstamped = _make_oauth2_server(
            "unstampedm2m",
            oauth2_flow=None,
            client_id="cid",
            client_secret="csecret",
            token_url="https://idp.test/token",
        )
        await self._run(unstamped, None, has_stored_token=False)
        await self._run(unstamped, self.LITELLM_KEY_HEADERS, has_stored_token=False)

    @pytest.mark.asyncio
    async def test_delegate_challenges_only_when_bearer_absent(self):
        """delegate_auth_to_upstream: a present bearer IS the upstream token,
        so challenge only when it is absent."""
        delegate = _make_oauth2_server("delegate", delegate_auth_to_upstream=True)
        with pytest.raises(HTTPException) as exc:
            await self._run(delegate, None, has_stored_token=False)
        assert exc.value.status_code == 401
        await self._run(delegate, self.LITELLM_KEY_HEADERS, has_stored_token=False)


class TestSingleServerPreflightReachesIdJag:
    """The connect-time preflight is what turns a credential failure into an HTTP status the client
    can read. An oauth2_id_jag server has to reach it: its subject comes from the assertion stored at
    SSO login, so the failure is decided before any IdP call and there is nothing later in the session
    that can report it (tools/list degrades to an empty list, tools/call to 'tool not found')."""

    def _id_jag_server(self) -> MCPServer:
        return MCPServer(
            server_id="id-idjag",
            name="idjag",
            alias="idjag",
            server_name="idjag",
            url="https://idjag.test/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2_id_jag,
            client_id="gateway-client",
            client_secret="gateway-secret",
            token_exchange_endpoint="https://org-idp.test/oauth2/token",
            id_jag_resource_token_endpoint="https://resource-as.test/oauth2/token",
            mcp_info={"server_name": "idjag"},
        )

    async def _run(self, server: MCPServer, mcp_servers: list[str], preflight: AsyncMock) -> None:
        from litellm.proxy.mcp_server import server as server_module

        with (
            patch.object(  # test-quality-ok: route wiring must use the manager's configured server
                mcp_operations.global_mcp_server_manager,
                "get_mcp_server_by_name",
                return_value=server,
            ),
            patch.object(  # test-quality-ok: route wiring must invoke the manager preflight
                mcp_operations.global_mcp_server_manager,
                "preflight_token_exchange",
                preflight,
            ),
            patch.object(  # test-quality-ok: allowed-set resolution needs the DB; the test controls its answer
                mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])
            ),
        ):
            await server_module._raise_preemptive_401_for_unauthenticated_servers(
                scope={"type": "http", "method": "POST", "path": "/mcp/idjag", "headers": []},
                mcp_servers=mcp_servers,
                oauth2_headers={"Authorization": "Bearer sk-litellm-virtual-key"},
                mcp_server_auth_headers=None,
                user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-virtual-key", user_id="u-1"),
                client_ip=None,
            )

    @pytest.mark.asyncio
    async def test_id_jag_single_server_route_surfaces_the_preflight_status(self):
        """The 412 the preflight raises must propagate out of connect, not be swallowed."""
        server = self._id_jag_server()
        preflight = AsyncMock(side_effect=HTTPException(status_code=412, detail="no stored assertion"))

        with pytest.raises(HTTPException) as exc:
            await self._run(server, ["idjag"], preflight)

        assert exc.value.status_code == 412
        assert preflight.await_args.kwargs["server"] is server

    @pytest.mark.asyncio
    async def test_token_exchange_without_a_bearer_still_challenges_and_never_pre_flights(self):
        """The already-shipped OBO path must be untouched by the call site dropping its mode test.
        A token_exchange server with no inbound bearer has nothing to exchange, so it still gets the
        RFC 9728 discovery challenge from the block above and the preflight is never reached; pushing
        a subject-less exchange through the resolver would turn that challenge into some other status
        and strand a client that only had to SSO and retry."""
        from litellm.proxy.mcp_server import server as server_module

        token_exchange = MCPServer(
            server_id="id-obo",
            name="obo",
            alias="obo",
            server_name="obo",
            url="https://obo.test/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2_token_exchange,
            token_exchange_endpoint="https://idp.test/oauth2/token",
            client_id="cid",
            client_secret="csec",
            mcp_info={"server_name": "obo"},
        )
        preflight = AsyncMock()

        with (
            patch.object(  # test-quality-ok: route wiring must use the manager's configured server
                mcp_operations.global_mcp_server_manager,
                "get_mcp_server_by_name",
                return_value=token_exchange,
            ),
            patch.object(  # test-quality-ok: route wiring must invoke the manager preflight
                mcp_operations.global_mcp_server_manager,
                "preflight_token_exchange",
                preflight,
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await server_module._raise_preemptive_401_for_unauthenticated_servers(
                scope={"type": "http", "method": "POST", "path": "/mcp/obo", "headers": []},
                mcp_servers=["obo"],
                oauth2_headers=None,
                mcp_server_auth_headers=None,
                user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-virtual-key", user_id="u-1"),
                client_ip=None,
            )

        assert exc.value.status_code == 401
        headers = exc.value.headers or {}
        assert "resource_metadata" in (headers.get("WWW-Authenticate") or headers.get("www-authenticate") or "")
        preflight.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_id_jag_multi_server_route_still_absorbs_the_failure(self):
        """The aggregate contract is unchanged: with more than one target the preflight does not run,
        so one server with no stored assertion cannot fail the whole connect."""
        preflight = AsyncMock(side_effect=HTTPException(status_code=412, detail="no stored assertion"))

        await self._run(self._id_jag_server(), ["idjag", "other"], preflight)

        preflight.assert_not_awaited()


def _make_obo_server(alias: str) -> MCPServer:
    return MCPServer(
        server_id=f"id-{alias}",
        name=alias,
        alias=alias,
        server_name=alias,
        url=f"https://{alias}.test/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2_token_exchange,
        token_exchange_endpoint="https://idp.test/token",
        client_id="cid",
        client_secret="csecret",
        mcp_info={"server_name": alias},
    )


class TestOboPreflightScopedToAllowedServers:
    """The connect-time OBO exchange is an outbound IdP call whose result is cached, so it must
    only run for a server the caller's key resolves to through the allowed set, not for any
    server the requested path happens to name."""

    SUBJECT_HEADERS = {"Authorization": "Bearer upstream-subject-token"}

    async def _run(self, requested: MCPServer, allowed: list[MCPServer], user_api_key_auth: UserAPIKeyAuth | None):
        from litellm.proxy.mcp_server import server as server_module

        allowed_lookup = AsyncMock(return_value=allowed)
        preflight = AsyncMock()
        with (
            patch.object(  # test-quality-ok: route handler reads the module-level manager, no injection seam
                mcp_operations.global_mcp_server_manager, "get_mcp_server_by_name", return_value=requested
            ),
            patch.object(  # test-quality-ok: the exchanger is the observable; a real one would call an IdP
                mcp_operations.global_mcp_server_manager, "preflight_token_exchange", preflight
            ),
            patch.object(  # test-quality-ok: allowed-set resolution needs the DB; the test controls its answer
                mcp_operations, "_get_allowed_mcp_servers", allowed_lookup
            ),
        ):
            await server_module._raise_preemptive_401_for_unauthenticated_servers(
                scope={"type": "http", "method": "POST", "path": f"/mcp/{requested.alias}", "headers": []},
                mcp_servers=[requested.alias],
                oauth2_headers=self.SUBJECT_HEADERS,
                mcp_server_auth_headers=None,
                user_api_key_auth=user_api_key_auth,
                client_ip="10.0.0.7",
            )
        return allowed_lookup, preflight

    @pytest.mark.asyncio
    async def test_unentitled_key_never_reaches_the_exchanger(self):
        requested = _make_obo_server("obo_tools")
        key = UserAPIKeyAuth(api_key="sk-plain-only")

        allowed_lookup, preflight = await self._run(
            requested, allowed=[_make_obo_server("plain_tools")], user_api_key_auth=key
        )

        preflight.assert_not_awaited()
        allowed_lookup.assert_awaited_once_with(
            user_api_key_auth=key, mcp_servers=[requested.alias], client_ip="10.0.0.7"
        )

    @pytest.mark.asyncio
    async def test_entitled_key_still_exchanges_at_connect(self):
        requested = _make_obo_server("obo_tools")
        key = UserAPIKeyAuth(api_key="sk-obo")

        _, preflight = await self._run(requested, allowed=[requested], user_api_key_auth=key)

        preflight.assert_awaited_once_with(
            server=requested, oauth2_headers=self.SUBJECT_HEADERS, user_api_key_auth=key, raw_headers=None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("listed", "expected"), [(("scoped-guardrail",), ["scoped-guardrail"]), (None, [])])
async def test_call_mcp_tool_hands_server_guardrails_to_post_mcp_call_hook(
    listed: tuple[str, ...] | None, expected: Sequence[str]
) -> None:
    from litellm.proxy.mcp_server.server import call_mcp_tool
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        alias="tickets",
        server_name="tickets",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
        mcp_info={"server_name": "tickets"},
        guardrails=listed,
    )
    proxy_logging_mock: Final = _mock_mcp_proxy_logging()

    with _managed_tool_returning(server, _call_tool_result(False, "ok"), proxy_logging_mock):
        await call_mcp_tool(
            name="tickets-get_ticket",
            arguments={},
            user_api_key_auth=UserAPIKeyAuth(api_key="test-key", user_id="test-user"),
            litellm_logging_obj=_mock_mcp_logging_obj(),
        )

    assert (
        proxy_logging_mock.post_mcp_call_hook.await_args.kwargs["request_data"][MCP_SERVER_GUARDRAILS_KEY] == expected
    )


@pytest.mark.asyncio
async def test_post_mcp_call_guardrails_return_the_rewritten_result() -> None:
    """The result a post_mcp_call guardrail rewrote must be what the caller sends back."""
    from litellm.proxy.mcp_server.server import (
        _run_post_mcp_call_guardrails,
    )

    logging_obj = _mock_mcp_logging_obj()
    raw_result = _call_tool_result(False, "jane@example.com")
    masked_result = _call_tool_result(False, "<EMAIL_ADDRESS>")
    auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
    proxy_logging_mock = _mock_mcp_proxy_logging()
    proxy_logging_mock.post_mcp_call_hook = AsyncMock(return_value=masked_result)

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        returned = await _run_post_mcp_call_guardrails(
            result=raw_result,
            litellm_logging_obj=logging_obj,
            original_auth=auth,
            guardrail_auth=auth,
            request_data={},
            server_guardrails=(),
        )

    assert returned is masked_result
    hook_kwargs = proxy_logging_mock.post_mcp_call_hook.await_args.kwargs
    assert hook_kwargs["response"] is raw_result
    assert hook_kwargs["request_data"] is logging_obj.model_call_details


@pytest.mark.asyncio
async def test_post_mcp_call_guardrails_run_without_a_logging_object() -> None:
    """Enforcement must not depend on logging being configured.

    A tool call dispatched without a litellm_logging_obj (tool search, and any
    caller that omits it) would otherwise skip the guardrail entirely and return
    the unscanned tool output to the client.
    """
    from litellm.proxy.mcp_server.server import (
        _run_post_mcp_call_guardrails,
    )

    raw_result = _call_tool_result(False, "jane@example.com")
    masked_result = _call_tool_result(False, "<EMAIL_ADDRESS>")
    auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
    proxy_logging_mock = _mock_mcp_proxy_logging()
    proxy_logging_mock.post_mcp_call_hook = AsyncMock(return_value=masked_result)

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        returned = await _run_post_mcp_call_guardrails(
            result=raw_result,
            litellm_logging_obj=None,
            original_auth=auth,
            guardrail_auth=auth,
            request_data={"name": "fetch_record"},
            server_guardrails=(),
        )

    assert returned is masked_result
    proxy_logging_mock.post_mcp_call_hook.assert_awaited_once()
    assert proxy_logging_mock.post_mcp_call_hook.await_args.kwargs["request_data"] == {
        "name": "fetch_record",
        MCP_SERVER_GUARDRAILS_KEY: [],
    }


@pytest.mark.asyncio
async def test_post_mcp_call_guardrails_propagate_a_block() -> None:
    """A post_mcp_call guardrail rejection must propagate instead of returning the result."""
    from litellm.exceptions import BlockedPiiEntityError
    from litellm.proxy.mcp_server.server import (
        _run_post_mcp_call_guardrails,
    )

    proxy_logging_mock = _mock_mcp_proxy_logging()
    proxy_logging_mock.post_mcp_call_hook = AsyncMock(
        side_effect=BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="presidio-mcp")
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        with pytest.raises(BlockedPiiEntityError):
            await _run_post_mcp_call_guardrails(
                result=_call_tool_result(False, "jane@example.com"),
                litellm_logging_obj=_mock_mcp_logging_obj(),
                original_auth=None,
                guardrail_auth=None,
                request_data={},
                server_guardrails=(),
            )


@pytest.mark.asyncio
async def test_post_mcp_call_guardrails_preserve_and_deduplicate_mapping_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.server import _run_post_mcp_call_guardrails

    monkeypatch.setattr("litellm.proxy.utils.premium_user_check", MagicMock())
    monkeypatch.setattr(proxy_server, "premium_user", True, raising=False)
    original_auth: Final = UserAPIKeyAuth(api_key="personal-key", user_id="alice")
    guardrail_auth: Final = original_auth.model_copy(
        update={
            "team_id": "team-a",
            "team_metadata": {
                "guardrails": [
                    {"request-guardrail": {"team": True}},
                    {"team-guardrail": {"x": 1}},
                    {"team-guardrail": {"x": 2}},
                    "request-guardrail",
                    "string-guardrail",
                ]
            },
        }
    )
    proxy_logging_mock = _mock_mcp_proxy_logging()
    proxy_logging_mock.post_mcp_call_hook = AsyncMock(return_value=_call_tool_result(False, "ok"))

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_mock):
        await _run_post_mcp_call_guardrails(
            result=_call_tool_result(False, "ok"),
            litellm_logging_obj=None,
            original_auth=original_auth,
            guardrail_auth=guardrail_auth,
            request_data={"metadata": {"guardrails": [{"request-guardrail": {"request": True}}]}},
            server_guardrails=(),
        )

    request_data: Final = proxy_logging_mock.post_mcp_call_hook.await_args.kwargs["request_data"]
    assert request_data["metadata"]["guardrails"] == [
        {"request-guardrail": {"request": True}},
        {"team-guardrail": {"x": 1}},
        "string-guardrail",
    ]


class TestListFiltersHonorThePrefixBoundary:
    """The listing filters compare a published (prefixed) tool name against
    configured entries, so they have to locate the boundary with the server's
    registered prefixes. An alias-less server publishes its UUID server_id as
    the prefix, and that prefix contains the separator, so cutting at the first
    separator drops every tool on the server from the listing.
    """

    SERVER_ID = "117c814c-1a2b-4c4d-8e8f-0a1b2c3d4e5f"

    @staticmethod
    def _alias_less_server(**overrides):
        from litellm.proxy.mcp_server.mcp_server_manager import MCPServer

        return MCPServer(
            server_id=TestListFiltersHonorThePrefixBoundary.SERVER_ID,
            name=TestListFiltersHonorThePrefixBoundary.SERVER_ID,
            url="http://127.0.0.1:5115/mcp",
            transport=MCPTransport.http,
            **overrides,
        )

    def _published_tools(self, *bare_names: str):
        from mcp.types import Tool as MCPTool

        return [
            MCPTool(name=f"{self.SERVER_ID}-{bare}", description=bare, inputSchema={"type": "object"})
            for bare in bare_names
        ]

    def test_bare_allowlist_entry_keeps_the_published_tool(self):
        from litellm.proxy.mcp_server.server import (
            filter_tools_by_allowed_tools,
        )

        server = self._alias_less_server(allowed_tools=["read_wiki_contents"])
        tools = self._published_tools("read_wiki_contents", "read_wiki_structure")

        kept = filter_tools_by_allowed_tools(tools, server)

        assert [tool.name for tool in kept] == [f"{self.SERVER_ID}-read_wiki_contents"]

    def test_bare_blocklist_entry_excludes_the_published_tool(self):
        from litellm.proxy.mcp_server.server import (
            filter_tools_by_allowed_tools,
        )

        server = self._alias_less_server(disallowed_tools=["read_wiki_structure"])
        tools = self._published_tools("read_wiki_contents", "read_wiki_structure")

        kept = filter_tools_by_allowed_tools(tools, server)

        assert [tool.name for tool in kept] == [f"{self.SERVER_ID}-read_wiki_contents"]

    def test_unrelated_entry_does_not_match(self):
        from litellm.proxy.mcp_server.server import _tool_name_matches

        server = self._alias_less_server()

        assert not _tool_name_matches(f"{self.SERVER_ID}-read_wiki_contents", ["read_wiki_structure"], server)

    def test_case_folding_applies_to_openapi_servers_and_not_to_native_ones(self):
        # Registration rewrites operationIds through sanitize_openapi_tool_name, so
        # folding recovers a spec-spelled entry on an OpenAPI server. A native server
        # gets none of it: routing dispatches two names differing only in case as two
        # tools, so one policy must not decide both.
        from litellm.proxy.mcp_server.server import _tool_name_matches

        native = self._alias_less_server()
        openapi = self._alias_less_server(spec_path="/specs/petstore.yaml")

        assert _tool_name_matches(f"{self.SERVER_ID}-findPetsByStatus", ["findpetsbystatus"], openapi)
        assert not _tool_name_matches(f"{self.SERVER_ID}-findPetsByStatus", ["findpetsbystatus"], native)
        assert _tool_name_matches(f"{self.SERVER_ID}-findpetsbystatus", ["findpetsbystatus"], native)

    def test_alias_form_entry_matches_a_tool_published_under_the_short_prefix(self, monkeypatch):
        # Routing accepts the alias form, so an entry stored before short
        # prefixes were turned on still governs the tool. Matching only the
        # published spelling left it advertised while dispatch refused it.
        from litellm.proxy.mcp_server.mcp_server_manager import MCPServer
        from litellm.proxy.mcp_server.server import _tool_name_matches

        monkeypatch.setenv("LITELLM_USE_SHORT_MCP_TOOL_PREFIX", "true")
        server = MCPServer(
            server_id=self.SERVER_ID,
            name="deepwiki_cfg",
            alias="deepwiki_cfg",
            short_prefix="eiG",
            url="http://127.0.0.1:5115/mcp",
            transport=MCPTransport.http,
        )

        assert _tool_name_matches("eiG-read_wiki_contents", ["deepwiki_cfg-read_wiki_contents"], server)

    def test_discovery_hides_exactly_what_dispatch_refuses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both halves of one decision, driven through both production paths.

        A spelling the blocklist enforces but the filter misses leaves a blocked
        tool advertised; the reverse hides a tool that would have been callable.
        Every spelling routing registers bans, and its upper-cased form bans nothing,
        because a tool's identity is its exact name; asserting the verdict and not only
        the agreement is what keeps this from passing on a matcher that answers wrongly
        but consistently.
        """
        from mcp.types import Tool as MCPTool

        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServer,
            MCPServerManager,
        )
        from litellm.proxy.mcp_server.server import (
            filter_tools_by_allowed_tools,
        )

        monkeypatch.setenv("LITELLM_USE_SHORT_MCP_TOOL_PREFIX", "true")

        def _server(
            allowed_tools: list[str] | None = None,
            disallowed_tools: list[str] | None = None,
        ) -> MCPServer:
            return MCPServer(
                server_id=self.SERVER_ID,
                name="deepwiki_prod",
                alias="deepwiki",
                server_name="deepwiki_prod",
                short_prefix="eiG",
                url="http://127.0.0.1:5115/mcp",
                transport=MCPTransport.http,
                allowed_tools=allowed_tools,
                disallowed_tools=disallowed_tools,
            )

        manager: Final = MCPServerManager()
        manager._create_prefixed_tools(
            [MCPTool(name="read_wiki_contents", description="", inputSchema={"type": "object"})],
            _server(),
        )
        registered: Final = sorted(manager.tool_name_to_mcp_server_name_mapping)
        assert len(registered) > 1

        published: Final = MCPTool(name="eiG-read_wiki_contents", description="", inputSchema={"type": "object"})
        for spelling in registered:
            policies: Final[tuple[tuple[list[str] | None, list[str], bool], ...]] = (
                (None, [spelling], True),
                (None, [spelling.upper()], False),
                (["read_wiki_contents"], [spelling], True),
                ([spelling], ["read_wiki_contents"], True),
                ([spelling], [spelling.upper()], False),
            )
            for allowed_tools, disallowed_tools, expected in policies:
                server: Final = _server(allowed_tools, disallowed_tools)

                refused: Final = not manager.check_allowed_or_banned_tools("read_wiki_contents", server)
                hidden: Final = filter_tools_by_allowed_tools([published], server) == []

                assert refused == hidden, (allowed_tools, disallowed_tools)
                assert refused is expected, (allowed_tools, disallowed_tools)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "grants,expected",
        [
            (None, True),
            ([], False),
            (["read_wiki_contents"], True),
            (["read_wiki_structure"], False),
            ([f"{SERVER_ID}-read_wiki_contents"], False),
            (["READ_WIKI_CONTENTS"], False),
        ],
    )
    async def test_key_team_listing_and_dispatch_agree(self, grants, expected):
        """The key/team grant question, driven through both production paths.

        Listing and dispatch read one predicate, so a row where the tool is advertised
        and then refused (or hidden while callable) cannot exist. Asserting the expected
        verdict as well as the agreement matters: both paths reading one predicate makes
        equality alone tautological, so a wrong predicate would keep them consistent.
        Grants are stored bare, so the wire-form and case-variant rows deny; that is
        deliberately unlike the server-level lists, which honor every spelling.
        """
        from mcp.types import Tool as MCPTool

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )
        from litellm.proxy.mcp_server.server import (
            filter_tools_by_key_team_permissions,
        )

        server = MCPServer(
            server_id=self.SERVER_ID,
            name=self.SERVER_ID,
            url="http://127.0.0.1:5115/mcp",
            transport=MCPTransport.http,
        )
        published = MCPTool(name=f"{self.SERVER_ID}-read_wiki_contents", description="", inputSchema={"type": "object"})
        auth = UserAPIKeyAuth(api_key="sk-test")

        with (
            patch.object(MCPRequestHandler, "get_allowed_tools_for_server", AsyncMock(return_value=grants)),
            patch("litellm.proxy.mcp_server.operations.global_mcp_server_manager") as mock_manager,
        ):
            mock_manager.get_mcp_server_by_id.return_value = server

            listed = await filter_tools_by_key_team_permissions([published], self.SERVER_ID, auth) != []
            callable_ = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="read_wiki_contents", server_id=self.SERVER_ID, user_api_key_auth=auth
            )

        assert listed == callable_, f"grants={grants!r} listed={listed} callable={callable_}"
        assert listed is expected, f"grants={grants!r} expected={expected} got={listed}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth_type",
    [MCPAuth.authorization, MCPAuth.bearer_token, MCPAuth.api_key, MCPAuth.basic, MCPAuth.token],
)
async def test_list_tools_injects_byok_credential_for_non_oauth2_auth_types(auth_type):
    """Regression for BYOK servers on a non-oauth2 auth_type: the stored per-user credential must be
    attached when listing tools, otherwise the upstream 401 is absorbed and the server lists nothing."""
    try:
        from litellm.proxy.mcp_server.server import (
            _get_tools_from_mcp_servers,
            set_auth_context,
        )
    except ImportError:
        pytest.skip("MCP server not available")

    user_api_key_auth = UserAPIKeyAuth(api_key="test_key", user_id="byok_user")
    set_auth_context(user_api_key_auth)

    server: Final = MagicMock(
        additional_auth=None, auth_profiles_unreadable=False, uses_auth_profile=False, auth_profile_id=None
    )
    server.server_id = "byok_server"
    server.name = "byok"
    server.alias = "byok"
    server.server_name = "byok"
    server.auth_type = auth_type
    server.is_byok = True
    server.allowed_tools = None
    server.disallowed_tools = None
    server.extra_headers = None
    server.tool_name_to_display_name = None
    server.tool_name_to_description = None

    seen_auth_headers = []

    async def mock_get_tools_from_server(server, mcp_auth_header=None, add_prefix=False, **kwargs):
        seen_auth_headers.append(mcp_auth_header)
        tool = Tool(name="placeholder", inputSchema={})
        tool.name = f"{server.alias}-toolA" if add_prefix else "toolA"
        tool.description = "desc"
        tool.input_schema = {}
        return [tool]

    mock_manager = MagicMock()
    mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=[server.server_id])
    mock_manager.get_mcp_server_by_id = MagicMock(return_value=server)
    mock_manager.filter_server_ids_by_ip_with_info = lambda server_ids, client_ip: (server_ids, 0)
    mock_manager.get_tools_from_server = mock_get_tools_from_server

    with (
        patch(
            "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
            mock_manager,
        ),
        patch(
            "litellm.proxy.mcp_server.operations._get_byok_credential",
            AsyncMock(return_value="personal-api-key"),
        ),
    ):
        listing = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
        )

    assert seen_auth_headers == ["personal-api-key"]
    assert [tool.name for tool in listing.tools] == ["byok-toolA"]


@pytest.mark.asyncio
async def test_active_request_ctx_var_feeds_get_current_session(_mcp_request_ctx) -> None:
    from litellm.proxy.mcp_server.server import _get_current_session

    session = SimpleNamespace()
    ctx = _mcp_request_ctx(session=session)
    token = active_mcp_request_ctx_var.set(ctx)
    try:
        assert _get_current_session() is session
    finally:
        active_mcp_request_ctx_var.reset(token)
    assert _get_current_session() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "session_headers"),
    (
        ("POST", "/mcp", ()),
        ("GET", "/mcp", (("mcp-session-id", "existing-session"),)),
        ("DELETE", "/mcp", (("mcp-session-id", "existing-session"),)),
        ("POST", "/server/mcp", ()),
        ("GET", "/sse", ()),
        ("POST", "/sse/messages", ()),
    ),
)
@pytest.mark.parametrize(
    ("allowed_origins", "origin_headers", "expected_status"),
    (
        (("https://allowed.example",), (("origin", "https://evil.example"),), 403),
        (("https://allowed.example",), (("origin", "https://allowed.example.evil.example"),), 403),
        (("https://allowed.example",), (("origin", "null"),), 403),
        (("https://allowed.example",), (("origin", ""),), 403),
        (
            ("https://allowed.example",),
            (("origin", "https://allowed.example"), ("origin", "https://evil.example")),
            403,
        ),
        (("https://allowed.example",), (("origin", "https://allowed.example"),), 401),
        (("https://allowed.example",), (), 401),
        (("*",), (("origin", "https://another.example"),), 401),
    ),
)
async def test_mcp_origin_admission_precedes_authentication(
    method: str,
    path: str,
    session_headers: tuple[tuple[str, str], ...],
    allowed_origins: tuple[str, ...],
    origin_headers: tuple[tuple[str, str], ...],
    expected_status: int,
) -> None:
    import httpx

    from litellm.proxy.mcp_server import server

    authenticate: Final = AsyncMock(side_effect=HTTPException(status_code=401, detail="authentication required"))
    with (
        patch("litellm.proxy.proxy_server.origins", allowed_origins),
        patch.object(server, "extract_mcp_auth_context", authenticate),
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://gateway"
        ) as client:
            response: Final = await client.request(method, path, headers=(*session_headers, *origin_headers))

    assert response.status_code == expected_status
    if expected_status == 403:
        assert response.json() == {"detail": "Invalid Origin header"}
        authenticate.assert_not_awaited()
    else:
        assert response.json() == {"detail": "authentication required"}
        authenticate.assert_awaited_once()


@pytest.mark.asyncio
async def test_active_request_ctx_var_feeds_auth_resolution_recording(_mcp_request_ctx) -> None:
    from starlette.requests import Request

    from litellm.proxy.mcp_server.mcp_debug import (
        MCP_AUTH_DIAGNOSTICS_SCOPE_KEY,
        MCPAuthDiagnostics,
        record_auth_resolution,
    )
    from litellm.proxy.mcp_server.outbound_credentials.types import AuthResolution

    diagnostics = MCPAuthDiagnostics()
    ctx = _mcp_request_ctx(request=Request({"type": "http", MCP_AUTH_DIAGNOSTICS_SCOPE_KEY: diagnostics}))
    token = active_mcp_request_ctx_var.set(ctx)
    try:
        record_auth_resolution("s1", AuthResolution.static_token)
    finally:
        active_mcp_request_ctx_var.reset(token)

    assert diagnostics.resolution() == "static-token"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header_value", "expected_rejected"),
    [
        ("2025-06-18", False),
        ("2025-11-25", False),
        ("2026-07-28", True),
        ("1999-01-01", True),
    ],
)
@pytest.mark.parametrize("handler", ("handle_streamable_http_mcp", "handle_sse_mcp"))
async def test_streamable_http_rejects_modern_protocol_version(
    header_value: str, expected_rejected: bool, handler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.mcp_server import server as mcp_module
    from litellm.proxy.mcp_server.server import unsupported_protocol_version

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"mcp-protocol-version", header_value.encode("latin-1"))],
    }
    assert (unsupported_protocol_version(scope) == header_value) is expected_rejected

    if not expected_rejected:
        return

    sent: list[Message] = []

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    await getattr(mcp_module, handler)(scope, receive, send)

    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 400
    body = json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))
    assert body["error"]["code"] == INVALID_REQUEST
    assert header_value in body["error"]["message"]
    for version in body["error"]["message"].split("supported: ")[1].split(", "):
        assert version in HANDSHAKE_PROTOCOL_VERSIONS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler_name,field",
    [
        ("handle_list_tools", "tools"),
        ("list_prompts", "prompts"),
        ("list_resources", "resources"),
        ("list_resource_templates", "resource_templates"),
    ],
)
async def test_native_listing_preserves_empty_result_on_auth_failure(_mcp_request_ctx, handler_name, field):
    from litellm.proxy.mcp_server import server

    with patch.object(server, "get_or_extract_auth_context", AsyncMock(side_effect=RuntimeError("auth failure"))):
        result = await getattr(server, handler_name)(_mcp_request_ctx(), _paged_params())
    assert getattr(result, field) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_hook_raises", [False, True])
async def test_tool_listing_preserves_permission_denial_when_failure_logging_fails(failure_hook_raises):
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations

    auth = UserAPIKeyAuth(user_id="denied-caller")
    denial = HTTPException(status_code=403, detail="scope denied")
    logger = MagicMock()
    logger.post_call_failure_hook = AsyncMock(
        side_effect=RuntimeError("log unavailable") if failure_hook_raises else None
    )
    upstream = AsyncMock()
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(side_effect=denial)),
        patch.object(operations, "function_setup", return_value=(None, None)),
        patch.object(proxy_server, "proxy_logging_obj", logger),
        patch.object(operations.global_mcp_server_manager, "get_tools_from_server", upstream),
    ):
        with pytest.raises(HTTPException) as rejected:
            await operations._get_tools_from_mcp_servers(
                user_api_key_auth=auth, mcp_auth_header=None, mcp_servers=["catalog"], log_list_tools_to_spendlogs=True
            )
    assert rejected.value is denial
    upstream.assert_not_awaited()
    logger.post_call_failure_hook.assert_awaited_once()
    assert logger.post_call_failure_hook.await_args.kwargs["original_exception"] is denial
    assert logger.post_call_failure_hook.await_args.kwargs["user_api_key_dict"] == auth


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix,suffix", (("", ""), ("/gateway", "/")))
@pytest.mark.parametrize("opening_protocol", (None, *MODERN_PROTOCOL_VERSIONS))
async def test_legacy_sse_mount_emits_message_endpoint(
    prefix: str,
    suffix: str,
    opening_protocol: str | None,
) -> None:
    from starlette.applications import Starlette
    from starlette.routing import Mount

    from litellm.proxy.mcp_server import server as mcp_server
    from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing

    app: Final = Starlette(routes=[Mount("/mcp", app=mcp_server.app)])
    incoming: Final[asyncio.Queue[Message]] = asyncio.Queue()
    outgoing: Final[asyncio.Queue[Message]] = asyncio.Queue()
    await incoming.put({"type": "http.request", "body": b"", "more_body": False})
    path: Final = f"{prefix}/mcp/sse{suffix}"
    scope: Final[Scope] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": prefix,
        "server": ("localhost", 80),
        "client": ("127.0.0.1", 1234),
        "headers": [(b"accept", b"text/event-stream")],
    }
    auth: Final = UserAPIKeyAuth(api_key="test-owner")
    with (
        patch.object(
            mcp_server, "extract_mcp_auth_context", AsyncMock(return_value=(auth, None, None, None, None, None))
        ),
        patch.object(mcp_server, "_raise_preemptive_401_for_unauthenticated_servers", AsyncMock()),
        patch.object(mcp_server, "_check_passthrough_upstream_auth", AsyncMock()),
        patch.object(mcp_server.operations, "_raise_if_initialize_grants_no_mcp_servers", AsyncMock()),
        patch.object(mcp_server, "_SESSION_MANAGERS_INITIALIZED", True),
    ):
        task: Final = asyncio.create_task(app(scope, incoming.get, outgoing.put))
        try:
            start: Final = await asyncio.wait_for(outgoing.get(), 2)
            assert start["type"] == "http.response.start"
            assert start["status"] == 200
            endpoint_frame: Final = await asyncio.wait_for(outgoing.get(), 2)
            frame: Final = endpoint_frame["body"].decode()
            assert "event: endpoint" in frame
            endpoint: Final = frame.split("data: ", 1)[1].splitlines()[0]
            assert endpoint.startswith(f"{prefix}/mcp/sse/messages?session_id=")
            message_path, query = endpoint.split("?", 1)

            async def post(body: bytes) -> int:
                messages: Final[asyncio.Queue[Message]] = asyncio.Queue()
                requests: Final[asyncio.Queue[Message]] = asyncio.Queue()
                await requests.put({"type": "http.request", "body": body, "more_body": False})
                post_scope: Final[Scope] = {
                    **scope,
                    "method": "POST",
                    "path": message_path + suffix,
                    "raw_path": (message_path + suffix).encode(),
                    "query_string": query.encode(),
                    "root_path": prefix,
                    "headers": [(b"content-type", b"application/json")],
                }
                await asyncio.wait_for(app(post_scope, requests.get, messages.put), 2)
                return (await messages.get())["status"]

            if opening_protocol is not None:
                discover: Final = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "server/discover",
                        "params": {
                            "_meta": {
                                "io.modelcontextprotocol/protocolVersion": opening_protocol,
                                "io.modelcontextprotocol/clientInfo": {"name": "modern-client", "version": "1"},
                                "io.modelcontextprotocol/clientCapabilities": {},
                            }
                        },
                    }
                ).encode()
                assert await post(discover) == 202
                discovered_frame: Final = (await asyncio.wait_for(outgoing.get(), 2))["body"].decode()
                discovered: Final = json.loads(discovered_frame.split("data: ", 1)[1].splitlines()[0])
                assert discovered["id"] == 0
                assert discovered["error"]["code"] == METHOD_NOT_FOUND

            initialization: Final = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": LATEST_HANDSHAKE_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "legacy-client", "version": "1"},
                    },
                }
            ).encode()
            assert await post(initialization) == 202
            reply: Final = (await asyncio.wait_for(outgoing.get(), 2))["body"].decode()
            initialized: Final = json.loads(reply.split("data: ", 1)[1].splitlines()[0])
            assert initialized["id"] == 1
            assert initialized["result"]["serverInfo"]["name"] == "litellm-mcp-server"

            assert await post(b'{"jsonrpc":"2.0","method":"notifications/initialized"}') == 202
            for request_id, marker in ((2, "first-post"), (3, "second-post")):
                post_auth: Final = UserAPIKeyAuth(api_key="test-owner", user_id=marker)
                listing: Final = AsyncMock(return_value=AggregateToolListing(tools=[], outcomes={}))
                with (
                    patch.object(
                        mcp_server,
                        "extract_mcp_auth_context",
                        AsyncMock(
                            return_value=(
                                post_auth,
                                None,
                                [marker],
                                {marker: {"Authorization": marker}},
                                {"Authorization": marker},
                                {"x-request-marker": marker},
                            )
                        ),
                    ),
                    patch.object(mcp_server.operations, "_get_tools_from_mcp_servers", listing),
                ):
                    assert (
                        await post(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": "tools/list"}).encode())
                        == 202
                    )
                    listed_frame: Final = (await asyncio.wait_for(outgoing.get(), 2))["body"].decode()
                    listed: Final = json.loads(listed_frame.split("data: ", 1)[1].splitlines()[0])
                    assert listed["id"] == request_id
                    assert listed["result"]["tools"] == []
                    listing.assert_awaited_once()
                    assert listing.await_args.kwargs["user_api_key_auth"].user_id == marker
                    assert listing.await_args.kwargs["mcp_servers"] == [marker]
                    assert listing.await_args.kwargs["mcp_server_auth_headers"] == {marker: {"Authorization": marker}}
                    assert listing.await_args.kwargs["oauth2_headers"] == {"Authorization": marker}
                    assert listing.await_args.kwargs["raw_headers"] == {"x-request-marker": marker}

            stranger: Final = UserAPIKeyAuth(api_key="different-owner")
            with patch.object(
                mcp_server, "extract_mcp_auth_context", AsyncMock(return_value=(stranger, None, None, None, None, None))
            ):
                assert await post(initialization) == 404
        finally:
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(task, 2)
        assert await post(initialization) == 404


@pytest.mark.parametrize("revision,rejected", [("2024-11-05", False), ("2025-11-25", True), ("2026-07-28", True)])
def test_protocol_header_respects_configured_advertisement(revision, rejected):
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.server import unsupported_protocol_version

    with patch.dict(proxy_server.general_settings, {"mcp_advertised_versions": ["2024-11-05"]}):
        result = unsupported_protocol_version({"headers": [(b"mcp-protocol-version", revision.encode())]})
    assert result == (revision if rejected else None)


@pytest.mark.asyncio
async def test_discovery_adapter_preserves_authenticated_context(_mcp_request_ctx):
    from mcp.types import DiscoverResult, RequestParams, ServerCapabilities

    from litellm.proxy.mcp_server import server

    expected = DiscoverResult(supported_versions=["2025-11-25"], capabilities=ServerCapabilities())
    dispatched = AsyncMock(return_value=expected)
    auth = UserAPIKeyAuth(user_id="discover-caller")
    with (
        patch.object(
            server,
            "get_or_extract_auth_context",
            AsyncMock(return_value=(auth, None, ["allowed"], None, None, None, None)),
        ),
        patch.object(server.operations.GatewayOperations, "execute", dispatched),
    ):
        result = await server.discover(_mcp_request_ctx(), RequestParams())
    assert result is expected
    context = dispatched.await_args.args[1]
    assert context.user_api_key_auth.user_id == "discover-caller"
    assert context.mcp_servers == ("allowed",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,params",
    (
        ("tools/call", {"name": "confirm", "arguments": {}}),
        ("prompts/get", {"name": "confirm"}),
        ("resources/read", {"uri": "test://confirm"}),
    ),
)
@pytest.mark.parametrize("continuation", ("initial", "valid", "tampered", "revoked"))
@pytest.mark.parametrize("large_body", (False, True))
@pytest.mark.parametrize("passthrough", (False, True))
@pytest.mark.parametrize("route_name", ("interactive", "friendly"))
async def test_modern_oauth_challenge_follows_continuation_authorization(
    method: str,
    params: dict[str, JsonValue],
    continuation: Literal["initial", "valid", "tampered", "revoked"],
    large_body: bool,
    passthrough: bool,
    route_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    from mcp.types import InputRequiredResult
    from pydantic import TypeAdapter

    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.contracts import OperationContext
    from litellm.proxy.mcp_server.interactions import InteractionOperation, bind_target, seal_continuation

    monkeypatch.setenv("LITELLM_SALT_KEY", "challenge-test-salt")
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"mcp_advertised_versions": ["2026-07-28"]})
    caller: Final = UserAPIKeyAuth(user_id="alice")
    target: Final = _make_oauth2_server("interactive", oauth2_flow="authorization_code").model_copy(
        update={
            "alias": "friendly",
            **(
                {"auth_type": MCPAuth.none, "extra_headers": ["Authorization"], "oauth_passthrough": True}
                if passthrough
                else {}
            ),
        }
    )
    operation: Final = TypeAdapter(InteractionOperation).validate_python({"method": method, "params": params})
    context: Final = OperationContext(_caller=caller, mcp_servers=(route_name,))
    sealed: Final = seal_continuation(
        bind_target(InputRequiredResult(request_state="upstream"), target), operation, context, now=int(time.time())
    )
    request_params: Final = {
        **params,
        **(
            {"requestState": "invalid" if continuation == "tampered" else sealed.request_state}
            if continuation != "initial"
            else {}
        ),
    }
    body: Final = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": method,
            "params": {
                **request_params,
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                    "padding": "x" * (server._MCP_ROUTING_PEEK_MAX_BYTES * 2 if large_body else 0),
                },
            },
        }
    ).encode()
    route_value: Final = params["uri" if method == "resources/read" else "name"]
    assert isinstance(route_value, str)
    scope: Final[Scope] = {
        "type": "http",
        "method": "POST",
        "path": f"/mcp/{route_name}",
        "scheme": "http",
        "server": ("localhost", 8000),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-litellm-api-key", b"test-gateway-key"),
            (b"authorization", b"Bearer expired-upstream-token"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"mcp-method", method.encode()),
            (b"mcp-name", route_value.encode()),
            (b"accept", b"application/json, text/event-stream"),
        ],
    }
    receive: Final = AsyncMock(
        side_effect=[
            {"type": "http.request", "body": body[: len(body) // 2], "more_body": True},
            {"type": "http.request", "body": body[len(body) // 2 :], "more_body": False},
        ]
    )
    send: Final = AsyncMock()
    with (
        patch.object(
            server,
            "extract_mcp_auth_context",
            AsyncMock(
                return_value=(
                    caller,
                    None,
                    [route_name],
                    None,
                    {"Authorization": "Bearer expired-upstream-token"},
                    {"Authorization": "Bearer expired-upstream-token"},
                )
            ),
        ),
        patch.object(server, "_SESSION_MANAGERS_INITIALIZED", True),
        patch.object(server, "_probe_upstream_auth", AsyncMock(return_value=(401, None))) as probe,
        patch.object(server.session_manager_stateless, "handle_request", AsyncMock()) as dispatch,
        patch.object(
            mcp_operations,
            "_get_allowed_mcp_servers",
            AsyncMock(return_value=[] if continuation == "revoked" else [target]),
        ),
        patch.object(mcp_operations.global_mcp_server_manager, "get_mcp_server_by_id", return_value=target),
        patch.object(mcp_operations.global_mcp_server_manager, "get_mcp_server_by_name", return_value=target),
        patch.object(
            mcp_operations.global_mcp_server_manager, "ensure_oauth_metadata_discovered", AsyncMock(return_value=target)
        ) as discovery,
        patch.object(
            mcp_operations.global_mcp_server_manager, "has_user_oauth_token", AsyncMock(return_value=False)
        ) as token,
    ):
        if continuation in ("initial", "valid"):
            with pytest.raises(HTTPException) as rejected:
                await server.handle_streamable_http_mcp(scope, receive, send)
            assert rejected.value.status_code == 401
            if passthrough:
                assert "resource_metadata=" in rejected.value.headers["www-authenticate"]
                assert "invalid_token" in rejected.value.headers["www-authenticate"]
                probe.assert_awaited_once_with(target.url, "Bearer expired-upstream-token")
                token.assert_not_awaited()
            else:
                assert (
                    f'Bearer authorization_uri="http://localhost:8000/.well-known/oauth-authorization-server/mcp/{route_name}"'
                    == rejected.value.headers["www-authenticate"]
                )
                token.assert_awaited_once()
                probe.assert_not_awaited()
        elif continuation == "revoked":
            with pytest.raises(HTTPException) as rejected:
                await server.handle_streamable_http_mcp(scope, receive, send)
            assert rejected.value.status_code == 403
            probe.assert_not_awaited()
            discovery.assert_not_awaited()
            token.assert_not_awaited()
        else:
            await server.handle_streamable_http_mcp(scope, receive, send)
            response_body: Final = json.loads(
                next(
                    call.args[0]["body"]
                    for call in send.await_args_list
                    if call.args[0]["type"] == "http.response.body"
                )
            )
            assert response_body["error"]["code"] == -32602
            probe.assert_not_awaited()
            discovery.assert_not_awaited()
            token.assert_not_awaited()
        dispatch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("tools/call", "prompts/get", "resources/read"))
@pytest.mark.parametrize("size_delta", (-1, 0, 1))
@pytest.mark.parametrize("chunked", (False, True))
async def test_modern_preflight_enforces_sdk_body_limit(
    method: str, size_delta: int, chunked: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.mcp_server import server

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"mcp_advertised_versions": ["2026-07-28"]})
    limit: Final = server.session_manager_stateless.max_request_body_size
    params: Final = {"uri": "test://confirm"} if method == "resources/read" else {"name": "confirm"}
    payload: Final = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": method,
            "params": {
                **params,
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                    "padding": "",
                },
            },
        }
    ).encode()
    body: Final = payload.replace(
        b'"padding": ""', b'"padding": "' + b"x" * (limit + size_delta - len(payload)) + b'"', 1
    )
    assert len(body) == limit + size_delta
    chunks: Final = (body[: limit - 1], body[limit - 1 :]) if chunked else (body,)
    messages: Final[list[Message]] = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1 or size_delta > 0}
        for index, chunk in enumerate(chunks)
    ]
    receive: Final = AsyncMock(side_effect=[*messages, {"type": "http.request", "body": b"", "more_body": False}])
    scope: Final[Scope] = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "scheme": "http",
        "server": ("localhost", 8000),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-key"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"mcp-method", method.encode()),
            (b"mcp-name", next(iter(params.values())).encode()),
            *([] if chunked else [(b"content-length", str(len(body)).encode())]),
        ],
    }
    with (
        patch.object(
            server, "extract_mcp_auth_context", AsyncMock(return_value=(UserAPIKeyAuth(), None, None, None, None, None))
        ),
        patch.object(server, "_SESSION_MANAGERS_INITIALIZED", True),
        patch.object(server.session_manager_stateless, "handle_request", AsyncMock()) as dispatch,
        patch.object(server.operations, "_get_allowed_mcp_servers", AsyncMock()) as authorization,
    ):
        if size_delta > 0:
            with pytest.raises(HTTPException) as rejected:
                await server.handle_streamable_http_mcp(scope, receive, AsyncMock())
            assert rejected.value.status_code == 413
            assert rejected.value.detail == "Request body too large"
            dispatch.assert_not_awaited()
        else:
            await server.handle_streamable_http_mcp(scope, receive, AsyncMock())
            dispatch.assert_awaited_once()
        assert receive.await_count == len(chunks)
        authorization.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_request", ("malformed", "other_method", "header_mismatch", "duplicate_header"))
async def test_modern_preflight_leaves_invalid_envelopes_to_sdk_without_upstream_work(
    invalid_request: Literal["malformed", "other_method", "header_mismatch", "duplicate_header"],
) -> None:
    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.contracts import OperationContext

    envelope: Final = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/list" if invalid_request == "other_method" else "tools/call",
        "params": {
            "name": "confirm",
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }
    headers: Final = [
        (b"mcp-protocol-version", b"2026-07-28"),
        (b"mcp-method", b"tools/call"),
        (b"mcp-name", b"wrong" if invalid_request == "header_mismatch" else b"confirm"),
    ]
    scope: Final[Scope] = {
        "type": "http",
        "headers": [*headers, *([(b"mcp-method", b"tools/call")] if invalid_request == "duplicate_header" else [])],
    }
    with patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock()) as resolve:
        result: Final = await server._preflight_modern_interaction(
            scope,
            b"{" if invalid_request == "malformed" else json.dumps(envelope).encode(),
            OperationContext(_caller=UserAPIKeyAuth(user_id="alice"), mcp_servers=("interactive",)),
        )
    assert result is None
    resolve.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("binding", ("probe", "PROBE", "shared"))
@pytest.mark.parametrize("forwarded_token", (False, True))
async def test_modern_passthrough_probe_uses_scrubbed_server_credential(binding: str, forwarded_token: bool):
    import respx

    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.contracts import OperationContext

    target: Final = MCPServer(
        server_id="probe-id",
        name="probe",
        alias="probe",
        access_groups=["shared"],
        url="http://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        oauth_passthrough=True,
        extra_headers=["Authorization"],
    )
    scope: Final = _delegate_scope(
        [
            (b"x-litellm-api-key", b"sk-admission-key"),
            (b"authorization", b"Bearer distinct-upstream-token" if forwarded_token else b"Bearer sk-admission-key"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"mcp-method", b"tools/call"),
            (b"mcp-name", b"probe-add"),
        ]
    )
    context: Final = OperationContext(
        _caller=UserAPIKeyAuth(
            api_key="hashed-admission-key",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="probe-permission", mcp_servers=[target.server_id]
            ),
        ),
        mcp_servers=("probe",),
        mcp_server_auth_headers={
            binding: {"Authorization": "Bearer expired-token" if forwarded_token else "Bearer distinct-upstream-token"}
        },
        oauth2_headers={"Authorization": "Bearer distinct-upstream-token"} if forwarded_token else None,
        raw_headers={
            "x-litellm-api-key": "sk-admission-key",
            **({"Authorization": "Bearer distinct-upstream-token"} if forwarded_token else {}),
        },
    )
    body: Final = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "probe-add",
                "arguments": {"a": 2, "b": 3},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            },
        }
    ).encode()
    mcp_operations.global_mcp_server_manager.registry[target.server_id] = target
    with respx.mock as upstream:
        probe: Final = upstream.post(target.url).respond(200)
        result: Final = await server._preflight_modern_interaction(scope, body, context)
    assert result is None
    assert probe.call_count == 1
    sent_headers: Final = probe.calls[0].request.headers
    assert sent_headers["Authorization"] == "Bearer distinct-upstream-token"
    assert all("sk-admission-key" not in value for value in sent_headers.values())


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("allowed", (True, False))
@pytest.mark.parametrize("header_shape", ("mapping", "non_authorization"))
async def test_passthrough_probes_bind_each_token_to_its_authorized_server(allowed: bool, header_shape: str):
    import respx

    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server import server

    targets: Final = [
        MCPServer(
            server_id=name,
            name=name,
            alias=name,
            url=f"http://{name}/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
            oauth_passthrough=True,
            extra_headers=["Authorization"],
        )
        for name in ("first", "second")
    ]
    mcp_operations.global_mcp_server_manager.registry.update({target.server_id: target for target in targets})
    with respx.mock(assert_all_called=False) as upstream:
        first: Final = upstream.post(targets[0].url).respond(200)
        second: Final = upstream.post(targets[1].url).respond(200)
        result: Final = await server._check_passthrough_upstream_auth(
            raw_headers=None,
            scope=_delegate_scope([(b"authorization", b"Bearer sk-admission-key")]),
            user_api_key_auth=UserAPIKeyAuth(
                api_key="hashed-admission-key",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="probe-permission",
                    mcp_servers=[target.server_id for target in targets] if allowed else [],
                ),
            ),
            mcp_servers=["first", "second"],
            client_ip=None,
            oauth2_headers=None,
            mcp_server_auth_headers={
                "first": {"x-other" if header_shape == "non_authorization" else "aUtHoRiZaTiOn": "Bearer first-token"},
                "second": {
                    "x-other" if header_shape == "non_authorization" else "Authorization": "Bearer second-token"
                },
            },
        )
    assert result is None
    assert tuple(
        (str(call.request.url), call.request.headers["Authorization"]) for call in (*first.calls, *second.calls)
    ) == (
        (("http://first/mcp", "Bearer first-token"), ("http://second/mcp", "Bearer second-token"))
        if allowed and header_shape != "non_authorization"
        else ()
    )


@pytest.mark.asyncio
async def test_streamable_http_admission_auth_sees_only_peeked_jsonrpc_method() -> None:
    from litellm.constants import MCP_PEEKED_BODY_SCOPE_KEY
    from litellm.proxy.mcp_server import server as mcp_module

    scope: Final[Scope] = {"type": "http", "method": "POST", "path": "/mcp", "headers": []}
    receive: Final = AsyncMock(
        side_effect=[
            {"type": "http.request", "body": _INITIALIZE[:20], "more_body": True},
            {"type": "http.request", "body": _INITIALIZE[20:], "more_body": False},
        ]
    )
    send: Final = AsyncMock()
    downstream_bodies: Final[list[bytes]] = []
    auth_bodies: Final[list[bytes]] = []

    async def extract(auth_scope: Scope, _: str):
        auth_bodies.append(await auth_scope[MCP_PEEKED_BODY_SCOPE_KEY]())
        return (UserAPIKeyAuth(user_id="allowlist-user", jwt_claims=_LISTED_JWT), None, None, None, None, {})

    async def handle_request(_: Scope, downstream_receive: Receive, __: Send) -> None:
        downstream_bodies.append(await _drain_body(downstream_receive))

    stateful_handle: Final = AsyncMock(side_effect=handle_request)
    stateless_handle: Final = AsyncMock()

    with (
        patch(  # test-quality-ok: the ASGI handler resolves auth through a module-level function; no injection seam
            "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
            new_callable=AsyncMock,
            side_effect=extract,
        ),
        patch(  # test-quality-ok: module flag guarding lazy session-manager startup; no injection seam
            "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED", True
        ),
        patch(  # test-quality-ok: the allowlist is read off this module global; no injection seam
            "litellm.proxy.proxy_server.general_settings", _ALLOWLIST_SETTINGS
        ),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateful",
            SimpleNamespace(handle_request=stateful_handle),
        ),
        patch(  # test-quality-ok: session managers are module singletons; the downstream call is the observable
            "litellm.proxy.mcp_server.server.session_manager_stateless",
            SimpleNamespace(handle_request=stateless_handle),
        ),
    ):
        await mcp_module.handle_streamable_http_mcp(scope, receive, send)

    assert auth_bodies == [b'{"method": "initialize"}']
    assert downstream_bodies == [_INITIALIZE]
    stateless_handle.assert_not_awaited()
    send.assert_not_awaited()


_CUT_TOOL_CALL: Final = (
    b'{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"arguments": {"text": "' + b"a" * 4096
)


@pytest.mark.parametrize(
    "body, expected",
    [
        pytest.param(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "free_tools-echo", "arguments": {"text": "secret"}, "_meta": {"k": "v"}},
                }
            ).encode(),
            {"method": "tools/call", "params": {"name": "free_tools-echo"}, "mcp_servers": ["paid_tools"]},
            id="tool-call-keeps-only-the-method-the-tool-name-and-the-server-scope",
        ),
        pytest.param(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": 7}}).encode(),
            {"method": "tools/call"},
            id="tool-call-with-a-non-string-name-keeps-only-the-method",
        ),
        pytest.param(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"name": "x"}}).encode(),
            {"method": "resources/read"},
            id="other-methods-never-carry-params",
        ),
        pytest.param(_CUT_TOOL_CALL, {"method": "tools/call"}, id="tool-call-cut-by-the-peek-keeps-its-method"),
        pytest.param(b'{"method": "tools/call", "params": {"na', {}, id="short-malformed-body-carries-nothing"),
        pytest.param(
            b'{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"padding": "' + b"a" * 4096,
            {},
            id="other-method-cut-by-the-peek-carries-nothing-because-a-later-method-key-would-win",
        ),
    ],
)
def test_admission_auth_body_carries_the_method_and_only_the_name_of_a_tool_call(
    body: bytes, expected: dict[str, object]
) -> None:
    from litellm.proxy.mcp_server.server import _admission_auth_body

    assert json.loads(_admission_auth_body(body, scoped_to=("paid_tools",))) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload, valid",
    [
        (b"{", False),
        (b"\xff", False),
        ({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 0}}, True),
        ({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": "call"}}, True),
        ({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}, True),
        ({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": False}}, False),
        ({"jsonrpc": "2.0", "id": 4, "method": "notifications/cancelled", "params": {"requestId": 0}}, False),
        ({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, False),
    ],
)
async def test_stateful_cancellation_does_not_wait_for_call_or_change_its_auth(payload, valid):
    from litellm.proxy.mcp_server import server as mcp_server

    session_id = "cancellation-isolation-session"
    owner = UserAPIKeyAuth(api_key="owner-key", user_id="owner")
    original = mcp_server.MCPAuthenticatedUser(user_api_key_auth=owner, raw_headers={"x-call": "active"})
    mcp_server._stateful_session_auth_contexts[session_id] = original
    mcp_server._stateful_session_owners[session_id] = mcp_server._owner_fingerprint_for(owner)
    lock = asyncio.Lock()
    mcp_server._stateful_session_locks[session_id] = lock
    reached = asyncio.Event()

    async def handle(scope, receive, send):
        assert lock.locked(), "The active call must still own its session lock"
        assert mcp_server._stateful_session_auth_contexts[session_id] is original
        assert original.raw_headers == {"x-call": "active"}
        assert mcp_server.auth_context_var.get() is not original
        reached.set()

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"mcp-session-id", session_id.encode())],
    }
    receive = AsyncMock(
        return_value={
            "type": "http.request",
            "more_body": False,
            "body": payload if isinstance(payload, bytes) else json.dumps(payload).encode(),
        }
    )
    try:
        with (
            patch.object(
                mcp_server,
                "extract_mcp_auth_context",
                new_callable=AsyncMock,
                return_value=(owner, None, None, None, None, {"x-control": "cancel"}),
            ),
            patch.object(mcp_server, "_SESSION_MANAGERS_INITIALIZED", True),
            patch.object(mcp_server.session_manager_stateful, "handle_request", side_effect=handle),
            patch.object(mcp_server.session_manager_stateful, "_server_instances", {session_id: MagicMock()}),
        ):
            async with lock:
                task = asyncio.create_task(mcp_server.handle_streamable_http_mcp(scope, receive, AsyncMock()))
                try:
                    done, _ = await asyncio.wait((task,), timeout=0.5)
                    if valid:
                        assert task in done, "Cancellation waited behind the active tool call"
                        await task
                        assert reached.is_set()
                    else:
                        assert not done, "Only a valid cancellation notification may bypass the call lock"
                        assert not reached.is_set()
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
    finally:
        mcp_server._remove_stateful_session_tracking(session_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["MASK", "BLOCK"])
@pytest.mark.parametrize("message", [None, "", "halfway"])
@pytest.mark.parametrize("selected", [False, True])
async def test_progress_text_obeys_request_output_guardrails(
    monkeypatch: pytest.MonkeyPatch, action: str, message: str | None, selected: bool
) -> None:
    import litellm
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
    from litellm.proxy.mcp_server.operations import _guarded_progress_callback
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks

    policy = ContentFilterGuardrail(
        guardrail_name="progress-policy",
        event_hook=GuardrailEventHooks.post_mcp_call,
        blocked_words=[BlockedWord(keyword="halfway", action=ContentFilterAction(action))],
        keyword_redaction_tag="[masked]",
        default_on=False,
    )
    monkeypatch.setattr(litellm, "callbacks", [policy])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    delivered = AsyncMock()
    caller = UserAPIKeyAuth(user_id="progress-user")
    callback = _guarded_progress_callback(
        delivered,
        None,
        caller,
        caller,
        {"metadata": {"guardrails": ["progress-policy"] if selected else []}},
        server_guardrails=(),
    )
    assert callback is not None
    await callback(0, None, message)
    expected = ("[masked]" if action == "MASK" else None) if selected and message == "halfway" else message
    delivered.assert_awaited_once_with(0, None, expected)


@pytest.mark.asyncio
async def test_progress_callback_preserves_absence_and_cancellation() -> None:
    import asyncio

    from litellm.proxy.mcp_server.operations import _guarded_progress_callback

    assert _guarded_progress_callback(None, None, None, None, {}, server_guardrails=()) is None
    callback: Final = _guarded_progress_callback(
        AsyncMock(side_effect=asyncio.CancelledError), None, None, None, {}, server_guardrails=()
    )
    assert callback is not None
    with pytest.raises(asyncio.CancelledError):
        await callback(0, 0, None)


@pytest.mark.asyncio
async def test_execute_mcp_tool_derives_team_guardrail_auth_for_personal_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable, LiteLLM_UserTable
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.utils import get_server_prefix
    from litellm.proxy.utils import ProxyLogging

    user_api_key_auth: Final = UserAPIKeyAuth(api_key="sk-personal", user_id="owner")
    server: Final = MCPServer(
        server_id="team-server",
        name="math_a",
        server_name="math_a",
        transport=MCPTransport.http,
        url="http://localhost/mcp",
    )
    team: Final = LiteLLM_TeamTable(
        team_id="team-a",
        organization_id="org-team-a",
        object_permission_id="perm-team-a",
        metadata={"guardrails": ["team-guardrail"]},
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-team-a",
            mcp_servers=["team-server"],
            mcp_tool_permissions={"team-server": ["test_tool"]},
        ),
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.pre_call_hook = AsyncMock(return_value={})

    async def fake_handle_managed_mcp_tool(
        *,
        server_name: str,
        name: str,
        arguments: dict[str, object],
        user_api_key_auth: UserAPIKeyAuth | None,
        guardrail_auth: UserAPIKeyAuth | None,
        **_: object,
    ) -> CallToolResult:
        await global_mcp_server_manager.pre_call_tool_check(
            name=name,
            arguments=arguments,
            server_name=server_name,
            user_api_key_auth=user_api_key_auth,
            proxy_logging_obj=proxy_logging_obj,
            server=server,
            guardrail_auth=guardrail_auth,
        )
        return CallToolResult(content=[], is_error=False)

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging_obj)
    monkeypatch.setattr("litellm.proxy.utils.premium_user_check", MagicMock())
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(return_value=LiteLLM_UserTable(user_id="owner", teams=["team-a"])),
    )
    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(return_value=team))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_personal_key_team_within_budget", AsyncMock(return_value=True))
    monkeypatch.setattr(global_mcp_server_manager, "check_tool_permission_for_key_team", AsyncMock(return_value=None))
    monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)
    monkeypatch.setattr(mcp_operations, "_list_tools_before_first_call", AsyncMock(return_value=None))
    monkeypatch.setattr(mcp_operations, "_handle_managed_mcp_tool", fake_handle_managed_mcp_tool)
    monkeypatch.setattr(
        global_mcp_server_manager,
        "tool_name_to_mcp_server_name_mapping",
        {f"{get_server_prefix(server)}-test_tool": server.name},
    )

    await mcp_operations.execute_mcp_tool(
        name=f"{get_server_prefix(server)}-test_tool",
        arguments={},
        allowed_mcp_servers=[server],
        start_time=datetime.now(),
        user_api_key_auth=user_api_key_auth,
        requested_server_id=server.server_id,
    )

    guardrail_auth: Final = proxy_logging_obj.pre_call_hook.await_args.kwargs["user_api_key_dict"]
    assert guardrail_auth.team_id == "team-a"
    assert guardrail_auth.team_metadata == {"guardrails": ["team-guardrail"]}


@pytest.mark.parametrize("headers", ((), ((b"x-litellm-team-id", b"network-team"),)))
def test_legacy_sse_post_without_auth_does_not_crash(headers: tuple[tuple[bytes, bytes], ...]) -> None:
    from starlette.types import Scope

    from litellm.proxy.mcp_server import server as gateway

    scope: Final[Scope] = {
        "type": "http",
        "method": "POST",
        "path": "/sse/messages/",
        "headers": list(headers),
        "client": ("127.0.0.1", 12345),
    }
    expected: Final = gateway._UnscopedSseTeamHeader("network-team") if headers else gateway._USE_SSE_CONNECTION_TEAM
    assert gateway._sse_message_team_id(None, scope, path="/sse/messages/") == expected
    assert gateway._sse_message_team_id(None, scope, path="/mcp/non-passthrough") is None
    oversized_scope: Final[Scope] = {**scope, "headers": [(b"x-litellm-team-id", b"a" * 256)]}
    assert gateway._sse_message_team_id(None, oversized_scope, path="/sse/messages/") is None
    disallowed_scope: Final[Scope] = {**scope, "headers": [(b"x-litellm-team-id", b"team:window:1")]}
    assert gateway._sse_message_team_id(None, disallowed_scope, path="/sse/messages/") is None


def test_legacy_sse_message_billing_auth_inherits_and_overrides_team_id() -> None:
    from litellm.proxy.mcp_server import server as gateway
    from litellm.proxy.mcp_server.auth.litellm_auth_handler import MCPAuthenticatedUser

    stream_auth: Final = UserAPIKeyAuth().model_copy(update={"mcp_passthrough_team_id": "stream-team"})
    connection: Final = MCPAuthenticatedUser(user_api_key_auth=stream_auth)
    untrusted_connection: Final = MCPAuthenticatedUser(user_api_key_auth=UserAPIKeyAuth())
    base_auth: Final = UserAPIKeyAuth()

    inherited: Final = gateway._legacy_message_billing_auth(
        base_auth,
        {gateway._MCP_SSE_MESSAGE_TEAM_ID: gateway._USE_SSE_CONNECTION_TEAM},
        connection,
    )
    assert inherited is not None and inherited.mcp_passthrough_team_id == "stream-team"

    overridden: Final = gateway._legacy_message_billing_auth(
        base_auth,
        {gateway._MCP_SSE_MESSAGE_TEAM_ID: "post-team"},
        connection,
    )
    assert overridden is not None and overridden.mcp_passthrough_team_id == "post-team"

    unscoped_post: Final = gateway._legacy_message_billing_auth(
        base_auth,
        {gateway._MCP_SSE_MESSAGE_TEAM_ID: gateway._UnscopedSseTeamHeader("sdk-team")},
        connection,
    )
    assert unscoped_post is not None and unscoped_post.mcp_passthrough_team_id == "sdk-team"

    untrusted_post: Final = gateway._legacy_message_billing_auth(
        base_auth,
        {gateway._MCP_SSE_MESSAGE_TEAM_ID: gateway._UnscopedSseTeamHeader("spoofed-team")},
        untrusted_connection,
    )
    assert untrusted_post is not None and untrusted_post.mcp_passthrough_team_id is None

    cleared: Final = gateway._legacy_message_billing_auth(
        stream_auth,
        {gateway._MCP_SSE_MESSAGE_TEAM_ID: None},
        connection,
    )
    assert cleared is not None and cleared.mcp_passthrough_team_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "refresh",
        "replacement",
        "newer",
        "listed",
        "withdrawn",
        "empty",
        "failed",
        "revised",
        "retracted",
        "rollback",
        "recovered",
        "cached",
    ],
)
async def test_initialize_keeps_a_completed_guide_while_waiting_for_a_sibling(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    import httpx2

    from litellm.proxy.mcp_server import server as gateway
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server

    fast: Final = plain_server()
    slow: Final = fast.model_copy(update={"server_id": "slow", "alias": "slow", "url": "https://slow.example.com/mcp"})
    upstream: Final = ProfileUpstream()
    release: Final = asyncio.Event()
    fast_failed: Final = asyncio.Event()
    next_read: Final = asyncio.Event()
    slow_started: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "slow.example.com":
            slow_started.set()
            await release.wait()
            return httpx2.Response(503)
        if change == "failed" or (change == "recovered" and not next_read.is_set()):
            fast_failed.set()
            return httpx2.Response(503)
        response: Final = upstream(request)
        if response.status_code == 200 and response.content:
            payload: Final = response.json()
            if next_read.is_set():
                payload["result"]["instructions"] = "Updated guide" if change in ("revised", "recovered") else ""
            else:
                payload["result"]["instructions"] = "" if change == "empty" else "First guide"
            return httpx2.Response(200, json=payload)
        return response

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    manager.config_mcp_servers = {"plain": fast, "slow": slow}
    install_profile_manager(monkeypatch, manager)
    source: Final = gateway._InstructionSource([fast, slow], manager.server_definition_version)

    async def wait_for_fast() -> None:
        while manager.completed_instruction_probe("plain") is None and not fast_failed.is_set():
            await asyncio.sleep(0)

    if change == "cached":
        await manager.ensure_upstream_initialize_instructions_cached(fast)
    pending: Final = asyncio.create_task(source.resolve())
    try:
        await asyncio.wait_for(slow_started.wait(), 3)
        await asyncio.wait_for(wait_for_fast(), 3)
        manager.clear_initialize_instructions()
        if change == "replacement":
            manager.invalidate_server_definition_caches("plain")
            manager.config_mcp_servers.pop("plain")
        if change == "newer":
            manager._upstream_initialize_instructions_by_server_id["plain"] = "Updated guide"
        if change in ("listed", "empty", "failed"):
            manager._remember_instructions_if_missing(fast, "Older listing")
        if change in ("revised", "retracted", "withdrawn", "rollback", "recovered"):
            next_read.set()
            await manager.ensure_upstream_initialize_instructions_cached(fast)
            if change != "withdrawn":
                manager.clear_initialize_instructions()
            if change == "rollback":
                for server in (fast.model_copy(update={"alias": "other"}), fast):
                    manager.invalidate_server_definition_caches("plain", server)
                    manager.config_mcp_servers["plain"] = server
    finally:
        release.set()
    expected: Final = {
        "refresh": "First guide",
        "replacement": None,
        "newer": "Updated guide",
        "listed": "First guide",
        "withdrawn": None,
        "revised": "Updated guide",
        "retracted": None,
        "rollback": None,
        "empty": None,
        "failed": "Older listing",
        "recovered": "Updated guide",
        "cached": "First guide",
    }
    assert await pending == expected[change]
    if change == "refresh":
        assert not manager._upstream_initialize_instructions_by_server_id


@pytest.mark.asyncio
async def test_cached_instructions_do_not_trigger_a_probe_outside_initialize(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    server: Final = plain_server()
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(server, upstream)
    install_profile_manager(monkeypatch, manager)
    manager._remember_instructions_if_missing(server, "Listed")
    async with gateway._gateway_initialize_instructions_request_scope(None, ["plain"], None, is_initialize=False):
        assert upstream.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["list", "health", "call"])
@pytest.mark.parametrize(
    "newer", ["initialize", "empty", "health", "refresh", "timeout", "empty_health", "empty_call", "empty_list"]
)
async def test_earlier_request_does_not_replace_new_instruction_probe(
    monkeypatch: pytest.MonkeyPatch, operation: str, newer: str
) -> None:
    import httpx2

    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from tests._support.mcp_auth_profiles import ProfileUpstream, plain_server

    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    upstream: Final = ProfileUpstream()
    server: Final = plain_server()

    async def delayed(request: httpx2.Request) -> httpx2.Response:
        response: Final = upstream(request)
        if response.status_code != 200 or not response.content:
            return response
        payload: Final = response.json()
        if "instructions" not in payload["result"]:
            return response
        if not entered.is_set():
            entered.set()
            await release.wait()
            return response
        payload["result"]["instructions"] = "" if newer.startswith("empty") else "new"
        return httpx2.Response(200, json=payload)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(delayed))
    manager.config_mcp_servers = {"plain": server}
    manager.tool_name_to_mcp_server_name_mapping = {"add": "plain", "plain-add": "plain"}
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)

    async def start() -> None:
        async with manager.catalog.operation():
            if operation == "list":
                assert (await manager.get_tools_page(server)).tools
            elif operation == "health":
                assert (await manager.health_check_server("plain")).status == "healthy"
            else:
                assert (await manager.call_tool("plain", "add", {})).content

    pending: Final = asyncio.create_task(start())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        if newer in ("health", "empty_health"):
            assert (await manager.health_check_server("plain")).status == "healthy"
        elif newer == "empty_call":
            assert (await manager.call_tool("plain", "add", {})).content
        elif newer == "empty_list":
            assert (await manager.get_tools_page(server, extra_headers={"X-Read": "second"})).tools
        elif newer == "refresh":
            manager.clear_initialize_instructions()
        elif newer == "timeout":
            replacement: Final = server.model_copy(update={"timeout": 10.0})
            manager.invalidate_server_definition_caches("plain", replacement)
            manager.config_mcp_servers["plain"] = replacement
        else:
            await manager.ensure_upstream_initialize_instructions_cached(server)
    finally:
        release.set()
        await pending
    expected: Final = {
        "empty": None,
        "empty_health": None,
        "empty_list": None,
        "empty_call": None,
        "refresh": "instructions for anonymous",
        "timeout": "instructions for anonymous",
    }.get(newer, "new")
    assert mcp_operations._merge_gateway_initialize_instructions([server]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", ["none", "first", "follower", "all"])
async def test_concurrent_initializations_share_one_instruction_probe(
    monkeypatch: pytest.MonkeyPatch, cancel: str
) -> None:
    import httpx2

    from litellm.proxy.mcp_server import server as gateway
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server

    server: Final = plain_server()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    stopped: Final = asyncio.Event()
    closed: Final = asyncio.Event()
    upstream: Final = ProfileUpstream()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE" and request.headers.get("mcp-session-id") == "test-session":
            closed.set()
            return httpx2.Response(204)
        response: Final = upstream(request)
        if request.method == "POST" and response.status_code == 200:
            response.headers["mcp-session-id"] = "test-session"
            entered.set()
            try:
                await release.wait()
            finally:
                stopped.set()
        return response

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    manager.config_mcp_servers = {"plain": server}
    install_profile_manager(monkeypatch, manager)
    source: Final = gateway._InstructionSource([server], manager.server_definition_version)
    module: Final = "litellm.proxy.mcp_server.mcp_server_manager"
    monkeypatch.setattr(f"{module}.time", SimpleNamespace(monotonic=lambda: 100.0))
    first: Final = asyncio.create_task(source.resolve())
    await asyncio.wait_for(entered.wait(), 2)
    manager.refresh_instruction_text()
    # Even when the timeout callback is pending, there must be just one owner.
    monkeypatch.setattr(f"{module}.time", SimpleNamespace(monotonic=lambda: 200.0))
    others: Final = [asyncio.create_task(source.resolve()) for _ in range(23)]
    try:
        # Let each new request run its per-server lookup before releasing the upstream.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        if cancel in ("first", "all"):
            first.cancel()
        if cancel == "follower":
            others[0].cancel()
        if cancel == "all":
            for other in others:
                other.cancel()
            await asyncio.gather(first, *others, return_exceptions=True)
        elif cancel != "none":
            with pytest.raises(asyncio.CancelledError):
                await (first if cancel == "first" else others[0])
            assert not stopped.is_set()
    finally:
        release.set()
        results: Final = await asyncio.gather(first, *others, return_exceptions=True)
    await asyncio.wait_for(closed.wait(), 2)
    assert await source.resolve() == "instructions for anonymous"
    assert len(upstream.authorizations("initialize")) == 1
    for index, result in enumerate(results):
        if cancel == "all" or (cancel == "first" and index == 0) or (cancel == "follower" and index == 1):
            assert isinstance(result, asyncio.CancelledError)
        else:
            assert result == "instructions for anonymous"


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True], ids=["timeout", "replacement"])
async def test_config_reload_during_instruction_probe(monkeypatch: pytest.MonkeyPatch, replace: bool) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager

    upstream: Final = ProfileUpstream()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def delayed(request: httpx2.Request) -> httpx2.Response:
        entered.set()
        await release.wait()
        return upstream(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(delayed))
    install_profile_manager(monkeypatch, manager)

    async def load(url: str, timeout: float) -> None:
        await manager.load_servers_from_config(
            {"plain": {"server_id": "plain", "url": url, "transport": MCPTransport.http, "timeout": timeout}}
        )

    url: Final = "https://plain.example.com/mcp"
    await load(url, 5.0)
    source: Final = gateway._InstructionSource([manager.config_mcp_servers["plain"]], manager.server_definition_version)
    pending: Final = asyncio.create_task(source.resolve())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await load("https://other.example.com/mcp" if replace else url, 12.0)
    finally:
        release.set()
    expected: Final = None if replace else "instructions for anonymous"
    assert await pending == expected
    assert manager.upstream_instructions("plain", None) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("guide", ["revised", "", "first"])
async def test_timeout_edit_while_initialize_waits_preserves_latest_instructions(
    monkeypatch: pytest.MonkeyPatch, guide: str
) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server

    server: Final = plain_server()
    sibling: Final = server.model_copy(
        update={"server_id": "slow", "alias": "slow", "url": "https://slow.example.com/mcp"}
    )
    release: Final = asyncio.Event()
    upstream: Final = ProfileUpstream()
    updated: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "slow.example.com":
            await release.wait()
            return httpx2.Response(503)
        response: Final = upstream(request)
        if response.status_code != 200 or not response.content:
            return response
        payload: Final = response.json()
        if "instructions" in payload["result"]:
            payload["result"]["instructions"] = guide if updated.is_set() else "first"
        return httpx2.Response(200, json=payload)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    manager.registry = {"plain": server, "slow": sibling}
    install_profile_manager(monkeypatch, manager)
    source: Final = gateway._InstructionSource([server, sibling], manager.server_definition_version)

    async def wait_for_first() -> None:
        while manager.upstream_instructions("plain", None) != "first":
            await asyncio.sleep(0)

    pending: Final = asyncio.create_task(source.resolve())
    try:
        await asyncio.wait_for(wait_for_first(), 3)
        updated.set()
        assert (await manager.health_check_server("plain")).status == "healthy"
        assert manager.upstream_instructions("plain", None) == (guide or None)
        replacement: Final = server.model_copy(update={"timeout": 19.0})
        manager.invalidate_server_definition_caches("plain", replacement)
        manager.registry = {"plain": replacement, "slow": sibling}
    finally:
        release.set()
    assert await pending == (guide or None)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["Later guide", ""])
async def test_initialize_keeps_later_health_reply_when_refresh_precedes_older_response(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server

    upstream: Final = ProfileUpstream()
    server: Final = plain_server()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def delayed(request: httpx2.Request) -> httpx2.Response:
        response: Final = upstream(request)
        if response.status_code != 200 or not response.content:
            return response
        payload: Final = response.json()
        if "instructions" not in payload["result"]:
            return response
        if not entered.is_set():
            entered.set()
            await release.wait()
            return response
        payload["result"]["instructions"] = reply
        return httpx2.Response(200, json=payload)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(delayed))
    manager.config_mcp_servers = {"plain": server}
    install_profile_manager(monkeypatch, manager)
    source: Final = gateway._InstructionSource([server], manager.server_definition_version)
    pending: Final = asyncio.create_task(source.resolve())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        assert (await manager.health_check_server("plain")).status == "healthy"
        assert manager.upstream_instructions("plain", None) == (reply or None)
        manager.clear_initialize_instructions()
        manager._remember_instructions_if_missing(server, "Outdated listing")
    finally:
        release.set()
    assert await pending == (reply or None)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["timeout", "url", "alias"])
async def test_upstream_instructions_survive_only_a_timeout_edit(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    from litellm.proxy.mcp_server import server as gateway
    from tests._support.mcp_auth_profiles import ProfileUpstream, install_profile_manager, plain_server, profile_manager

    original: Final = plain_server()
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(original, upstream)
    install_profile_manager(monkeypatch, manager)
    source: Final = gateway._InstructionSource([original], manager.server_definition_version)
    updates: Final = {"timeout": 9.0, "url": "https://replacement.example.com/mcp", "alias": "renamed"}
    manager.invalidate_server_definition_caches(original.server_id)
    manager.config_mcp_servers[original.server_id] = original.model_copy(
        update={change: updates[change], "updated_at": datetime(2026, 12, 1)}
    )

    assert await source.resolve() == ("instructions for anonymous" if change == "timeout" else None)
    assert len(upstream.requests) == (2 if change == "timeout" else 0)
