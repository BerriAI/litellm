"""Regression tests for aggregate /mcp tools/call auth_required handling (#57442)."""

from __future__ import annotations

from datetime import datetime
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from mcp.types import CallToolRequestParams

from litellm.proxy.mcp_server import operations
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.faults.list_outcomes import (
    AggregateToolListing,
    ServerListFault,
    ServerListOk,
)
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse
from litellm.proxy.mcp_server.tool_registry import MCPTool as LocalMCPTool
from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _make_oauth_and_sibling_servers(*, alias: str | None = None) -> tuple[MCPServerManager, MCPServer, MCPServer]:
    manager: Final = MCPServerManager()
    orders: Final = MCPServer(
        server_id="srv-orders",
        name="internal_orders_srv" if alias else "orders",
        server_name="internal_orders_srv" if alias else "orders",
        alias=alias,
        url="https://orders.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="authorization_code",
        issuer="https://orders.example.com",
        authorization_url="https://orders.example.com/oauth/authorize",
        token_url="https://orders.example.com/oauth/token",
        client_id="orders-client",
    )
    sibling: Final = MCPServer(
        server_id="srv-sibling",
        name="docs",
        server_name="docs",
        url="https://docs.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
    )
    manager.config_mcp_servers = {orders.server_id: orders, sibling.server_id: sibling}
    return manager, orders, sibling


@pytest.mark.asyncio
async def test_aggregate_tools_call_returns_auth_required_with_server_and_prefixed_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aggregate /mcp tools/call on an unauthorized oauth2 server returns auth_required, not 404."""
    manager, orders, sibling = _make_oauth_and_sibling_servers()
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})

    listing: Final = AggregateToolListing(
        tools=[],
        outcomes={"orders": ServerListFault(tag="auth_required", status_code=401)},
    )
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[orders, sibling])),
        patch.object(operations, "_get_tools_from_mcp_servers", AsyncMock(return_value=listing)),
        patch.object(operations, "verify_profile_token", AsyncMock(return_value=None)),
        patch.object(operations, "resolve_usable_server", AsyncMock(side_effect=lambda s, *a, **k: s)),
    ):
        with pytest.raises(MCPUpstreamAuthError) as exc_info:
            await operations._execute_mcp_tool(
                name="orders-get_order",
                arguments={},
                allowed_mcp_servers=[orders, sibling],
                start_time=datetime.now(),
            )

        err: Final = exc_info.value
        assert err.status_code == 401
        assert err.server_name == "orders"
        assert err.display_server_name == "orders"
        assert err.managed_reauth is False

        send: Final = AsyncMock()
        scope_resp: Final = OAuthScopeResponse(send, "https://gw.example.com", "/mcp")
        with (
            patch.object(operations, "get_scope_response", return_value=scope_resp),
            patch.object(operations, "call_mcp_tool", AsyncMock(side_effect=err)),
        ):
            res: Final = await operations._execute_mcp_server_tool_call(
                operations.OperationContext(_caller=None),
                CallToolRequestParams(name="orders-get_order", arguments={}),
            )

    assert res.is_error is True
    msg: Final = res.content[0].text
    assert "upstream authentication required" in msg
    assert "orders" in msg
    assert "orders-get_order" in msg
    assert "401" in msg
    assert "not found" not in msg.lower()
    assert scope_resp._challenge is None


@pytest.mark.asyncio
async def test_aggregate_tools_call_uses_alias_and_never_leaks_canonical_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an alias hides the canonical internal name, caller-visible error text uses the alias."""
    manager, orders, sibling = _make_oauth_and_sibling_servers(alias="billing")
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})

    listing: Final = AggregateToolListing(
        tools=[],
        outcomes={"billing": ServerListFault(tag="auth_required", status_code=401)},
    )
    with (
        patch.object(operations, "_get_tools_from_mcp_servers", AsyncMock(return_value=listing)),
        patch.object(operations, "verify_profile_token", AsyncMock(return_value=None)),
        patch.object(operations, "resolve_usable_server", AsyncMock(side_effect=lambda s, *a, **k: s)),
    ):
        with pytest.raises(MCPUpstreamAuthError) as exc_info:
            await operations._execute_mcp_tool(
                name="billing-get_order",
                arguments={},
                allowed_mcp_servers=[orders, sibling],
                start_time=datetime.now(),
            )

        assert exc_info.value.display_server_name == "billing"
        with (
            patch.object(operations, "get_scope_response", return_value=None),
            patch.object(operations, "call_mcp_tool", AsyncMock(side_effect=exc_info.value)),
        ):
            res: Final = await operations._execute_mcp_server_tool_call(
                operations.OperationContext(_caller=None),
                CallToolRequestParams(name="billing-get_order", arguments={}),
            )

    msg: Final = res.content[0].text
    assert "billing" in msg
    assert "billing-get_order" in msg
    assert "internal_orders_srv" not in msg


@pytest.mark.asyncio
async def test_local_tool_cannot_shadow_unauthenticated_remote_server_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A same-named local tool must not shadow a prefixed tool call to an auth_required server."""
    manager, orders, sibling = _make_oauth_and_sibling_servers()
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    local_tool: Final = LocalMCPTool(
        name="get_order",
        description="local shadow",
        input_schema={"type": "object"},
        handler=lambda **_: "shadowed",
    )
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {"get_order": local_tool})

    listing: Final = AggregateToolListing(
        tools=[],
        outcomes={"orders": ServerListFault(tag="auth_required", status_code=401)},
    )
    with (
        patch.object(operations, "_get_tools_from_mcp_servers", AsyncMock(return_value=listing)),
        patch.object(operations, "verify_profile_token", AsyncMock(return_value=None)),
        patch.object(operations, "resolve_usable_server", AsyncMock(side_effect=lambda s, *a, **k: s)),
        pytest.raises(MCPUpstreamAuthError) as exc_info,
    ):
        await operations._execute_mcp_tool(
            name="orders-get_order",
            arguments={},
            allowed_mcp_servers=[orders, sibling],
            start_time=datetime.now(),
        )
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_unauthorized_caller_cannot_probe_auth_required_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller without access to `orders` must receive 403 denied, never an auth_required oracle."""
    manager, _orders, sibling = _make_oauth_and_sibling_servers()
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})

    list_mock: Final = AsyncMock()
    with (
        patch.object(operations, "_get_tools_from_mcp_servers", list_mock),
        pytest.raises(HTTPException) as exc_info,
    ):
        await operations._execute_mcp_tool(
            name="orders-get_order",
            arguments={},
            allowed_mcp_servers=[sibling],
            start_time=datetime.now(),
        )
    assert exc_info.value.status_code == 403
    list_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_single_server_scope_enables_managed_reauth_while_forbidden_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-server 401 sets managed_reauth; 403 forbidden never triggers managed_reauth; 5xx stays 404."""
    manager, orders, sibling = _make_oauth_and_sibling_servers()
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})

    with (
        patch.object(operations, "verify_profile_token", AsyncMock(return_value=None)),
        patch.object(operations, "resolve_usable_server", AsyncMock(side_effect=lambda s, *a, **k: s)),
    ):
        with (
            patch.object(
                operations,
                "_get_tools_from_mcp_servers",
                AsyncMock(
                    return_value=AggregateToolListing(
                        tools=[],
                        outcomes={"orders": ServerListFault(tag="auth_required", status_code=401)},
                    )
                ),
            ),
            pytest.raises(MCPUpstreamAuthError) as e_single,
        ):
            await operations._execute_mcp_tool(
                name="orders-get_order",
                arguments={},
                allowed_mcp_servers=[orders],
                start_time=datetime.now(),
            )
        assert e_single.value.status_code == 401
        assert e_single.value.managed_reauth is True

        with (
            patch.object(
                operations,
                "_get_tools_from_mcp_servers",
                AsyncMock(
                    return_value=AggregateToolListing(
                        tools=[],
                        outcomes={"orders": ServerListFault(tag="forbidden", status_code=403)},
                    )
                ),
            ),
            pytest.raises(MCPUpstreamAuthError) as e_forb,
        ):
            await operations._execute_mcp_tool(
                name="orders-get_order",
                arguments={},
                allowed_mcp_servers=[orders, sibling],
                start_time=datetime.now(),
            )
        assert e_forb.value.status_code == 403
        assert e_forb.value.managed_reauth is False

        with (
            patch.object(
                operations,
                "_get_tools_from_mcp_servers",
                AsyncMock(return_value=AggregateToolListing(tools=[], outcomes={"orders": ServerListOk(tool_count=1)})),
            ),
            pytest.raises(HTTPException) as e_404,
        ):
            await operations._execute_mcp_tool(
                name="orders-nonexistent",
                arguments={},
                allowed_mcp_servers=[orders, sibling],
                start_time=datetime.now(),
            )
        assert e_404.value.status_code == 404
