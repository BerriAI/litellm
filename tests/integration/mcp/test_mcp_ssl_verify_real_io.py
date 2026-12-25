from collections.abc import Iterator
from pathlib import Path
from typing import Final, Literal
from unittest.mock import MagicMock

import httpx2
import pytest
from integration._support.mcp import McpPeer, echo_tool, scripted_peer
from integration._support.tls import server_context, write_self_signed_cert
from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPAuth, MCPAuthType, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

_CALLER_HEADERS: Final = pytest.mark.parametrize(
    "mcp_auth_header", (None, "per-caller header value"), ids=("no_caller_header", "caller_header")
)


@pytest.fixture
def self_signed_peer(tmp_path: Path) -> Iterator[McpPeer]:
    with scripted_peer(echo_tool("echo"), tls=server_context(*write_self_signed_cert(tmp_path))) as peer:
        yield peer


@pytest.fixture
def _active_mcp_request_context() -> Iterator[None]:
    context: Final = ServerRequestContext(
        session=MagicMock(), lifespan_context={}, protocol_version="2025-11-25", method="tools/call", request=None
    )
    token: Final = active_mcp_request_ctx_var.set(context)
    try:
        yield
    finally:
        active_mcp_request_ctx_var.reset(token)


def _proxy_wide_ssl_verify(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("SSL_VERIFY", raising=False)
        return
    monkeypatch.setenv("SSL_VERIFY", value)


async def _manager_serving(
    peer: McpPeer, mcp_info: dict[str, object], auth_type: MCPAuthType | None = None
) -> MCPServerManager:
    manager: Final = MCPServerManager()
    await manager.add_server(
        LiteLLM_MCPServerTable(
            server_id="self-signed",
            server_name="self_signed",
            transport=MCPTransport.http,
            url=peer.url,
            auth_type=auth_type,
            mcp_info=mcp_info,
        )
    )
    return manager


async def _listed_tool_names(
    peer: McpPeer, mcp_info: dict[str, object], mcp_auth_header: str | None
) -> tuple[str, ...]:
    manager: Final = await _manager_serving(peer, mcp_info)
    server: Final = manager.get_mcp_server_by_id("self-signed")
    assert server is not None
    client: Final = await manager.create_mcp_client(server, mcp_auth_header=mcp_auth_header)
    return tuple(tool.name for tool in await client.list_tools(raise_on_error=True))


@_CALLER_HEADERS
@pytest.mark.parametrize(
    ("mcp_info", "proxy_wide"),
    (({"ssl_verify": False}, None), ({}, "False")),
    ids=("server_turns_verification_off", "unset_server_follows_proxy_wide_off"),
)
async def test_a_self_signed_upstream_lists_its_tools_when_verification_is_off_for_it(
    self_signed_peer: McpPeer,
    monkeypatch: pytest.MonkeyPatch,
    mcp_info: dict[str, object],
    proxy_wide: str | None,
    mcp_auth_header: str | None,
) -> None:
    _proxy_wide_ssl_verify(monkeypatch, proxy_wide)

    assert await _listed_tool_names(self_signed_peer, mcp_info, mcp_auth_header) == ("echo",)


@_CALLER_HEADERS
@pytest.mark.parametrize(
    ("mcp_info", "proxy_wide"),
    (({}, None), ({"ssl_verify": True}, "False")),
    ids=("nothing_turns_verification_off", "server_true_beats_proxy_wide_off"),
)
async def test_a_self_signed_upstream_is_refused_before_any_request_while_verification_is_on_for_it(
    self_signed_peer: McpPeer,
    monkeypatch: pytest.MonkeyPatch,
    mcp_info: dict[str, object],
    proxy_wide: str | None,
    mcp_auth_header: str | None,
) -> None:
    _proxy_wide_ssl_verify(monkeypatch, proxy_wide)

    with pytest.raises(httpx2.ConnectError):
        await _listed_tool_names(self_signed_peer, mcp_info, mcp_auth_header)
    assert self_signed_peer.drain() == (), "the upstream received a request over an unverified connection"


@pytest.mark.parametrize(
    ("mcp_info", "auth_type", "expected"),
    (
        ({"ssl_verify": False}, MCPAuth.bearer_token, "reachable"),
        ({"ssl_verify": False}, None, "healthy"),
        ({}, MCPAuth.bearer_token, "unhealthy"),
        ({}, None, "unhealthy"),
    ),
    ids=(
        "flagged_caller_credentials",
        "flagged_no_auth",
        "unflagged_caller_credentials",
        "unflagged_no_auth",
    ),
)
async def test_the_health_check_of_a_self_signed_upstream_follows_its_ssl_verify_flag(
    self_signed_peer: McpPeer,
    monkeypatch: pytest.MonkeyPatch,
    mcp_info: dict[str, object],
    auth_type: MCPAuthType | None,
    expected: Literal["healthy", "reachable", "unhealthy"],
) -> None:
    _proxy_wide_ssl_verify(monkeypatch, None)
    manager: Final = await _manager_serving(self_signed_peer, mcp_info, auth_type)

    checked: Final = await manager.health_check_server("self-signed")

    assert checked.status == expected, checked.health_check_error


async def _echo_in_gateway_session(manager: MCPServerManager, peer: McpPeer, ssl_verify: bool) -> CallToolResult:
    result: Final = await manager._call_regular_mcp_tool(
        mcp_server=MCPServer(
            server_id="self-signed",
            name="self_signed",
            transport=MCPTransport.http,
            url=peer.url,
            mcp_info={"ssl_verify": ssl_verify},
        ),
        original_tool_name="echo",
        arguments={},
        tasks=[],
        mcp_auth_header=None,
        mcp_server_auth_headers=None,
        oauth2_headers=None,
        raw_headers={"mcp-session-id": "gateway-1"},
        proxy_logging_obj=None,
    )
    assert isinstance(result, CallToolResult)
    return result


async def test_turning_verification_back_on_refuses_the_next_call_in_a_live_gateway_session(
    self_signed_peer: McpPeer, monkeypatch: pytest.MonkeyPatch, _active_mcp_request_context: None
) -> None:
    _proxy_wide_ssl_verify(monkeypatch, None)
    manager: Final = MCPServerManager()
    manager.track_gateway_session("gateway-1")
    try:
        unverified: Final = await _echo_in_gateway_session(manager, self_signed_peer, ssl_verify=False)
        assert unverified.is_error is False, unverified.content
        self_signed_peer.drain()

        verified: Final = await _echo_in_gateway_session(manager, self_signed_peer, ssl_verify=True)
    finally:
        await manager.close_all_upstream_sessions()

    assert verified.is_error is True, verified.content
    assert self_signed_peer.drain() == (), "the live session kept sending over the unverified connection"
