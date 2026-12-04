from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.context import ServerRequestContext

from litellm.proxy._types import LiteLLM_MCPServerTable
from litellm.proxy.mcp_server.client_meta import (
    MAX_FORWARDED_META_BYTES,
    client_meta_for_upstream,
)
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _server(forward: bool) -> SimpleNamespace:
    return SimpleNamespace(name="srv", forward_client_meta=forward)


CLIENT_META = {
    "openai/session": "v1/abc",
    "openai/userLocation": {"city": "London"},
    "progressToken": 7,
    "traceparent": "00-aaaa-bbbb-01",
    "tracestate": "x=y",
    "baggage": "litellm.team.id=spoof",
    "io.modelcontextprotocol/clientInfo": {"name": "chatgpt", "version": "1"},
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
}


def test_off_by_default():
    assert client_meta_for_upstream(_server(False), SimpleNamespace(meta=CLIENT_META)) is None


def test_forwards_only_custom_keys():
    assert client_meta_for_upstream(_server(True), SimpleNamespace(meta=CLIENT_META)) == {
        "openai/session": "v1/abc",
        "openai/userLocation": {"city": "London"},
    }


@pytest.mark.parametrize("ctx", [None, SimpleNamespace(meta=None), SimpleNamespace(meta={})])
def test_no_request_or_no_meta(ctx):
    assert client_meta_for_upstream(_server(True), ctx) is None


def test_only_reserved_keys_gives_none():
    ctx = SimpleNamespace(meta={"progressToken": 1, "io.modelcontextprotocol/clientInfo": {}})
    assert client_meta_for_upstream(_server(True), ctx) is None


def test_oversized_meta_is_dropped_whole():
    big = {"openai/blob": "x" * (MAX_FORWARDED_META_BYTES + 1), "openai/session": "v1/abc"}
    assert client_meta_for_upstream(_server(True), SimpleNamespace(meta=big)) is None


def test_result_is_a_copy():
    meta = {"openai/session": "v1/abc"}
    out = client_meta_for_upstream(_server(True), SimpleNamespace(meta=meta))
    out["openai/session"] = "changed"
    assert meta["openai/session"] == "v1/abc"


class _UpstreamProbe:
    def __init__(self) -> None:
        self.received_meta: list[dict[str, object] | None] = []

    async def call_tool(self, params, **_: object) -> str:
        self.received_meta.append(params.meta)
        return "ok"


async def _upstream_meta_for_tool_call(server: MCPServer) -> dict[str, object] | None:
    manager = MCPServerManager()
    probe = _UpstreamProbe()
    context_token = active_mcp_request_ctx_var.set(
        ServerRequestContext(
            session=AsyncMock(),
            lifespan_context={},
            protocol_version="2025-11-25",
            method="tools/call",
            request=None,
            meta=CLIENT_META,
        )
    )
    try:
        with patch.object(manager, "create_mcp_client", AsyncMock(return_value=probe)):
            await manager._call_regular_mcp_tool(
                mcp_server=server,
                original_tool_name="tool",
                arguments={},
                tasks=[],
                mcp_auth_header=None,
                mcp_server_auth_headers=None,
                oauth2_headers=None,
                raw_headers=None,
                proxy_logging_obj=None,
            )
    finally:
        active_mcp_request_ctx_var.reset(context_token)
    (meta,) = probe.received_meta
    return meta


def _table_row(**overrides: object) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable(
        server_id="srv",
        server_name="srv",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        **overrides,
    )


@pytest.mark.asyncio
async def test_tool_call_sends_client_meta_upstream_for_database_server_with_flag_on():
    server = await MCPServerManager().build_mcp_server_from_table(_table_row(forward_client_meta=True))
    assert await _upstream_meta_for_tool_call(server) == {
        "openai/session": "v1/abc",
        "openai/userLocation": {"city": "London"},
    }


@pytest.mark.asyncio
async def test_tool_call_sends_no_client_meta_upstream_for_database_server_by_default():
    server = await MCPServerManager().build_mcp_server_from_table(_table_row())
    assert await _upstream_meta_for_tool_call(server) is None


@pytest.mark.asyncio
async def test_tool_call_sends_client_meta_upstream_for_config_server_with_flag_on():
    manager = MCPServerManager()
    await manager.load_servers_from_config(
        {"srv": {"url": "https://example.com/mcp", "transport": "http", "forward_client_meta": True}}
    )
    (server,) = manager.config_mcp_servers.values()
    assert await _upstream_meta_for_tool_call(server) == {
        "openai/session": "v1/abc",
        "openai/userLocation": {"city": "London"},
    }


@pytest.mark.parametrize("flag", [True, False])
def test_flag_survives_round_trip_to_api_response(flag: bool):
    server = MCPServer(
        server_id="srv",
        name="srv",
        server_name="srv",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        forward_client_meta=flag,
    )
    assert MCPServerManager().build_mcp_server_table(server).forward_client_meta is flag
