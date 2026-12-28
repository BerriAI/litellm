from typing import Final

import pytest
from mcp.types import TextContent

import litellm
from litellm.proxy import proxy_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.memory_tools import MEMORY_ID, BuiltinMemoryServer, _result
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def test_native_memory_coexists_with_an_upstream_memory_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    manager = MCPServerManager()
    upstream = MCPServer(
        server_id="upstream",
        name="memory",
        server_name="memory",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
    )
    manager.registry[upstream.server_id] = upstream
    assert isinstance(manager.get_mcp_server_by_id(MEMORY_ID), BuiltinMemoryServer)
    assert manager.get_mcp_server_from_tool_name("save_knowledge") is None
    manager.tool_name_to_mcp_server_name_mapping["save_knowledge"] = upstream.name
    assert manager.get_mcp_server_from_tool_name("save_knowledge") is upstream


def test_memory_result_keeps_unicode_readable() -> None:
    result: Final = _result({"content": "София 東京"})
    assert result.content == [TextContent(type="text", text='{"content":"София 東京"}')]
