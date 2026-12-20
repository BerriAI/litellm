import pytest

import litellm
from litellm.proxy import proxy_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.memory_tools import MEMORY_ID, BuiltinMemoryServer
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def test_native_memory_coexists_with_an_upstream_memory_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "memory_content_search_enabled", True)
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


@pytest.mark.asyncio
async def test_autonomous_agent_can_discover_only_authorized_memory_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    from litellm.proxy.mcp_server.memory_tools import memory_definitions
    from litellm.types.agents import AgentResponse

    monkeypatch.setattr(litellm, "memory_content_search_enabled", True)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    agent = UserAPIKeyAuth(agent_id="release")
    agent.managed_agent_policy = AgentResponse(agent_id="release", agent_name="Release", agent_card_params={})

    async def grants(*args: object, **kwargs: object) -> list[str]:
        return [MEMORY_ID]

    async def allowed_tools(*args: object, **kwargs: object) -> list[str]:
        return ["search_knowledge"]

    monkeypatch.setattr(MCPRequestHandler, "get_allowed_mcp_servers", grants)
    monkeypatch.setattr(MCPRequestHandler, "get_allowed_tools_for_server", allowed_tools)
    assert [tool.name for tool in await memory_definitions(agent, None)] == ["search_knowledge"]
    assert not await memory_definitions(UserAPIKeyAuth(agent_id="release"), None)
