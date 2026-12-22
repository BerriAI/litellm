"""
Tests for MCP End User Permission Guardrail Hook
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


from litellm.exceptions import GuardrailRaisedException
from litellm.proxy._types import LiteLLM_ObjectPermissionTable
from litellm.proxy.guardrails.guardrail_hooks.mcp_end_user_permission import (
    MCPEndUserPermissionGuardrail,
)
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Function,
    Message,
    ModelResponse,
)


UUID_SERVER_ID = "3f0c9a52-6a1d-4c3e-9b57-0d2f6f1c8e11"


@pytest.fixture(autouse=True)
def registered_servers():
    servers = {
        **{
            f"id-{name}": MCPServer(server_id=f"id-{name}", name=name, server_name=name, transport="http")
            for name in ("github", "slack", "jira")
        },
        UUID_SERVER_ID: MCPServer(server_id=UUID_SERVER_ID, name=UUID_SERVER_ID, transport="http"),
    }
    with patch.object(global_mcp_server_manager, "get_registry", return_value=servers):
        yield


async def _surviving_tools(tool_names, **permission):
    end_user = MagicMock(object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="perm-1", **permission))
    with patch.object(MCPEndUserPermissionGuardrail, "_fetch_end_user_object", return_value=end_user):
        result = await MCPEndUserPermissionGuardrail().apply_guardrail(
            inputs={"tools": [{"type": "function", "function": {"name": name}} for name in tool_names]},
            request_data={"user_api_key_end_user_id": "end-user-123"},
            input_type="request",
        )
    return [tool["function"]["name"] for tool in result["tools"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["id-github", "github"])
async def test_server_granted_by_id_or_name_keeps_only_its_tools(entry):
    survivors = await _surviving_tools(["github-create_issue", "slack-send_message"], mcp_servers=[entry])
    assert survivors == ["github-create_issue"]


@pytest.mark.asyncio
async def test_server_granted_through_access_group_keeps_only_its_tools():
    with patch.object(MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=["id-github"])):
        survivors = await _surviving_tools(["github-create_issue", "slack-send_message"], mcp_access_groups=["support"])
    assert survivors == ["github-create_issue"]


@pytest.mark.asyncio
async def test_client_function_with_hyphen_is_not_treated_as_an_mcp_tool():
    survivors = await _surviving_tools(["get-weather", "slack-send_message"], mcp_servers=["id-github"])
    assert survivors == ["get-weather"]


@pytest.mark.asyncio
@pytest.mark.parametrize("granted, kept", [(UUID_SERVER_ID, True), ("id-github", False)])
async def test_server_whose_prefix_contains_the_separator(granted, kept):
    tool_name = f"{UUID_SERVER_ID}-search_docs"
    assert await _surviving_tools([tool_name], mcp_servers=[granted]) == ([tool_name] if kept else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("granted, kept", [("id-slack", True), ("id-github", False)])
async def test_unprefixed_mcp_tool_with_hyphen_follows_its_server(granted, kept):
    routes = {"close-account": "slack", "search": "slack"}
    with patch.dict(global_mcp_server_manager.tool_name_to_mcp_server_name_mapping, routes):
        survivors = await _surviving_tools(["close-account", "search"], mcp_servers=[granted])
    assert survivors == (["close-account", "search"] if kept else ["search"])


@pytest.mark.asyncio
async def test_grant_that_matches_no_server_still_removes_mcp_tools():
    assert await _surviving_tools(["github-create_issue", "search"], mcp_servers=["deleted-server"]) == ["search"]


class TestMCPEndUserPermissionGuardrail:
    """Test the MCP End User Permission Guardrail"""

    @pytest.mark.asyncio
    async def test_apply_guardrail_no_end_user(self):
        """Test guardrail when no end_user_id is present"""
        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs with MCP tools
        inputs = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "github-create_issue",
                        "description": "Create an issue",
                    },
                }
            ]
        }

        request_data = {}

        # Should pass through all tools when no end_user_id
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

        assert len(result.get("tools", [])) == 1
        assert result["tools"][0]["function"]["name"] == "github-create_issue"

    @pytest.mark.asyncio
    async def test_apply_guardrail_with_authorized_tools(self):
        """Test guardrail when end user has access to MCP servers"""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs with multiple tools
        inputs = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "github-create_issue",
                        "description": "Create an issue",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "slack-send_message",
                        "description": "Send a message",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Regular search tool",
                    },
                },
            ]
        }

        request_data = {"user_api_key_end_user_id": "end-user-123"}

        # Mock fetching end user object with permissions
        with patch.object(
            MCPEndUserPermissionGuardrail,
            "_fetch_end_user_object",
            return_value=MagicMock(
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-1",
                    mcp_servers=["github", "slack"],
                )
            ),
        ):
            result = await guardrail.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="request",
            )

            # Should keep all authorized MCP tools + non-MCP tools
            assert len(result.get("tools", [])) == 3

    @pytest.mark.asyncio
    async def test_apply_guardrail_with_unauthorized_tools(self):
        """Test guardrail filters out unauthorized MCP tools"""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs with tools where end user only has access to some
        inputs = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "github-create_issue",
                        "description": "Create an issue",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "slack-send_message",
                        "description": "Send a message",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "jira-create_ticket",
                        "description": "Create a ticket",
                    },
                },
            ]
        }

        request_data = {"user_api_key_end_user_id": "end-user-123"}

        # Mock fetching end user object with limited permissions (only slack and jira)
        with patch.object(
            MCPEndUserPermissionGuardrail,
            "_fetch_end_user_object",
            return_value=MagicMock(
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-1",
                    mcp_servers=["slack", "jira"],
                )
            ),
        ):
            result = await guardrail.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="request",
            )

            # Should filter out github tool
            assert len(result.get("tools", [])) == 2
            tool_names = [t["function"]["name"] for t in result["tools"]]
            assert "slack-send_message" in tool_names
            assert "jira-create_ticket" in tool_names
            assert "github-create_issue" not in tool_names

    @pytest.mark.asyncio
    async def test_apply_guardrail_no_permissions_configured(self):
        """Test guardrail when end user has no MCP permissions configured"""
        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs with MCP tools
        inputs = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "github-create_issue",
                        "description": "Create an issue",
                    },
                }
            ]
        }

        request_data = {"user_api_key_end_user_id": "end-user-123"}

        # Mock fetching end user object with no object_permission
        with patch.object(
            MCPEndUserPermissionGuardrail,
            "_fetch_end_user_object",
            return_value=MagicMock(object_permission=None),
        ):
            result = await guardrail.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="request",
            )

            # Should pass through all tools when no permissions configured
            assert len(result.get("tools", [])) == 1
            assert result["tools"][0]["function"]["name"] == "github-create_issue"

    @pytest.mark.asyncio
    async def test_apply_guardrail_with_non_mcp_tools(self):
        """Test guardrail passes through non-MCP tools"""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs with non-MCP tools
        inputs = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Search tool",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "description": "Calculate something",
                    },
                },
            ]
        }

        request_data = {"user_api_key_end_user_id": "end-user-123"}

        # Mock fetching end user object with MCP restrictions
        with patch.object(
            MCPEndUserPermissionGuardrail,
            "_fetch_end_user_object",
            return_value=MagicMock(
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-1",
                    mcp_servers=["github"],
                )
            ),
        ):
            result = await guardrail.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="request",
            )

            # Should keep all non-MCP tools even with MCP restrictions
            assert len(result.get("tools", [])) == 2

    @pytest.mark.asyncio
    async def test_apply_guardrail_with_mixed_tools(self):
        """Test guardrail with both MCP and non-MCP tools"""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs with both MCP and non-MCP tools
        inputs = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "github-create_issue",
                        "description": "Create an issue",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Search tool",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "slack-send_message",
                        "description": "Send a message",
                    },
                },
            ]
        }

        request_data = {"user_api_key_end_user_id": "end-user-123"}

        # Mock fetching end user object - only has access to slack
        with patch.object(
            MCPEndUserPermissionGuardrail,
            "_fetch_end_user_object",
            return_value=MagicMock(
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-1",
                    mcp_servers=["slack"],
                )
            ),
        ):
            result = await guardrail.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="request",
            )

            # Should keep slack MCP tool and non-MCP search tool, filter out github
            assert len(result.get("tools", [])) == 2
            tool_names = [t["function"]["name"] for t in result["tools"]]
            assert "search" in tool_names
            assert "slack-send_message" in tool_names
            assert "github-create_issue" not in tool_names

    @pytest.mark.asyncio
    async def test_apply_guardrail_no_tools_in_request(self):
        """Test guardrail when request has no tools"""
        guardrail = MCPEndUserPermissionGuardrail()

        # Create inputs without tools
        inputs = {"model": "gpt-4", "messages": [{"role": "user", "content": "test"}]}

        request_data = {"user_api_key_end_user_id": "end-user-123"}

        # Should pass through unchanged
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

        assert result == inputs
        assert "tools" not in result
