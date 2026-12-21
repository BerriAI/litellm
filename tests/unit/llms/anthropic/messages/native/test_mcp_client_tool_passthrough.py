from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.llms.anthropic.messages.native.mcp_handler import (
    anthropic_messages_with_mcp,
)

PATH_RESOLVE = "litellm.responses.mcp.request_context.MCPRequestContext.resolve"
PATH_SPLIT = "litellm.responses.mcp.litellm_proxy_mcp_handler.LiteLLM_Proxy_MCP_Handler.split_mcp_tools"
PATH_PROCESS = (
    "litellm.responses.mcp.litellm_proxy_mcp_handler."
    "LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform"
)
PATH_AUTO = "litellm.responses.mcp.litellm_proxy_mcp_handler.LiteLLM_Proxy_MCP_Handler.should_auto_execute_tools"
PATH_EXEC = "litellm.responses.mcp.litellm_proxy_mcp_handler.LiteLLM_Proxy_MCP_Handler.execute_tool_calls"
PATH_CALL = "litellm.llms.anthropic.messages.native.mcp_handler._AnthropicMessagesCall"
PATH_CLASSIFY = "litellm.llms.anthropic.messages.native.handler.proxy_classifies_tool_uses"

MCP_REFERENCE = {"type": "mcp", "server_url": "litellm_proxy/mcp/math", "require_approval": "never"}
CLIENT_TOOL = {"name": "Read", "description": "Client Read tool"}


def _mock_context() -> MagicMock:
    context = MagicMock()
    context.user_api_key_auth = None
    context.litellm_trace_id = "trace_123"
    context.mcp_auth_header = None
    context.mcp_server_auth_headers = None
    context.request_tags = None
    context.oauth2_headers = None
    context.raw_headers = None
    context.litellm_call_id = "call_123"
    context.guardrail_context = None
    return context


def _mock_mcp_tool(name: str = "mcp_tool_1") -> SimpleNamespace:
    return SimpleNamespace(name=name, description="MCP Tool", input_schema={"type": "object"})


@pytest.mark.asyncio
async def test_mcp_auto_execute_bypasses_client_side_tools():
    """
    Ensure that if a response contains client-native tools (not present in tool_server_map),
    the auto-execution loop breaks early and passes the response back to the client.
    """
    client_tools = [CLIENT_TOOL]
    mcp_tools = [_mock_mcp_tool()]
    mock_tool_server_map = {"mcp_tool_1": "http://localhost/mcp"}

    mock_anthropic_response = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "call_mcp", "name": "mcp_tool_1", "input": {}},
            {
                "type": "tool_use",
                "id": "call_client",
                "name": "Read",
                "input": {"file_path": "test.txt"},
            },
        ],
        "stop_reason": "tool_use",
    }

    with (
        patch(PATH_RESOLVE, return_value=_mock_context()),
        patch(PATH_SPLIT, new_callable=AsyncMock, return_value=([MCP_REFERENCE], client_tools)),
        patch(PATH_PROCESS, new_callable=AsyncMock) as mock_process,
        patch(PATH_AUTO, return_value=True),
        patch(PATH_EXEC, new_callable=AsyncMock) as mock_execute,
        patch(PATH_CALL) as mock_call,
        patch(PATH_CLASSIFY, return_value=False),
    ):
        mock_process.return_value = (mcp_tools, mock_tool_server_map)
        mock_fn = AsyncMock(return_value=mock_anthropic_response)
        mock_call.return_value.fn = mock_fn

        response = await anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "Read test.txt and run image_understand"}],
            model="claude-3-5-sonnet-20241022",
            tools=[MCP_REFERENCE, *client_tools],
        )

        mock_process.assert_called_once()  # proves the auto-execute loop path was reached
        mock_execute.assert_not_called()
        assert response == mock_anthropic_response


@pytest.mark.asyncio
async def test_mcp_auto_execute_runs_server_side_mcp_tools():
    """
    Ensure that if a response contains ONLY server-side MCP tools,
    auto-execution proceeds as expected and returns False for client-side tool check.
    """
    mcp_tools = [_mock_mcp_tool()]
    mock_tool_server_map = {"mcp_tool_1": "http://localhost/mcp"}

    mock_anthropic_response = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "call_mcp", "name": "mcp_tool_1", "input": {}},
        ],
        "stop_reason": "tool_use",
    }

    with (
        patch(PATH_RESOLVE, return_value=_mock_context()),
        patch(PATH_SPLIT, new_callable=AsyncMock, return_value=([MCP_REFERENCE], [])),
        patch(PATH_PROCESS, new_callable=AsyncMock) as mock_process,
        patch(PATH_AUTO, return_value=True),
        patch(PATH_EXEC, new_callable=AsyncMock) as mock_execute,
        patch(PATH_CALL) as mock_call,
        patch(PATH_CLASSIFY, return_value=False),
    ):
        mock_process.return_value = (mcp_tools, mock_tool_server_map)
        mock_execute.return_value = [{"tool_call_id": "call_mcp", "result": "ok"}]

        mock_final_response = {
            "id": "msg_124",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
        }

        mock_fn = AsyncMock(side_effect=[mock_anthropic_response, mock_final_response])
        mock_call.return_value.fn = mock_fn

        response = await anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "run mcp_tool_1"}],
            model="claude-3-5-sonnet-20241022",
            tools=[MCP_REFERENCE],
        )

        mock_execute.assert_called_once()
        assert response == mock_final_response


@pytest.mark.asyncio
async def test_mcp_passthrough_with_empty_tool_server_map():
    """
    Regression: an MCP reference may be attached while zero MCP tools resolve
    (empty tool_server_map). A client-native tool_use turn must then skip
    server-side execution entirely and be returned untouched.
    """
    client_tools = [CLIENT_TOOL]

    mock_anthropic_response = {
        "id": "msg_125",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "call_client", "name": "Read", "input": {"file_path": "a.txt"}},
        ],
        "stop_reason": "tool_use",
    }

    with (
        patch(PATH_RESOLVE, return_value=_mock_context()),
        patch(PATH_SPLIT, new_callable=AsyncMock, return_value=([MCP_REFERENCE], client_tools)),
        patch(PATH_PROCESS, new_callable=AsyncMock) as mock_process,
        patch(PATH_AUTO, return_value=True),
        patch(PATH_EXEC, new_callable=AsyncMock) as mock_execute,
        patch(PATH_CALL) as mock_call,
        patch(PATH_CLASSIFY, return_value=False),
    ):
        mock_process.return_value = ([], {})  # MCP server attached but resolves to no tools
        mock_fn = AsyncMock(return_value=mock_anthropic_response)
        mock_call.return_value.fn = mock_fn

        response = await anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "Read a.txt"}],
            model="claude-3-5-sonnet-20241022",
            tools=[MCP_REFERENCE, *client_tools],
        )

        mock_process.assert_called_once()  # proves the auto-execute loop path was reached
        mock_execute.assert_not_called()
        assert response == mock_anthropic_response
