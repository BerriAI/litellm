"""Unit tests for native MCP Tool Search in /v1/responses."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
from litellm.types.llms.openai import ResponsesAPIResponse


def _make_auth(*, mcp_tool_search_enabled: bool) -> Any:
    return SimpleNamespace(
        api_key="sk-test",
        user_id="user-1",
        team_id="team-1",
        object_permission=SimpleNamespace(mcp_tool_search_enabled=mcp_tool_search_enabled),
    )


def _make_responses_api_response(
    *,
    response_id: str,
    tool_calls: list[dict[str, Any]] | None = None,
    text: str | None = None,
) -> ResponsesAPIResponse:
    output: list[dict[str, Any]] = []
    if tool_calls:
        for tc in tool_calls:
            output.append(
                {
                    "type": "function_call",
                    "id": tc["id"],
                    "call_id": tc["call_id"],
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"]),
                }
            )
    if text is not None:
        output.append(
            {
                "type": "message",
                "id": f"msg_{response_id}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    return ResponsesAPIResponse.model_validate(
        {
            "id": response_id,
            "object": "response",
            "created_at": 1700000000,
            "model": "gpt-4o",
            "status": "completed",
            "output": output,
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }
    )


def test_virtual_tool_definitions_exposed_when_enabled() -> None:
    auth_enabled = _make_auth(mcp_tool_search_enabled=True)
    auth_disabled = _make_auth(mcp_tool_search_enabled=False)

    assert LiteLLM_Proxy_MCP_Handler.is_mcp_tool_search_enabled(auth_enabled) is True
    assert LiteLLM_Proxy_MCP_Handler.is_mcp_tool_search_enabled(auth_disabled) is False
    assert LiteLLM_Proxy_MCP_Handler.is_mcp_tool_search_enabled(None) is False

    tools = LiteLLM_Proxy_MCP_Handler.get_virtual_tool_search_openai_tools()
    names = [t["name"] for t in tools]
    assert names == ["mcp_tool_search", "mcp_tool_call"]
    assert all(t["type"] == "function" for t in tools)


def test_extract_scoped_mcp_servers() -> None:
    assert (
        LiteLLM_Proxy_MCP_Handler.extract_scoped_mcp_servers([{"type": "mcp", "server_url": "litellm_proxy"}]) is None
    )
    assert LiteLLM_Proxy_MCP_Handler.extract_scoped_mcp_servers(
        [
            {"type": "mcp", "server_url": "litellm_proxy/mcp/github"},
            {"type": "mcp", "server_url": "litellm_proxy/mcp/slack"},
        ]
    ) == ["github", "slack"]
    assert LiteLLM_Proxy_MCP_Handler.extract_scoped_mcp_servers([]) is None


@pytest.mark.asyncio
async def test_execute_tool_calls_routes_search_and_call_with_server_scoping() -> None:
    auth = _make_auth(mcp_tool_search_enabled=True)
    search_mock = AsyncMock(
        return_value=CallToolResult(
            content=[TextContent(type="text", text='{"tools": [{"name": "github_create_issue"}]}')],
            is_error=False,
        )
    )
    call_mock = AsyncMock(
        return_value=CallToolResult(
            content=[TextContent(type="text", text='{"issue_number": 42}')],
            is_error=False,
        )
    )

    with (
        patch("litellm.proxy.mcp_server.tool_search.handle_mcp_tool_search", search_mock),
        patch("litellm.proxy.mcp_server.tool_search.handle_mcp_tool_call", call_mock),
        patch("litellm.proxy.hooks.parallel_request_limiter_v3.mark_parallel_slot_reused_by_tool_calls"),
    ):
        results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={},
            tool_calls=[
                SimpleNamespace(
                    name="mcp_tool_search",
                    arguments=json.dumps({"query": "create github issue", "top_k": 3}),
                    call_id="call_search_1",
                ),
                SimpleNamespace(
                    name="mcp_tool_call",
                    arguments=json.dumps({"tool_name": "github_create_issue", "arguments": {"title": "Bug"}}),
                    call_id="call_exec_1",
                ),
            ],
            user_api_key_auth=auth,
            mcp_servers=["github"],
        )

    assert len(results) == 2
    assert results[0]["tool_call_id"] == "call_search_1"
    assert "github_create_issue" in results[0]["result"]
    assert results[1]["tool_call_id"] == "call_exec_1"
    assert "42" in results[1]["result"]

    search_mock.assert_awaited_once()
    assert search_mock.await_args is not None
    assert search_mock.await_args.kwargs["mcp_servers"] == ["github"]
    assert search_mock.await_args.kwargs["user_api_key_dict"] is auth

    call_mock.assert_awaited_once()
    assert call_mock.await_args is not None
    assert call_mock.await_args.kwargs["mcp_servers"] == ["github"]
    assert call_mock.await_args.kwargs["tool_name"] == "github_create_issue"
    assert call_mock.await_args.kwargs["arguments"] == {"title": "Bug"}


@pytest.mark.asyncio
async def test_responses_multi_step_mcp_tool_search_loop() -> None:
    from litellm.responses.main import aresponses

    auth = _make_auth(mcp_tool_search_enabled=True)

    round1_resp = _make_responses_api_response(
        response_id="resp_1",
        tool_calls=[
            {
                "id": "fc_1",
                "call_id": "call_1",
                "name": "mcp_tool_search",
                "arguments": {"query": "weather", "top_k": 5},
            }
        ],
    )
    round2_resp = _make_responses_api_response(
        response_id="resp_2",
        tool_calls=[
            {
                "id": "fc_2",
                "call_id": "call_2",
                "name": "mcp_tool_call",
                "arguments": {"tool_name": "get_weather", "arguments": {"city": "NYC"}},
            }
        ],
    )
    round3_resp = _make_responses_api_response(
        response_id="resp_3",
        text="It is sunny in NYC.",
    )

    mock_aresponses = AsyncMock(side_effect=[round1_resp, round2_resp, round3_resp])
    search_mock = AsyncMock(
        return_value=CallToolResult(
            content=[TextContent(type="text", text='{"tools": [{"name": "get_weather"}]}')],
            is_error=False,
        )
    )
    call_mock = AsyncMock(
        return_value=CallToolResult(
            content=[TextContent(type="text", text='{"temp": 72}')],
            is_error=False,
        )
    )
    process_catalog_mock = AsyncMock()

    with (
        patch("litellm.responses.main.aresponses", mock_aresponses),
        patch(
            "litellm.responses.mcp.litellm_proxy_mcp_handler.LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform",
            process_catalog_mock,
        ),
        patch("litellm.proxy.mcp_server.tool_search.handle_mcp_tool_search", search_mock),
        patch("litellm.proxy.mcp_server.tool_search.handle_mcp_tool_call", call_mock),
        patch("litellm.proxy.hooks.parallel_request_limiter_v3.mark_parallel_slot_reused_by_tool_calls"),
    ):
        final = await aresponses(
            model="gpt-4o",
            input="What is the weather in NYC?",
            tools=[{"type": "mcp", "server_label": "litellm", "server_url": "litellm_proxy/mcp/weather"}],
            user_api_key_auth=auth,
        )

    assert isinstance(final, ResponsesAPIResponse)
    assert final.id == "resp_3"
    # Raw catalog must NOT be fetched upfront when mcp_tool_search_enabled=True
    process_catalog_mock.assert_not_awaited()
    # Initial call should receive virtual tools only
    first_call_tools = mock_aresponses.await_args_list[0].kwargs["tools"]
    assert [t["name"] for t in first_call_tools] == ["mcp_tool_search", "mcp_tool_call"]
    assert mock_aresponses.await_count == 3
    search_mock.assert_awaited_once()
    call_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_responses_disabled_preserves_full_catalog_behavior() -> None:
    from litellm.responses.main import aresponses

    auth = _make_auth(mcp_tool_search_enabled=False)
    catalog_tool = MagicMock()
    catalog_tool.name = "get_weather"
    catalog_tool.description = "Get weather"
    catalog_tool.inputSchema = {"type": "object", "properties": {}}

    process_catalog_mock = AsyncMock(return_value=([catalog_tool], {"get_weather": "weather"}))
    final_resp = _make_responses_api_response(response_id="resp_1", text="Done")
    mock_aresponses = AsyncMock(return_value=final_resp)

    with (
        patch("litellm.responses.main.aresponses", mock_aresponses),
        patch(
            "litellm.responses.mcp.litellm_proxy_mcp_handler.LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform",
            process_catalog_mock,
        ),
    ):
        final = await aresponses(
            model="gpt-4o",
            input="Hi",
            tools=[{"type": "mcp", "server_label": "litellm", "server_url": "litellm_proxy"}],
            user_api_key_auth=auth,
        )

    assert isinstance(final, ResponsesAPIResponse)
    process_catalog_mock.assert_awaited_once()
    first_call_tools = mock_aresponses.await_args_list[0].kwargs["tools"]
    assert [t["name"] for t in first_call_tools] == ["get_weather"]
