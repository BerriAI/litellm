import asyncio
import contextvars
import copy
import importlib
import json
import logging
import pickle
import sys
import types
from types import MappingProxyType
from collections.abc import Awaitable, AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
import pytest_asyncio
import respx
from fastapi import HTTPException
from mcp.types import CallToolResult, ListToolsResult, TextContent
from mcp.types import Tool as MCPTool
from openai.types.responses.tool_param import Mcp

import litellm
from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.redact_messages import KEEP_MCP_TOOL_ARGUMENTS
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.common_utils.state_cache import StateCache
from litellm._internal_context import reporting_nested_tool_call_failure
from litellm.proxy.mcp_server import operations as mcp_operations
from litellm.proxy.mcp_server.exceptions import MCPToolResultError
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.mcp_server.utils import build_synthetic_mcp_request
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing
from litellm.proxy.mcp_server.mcp_server_manager import ListedToolsCaller, MCPServerManager
from litellm.proxy._types import UI_TEAM_ID, AlertType, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTableCachedObj
from litellm.proxy.mcp_server.ui_session_utils import GrantedToolsetIds, granted_toolset_ids
from litellm.proxy.mcp_server.utils import add_server_prefix_to_name, get_server_prefix
from litellm.types.mcp_server.mcp_toolset import MCPToolset
from litellm.litellm_core_utils.core_helpers import budget_reservation_from_metadata
from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
from litellm.responses import main as responses_main
from litellm.responses.mcp import litellm_proxy_mcp_handler as mcp_handler_module
from litellm.responses.mcp.litellm_proxy_mcp_handler import (
    LiteLLM_Proxy_MCP_Handler,
    MCPGatewayListing,
)
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
from tests._support.rust_parallel_request_limiter import PROXY_MaxParallelRequestsHandler_v3
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.responses.main import OutputFunctionToolCall
from litellm.types.llms.base import HiddenParams
from litellm.types.mcp import MCPPostCallResponseObject
from litellm.types.utils import CallTypes, CallTypesLiteral, GenericGuardrailAPIInputs, ModelResponse
from litellm.utils import Rules, function_setup

if TYPE_CHECKING:
    from prometheus_client import Counter
    from prometheus_client.samples import Sample
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from litellm.integrations.prometheus import PrometheusLogger
    from opentelemetry.sdk.trace import ReadableSpan


class _DummyMCPResult:
    def __init__(self):
        self.content = []


def _setup_mcp_call_environment(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch MCP globals so _execute_tool_calls can run in tests."""
    proxy_module = types.SimpleNamespace(proxy_logging_obj=object(), prisma_client=None)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_module)

    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=AsyncMock(return_value=_DummyMCPResult()),
        guardrails_for_tool_call=MagicMock(return_value=()),
        server_for_tool_call=MagicMock(return_value=None),
        # Newer logging path calls this to enrich spend logs metadata
        get_mcp_server_from_tool_name=MagicMock(return_value=None),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )
    return fake_manager.call_tool


def _serve_local_server_the_key_holds() -> None:
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = mcp_server_manager.global_mcp_server_manager
    manager.get_mcp_server_by_name = MagicMock(
        return_value=MCPServer(server_id="local", name="local", transport=MCPTransport.http, url="http://upstream")
    )
    manager.get_allowed_mcp_servers = AsyncMock(return_value=["local"])


def _setup_proxy_logging(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch proxy_logging_obj so failure hook can be asserted."""
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock()
    proxy_module = types.SimpleNamespace(proxy_logging_obj=proxy_logging_obj, prisma_client=None)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_module)
    return proxy_logging_obj.post_call_failure_hook


def _listing_client() -> types.SimpleNamespace:
    return types.SimpleNamespace(discovery_auth_fingerprint=AsyncMock(return_value="test-credential-hash"))


def test_deduplicate_mcp_tools_single_allowed_server():
    tools = [{"name": "search"}, {"name": "search"}]  # duplicate on purpose

    deduped, server_map = LiteLLM_Proxy_MCP_Handler._deduplicate_mcp_tools(
        tools,
        ["everything"],
    )

    assert len(deduped) == 1
    assert server_map == {"search": "everything"}


@pytest.mark.parametrize(
    "tool_name,expected_server",
    [
        ("alpha-tool", "alpha"),
        ("beta-another_tool", "beta"),
    ],
)
def test_deduplicate_mcp_tools_prefixed_names(tool_name, expected_server):
    tools = [{"name": tool_name}]

    _, server_map = LiteLLM_Proxy_MCP_Handler._deduplicate_mcp_tools(
        tools,
        ["alpha", "beta"],
    )

    assert server_map[tool_name] == expected_server


def test_extract_tool_calls_from_chat_response_handles_tool_calls():
    response = ModelResponse(
        id="resp-1",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-123",
                            "type": "function",
                            "function": {"name": "foo", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        model="gpt",
        created=0,
        object="chat.completion",
    )

    tool_calls = LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_chat_response(response)

    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "foo"


def test_chat_follow_up_answers_only_tool_calls_in_its_assistant_turn():
    response = ModelResponse(
        id="resp-n2",
        choices=[
            {
                "index": index,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "foo", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }
            for index, call_id in enumerate(("call-a", "call-b"))
        ],
        model="gpt",
        created=0,
        object="chat.completion",
    )
    tool_results = [
        {"tool_call_id": tool_call["id"], "name": tool_call["function"]["name"], "result": "done"}
        for tool_call in LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_chat_response(response)
    ]

    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_messages_for_chat(
        [{"role": "user", "content": "hi"}], response, tool_results
    )

    assistant_call_ids = [tool_call["id"] for tool_call in follow_up[1]["tool_calls"]]
    answered_call_ids = [message["tool_call_id"] for message in follow_up if message["role"] == "tool"]
    assert answered_call_ids == assistant_call_ids == ["call-a"]


def test_chat_follow_up_continues_the_choice_that_called_a_tool_when_choice_0_answered():
    response = ModelResponse(
        id="resp-n2-second",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "no tool needed"},
                "finish_reason": "stop",
            },
            {
                "index": 1,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call-b", "type": "function", "function": {"name": "foo", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            },
        ],
        model="gpt",
        created=0,
        object="chat.completion",
    )
    tool_results = [
        {"tool_call_id": tool_call["id"], "name": tool_call["function"]["name"], "result": "done"}
        for tool_call in LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_chat_response(response)
    ]

    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_messages_for_chat(
        [{"role": "user", "content": "hi"}], response, tool_results
    )

    assistant_call_ids = [tool_call["id"] for tool_call in follow_up[1]["tool_calls"]]
    answered_call_ids = [message["tool_call_id"] for message in follow_up if message["role"] == "tool"]
    assert answered_call_ids == assistant_call_ids == ["call-b"]


def test_extract_tool_calls_from_chat_response_without_choices_finds_none():
    response = ModelResponse(id="resp-empty", choices=[], model="gpt", created=0, object="chat.completion")

    assert LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_chat_response(response) == []


def test_create_follow_up_messages_for_chat_appends_tool_results():
    original_messages = [{"role": "user", "content": "hi"}]
    response = ModelResponse(
        id="resp-2",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-abc",
                            "type": "function",
                            "function": {"name": "foo", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
        model="gpt",
        created=0,
        object="chat.completion",
    )
    tool_results = [
        {
            "tool_call_id": "call-abc",
            "name": "foo",
            "result": "done",
        }
    ]

    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_messages_for_chat(
        original_messages,
        response,
        tool_results,
    )

    assert follow_up[0]["role"] == "user"
    assert follow_up[-1]["role"] == "tool"
    assert follow_up[-1]["name"] == "foo"
    assert follow_up[-1]["content"] == "done"


def test_transform_mcp_tools_to_openai_uses_chat_format(monkeypatch):
    captured = {}

    def fake_transform_chat(tool):
        captured.setdefault("chat", []).append(tool)
        return {"chat": True}

    def fake_transform_responses(tool):
        captured.setdefault("responses", []).append(tool)
        return {"responses": True}

    monkeypatch.setattr(
        "litellm.mcp_client.tools.transform_mcp_tool_to_openai_tool",
        fake_transform_chat,
    )
    monkeypatch.setattr(
        "litellm.mcp_client.tools.transform_mcp_tool_to_openai_responses_api_tool",
        fake_transform_responses,
    )

    chat_tools = LiteLLM_Proxy_MCP_Handler.transform_mcp_tools_to_openai(["tool"], target_format="chat")
    resp_tools = LiteLLM_Proxy_MCP_Handler.transform_mcp_tools_to_openai(["tool"])

    assert chat_tools == [{"chat": True}]
    assert resp_tools == [{"responses": True}]
    assert captured["chat"] == ["tool"]
    assert captured["responses"] == ["tool"]


def test_create_follow_up_input_handles_response_function_tool_call():
    response = types.SimpleNamespace(
        output=[
            OutputFunctionToolCall(
                id="id",
                type="function_call",
                call_id="call-1",
                name="foo",
                arguments="{}",
                status="completed",
            )
        ]
    )

    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
        response=cast(Any, response),
        tool_results=[],
        original_input=None,
    )

    assert follow_up == [
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "foo",
            "arguments": "{}",
        }
    ]


@pytest.mark.asyncio
async def test_execute_tool_calls_strips_server_prefix(monkeypatch):
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)
    tool_name = "deepwiki-read_wiki_structure"
    tool_calls = [
        {
            "id": "call-1",
            "function": {"name": tool_name, "arguments": "{}"},
        }
    ]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
    )

    assert call_tool_mock.await_count == 1
    assert call_tool_mock.await_args is not None
    assert call_tool_mock.await_args.kwargs["name"] == "read_wiki_structure"


@pytest.mark.asyncio
async def test_execute_tool_calls_keeps_tool_name_without_prefix(monkeypatch):
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)
    tool_name = "read_wiki_structure"
    tool_calls = [
        {
            "id": "call-2",
            "function": {"name": tool_name, "arguments": "{}"},
        }
    ]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
    )

    assert call_tool_mock.await_count == 1
    assert call_tool_mock.await_args is not None
    assert call_tool_mock.await_args.kwargs["name"] == tool_name


@pytest.mark.asyncio
async def test_execute_tool_calls_keeps_tool_name_when_equal_to_server(monkeypatch):
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)
    tool_name = "echo"
    tool_calls = [
        {
            "id": "call-3",
            "function": {"name": tool_name, "arguments": "{}"},
        }
    ]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "echo"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
    )

    assert call_tool_mock.await_count == 1
    assert call_tool_mock.await_args is not None
    assert call_tool_mock.await_args.kwargs["name"] == tool_name


@pytest.mark.asyncio
async def test_execute_tool_calls_strips_prefix_when_alias_differs_from_server_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)
    fake_server = types.SimpleNamespace(
        alias="my_deepwiki",
        server_name="deepwiki_test",
        server_id="test-server-id",
        short_prefix=None,
        mcp_info=None,
        guardrails=None,
        tool_name_to_display_name=None,
    )
    from litellm.proxy.mcp_server import mcp_server_manager as _msm

    _msm.global_mcp_server_manager.get_mcp_server_from_tool_name = MagicMock(return_value=fake_server)

    tool_name = "my_deepwiki-read_wiki_structure"
    tool_calls = [
        {
            "id": "call-4",
            "function": {"name": tool_name, "arguments": "{}"},
        }
    ]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki_test"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
    )

    assert call_tool_mock.await_count == 1
    assert call_tool_mock.await_args is not None
    assert call_tool_mock.await_args.kwargs["name"] == "read_wiki_structure"


@pytest.mark.asyncio
async def test_execute_tool_calls_reverse_maps_display_name(monkeypatch: pytest.MonkeyPatch) -> None:
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)
    colliding_server = types.SimpleNamespace(
        alias=None,
        server_name="other_mcp",
        server_id="other-server-id",
        short_prefix=None,
        mcp_info=None,
        tool_name_to_display_name={"search": "search_docs"},
    )
    fake_server = types.SimpleNamespace(
        alias=None,
        server_name="deepwiki_mcp",
        server_id="test-server-id",
        short_prefix=None,
        mcp_info=None,
        guardrails=None,
        tool_name_to_display_name={"read_wiki_structure": "browse_repo_docs"},
    )
    from litellm.proxy.mcp_server import mcp_server_manager as _msm

    _msm.global_mcp_server_manager.get_mcp_server_from_tool_name = MagicMock(return_value=colliding_server)
    _msm.global_mcp_server_manager.get_mcp_server_by_name = MagicMock(return_value=fake_server)

    tool_name = "browse_repo_docs"
    tool_calls = [
        {
            "id": "call-5",
            "function": {"name": tool_name, "arguments": "{}"},
        }
    ]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki_mcp"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
    )

    assert call_tool_mock.await_count == 1
    assert call_tool_mock.await_args is not None
    assert call_tool_mock.await_args.kwargs["name"] == "read_wiki_structure"


@pytest.mark.asyncio
async def test_execute_tool_calls_logs_failure_via_post_call_failure_hook(monkeypatch):
    """
    Regression test for ae4d92ad...:
    Ensure responses-side MCP tool execution logs failures via proxy_logging_obj.post_call_failure_hook.
    """
    post_call_failure_hook = _setup_proxy_logging(monkeypatch)

    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=AsyncMock(side_effect=HTTPException(status_code=500, detail="boom")),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )

    tool_name = "deepwiki-read_wiki_structure"
    tool_calls = [{"id": "call-err", "function": {"name": tool_name, "arguments": "{}"}}]

    user_auth = types.SimpleNamespace(api_key="test_key", user_id="test_user")

    results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=tool_calls,
        user_api_key_auth=user_auth,
        litellm_call_id="cid",
        litellm_trace_id="tid",
    )

    assert len(results) == 1
    assert results[0]["tool_call_id"] == "call-err"
    assert results[0]["name"] == tool_name

    post_call_failure_hook.assert_awaited_once()
    assert post_call_failure_hook.await_args is not None
    assert post_call_failure_hook.await_args.kwargs.get("route") == "/responses/mcp/call_tool"


@pytest.mark.asyncio
async def test_execute_tool_calls_reports_an_unmapped_tool_failure_inside_the_nested_tool_call_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_tool_mock: Final = _setup_mcp_call_environment(monkeypatch)
    post_call_failure_hook: Final = _setup_proxy_logging(monkeypatch)
    reported_inside_a_nested_tool_call: Final = MagicMock()
    post_call_failure_hook.side_effect = lambda **_: reported_inside_a_nested_tool_call(
        reporting_nested_tool_call_failure()
    )

    results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={},
        tool_calls=[{"id": "call-unmapped", "function": {"name": "unknown_tool", "arguments": "{}"}}],
        user_api_key_auth=types.SimpleNamespace(api_key="test_key", user_id="test_user"),
        litellm_call_id="cid",
    )

    assert results[0]["result"].startswith("Error executing tool")
    call_tool_mock.assert_not_awaited()
    post_call_failure_hook.assert_awaited_once()
    reported_inside_a_nested_tool_call.assert_called_once_with(True)
    assert reporting_nested_tool_call_failure() is False


@pytest.mark.asyncio
async def test_a_round_logged_before_an_unmapped_tool_call_leaves_the_requests_parallel_slot_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_cache: Final = DualCache()
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(local_cache))
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-unmapped-tool-slot"), max_parallel_requests=1)
    owner_call_id: Final = "unmapped-tool-slot-owner"

    async def pre_call(data: dict[str, object]) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=caller, cache=local_cache, data=data, call_type=CallTypes.acompletion.value
        )

    async def pre_call_from_another_request() -> None:
        await contextvars.Context().run(
            asyncio.create_task, pre_call({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "next"}]})
        )

    async def log_owner_success(end_time: datetime) -> None:
        await limiter.async_log_success_event(
            kwargs={"litellm_call_id": owner_call_id}, response_obj=None, start_time=None, end_time=end_time
        )

    await pre_call(
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "weather in Paris"}],
            "litellm_call_id": owner_call_id,
        }
    )
    with monkeypatch.context() as mcp_environment:
        _setup_mcp_call_environment(mcp_environment)
        _setup_proxy_logging(mcp_environment)
        await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={},
            tool_calls=[{"id": "call-unmapped", "function": {"name": "get_weather", "arguments": "{}"}}],
            user_api_key_auth=caller,
            litellm_call_id=owner_call_id,
        )
    await log_owner_success(datetime(2000, 1, 1))

    with pytest.raises(HTTPException):
        await pre_call_from_another_request()

    await log_owner_success(datetime(2999, 1, 1))
    await pre_call_from_another_request()


class _SpendLogRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.metadata: tuple[Mapping[str, object], ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.metadata = (*self.metadata, kwargs["litellm_params"]["metadata"])


def _caller_holding_a_budget_reservation(key: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=hash_token(key), user_id="u", budget_reservation={"reserved_cost": 0.5, "finalized": False}
    )


def _logged_attribution_and_reservation(recorder: _SpendLogRecorder) -> list[tuple[object, object]]:
    return [
        (metadata.get("user_api_key_user_id"), budget_reservation_from_metadata(metadata))
        for metadata in recorder.metadata
    ]


@pytest.mark.asyncio
async def test_a_tool_calls_spend_log_leaves_the_requests_budget_reservation_to_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

    recorder: Final = _SpendLogRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    server: Final = MCPServer(
        server_id="srv-budget-hold",
        name="report_api",
        server_name="report_api",
        url="https://api.example.com",
        transport=MCPTransport.http,
        spec_path="https://api.example.com/openapi.json",
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    tool_name: Final = add_server_prefix_to_name("list_reports", get_server_prefix(server))
    ran: Final = asyncio.Event()

    async def list_reports() -> str:
        ran.set()
        return "no reports"

    global_mcp_tool_registry.register_tool(
        name=tool_name,
        description="Lists reports",
        input_schema={"type": "object", "properties": {}},
        handler=list_reports,
        server_id=server.server_id,
    )
    caller: Final = _caller_holding_a_budget_reservation(STUB_KEY)
    caller.object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="op-budget", mcp_servers=[server.server_id]
    )

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: server.server_name},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=caller,
        litellm_call_id="budget-hold-owner",
    )

    assert ran.is_set()
    assert _logged_attribution_and_reservation(recorder) == [("u", None)]
    assert caller.budget_reservation == {"reserved_cost": 0.5, "finalized": False}


@pytest.mark.asyncio
async def test_the_mcp_tool_listings_spend_log_leaves_the_requests_budget_reservation_to_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _SpendLogRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    caller: Final = _caller_holding_a_budget_reservation("sk-listing-budget-hold")

    await LiteLLM_Proxy_MCP_Handler._get_mcp_tools_from_manager(
        user_api_key_auth=caller,
        mcp_tools_with_litellm_proxy=[{"type": "mcp", "server_url": "litellm_proxy"}],
    )

    await drain_logging_tasks()
    assert _logged_attribution_and_reservation(recorder) == [("u", None)]
    assert caller.budget_reservation == {"reserved_cost": 0.5, "finalized": False}


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", [None, "tool_result", "raise"])
@pytest.mark.parametrize("error_kind", ["pii", "guardrail", "http", "string_http", "unattributed_http"])
@pytest.mark.parametrize("mode", ["pre_mcp_call", "during_mcp_call"])
async def test_mcp_block_behavior_preserves_failure_logging_and_propagates_only_opted_in_blocks(
    monkeypatch: pytest.MonkeyPatch,
    behavior: Literal["tool_result", "raise"] | None,
    error_kind: str,
    mode: str,
) -> None:
    call_tool: Final = _setup_mcp_call_environment(monkeypatch)
    _serve_local_server_the_key_holds()
    failure_hook: Final = _setup_proxy_logging(monkeypatch)
    callback: Final = CustomGuardrail(guardrail_name="blocked", event_hook=mode, default_on=True)
    callback.mcp_block_behavior = behavior
    callback.use_native_lifecycle_hooks = True
    unrelated: Final = CustomGuardrail(guardrail_name="blocked", event_hook=mode, default_on=True)
    unrelated.mcp_block_behavior = "tool_result" if behavior == "raise" else "raise"
    monkeypatch.setattr(litellm, "callbacks", [unrelated, callback])
    error: Final = (
        BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="blocked")
        if error_kind == "pii"
        else GuardrailRaisedException(guardrail_name="blocked", message="denied")
        if error_kind == "guardrail"
        else HTTPException(status_code=400, detail="denied")
        if error_kind == "string_http"
        else HTTPException(
            status_code=400,
            detail={"error": "denied", **({"guardrail_name": "blocked"} if error_kind == "http" else {})},
        )
    )
    logger: Final = ProxyLogging(user_api_key_cache=DualCache())
    settings: Final = types.SimpleNamespace(
        guardrail_list=[{"guardrail_name": "blocked", "callback": item} for item in (unrelated, callback)],
        is_set=lambda name: name == "guardrail_list",
        guardrail=lambda name: {"callback": callback},
    )
    monkeypatch.setattr(
        sys.modules["litellm.proxy.proxy_server"],
        "llm_router",
        types.SimpleNamespace(settings=lambda: settings),
        raising=False,
    )
    auth: Final = UserAPIKeyAuth(api_key="test-key")

    async def block(**kwargs: object) -> None:
        raise error

    callback.async_pre_call_hook = block
    callback.async_moderation_hook = block

    async def call_with_guardrail(**kwargs: object) -> None:
        if error_kind == "unattributed_http":
            raise error
        data: Final = {"mcp_arguments": {"query": "denied"}}
        if mode == "pre_mcp_call":
            await logger._process_guardrail_callback(
                unrelated, data, auth, "call_mcp_tool", GuardrailEventHooks.pre_mcp_call
            )
        else:
            await logger._run_during_call_guardrail(callback, data, auth, auth, "call_mcp_tool")

    call_tool.side_effect = call_with_guardrail
    tool_calls: Final = [{"id": "blocked-call", "function": {"name": "search", "arguments": "{}"}}]

    if behavior == "raise" and error_kind != "unattributed_http":
        with pytest.raises(type(error)) as caught:
            await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
                tool_server_map={"search": "local"}, tool_calls=tool_calls, user_api_key_auth=auth
            )
        assert caught.value is error
    else:
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={"search": "local"}, tool_calls=tool_calls, user_api_key_auth=auth
        )
        assert len(results) == 1
        assert results[0]["tool_call_id"] == "blocked-call"
        expected_prefix: Final = "Tool call failed" if "http" in error_kind else "Tool call blocked"
        assert results[0]["result"].startswith(expected_prefix)
    failure_hook.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", [None, "tool_result", "raise"])
async def test_initialized_content_filter_blocks_mcp_according_to_its_config(
    monkeypatch: pytest.MonkeyPatch, behavior: Literal["tool_result", "raise"] | None
) -> None:
    for name in (
        "callbacks",
        "input_callback",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, name, [])
    handler: Final = InMemoryGuardrailHandler()
    handler.initialize_guardrail(
        guardrail={
            "guardrail_name": "configured-block",
            "litellm_params": {
                "guardrail": "litellm_content_filter",
                "mode": "pre_mcp_call",
                "default_on": True,
                "blocked_words": [{"keyword": "forbiddenmarker", "action": "BLOCK"}],
                **({"mcp_block_behavior": behavior} if behavior is not None else {}),
            },
        }
    )
    manager: Final = MCPServerManager()
    server: Final = MCPServer(server_id="local", name="local", transport=MCPTransport.http, url="http://upstream")
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"local-search": "local"}
    manager.get_allowed_mcp_servers = AsyncMock(return_value=[server.server_id])
    client: Final = AsyncMock()
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ok")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    logger: Final = ProxyLogging(user_api_key_cache=DualCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", logger)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    tool_calls: Final = [{"id": "blocked", "function": {"name": "search", "arguments": '{"query":"forbiddenmarker"}'}}]
    kwargs: Final = {
        "tool_server_map": {"search": "local"},
        "tool_calls": tool_calls,
        "user_api_key_auth": UserAPIKeyAuth(api_key="test-key"),
        "served_tools": [MCPTool(name="search", inputSchema={"type": "object"})],
    }
    if behavior == "raise":
        with pytest.raises(HTTPException, match="forbiddenmarker"):
            await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(**kwargs)
    else:
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(**kwargs)
        assert len(results) == 1
        assert results[0]["tool_call_id"] == "blocked"
        assert "Content blocked: keyword 'forbiddenmarker' detected" in results[0]["result"]
    client.call_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_tool_calls_logs_each_tool_call_under_its_own_id_on_the_request_trace(
    monkeypatch,
):
    _setup_proxy_logging(monkeypatch)
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)

    captured: list[dict[str, object]] = []

    def fake_function_setup(*_args, **kwargs):
        captured.append(kwargs)
        return None, None

    # NOTE: Don't patch via dotted string path here because `litellm.responses`
    # is a function attribute on the `litellm` package (shadowing the submodule),
    # which breaks monkeypatch's importpath resolution.
    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", fake_function_setup)

    tool_name = "deepwiki-read_wiki_structure"
    tool_calls = [
        {"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}},
        {"id": "call-2", "function": {"name": tool_name, "arguments": "{}"}},
    ]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
        litellm_call_id="cid",
        litellm_trace_id="tid",
    )

    assert call_tool_mock.await_count == 2
    tool_call_ids: Final = [kwargs.get("litellm_call_id") for kwargs in captured]
    assert len(tool_call_ids) == 2
    assert "cid" not in tool_call_ids
    assert len(set(tool_call_ids)) == 2
    assert all(isinstance(tool_call_id, str) and tool_call_id.startswith("cid") for tool_call_id in tool_call_ids)
    assert [kwargs.get("litellm_trace_id") for kwargs in captured] == ["tid", "tid"]


class _LoggedToolCalls(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.server_ids: tuple[str | None, ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        record: Final = kwargs["standard_logging_object"]["metadata"]["mcp_tool_call_metadata"]
        self.server_ids = (*self.server_ids, record["mcp_server_id"])


@pytest.mark.asyncio
async def test_a_model_driven_tool_call_is_logged_with_its_servers_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

    logged: Final = _LoggedToolCalls()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    server: Final = MCPServer(
        server_id="srv-reports",
        name="report_api",
        server_name="report_api",
        url="https://api.example.com",
        transport=MCPTransport.http,
        spec_path="https://api.example.com/openapi.json",
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    tool_name: Final = add_server_prefix_to_name("list_reports", get_server_prefix(server))

    async def list_reports() -> str:
        return "no reports"

    global_mcp_tool_registry.register_tool(
        name=tool_name,
        description="Lists reports",
        input_schema={"type": "object", "properties": {}},
        handler=list_reports,
        server_id=server.server_id,
    )

    results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: server.server_name},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
    )
    await drain_logging_tasks()

    assert results[0]["result"] == "no reports"
    assert logged.server_ids == (server.server_id,)


@pytest.mark.asyncio
async def test_a_model_driven_tool_call_is_logged_with_the_id_of_the_server_that_ran_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

    logged: Final = _LoggedToolCalls()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    same_named_server: Final = MCPServer(
        server_id="srv-same-name",
        name="reports",
        alias="reports",
        server_name="reports",
        url="https://other.example.com",
        transport=MCPTransport.http,
    )
    running_server: Final = MCPServer(
        server_id="srv-runs-the-tool",
        name="reports",
        server_name="reports",
        url="https://api.example.com",
        transport=MCPTransport.http,
        spec_path="https://api.example.com/openapi.json",
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, same_named_server.server_id, same_named_server)
    monkeypatch.setitem(global_mcp_server_manager.registry, running_server.server_id, running_server)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    tool_name: Final = add_server_prefix_to_name("list_reports", get_server_prefix(running_server))

    async def list_reports() -> str:
        return "ran on the running server"

    global_mcp_tool_registry.register_tool(
        name=tool_name,
        description="Lists reports",
        input_schema={"type": "object", "properties": {}},
        handler=list_reports,
        server_id=running_server.server_id,
    )

    results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "reports"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
    )
    await drain_logging_tasks()

    assert results[0]["result"] == "ran on the running server"
    assert logged.server_ids == (running_server.server_id,)


@pytest.mark.asyncio
async def test_execute_tool_calls_threads_logging_obj_into_call_tool(monkeypatch):
    """The Responses-API MCP path must hand the request's litellm_logging_obj to
    global_mcp_server_manager.call_tool, otherwise pre_call_tool_check /
    _create_during_hook_task get None and no guardrail evaluation is bridged onto
    the request logger, so MCP tool calls made through the Responses API report zero
    guardrail evaluations in the monitor. Drop the litellm_logging_obj kwarg on the
    call_tool invocation and this fails."""
    _setup_proxy_logging(monkeypatch)
    call_tool_mock = _setup_mcp_call_environment(monkeypatch)

    sentinel_logging_obj = MagicMock()
    sentinel_logging_obj.async_post_mcp_tool_call_hook = AsyncMock()
    sentinel_logging_obj.async_success_handler = AsyncMock()

    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(
        handler_module,
        "function_setup",
        lambda *_args, **_kwargs: (sentinel_logging_obj, None),
    )

    tool_name = "deepwiki-read_wiki_structure"
    tool_calls = [{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}]

    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=tool_calls,
        user_api_key_auth=None,
    )

    assert call_tool_mock.await_count == 1
    assert call_tool_mock.await_args is not None
    assert call_tool_mock.await_args.kwargs["litellm_logging_obj"] is sentinel_logging_obj


@pytest.mark.asyncio
async def test_execute_tool_calls_applies_post_call_hook_content(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy_module = types.SimpleNamespace(proxy_logging_obj=None)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_module)

    result = CallToolResult(
        content=[TextContent(type="text", text="SECRET-1234")],
        structuredContent={"result": "SECRET-1234"},
        isError=False,
    )
    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=AsyncMock(return_value=result),
        guardrails_for_tool_call=MagicMock(return_value=()),
        server_for_tool_call=MagicMock(return_value=None),
        get_mcp_server_from_tool_name=MagicMock(return_value=None),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_post_mcp_tool_call_hook = AsyncMock(
        return_value=CallToolResult(content=[TextContent(type="text", text="[REDACTED]")], is_error=False)
    )
    logging_obj.async_success_handler = AsyncMock()
    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", lambda *_args, **_kwargs: (logging_obj, None))

    tool_name = "deepwiki-read_wiki_structure"
    results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
    )

    assert results == [{"tool_call_id": "call-1", "result": "[REDACTED]", "name": tool_name}]
    assert logging_obj.async_success_handler.await_args.kwargs["result"].content[0].text == "[REDACTED]"
    assert logging_obj.async_success_handler.await_args.kwargs["result"].structured_content is None


_TOOL_ERROR: Final = "The MCP tool returned an error"


class _LoggedOutcomes(CustomLogger):
    def __init__(self, *, turn_off_message_logging: bool = False, message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.successes: tuple[str, ...] = ()
        self.success_payloads: tuple[Mapping[str, object], ...] = ()
        self.logged_requests: tuple[Mapping[str, object], ...] = ()
        self.failures: tuple[str, ...] = ()
        self.failure_payloads: tuple[Mapping[str, object], ...] = ()
        self.sync_failure_payloads: tuple[Mapping[str, object], ...] = ()
        self.failure_hooks: tuple[str, ...] = ()
        self.raw_responses: tuple[str, ...] = ()
        self.everything_seen: tuple[str, ...] = ()
        self.hook_data: tuple[str, ...] = ()
        self.hook_requests: tuple[Mapping[str, object], ...] = ()

    def _see_failure(self, kwargs, response_obj) -> None:
        self.raw_responses = (*self.raw_responses, str(kwargs["original_response"]))
        self.everything_seen = (*self.everything_seen, str((kwargs, response_obj)))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.successes = (*self.successes, str(response_obj))
        self.success_payloads = (*self.success_payloads, kwargs["standard_logging_object"])
        self.logged_requests = (
            *self.logged_requests,
            {
                "tool_call": kwargs["mcp_tool_call_metadata"],
                "request": kwargs["litellm_params"]["proxy_server_request"],
            },
        )

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.failures = (*self.failures, str(kwargs["exception"]))
        self.failure_payloads = (*self.failure_payloads, kwargs["standard_logging_object"])
        self._see_failure(kwargs, response_obj)

    def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.sync_failure_payloads = (*self.sync_failure_payloads, kwargs["standard_logging_object"])
        self._see_failure(kwargs, response_obj)

    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None
    ) -> None:
        self.failure_hooks = (*self.failure_hooks, str(original_exception))
        self.hook_data = (*self.hook_data, str(request_data))
        self.hook_requests = (*self.hook_requests, {**request_data})


def _serve_an_in_process_tool(monkeypatch: pytest.MonkeyPatch, handler: Callable[[], Awaitable[str]]) -> str:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

    server: Final = MCPServer(
        server_id="srv-reports",
        name="report_api",
        server_name="report_api",
        url="https://api.example.com",
        transport=MCPTransport.http,
        spec_path="https://api.example.com/openapi.json",
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    tool_name: Final = add_server_prefix_to_name("list_reports", get_server_prefix(server))
    global_mcp_tool_registry.register_tool(
        name=tool_name,
        description="Lists reports",
        input_schema={"type": "object", "properties": {}},
        handler=handler,
        server_id=server.server_id,
    )
    return tool_name


async def _call_the_tool(tool_name: str, arguments: Mapping[str, object] = {}, **context: object) -> str:
    """Call it as a key that holds the server, then wait for the logging callbacks."""
    caller: Final = UserAPIKeyAuth(
        api_key=hash_token("tool-caller"),
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op", mcp_servers=["srv-reports"]),
    )
    results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "report_api"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": json.dumps(arguments)}}],
        user_api_key_auth=caller,
        **context,
    )
    await drain_logging_tasks()
    return results[0]["result"]


_OFF: Final = {"turn_off_message_logging": True}
_ON_THE_REQUEST: Final = MappingProxyType(
    {
        "the request body": {"body": _OFF},
        "the key": {
            "metadata": {
                "logging": [{"callback_name": "langfuse", "callback_type": "success", "callback_vars": _OFF}]
            }
        },
        "the team": {"team_metadata": {"callback_settings": {"callback_vars": _OFF}}},
    }
)


_OPTED_OUT_KEY: Final = MappingProxyType(
    {
        "metadata": {
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": {"turn_off_message_logging": False},
                }
            ]
        }
    }
)


_ON: Final = {"turn_off_message_logging": False}
_CLIENT_MAY_OPT_OUT: Final = MappingProxyType({"metadata": {"allow_client_message_redaction_opt_out": True}})
_OPTED_OUT: Final = MappingProxyType(
    {
        "nothing, its key opts out": _OPTED_OUT_KEY,
        "nothing, its team opts out": {"team_metadata": {"callback_settings": {"callback_vars": _ON}}},
        "nothing, its body opts out": {**_CLIENT_MAY_OPT_OUT, "body": _ON},
        "nothing, its header opts out": {
            **_CLIENT_MAY_OPT_OUT,
            "headers": {"litellm-disable-message-redaction": "true"},
        },
        "nothing, its header opts out next to the client's own metadata": {
            **_CLIENT_MAY_OPT_OUT,
            "headers": {"litellm-disable-message-redaction": "true"},
            "body": {"metadata": {"user_id": "client-user"}},
        },
        "nothing, its header opts out of a guarded chat": {
            **_CLIENT_MAY_OPT_OUT,
            "headers": {"litellm-disable-message-redaction": "true"},
            "path": "/v1/chat/completions",
            "added_later": {"litellm_metadata": {"applied_guardrails": ["content-filter"]}},
        },
    }
)


_KEEP: Final = {KEEP_MCP_TOOL_ARGUMENTS: True}
_ASKS_FOR_THE_INTERNAL_FLAG: Final = MappingProxyType(
    {
        "a key's callback settings": {
            "metadata": {"logging": [{"callback_name": "langfuse", "callback_type": "success", "callback_vars": _KEEP}]}
        },
        "a team's callback settings": {"team_metadata": {"callback_settings": {"callback_vars": _KEEP}}},
        "a key's metadata": {"metadata": _KEEP},
        "a team's metadata": {"team_metadata": _KEEP},
        "a request body": {"body": {**_KEEP, "metadata": _KEEP, "standard_callback_dynamic_params": _KEEP}},
        "request headers": {
            "headers": dict.fromkeys((KEEP_MCP_TOOL_ARGUMENTS, "litellm-keep-mcp-tool-arguments"), "true")
        },
    }
)


_HEADERS_FROM_THE_CLIENT: Final = MappingProxyType(
    {
        "a refused opt-out header in its own metadata": {
            "added_later": {"metadata": {"headers": {"litellm-disable-message-redaction": "true"}}}
        },
        "text in its own metadata": {"added_later": {"metadata": {"headers": "Q3 columns"}}},
        "null in its own metadata": {"added_later": {"metadata": {"headers": None}}},
        "text on a chat request": {
            "path": "/v1/chat/completions",
            "added_later": {"litellm_metadata": {"headers": "Q3 columns"}},
        },
    }
)


async def _model_request_log(redacted_by: str) -> Logging:
    """The model request's own log, set up as the proxy sets it up for a body, key or team that turns logging off."""
    from litellm.proxy.proxy_server import ProxyConfig

    settings: Final = dict(
        {**_ON_THE_REQUEST, **_OPTED_OUT, **_ASKS_FOR_THE_INTERNAL_FLAG, **_HEADERS_FROM_THE_CLIENT}.get(
            redacted_by, {}
        )
    )
    body: Final = settings.pop("body", {})
    headers: Final = settings.pop("headers", None)
    path: Final = settings.pop("path", "/v1/responses")
    added_later: Final = settings.pop("added_later", {})
    data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4o-mini", "input": "hi", "litellm_call_id": "model-request", **body},
        request=build_synthetic_mcp_request(path=path, raw_headers=headers, client_ip=None),
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("tool-caller"), **settings),
        proxy_config=ProxyConfig(),
    )
    request_log, _ = function_setup(
        original_function="aresponses", rules_obj=Rules(), start_time=datetime.now(), **data, **added_later
    )
    return request_log


async def _failing_tool() -> str:
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_a_callbacks_rewrite_of_a_tool_result_is_what_the_failure_log_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Masks(CustomLogger):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            return MCPPostCallResponseObject(
                mcp_tool_call_response=[TextContent(type="text", text="[REDACTED]")], hidden_params=HiddenParams()
            )

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "success_callback", [_Masks()])

    result: Final = await _call_the_tool(_serve_an_in_process_tool(monkeypatch, _failing_tool))

    assert result == "[REDACTED]"
    assert [payload["response"]["content"][0]["text"] for payload in logged.failure_payloads] == ["[REDACTED]"]
    assert logged.successes == ()


@pytest.mark.asyncio
async def test_a_failed_tool_call_is_reported_and_leaves_the_requests_parallel_slot_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_cache: Final = DualCache()
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(local_cache))
    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged, limiter])
    owner: Final = UserAPIKeyAuth(api_key=hash_token("tool-caller"), max_parallel_requests=1)

    async def pre_call(data: dict[str, object]) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=owner, cache=local_cache, data=data, call_type=CallTypes.acompletion.value
        )

    await pre_call({"model": "gpt-4o-mini", "messages": [], "litellm_call_id": "slot-owner"})

    await _call_the_tool(_serve_an_in_process_tool(monkeypatch, _failing_tool), litellm_call_id="slot-owner")

    assert len(logged.failure_hooks) == 1
    with pytest.raises(HTTPException):
        await contextvars.Context().run(asyncio.create_task, pre_call({"model": "gpt-4o-mini", "messages": []}))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redact_everywhere, headers, logger_opted_out, readable",
    [
        (False, {}, False, True),
        (True, {}, False, False),
        (False, {"x-litellm-enable-message-redaction": "true"}, False, False),
        (False, {}, True, False),
    ],
    ids=["content on", "redacted for the proxy", "redacted by a header", "logger opted out"],
)
async def test_a_tools_error_text_is_logged_only_as_the_calls_response(
    monkeypatch: pytest.MonkeyPatch,
    redact_everywhere: bool,
    headers: dict[str, str],
    logger_opted_out: bool,
    readable: bool,
) -> None:
    logged: Final = _LoggedOutcomes(turn_off_message_logging=logger_opted_out)
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", redact_everywhere)

    result: Final = await _call_the_tool(_serve_an_in_process_tool(monkeypatch, _failing_tool), raw_headers=headers)

    assert "boom" in result
    assert set(logged.failures) == {_TOOL_ERROR}
    assert logged.failure_hooks == (_TOOL_ERROR,)
    (payload,) = logged.failure_payloads
    (sync_payload,) = logged.sync_failure_payloads
    assert sync_payload["response"] == payload["response"]
    assert payload["status"] == "failure"
    assert payload["error_str"] == payload["error_information"]["error_message"] == _TOOL_ERROR
    assert ("boom" in str(payload["response"])) is readable
    assert "boom" not in str({key: value for key, value in payload.items() if key != "response"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registered_as, settings",
    [
        ("callbacks", {}),
        ("failure_callback", {}),
        ("callbacks", {"turn_off_message_logging": True}),
        ("callbacks", {"message_logging": False}),
    ],
    ids=["a logger", "a failure callback only", "a logger opted out", "a logger with message_logging off"],
)
@pytest.mark.parametrize(
    "redact_everywhere, headers, redacted_by",
    [
        (False, {}, None),
        (True, {}, None),
        (False, {"x-litellm-enable-message-redaction": "true"}, None),
        (False, {}, "the request body"),
        (False, {}, "the key"),
        (False, {}, "the team"),
    ],
    ids=[
        "content on",
        "redacted for the proxy",
        "redacted by a header",
        "redacted by the request body",
        "redacted by the key",
        "redacted by the team",
    ],
)
async def test_redaction_keeps_a_failed_tools_text_from_every_failure_logger(
    monkeypatch: pytest.MonkeyPatch,
    redact_everywhere: bool,
    headers: dict[str, str],
    redacted_by: str | None,
    registered_as: str,
    settings: dict[str, bool],
) -> None:
    logged: Final = _LoggedOutcomes(**settings)
    request: Final = {} if redacted_by is None else {"request_logging_obj": await _model_request_log(redacted_by)}
    monkeypatch.setattr(litellm, registered_as, [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", redact_everywhere)

    await _call_the_tool(_serve_an_in_process_tool(monkeypatch, _failing_tool), raw_headers=headers, **request)

    runs: Final = 1 if registered_as == "failure_callback" else 2
    assert len(logged.raw_responses) == runs
    request_redacted: Final = bool(redact_everywhere or headers or redacted_by)
    if settings or request_redacted:
        assert logged.raw_responses == ("redacted-by-litellm",) * runs
        if settings != {"message_logging": False}:
            assert "boom" not in str(logged.everything_seen)
        # A logger's own setting has never applied to the post-call failure hook, only the request's redaction does
        if request_redacted:
            assert "boom" not in str(logged.hook_data)
    else:
        assert all("boom" in response for response in logged.raw_responses)


@pytest.mark.asyncio
@pytest.mark.parametrize("redacted_by", ["nothing", *_OPTED_OUT, "the proxy", *_ON_THE_REQUEST])
async def test_a_successful_tools_arguments_and_result_are_logged_only_while_the_request_logs_messages(
    monkeypatch: pytest.MonkeyPatch, redacted_by: str
) -> None:
    async def tool(note: str) -> str:
        return "private-result"

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", redacted_by in ("the proxy", *_OPTED_OUT))

    result: Final = await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        request_logging_obj=await _model_request_log(redacted_by),
    )

    assert result == "private-result"
    (payload,) = logged.success_payloads
    (request,) = logged.logged_requests
    tool_call: Final = payload["metadata"]["mcp_tool_call_metadata"]
    assert tool_call["mcp_server_name"] == "report_api"
    arguments: Final = {"note": "private-note"} if redacted_by.startswith("nothing") else None
    assert [part.get("arguments") for part in (tool_call, request["tool_call"], request["request"]["body"])] == [
        arguments
    ] * 3
    # Opting out of the global setting brings back the arguments, the tool's own log still hides the rest
    assert ("private-result" in str(payload)) is (redacted_by == "nothing")


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_out_by", _OPTED_OUT)
async def test_a_logger_with_message_logging_off_gets_no_tool_content_from_an_opted_out_request(
    monkeypatch: pytest.MonkeyPatch, opted_out_by: str
) -> None:
    async def tool(note: str) -> str:
        return "private-result"

    logged: Final = _LoggedOutcomes(turn_off_message_logging=True)
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        request_logging_obj=await _model_request_log(opted_out_by),
    )

    seen: Final = str((logged.success_payloads, logged.logged_requests))
    assert "report_api" in seen
    assert "private-note" not in seen and "private-result" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("asked_by", _ASKS_FOR_THE_INTERNAL_FLAG)
async def test_only_the_gateway_can_keep_a_tools_arguments_in_redacted_logs(
    monkeypatch: pytest.MonkeyPatch, asked_by: str
) -> None:
    async def tool(note: str) -> str:
        return "private-result"

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    asks: Final = _ASKS_FOR_THE_INTERNAL_FLAG[asked_by]
    request_log: Final = await _model_request_log(asked_by)
    request_log.update_environment_variables(
        model="gpt-4o-mini", user="", optional_params={**asks.get("body", {})}, litellm_params=request_log.litellm_params
    )

    await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        raw_headers=asks.get("headers"),
        request_logging_obj=request_log,
    )

    seen: Final = str((logged.success_payloads, logged.logged_requests))
    assert "report_api" in seen
    assert "private-note" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", _HEADERS_FROM_THE_CLIENT)
async def test_a_tool_runs_and_stays_redacted_whatever_headers_the_client_puts_in_its_metadata(
    monkeypatch: pytest.MonkeyPatch, sent: str
) -> None:
    async def tool(note: str) -> str:
        return "private-result"

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    result: Final = await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        request_logging_obj=await _model_request_log(sent),
    )

    seen: Final = str((logged.success_payloads, logged.logged_requests))
    assert result == "private-result"
    assert "report_api" in seen
    assert "private-note" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_out_by", _OPTED_OUT)
async def test_result_text_a_guardrail_matched_stays_hidden_from_an_opted_out_requests_logs(
    monkeypatch: pytest.MonkeyPatch, opted_out_by: str
) -> None:
    async def tool(note: str) -> str:
        return "private-result"

    logged: Final = _LoggedOutcomes()
    masks_the_result: Final = ContentFilterGuardrail(
        guardrail_name="masks-results",
        event_hook=GuardrailEventHooks.post_mcp_call,
        default_on=True,
        blocked_words=[BlockedWord(keyword="private-result", action=ContentFilterAction.MASK)],
    )
    monkeypatch.setattr(litellm, "callbacks", [logged, masks_the_result])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    answer: Final = await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        request_logging_obj=await _model_request_log(opted_out_by),
    )

    assert "private-result" not in answer
    (payload,) = logged.success_payloads
    assert [entry["guardrail_name"] for entry in payload["guardrail_information"]] == ["masks-results"]
    assert "private-note" in str(payload) and "private-result" not in str(payload)


class _BlocksEveryTool(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="blocks-tools", event_hook=GuardrailEventHooks.pre_mcp_call, default_on=True)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> None:
        raise GuardrailRaisedException(self.guardrail_name, "blocked")


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True], ids=["tool error", "guardrail block"])
@pytest.mark.parametrize("redacted_by", ["nothing", *_OPTED_OUT, "the proxy", *_ON_THE_REQUEST])
async def test_a_failed_tools_arguments_are_stored_only_while_the_request_logs_messages(
    monkeypatch: pytest.MonkeyPatch, redacted_by: str, blocked: bool
) -> None:
    from litellm.proxy import proxy_server

    async def tool(note: str) -> str:
        raise RuntimeError("private-result")

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged, *([_BlocksEveryTool()] if blocked else [])])
    monkeypatch.setattr(litellm, "turn_off_message_logging", redacted_by in ("the proxy", *_OPTED_OUT))
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})

    answer: Final = await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        request_logging_obj=await _model_request_log(redacted_by),
    )

    assert ("after MCP guardrail checks" if blocked else "private-result") in answer
    (request,) = logged.hook_requests
    row: Final = get_logging_payload(
        kwargs={
            **request,
            "call_type": CallTypes.call_mcp_tool.value,
            "litellm_params": {
                "metadata": request["metadata"],
                "proxy_server_request": request["proxy_server_request"],
            },
        },
        response_obj=None,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    stored: Final = json.loads(row["proxy_server_request"])
    assert stored["name"] == "list_reports"
    assert stored.get("arguments") == ({"note": "private-note"} if redacted_by.startswith("nothing") else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("redacted_by", ["nothing", *_OPTED_OUT, "the proxy", *_ON_THE_REQUEST])
async def test_a_failed_tools_arguments_reach_callbacks_only_while_the_request_logs_messages(
    monkeypatch: pytest.MonkeyPatch, redacted_by: str
) -> None:
    async def tool(note: str) -> str:
        raise RuntimeError("boom")

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "turn_off_message_logging", redacted_by in ("the proxy", *_OPTED_OUT))

    await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        request_logging_obj=await _model_request_log(redacted_by),
    )

    arguments: Final = {"note": "private-note"} if redacted_by.startswith("nothing") else None
    for (payload,) in (logged.failure_payloads, logged.sync_failure_payloads):
        assert payload["metadata"]["mcp_tool_call_metadata"].get("arguments") == arguments


@pytest.mark.asyncio
@pytest.mark.parametrize("redacted_by", ["nothing", "nothing, its key opts out"])
@pytest.mark.parametrize("header", ["x-litellm-enable-message-redaction", "litellm-enable-message-redaction"])
async def test_a_redaction_header_on_the_tool_call_applies_when_a_model_request_ran_it(
    monkeypatch: pytest.MonkeyPatch, header: str, redacted_by: str
) -> None:
    async def tool(note: str) -> str:
        return f"found {note}"

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    await _call_the_tool(
        _serve_an_in_process_tool(monkeypatch, tool),
        arguments={"note": "private-note"},
        raw_headers={header: "true"},
        request_logging_obj=await _model_request_log(redacted_by),
    )

    assert "private-note" not in str((logged.success_payloads, logged.logged_requests))


@pytest.mark.asyncio
async def test_a_tool_waiting_for_input_is_not_logged_as_a_completed_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp.types import InputRequiredResult

    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def unused_tool() -> str:
        return ""

    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    tool_name: Final = _serve_an_in_process_tool(monkeypatch, unused_tool)
    monkeypatch.setattr(  # test-quality-ok: no upstream can answer this way on this route yet, so nothing real returns it
        global_mcp_server_manager, "call_tool", AsyncMock(return_value=InputRequiredResult(request_state="pending"))
    )

    await _call_the_tool(tool_name)

    assert (logged.successes, logged.failures) == ((), ())


def _fake_llm(request: httpx.Request) -> httpx.Response:
    """An OpenAI-compatible model that calls the first tool it is offered, then answers."""
    body: Final = json.loads(request.content)
    answered: Final = any(message["role"] == "tool" for message in body["messages"])
    call: Final = {"id": "call-1", "type": "function", "function": {"arguments": "{}"}}
    message: Final = (
        {"role": "assistant", "content": "done"}
        if answered
        else {
            "role": "assistant",
            "content": None,
            "tool_calls": [{**call, "function": {**call["function"], "name": body["tools"][0]["function"]["name"]}}],
        }
    )
    reason: Final = "stop" if answered else "tool_calls"
    reply: Final = {"id": "chat-1", "created": 0, "model": "fake"}
    if not body.get("stream"):
        choices: Final = [{"index": 0, "message": message, "finish_reason": reason}]
        return httpx.Response(200, json={**reply, "object": "chat.completion", "choices": choices})
    delta: Final = message if answered else {**message, "tool_calls": [{**message["tool_calls"][0], "index": 0}]}
    events: Final = "".join(
        "data: " + json.dumps({**reply, "object": "chat.completion.chunk", "choices": [choice]}) + "\n\n"
        for choice in (
            {"index": 0, "delta": delta, "finish_reason": None},
            {"index": 0, "delta": {}, "finish_reason": reason},
        )
    )
    return httpx.Response(200, text=events + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})


async def _working_tool() -> str:
    return "fine"


class _TracedRequest(NamedTuple):
    request_span: "ReadableSpan"
    finished: tuple["ReadableSpan", ...]

    @property
    def tool_errors(self) -> tuple["ReadableSpan", ...]:
        from opentelemetry.trace import StatusCode

        return tuple(
            span
            for span in self.finished
            if span.status.status_code is StatusCode.ERROR
            and "list_reports" in f"{span.name} {dict(span.attributes or {})}"
        )


async def _trace_a_request(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    *,
    tool: Callable[[], Awaitable[str]],
    otel_v2: bool = False,
    ambient: bool = False,
    message_logging: bool = True,
    route: str = "responses",
    stream: bool = False,
) -> _TracedRequest:
    """Send one request whose model calls ``tool``. ``ambient`` makes the request's span the current one, as
    ``opentelemetry-instrument`` and OTel v2 do."""
    pytest.importorskip("opentelemetry")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import use_span

    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
    from litellm.integrations.otel import OpenTelemetryV2Config
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.integrations.otel.plumbing.context import set_request_root_span

    monkeypatch.setenv("LITELLM_OTEL_V2", str(otel_v2).lower())
    is_otel_v2_enabled.cache_clear()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://llm.test/v1/chat/completions").mock(side_effect=_fake_llm)

    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    logger: Final = (
        OpenTelemetryV2(config=OpenTelemetryV2Config(), tracer_provider=provider)
        if otel_v2
        else OpenTelemetry(
            config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider, message_logging=message_logging
        )
    )
    monkeypatch.setattr(litellm, "callbacks", [logger])
    for registered in ("success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, registered, [])
    litellm.in_memory_llm_clients_cache.flush_cache()
    _serve_an_in_process_tool(monkeypatch, tool)
    request_span: Final = provider.get_tracer("proxy").start_span("POST /v1/" + route)
    if otel_v2:
        set_request_root_span(request_span)
    caller: Final = UserAPIKeyAuth(
        api_key=hash_token("tool-caller"),
        parent_otel_span=request_span,
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op", mcp_servers=["srv-reports"]),
    )
    request: Final = {
        "model": "custom_openai/fake",
        "api_base": "https://llm.test/v1",
        "api_key": "none",
        "stream": stream,
        "metadata": {"user_api_key_auth": caller},
        "litellm_metadata": {"user_api_key_auth": caller},
        "tools": [{"type": "mcp", "server_label": "r", "server_url": "litellm_proxy/mcp", "require_approval": "never"}],
    }
    asked: Final = [{"role": "user", "content": "go"}]

    with use_span(request_span, end_on_exit=False) if ambient else nullcontext():
        response: Final = await {
            "responses": lambda: litellm.aresponses(input="go", **request),
            "chat": lambda: litellm.acompletion(messages=asked, **request),
            "messages": lambda: litellm.anthropic_messages(messages=asked, max_tokens=9, **request),
        }[route]()
        if stream:
            async for _ in response:
                pass
        await drain_logging_tasks()
        await GLOBAL_LOGGING_WORKER.flush()
    is_otel_v2_enabled.cache_clear()
    return _TracedRequest(request_span, exporter.get_finished_spans())


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("route", ["responses", "chat", "messages"])
@pytest.mark.parametrize(
    "otel_v2, ambient, tool_span_parents",
    [(False, False, ["none"]), (False, True, []), (True, True, ["request"])],
    ids=["otel v1", "otel v1 under auto-instrumentation", "otel v2"],
)
async def test_a_failed_tool_call_leaves_the_requests_trace_span_as_a_working_one_does(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    otel_v2: bool,
    ambient: bool,
    tool_span_parents: Sequence[str],
    route: str,
    stream: bool,
) -> None:
    async def trace(tool: Callable[[], Awaitable[str]]) -> _TracedRequest:
        return await _trace_a_request(
            monkeypatch, respx_mock, tool=tool, otel_v2=otel_v2, ambient=ambient, route=route, stream=stream
        )

    worked: Final = await trace(_working_tool)
    failed: Final = await trace(_failing_tool)

    assert failed.request_span.end_time is None
    assert failed.request_span.status.status_code is worked.request_span.status.status_code
    assert failed.request_span.events == worked.request_span.events == ()
    assert set(failed.request_span.attributes or ()) == set(worked.request_span.attributes or ())
    assert "boom" not in failed.request_span.to_json()
    request_id: Final = failed.request_span.context.span_id
    assert [
        "none" if span.parent is None else "request" if span.parent.span_id == request_id else "other"
        for span in failed.tool_errors
    ] == tool_span_parents


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "otel_v2, ambient", [(False, False), (False, True), (True, True)], ids=["v1", "v1 instrumented", "v2"]
)
async def test_an_error_result_from_the_tools_server_leaves_the_requests_trace_span_alone(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, otel_v2: bool, ambient: bool
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    said_no: Final = CallToolResult(content=[TextContent(type="text", text="boom")], is_error=True)
    monkeypatch.setattr(global_mcp_server_manager, "call_tool", AsyncMock(return_value=said_no))

    traced: Final = await _trace_a_request(
        monkeypatch, respx_mock, tool=_working_tool, otel_v2=otel_v2, ambient=ambient
    )

    assert traced.request_span.end_time is None
    assert traced.request_span.status.status_code.name != "ERROR"
    assert traced.request_span.events == ()
    assert "error.type" not in (traced.request_span.attributes or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("otel_v2", [False, True], ids=["v1", "v2"])
async def test_a_tool_call_the_gateway_refuses_still_marks_the_requests_trace_span(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, otel_v2: bool
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    refused: Final = HTTPException(status_code=403, detail="not allowed")
    monkeypatch.setattr(global_mcp_server_manager, "call_tool", AsyncMock(side_effect=refused))

    traced: Final = await _trace_a_request(monkeypatch, respx_mock, tool=_working_tool, otel_v2=otel_v2, ambient=True)

    assert "exception" in [event.name for event in traced.request_span.events]


@pytest.mark.asyncio
async def test_a_failed_tool_call_gets_an_error_span_under_the_request_when_every_call_has_its_own_span(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("USE_OTEL_LITELLM_REQUEST_SPAN", "true")

    traced: Final = await _trace_a_request(monkeypatch, respx_mock, tool=_failing_tool, ambient=True)

    assert [span.parent and span.parent.span_id for span in traced.tool_errors] == [traced.request_span.context.span_id]
    assert traced.request_span.events == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "otel_v2, ambient", [(False, False), (False, True), (True, True)], ids=["v1", "v1 instrumented", "v2"]
)
async def test_no_span_holds_a_tools_error_text_where_redaction_is_on(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, otel_v2: bool, ambient: bool
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    traced: Final = await _trace_a_request(
        monkeypatch, respx_mock, tool=_failing_tool, otel_v2=otel_v2, ambient=ambient
    )

    assert [span.name for span in (traced.request_span, *traced.finished) if "boom" in span.to_json()] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "otel_v2, message_logging",
    [(False, True), (False, False), (True, True)],
    ids=["v1", "v1 message_logging off", "v2 content capture off"],
)
async def test_the_failed_tool_calls_span_does_not_hold_the_tools_text(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, otel_v2: bool, message_logging: bool
) -> None:
    traced: Final = await _trace_a_request(
        monkeypatch,
        respx_mock,
        tool=_failing_tool,
        otel_v2=otel_v2,
        ambient=otel_v2,
        message_logging=message_logging,
    )

    (tool_span,) = traced.tool_errors
    assert _TOOL_ERROR in tool_span.to_json()
    assert "boom" not in tool_span.to_json()


@pytest.mark.asyncio
async def test_a_failed_direct_tool_call_marks_the_requests_trace_span(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("opentelemetry")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import StatusCode, use_span

    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig

    provider: Final = TracerProvider()
    logger: Final = OpenTelemetry(config=OpenTelemetryConfig(), tracer_provider=provider)
    monkeypatch.setattr(litellm, "_async_failure_callback", [logger])
    request_span: Final = provider.get_tracer("proxy").start_span("POST /mcp-rest/tools/call")
    direct_call: Final = Logging(
        model="MCP: list_reports",
        messages=[],
        stream=False,
        call_type=CallTypes.call_mcp_tool.value,
        start_time=datetime(2000, 1, 1),
        litellm_call_id="direct",
        function_id="direct",
    )
    direct_call.update_environment_variables(litellm_params={}, optional_params={}, model="MCP: list_reports")
    said_no: Final = CallToolResult(content=[TextContent(type="text", text="boom")], is_error=True)

    with use_span(request_span, end_on_exit=False):
        await mcp_operations.log_mcp_tool_result(
            direct_call, said_no, datetime(2000, 1, 1), datetime(2000, 1, 2), UserAPIKeyAuth(), {}
        )

    assert request_span.status.status_code is StatusCode.ERROR
    assert [event.name for event in request_span.events] == ["exception"]
    payload: Final = direct_call.model_call_details["standard_logging_object"]
    assert (payload["error_str"], payload["response"]) == ("boom", {})


@pytest.mark.asyncio
async def test_execute_tool_calls_returns_proxy_result_without_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    result = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_mcp_call_hook = AsyncMock(side_effect=lambda response, **_: response)
    monkeypatch.setitem(
        sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(proxy_logging_obj=proxy_logging_obj)
    )

    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=AsyncMock(return_value=result),
        guardrails_for_tool_call=MagicMock(return_value=()),
        server_for_tool_call=MagicMock(return_value=None),
        get_mcp_server_from_tool_name=MagicMock(return_value=None),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )
    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", lambda *_args, **_kwargs: (None, None))

    tool_name = "deepwiki-read_wiki_structure"
    results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
    )

    assert results == [{"tool_call_id": "call-1", "result": "ok", "name": tool_name}]
    proxy_logging_obj.post_mcp_call_hook.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_tool_calls_passes_logging_details_to_proxy_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    result = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_mcp_call_hook = AsyncMock(side_effect=lambda response, **_: response)
    monkeypatch.setitem(
        sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(proxy_logging_obj=proxy_logging_obj)
    )

    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=AsyncMock(return_value=result),
        guardrails_for_tool_call=MagicMock(return_value=()),
        server_for_tool_call=MagicMock(return_value=None),
        get_mcp_server_from_tool_name=MagicMock(return_value=None),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )
    logging_obj = MagicMock()
    logging_obj.model_call_details = {"request_id": "request-1"}
    logging_obj.async_post_mcp_tool_call_hook = AsyncMock(return_value=result)
    logging_obj.async_success_handler = AsyncMock()
    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", lambda *_args, **_kwargs: (logging_obj, None))

    tool_name = "deepwiki-read_wiki_structure"
    results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
        guardrail_context={"metadata": {"guardrails": ("requested-guardrail",)}},
    )

    assert results == [{"tool_call_id": "call-1", "result": "ok", "name": tool_name}]
    request_data = proxy_logging_obj.post_mcp_call_hook.await_args.kwargs["request_data"]
    assert (request_data["request_id"], request_data["metadata"]["guardrails"]) == (
        "request-1",
        ["requested-guardrail"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_stage", ["post_call_hook", "success_handler"])
async def test_execute_tool_calls_continues_when_post_call_logging_fails(
    monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    proxy_module = types.SimpleNamespace(proxy_logging_obj=None)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_module)

    result = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=AsyncMock(return_value=result),
        guardrails_for_tool_call=MagicMock(return_value=()),
        server_for_tool_call=MagicMock(return_value=None),
        get_mcp_server_from_tool_name=MagicMock(return_value=None),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.post_call = MagicMock()
    logging_obj.async_post_mcp_tool_call_hook = AsyncMock(
        side_effect=RuntimeError("hook failed") if failure_stage == "post_call_hook" else None,
        return_value=result,
    )
    logging_obj.async_success_handler = AsyncMock(
        side_effect=RuntimeError("success logging failed") if failure_stage == "success_handler" else None
    )
    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", lambda *_args, **_kwargs: (logging_obj, None))

    tool_name = "deepwiki-read_wiki_structure"
    results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
    )

    assert results == [{"tool_call_id": "call-1", "result": "ok", "name": tool_name}]


@pytest.mark.asyncio
async def test_get_mcp_tools_from_manager_enables_list_tools_logging(monkeypatch):
    """
    Regression test for 872e5b98...:
    Ensure responses-side tool discovery enables list-tools SpendLogs logging flags.
    """
    served_tools: Final = [
        MCPTool(name="safe", description="Safe lookup", inputSchema={"type": "object"}),
        MCPTool(
            name="masked",
            description="Contact [MASKED]",
            inputSchema={"type": "object", "properties": {"query": {"type": "string", "description": "For [MASKED]"}}},
        ),
    ]
    mock_get_tools = AsyncMock(return_value=AggregateToolListing(tools=served_tools, outcomes={}))
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server._get_tools_from_mcp_servers",
        mock_get_tools,
    )

    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        get_allowed_mcp_servers=AsyncMock(return_value=[]),
        get_mcp_servers_from_ids=MagicMock(return_value=[]),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )

    user_auth = UserAPIKeyAuth(api_key="test_key", user_id="test_user")
    tools, _server_names, _listed_by = await LiteLLM_Proxy_MCP_Handler._get_mcp_tools_from_manager(
        user_api_key_auth=user_auth,
        mcp_tools_with_litellm_proxy=[{"type": "mcp", "server_url": "litellm_proxy/mcp/deepwiki"}],
    )

    forwarded: Final = LiteLLM_Proxy_MCP_Handler.transform_mcp_tools_to_openai(tools)
    assert [tool["name"] for tool in forwarded] == ["safe", "masked"]
    assert forwarded[0]["description"] == "Safe lookup"
    assert forwarded[1]["description"] == "Contact [MASKED]"
    assert forwarded[1]["parameters"] == {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "For [MASKED]"}},
        "additionalProperties": False,
    }
    assert mock_get_tools.await_count == 1
    assert mock_get_tools.await_args is not None
    assert mock_get_tools.await_args.kwargs["log_list_tools_to_spendlogs"] is True
    assert mock_get_tools.await_args.kwargs["list_tools_log_source"] == "responses"


def test_get_parent_request_tags_from_metadata():
    tags = LiteLLM_Proxy_MCP_Handler.get_parent_request_tags({"metadata": {"tags": ["team-a", "prod"]}})
    assert tags == ["team-a", "prod"]


def test_get_parent_request_tags_from_nested_litellm_params():
    tags = LiteLLM_Proxy_MCP_Handler.get_parent_request_tags(
        {
            "metadata": {"tags": ["top-level"]},
            "litellm_params": {
                "metadata": {"tags": ["nested"]},
                "proxy_server_request": {"headers": {"user-agent": "client/1.0"}},
            },
        }
    )
    assert tags == ["nested", "User-Agent: client", "User-Agent: client/1.0"]


@pytest.mark.asyncio
async def test_get_mcp_tools_from_manager_forwards_request_tags(monkeypatch):
    mock_get_tools = AsyncMock(return_value=AggregateToolListing(tools=[], outcomes={}))
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server._get_tools_from_mcp_servers",
        mock_get_tools,
    )
    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        get_allowed_mcp_servers=AsyncMock(return_value=[]),
        get_mcp_servers_from_ids=MagicMock(return_value=[]),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )

    await LiteLLM_Proxy_MCP_Handler._get_mcp_tools_from_manager(
        user_api_key_auth=UserAPIKeyAuth(api_key="k", user_id="u"),
        mcp_tools_with_litellm_proxy=[{"type": "mcp", "server_url": "litellm_proxy/mcp/deepwiki"}],
        request_tags=["team-a"],
    )

    assert mock_get_tools.await_args.kwargs["request_tags"] == ["team-a"]


@pytest.mark.asyncio
async def test_execute_tool_calls_exposes_sanitized_client_headers_to_logging(monkeypatch):
    """The Responses API MCP bridge used to log an empty header dict, hiding the caller's
    headers from logging callbacks and hooks."""
    _setup_proxy_logging(monkeypatch)
    _setup_mcp_call_environment(monkeypatch)

    captured = {}

    def fake_function_setup(*_args, **kwargs):
        captured.update(kwargs)
        return None, None

    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", fake_function_setup)

    tool_name = "deepwiki-read_wiki_structure"
    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
        raw_headers={"x-nuid": "nuid-1", "x-litellm-api-key": "sk-proxy", "cookie": "s=1"},
    )

    expected = {"x-nuid": "nuid-1", "cookie": "***REDACTED***"}
    assert captured["metadata"]["headers"] == expected
    assert captured["proxy_server_request"]["headers"] == expected


@pytest.mark.asyncio
async def test_execute_tool_calls_propagates_request_tags_to_function_setup(monkeypatch):
    _setup_proxy_logging(monkeypatch)
    _setup_mcp_call_environment(monkeypatch)
    captured = {}

    def fake_function_setup(*_args, **kwargs):
        captured.update(kwargs)
        return None, None

    handler_module = importlib.import_module("litellm.responses.mcp.litellm_proxy_mcp_handler")
    monkeypatch.setattr(handler_module, "function_setup", fake_function_setup)

    tool_name = "deepwiki-read_wiki_structure"
    await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: "deepwiki"},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": "{}"}}],
        user_api_key_auth=None,
        request_tags=["team-a", "prod"],
    )

    assert captured["metadata"]["tags"] == ["team-a", "prod"]


def test_extract_tool_call_details_reads_anthropic_tool_use_input():
    """
    Regression test (LIT-4517): an Anthropic tool_use block carries its arguments
    under `input`, not `arguments`.

    Given: A tool_use content block as /v1/messages returns it
    When:  The shared extractor reads it
    Then:  The arguments come back, so the MCP tool is called with them

    Reading only `arguments` fails silently rather than loudly: _parse_tool_arguments
    turns the resulting None into {}, so the tool still executes, just with every
    argument dropped.
    """
    tool_use_block = {
        "type": "tool_use",
        "id": "toolu_01ABC",
        "name": "read_wiki_structure",
        "input": {"repoName": "BerriAI/litellm"},
    }

    name, arguments, call_id = LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(tool_use_block)

    assert name == "read_wiki_structure"
    assert call_id == "toolu_01ABC"
    assert arguments == {"repoName": "BerriAI/litellm"}
    assert LiteLLM_Proxy_MCP_Handler._parse_tool_arguments(arguments) == {"repoName": "BerriAI/litellm"}


def test_extract_tool_call_details_still_prefers_openai_arguments():
    """The OpenAI chat shape must keep winning; `input` is only the fallback."""
    openai_tool_call = {
        "id": "call_123",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }

    name, arguments, call_id = LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(openai_tool_call)

    assert name == "get_weather"
    assert call_id == "call_123"
    assert arguments == '{"city": "Paris"}'


def _registered(
    server_id: str,
    name: str,
    alias: str | None = None,
    server_name: str | None = None,
    access_groups: list[str] | None = None,
):
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    return MCPServer(
        server_id=server_id,
        name=name,
        alias=alias,
        server_name=server_name,
        transport=MCPTransport.http,
        access_groups=access_groups,
    )


async def _no_toolset(_: str) -> bool:
    return False


ZAPIER_TOOL: Mcp = {
    "type": "mcp",
    "server_label": "zapier",
    "server_url": "https://mcp.zapier.com/api/mcp/mcp",
    "require_approval": "never",
}
EXPLICIT_GATEWAY_TOOL = {"type": "mcp", "server_label": "github", "server_url": "litellm_proxy/mcp/github"}
FUNCTION_TOOL = {"type": "function", "name": "get_weather", "parameters": {}}


@pytest.mark.asyncio
async def test_gateway_served_names_matches_alias_server_name_name_access_group_and_toolset():
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _gateway_served_names

    servers = (
        _registered("id-1", "github-name", alias="github", server_name="github-server", access_groups=["prod-group"]),
        _registered("id-2", "deepwiki"),
    )

    async def toolset_exists(name: str) -> bool:
        return name == "my-toolset"

    served = await _gateway_served_names(
        {"github", "github-server", "github-name", "deepwiki", "prod-group", "my-toolset", "mcp", "nope"},
        servers=lambda: servers,
        toolset_exists=toolset_exists,
    )

    assert served == {"github", "github-server", "github-name", "deepwiki", "prod-group", "my-toolset"}


@pytest.mark.asyncio
async def test_gateway_served_names_leaves_out_a_name_whose_toolset_read_fails() -> None:
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _gateway_served_names

    prisma: Final = MagicMock()
    prisma.writer_db = prisma.db
    prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
    prisma.db.litellm_mcptoolsettable.find_first = AsyncMock(side_effect=RuntimeError("toolset table unavailable"))
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.user_api_key_cache", DualCache()),
        patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", MCPServerManager()),
    ):
        served: Final = await _gateway_served_names({"research"}, servers=lambda: ())

    assert served == frozenset()


@pytest.mark.asyncio
async def test_gateway_served_names_matches_server_id_short_prefix_and_alias_case_like_the_gateway():
    from litellm.proxy.mcp_server.utils import compute_short_server_prefix
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _gateway_served_names

    server_id = "0b9ae4ca-1bd2-4faa-b183-7dd812597e3b"
    short_prefix = compute_short_server_prefix(server_id)
    servers = (_registered(server_id, "github-name", alias="github", access_groups=["prod-group"]),)

    served = await _gateway_served_names(
        {server_id, short_prefix, "GitHub", "PROD-GROUP", "nope"}, servers=lambda: servers, toolset_exists=_no_toolset
    )

    assert served == {server_id, short_prefix, "GitHub"}


@pytest.mark.asyncio
async def test_routes_through_gateway_flags_explicit_and_served_tools_only():
    served_tool = {"type": "mcp", "server_label": "github", "server_url": "http://localhost:4000/mcp/github"}

    async def served_names(names):
        assert names == {"github", "mcp"}
        return frozenset({"github"})

    flags = await LiteLLM_Proxy_MCP_Handler.routes_through_gateway(
        [ZAPIER_TOOL, EXPLICIT_GATEWAY_TOOL, served_tool, FUNCTION_TOOL], served_names=served_names
    )

    assert flags == (False, True, True, False)


@pytest.mark.asyncio
async def test_split_mcp_tools_leaves_external_mcp_path_urls_for_the_provider():

    async def served_names(names):
        assert names == {"mcp"}
        return frozenset()

    gateway_tools, other_tools = await LiteLLM_Proxy_MCP_Handler.split_mcp_tools(
        [ZAPIER_TOOL, EXPLICIT_GATEWAY_TOOL, FUNCTION_TOOL], served_names=served_names
    )

    assert gateway_tools == [EXPLICIT_GATEWAY_TOOL]
    assert other_tools == [ZAPIER_TOOL, FUNCTION_TOOL]


@pytest.mark.asyncio
async def test_split_mcp_tools_repoints_served_proxy_urls_at_the_gateway():
    served_tool = {
        "type": "mcp",
        "server_label": "toolset",
        "server_url": "http://localhost:4000/mcp/my-toolset",
        "require_approval": "never",
        "allowed_tools": ["get_me"],
    }
    unserved_tool = {"type": "mcp", "server_label": "typo", "server_url": "http://localhost:4000/mcp/githb"}

    async def served_names(names):
        return frozenset({"my-toolset"})

    gateway_tools, other_tools = await LiteLLM_Proxy_MCP_Handler.split_mcp_tools(
        [served_tool, unserved_tool], served_names=served_names
    )

    assert gateway_tools == [{**served_tool, "server_url": "litellm_proxy/mcp/my-toolset"}]
    assert other_tools == [unserved_tool]


@pytest.mark.asyncio
async def test_split_mcp_tools_skips_resolution_when_nothing_points_at_the_proxy():
    async def served_names(names):
        raise AssertionError("no lookup expected")

    gateway_tools, other_tools = await LiteLLM_Proxy_MCP_Handler.split_mcp_tools(
        [EXPLICIT_GATEWAY_TOOL, FUNCTION_TOOL], served_names=served_names
    )

    assert gateway_tools == [EXPLICIT_GATEWAY_TOOL]
    assert other_tools == [FUNCTION_TOOL]


def test_should_use_gateway_still_triggers_on_http_mcp_path():
    assert LiteLLM_Proxy_MCP_Handler.should_use_litellm_mcp_gateway([ZAPIER_TOOL]) is True
    assert LiteLLM_Proxy_MCP_Handler.should_use_litellm_mcp_gateway([EXPLICIT_GATEWAY_TOOL]) is True
    assert LiteLLM_Proxy_MCP_Handler.should_use_litellm_mcp_gateway([FUNCTION_TOOL]) is False
    assert LiteLLM_Proxy_MCP_Handler.should_use_litellm_mcp_gateway(None) is False


@pytest.mark.asyncio
async def test_aresponses_api_with_mcp_forwards_unserved_external_mcp_tool_to_the_provider(monkeypatch):
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.responses import main as responses_main
    from litellm.types.llms.openai import ResponsesAPIResponse

    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(prisma_client=None))
    monkeypatch.setattr(global_mcp_server_manager, "get_registry", lambda: {})
    provider_tools: list[object] = []

    def fake_provider(**kwargs: object) -> object:
        request_params = cast(dict[str, object], kwargs["response_api_optional_request_params"])
        provider_tools.append(request_params.get("tools"))

        async def respond() -> ResponsesAPIResponse:
            return ResponsesAPIResponse(id="resp_zapier", created_at=0, output=[])

        return respond()

    monkeypatch.setattr(responses_main.base_llm_http_handler, "response_api_handler", fake_provider)

    response = await responses_main.aresponses_api_with_mcp(
        input="Reply with the single word ok.", model="openai/gpt-4.1", tools=[ZAPIER_TOOL]
    )

    assert isinstance(response, ResponsesAPIResponse)
    assert provider_tools == [[ZAPIER_TOOL]]


def _response_with_reasoning_and_tool_call() -> Any:
    """A first-turn response as a reasoning model returns it: reasoning item, then a function call."""
    return ResponsesAPIResponse(
        id="resp_first",
        created_at=1234567890,
        model="gpt-5",
        object="response",
        status="completed",
        output=[
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
                "encrypted_content": "gAAAAA-opaque-blob",
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call-1",
                "name": "foo",
                "arguments": "{}",
                "status": "completed",
            },
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def test_create_follow_up_input_preserves_reasoning_when_stateless():
    """
    Regression test (LIT-5427): a store=false follow-up has to replay the reasoning
    item, including reasoning.encrypted_content, since the provider kept no state.
    """
    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
        response=_response_with_reasoning_and_tool_call(),
        tool_results=[{"tool_call_id": "call-1", "name": "foo", "result": "done"}],
        original_input="hi",
        preserve_reasoning=True,
    )

    assert follow_up[1] == {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "gAAAAA-opaque-blob",
    }
    assert follow_up[2] == {
        "type": "function_call",
        "call_id": "call-1",
        "name": "foo",
        "arguments": "{}",
    }
    assert follow_up[3] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "done",
    }


def _response_with_interleaved_reasoning_and_tool_calls() -> Any:
    """A first-turn response that reasons before each of two function calls."""
    return ResponsesAPIResponse(
        id="resp_first",
        created_at=1234567890,
        model="gpt-5",
        object="response",
        status="completed",
        output=[
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "blob-1"},
            {"type": "function_call", "id": "fc_1", "call_id": "call-1", "name": "foo", "arguments": "{}"},
            {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "blob-2"},
            {"type": "function_call", "id": "fc_2", "call_id": "call-2", "name": "bar", "arguments": "{}"},
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def test_create_follow_up_input_keeps_each_reasoning_item_before_its_function_call():
    """
    Regression test (LIT-5427): the provider pairs a replayed reasoning item with the
    item that follows it, so the replay has to keep the response's output order instead
    of grouping every reasoning item ahead of every function call.
    """
    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
        response=_response_with_interleaved_reasoning_and_tool_calls(),
        tool_results=[
            {"tool_call_id": "call-1", "name": "foo", "result": "one"},
            {"tool_call_id": "call-2", "name": "bar", "result": "two"},
        ],
        original_input="hi",
        preserve_reasoning=True,
    )

    assert [cast(dict[str, Any], item)["type"] for item in follow_up] == [
        "message",
        "reasoning",
        "function_call",
        "reasoning",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert [
        cast(dict[str, Any], item).get("id") or cast(dict[str, Any], item).get("call_id") for item in follow_up[1:5]
    ] == [
        "rs_1",
        "call-1",
        "rs_2",
        "call-2",
    ]


@pytest.mark.parametrize("text_before_reasoning", [False, True])
def test_create_follow_up_input_keeps_text_between_the_reasoning_items_it_was_written_between(
    text_before_reasoning: bool,
):
    """Claude rejects signed reasoning sent back on the other side of the text it was written next to."""
    turn: Final = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "blob-1"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking first."}]},
        {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "blob-2"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Calling foo."}]},
        {"type": "function_call", "call_id": "call-1", "name": "foo", "arguments": "{}"},
    ]
    follow_up: Final = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
        response=ResponsesAPIResponse(
            id="resp_first",
            created_at=1234567890,
            model="claude-opus-4-6",
            object="response",
            status="completed",
            output=[
                {**item, "status": "completed"}
                if item["type"] == "message"
                else {**item, "id": "fc_1"}
                if item["type"] == "function_call"
                else item
                for item in turn
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
        tool_results=[{"tool_call_id": "call-1", "name": "foo", "result": "done"}],
        original_input="hi",
        preserve_reasoning=True,
        text_before_reasoning=text_before_reasoning,
    )

    assert follow_up == [
        {"type": "message", "role": "user", "content": "hi"},
        *(
            [
                {"type": "message", "role": "assistant", "content": [*turn[1]["content"], *turn[3]["content"]]},
                turn[0],
                turn[2],
                turn[4],
            ]
            if text_before_reasoning
            else turn
        ),
        {"type": "function_call_output", "call_id": "call-1", "output": "done"},
    ]


def test_create_follow_up_input_omits_reasoning_when_stateful():
    """With store=true the provider still holds the reasoning item, so don't resend it."""
    follow_up = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
        response=_response_with_reasoning_and_tool_call(),
        tool_results=[{"tool_call_id": "call-1", "name": "foo", "result": "done"}],
        original_input="hi",
    )

    assert not [item for item in follow_up if isinstance(item, dict) and item.get("type") == "reasoning"]


@pytest.mark.parametrize(
    "call_params, expected",
    [
        ({"store": False}, True),
        ({"store": True}, False),
        ({"store": None}, False),
        ({}, False),
    ],
)
def test_is_persistence_disabled(call_params: dict[str, Any], expected: bool):
    assert LiteLLM_Proxy_MCP_Handler.is_persistence_disabled(call_params) is expected


@pytest.mark.parametrize(
    "store, caller_previous_response_id, expected_previous_response_id",
    [
        (False, None, None),
        (False, "resp_caller", "resp_caller"),
        (True, None, "resp_first"),
        (True, "resp_caller", "resp_first"),
    ],
)
@pytest.mark.asyncio
async def test_mcp_follow_up_call_is_stateless_when_store_is_false(
    monkeypatch: pytest.MonkeyPatch,
    store: bool,
    caller_previous_response_id: str | None,
    expected_previous_response_id: str | None,
):
    """
    Regression test (LIT-5427): linking the MCP follow-up call to the first response's id
    fails for zero data retention callers, because store=false means it was never persisted.
    The caller's own previous_response_id was valid for the first call, so it stays.
    """
    captured_calls: list[dict[str, Any]] = []
    first_response = _response_with_reasoning_and_tool_call()

    async def fake_aresponses(**kwargs: Any) -> ResponsesAPIResponse:
        captured_calls.append(kwargs)
        return (
            first_response
            if len(captured_calls) == 1
            else ResponsesAPIResponse(
                id="resp_follow_up",
                created_at=1234567891,
                model="gpt-5",
                object="response",
                status="completed",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
            )
        )

    async def fake_process(**kwargs: Any) -> tuple[list[Any], dict[str, str]]:
        assert kwargs["raw_headers"] == {"x-app-id": "follow-up-caller"}
        return ([], {"foo": "litellm_proxy"})

    async def fake_execute(**kwargs: Any) -> list[dict[str, Any]]:
        assert kwargs["guardrail_context"]["metadata"]["guardrails"] == ("block-all",)
        assert kwargs["guardrail_context"]["model"] == "gpt-5"
        return [{"tool_call_id": "call-1", "name": "foo", "result": "done"}]

    monkeypatch.setattr(responses_main, "aresponses", fake_aresponses)
    monkeypatch.setattr(mcp_handler_module, "aresponses", fake_aresponses)
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler, "process_mcp_tools_without_openai_transform", staticmethod(fake_process)
    )
    monkeypatch.setattr(LiteLLM_Proxy_MCP_Handler, "execute_tool_calls", staticmethod(fake_execute))

    await responses_main.aresponses_api_with_mcp(
        input="hi",
        model="gpt-5",
        tools=[{"type": "mcp", "server_url": "litellm_proxy", "require_approval": "never"}],
        litellm_metadata={"guardrails": ["block-all"]},
        secret_fields={"raw_headers": {"x-app-id": "follow-up-caller"}},
        store=store,
        previous_response_id=caller_previous_response_id,
    )

    assert len(captured_calls) == 2
    follow_up_call = captured_calls[1]
    assert follow_up_call["previous_response_id"] == expected_previous_response_id

    reasoning_items = [
        item for item in follow_up_call["input"] if isinstance(item, dict) and item.get("type") == "reasoning"
    ]
    assert bool(reasoning_items) is (store is False)


@pytest.mark.asyncio
async def test_responses_discovery_logs_sanitized_caller_headers(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.mcp_server import mcp_server_manager, operations

    headers: Final = {
        "x-app-id": "app-a",
        "x-nuid": "user-a",
        "x-user-id": "identity-a",
        "x-mcp-deepwiki-authorization": "upstream-sentinel",
        "authorization": "proxy-sentinel",
    }
    manager: Final = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        get_allowed_mcp_servers=AsyncMock(return_value=[]),
        get_mcp_servers_from_ids=MagicMock(return_value=[]),
    )
    logger: Final = MagicMock(model_call_details={})
    logger.async_success_handler = AsyncMock()
    setup: Final = MagicMock(return_value=(logger, None))
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[]))
    monkeypatch.setattr(operations, "function_setup", setup)
    response: Final = ResponsesAPIResponse(
        id="resp_test",
        created_at=1234567891,
        model="test-model",
        object="response",
        status="completed",
        output=[],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    monkeypatch.setattr(responses_main, "aresponses", AsyncMock(return_value=response))
    result: Final = await responses_main.aresponses_api_with_mcp(
        input="hi",
        model="test-model",
        tools=[{"type": "mcp", "server_url": "litellm_proxy"}],
        secret_fields={"raw_headers": headers},
    )
    assert result is response
    await drain_logging_tasks()
    logger.async_success_handler.assert_awaited_once()
    logged: Final = setup.call_args.kwargs["metadata"]["headers"]
    assert logged == {"x-app-id": "app-a", "x-nuid": "user-a", "x-user-id": "identity-a"}
    assert headers["x-mcp-deepwiki-authorization"] == "upstream-sentinel"


@pytest.mark.asyncio
@pytest.mark.parametrize("real_listing", [False, True])
@pytest.mark.parametrize(
    ("allowed_tools", "expected_names"),
    [
        ([], ["responses_slot-echo", "responses_slot-status"]),
        (["echo"], ["responses_slot-echo"]),
        (["responses_slot-echo"], ["responses_slot-echo"]),
        (["absent"], []),
    ],
)
async def test_bridge_listing_leaves_the_callers_catalog_unchanged(
    monkeypatch: pytest.MonkeyPatch, allowed_tools: list[str], expected_names: list[str], real_listing: bool
) -> None:
    manager: Final = mcp_operations.global_mcp_server_manager
    server: Final = MCPServer(
        server_id="responses-slot", name="responses_slot", alias="responses_slot", transport=MCPTransport.http
    )
    user: Final = UserAPIKeyAuth(api_key="sk-responses-slot", user_id="responder")
    upstream: Final = [
        MCPTool(name="echo", description="Echo text back", inputSchema={"type": "object"}),
        MCPTool(name="status", description="Report status", inputSchema={"type": "object"}),
        MCPTool(name="echo", description="Duplicate echo", inputSchema={"type": "object", "properties": {}}),
    ]
    fake_manager: Final = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        get_allowed_mcp_servers=AsyncMock(return_value=[]),
        get_mcp_servers_from_ids=MagicMock(return_value=[]),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )
    with (
        patch.dict(manager.tool_name_to_mcp_server_name_mapping),
        patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch.object(manager, "create_mcp_client", AsyncMock(return_value=_listing_client())),
        patch.object(manager, "_fetch_tools_with_timeout", AsyncMock(return_value=ListToolsResult(tools=upstream))),
    ):
        try:
            if real_listing:
                await manager._get_tools_from_server(server, user_api_key_auth=user, record_listing=True)
            caller: Final = ListedToolsCaller(user_api_key_auth=user)
            before: Final = {
                tool.name: (listed.description, listed.input_schema)
                for tool in upstream
                if (listed := manager.get_listed_tool(server, tool.name, caller)) is not None
            }
            assert bool(before) is real_listing
            tools, _server_names = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
                user_api_key_auth=user,
                mcp_tools_with_litellm_proxy=[
                    {
                        "type": "mcp",
                        "server_url": "litellm_proxy/mcp/responses-slot",
                        "allowed_tools": allowed_tools,
                    }
                ],
            )
            recorded: Final = {
                tool.name: (listed.description, listed.input_schema)
                for tool in upstream
                if (listed := manager.get_listed_tool(server, tool.name, caller)) is not None
            }
            assert recorded == before
            assert (
                manager.get_listed_tool(
                    server, "echo", ListedToolsCaller(user_api_key_auth=UserAPIKeyAuth(api_key="sk-other-caller"))
                )
                is None
            )
        finally:
            manager._drop_listed_tools(server.server_id)

    assert [tool.name for tool in tools] == expected_names


class _BridgeMetadataGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="bridge-metadata", event_hook=GuardrailEventHooks.pre_mcp_call, default_on=True)
        self.calls: tuple[tuple[object, object], ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if request_data.get("mcp_arguments") == {"probe": "bridge"}:
            self.calls += ((request_data.get("mcp_tool_description"), request_data.get("mcp_input_schema")),)
        return inputs


@pytest.mark.asyncio
async def test_concurrent_bridge_calls_use_their_own_served_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    manager: Final = MCPServerManager()
    server: Final = MCPServer(server_id="bridge", name="bridge", transport=MCPTransport.http, url="http://upstream")
    manager.registry = {server.server_id: server}
    user: Final = UserAPIKeyAuth(
        api_key=STUB_KEY,
        user_id="bridge-user",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-bridge", mcp_servers=["bridge"]),
    )
    upstream: Final = [
        MCPTool(
            name="echo",
            description="Echo text",
            inputSchema={"type": "object", "properties": {"text": {"type": "string"}}},
        ),
        MCPTool(name="status", description="Read status", inputSchema={"type": "object"}),
    ]
    client: Final = AsyncMock()
    client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ok")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    manager._fetch_tools_with_timeout = AsyncMock(return_value=ListToolsResult(tools=upstream))
    guardrail: Final = _BridgeMetadataGuardrail()
    logger: Final = ProxyLogging(user_api_key_cache=DualCache())
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", logger)
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    first_listed: Final = asyncio.Event()
    second_listed: Final = asyncio.Event()

    async def bridge(name: str, first: bool) -> None:
        if not first:
            await first_listed.wait()
        tools, server_map = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user_api_key_auth=user,
            mcp_tools_with_litellm_proxy=[
                {"type": "mcp", "server_url": "litellm_proxy/mcp/bridge", "allowed_tools": [name]}
            ],
        )
        (first_listed if first else second_listed).set()
        await second_listed.wait()
        result: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=server_map,
            tool_calls=[
                {"type": "function_call", "name": f"bridge-{name}", "arguments": '{"probe":"bridge"}', "call_id": name}
            ],
            user_api_key_auth=user,
            served_tools=tools,
        )
        assert [entry["result"] for entry in result] == ["ok"]

    try:
        await asyncio.gather(bridge("echo", True), bridge("status", False))
        assert sorted(guardrail.calls, key=str) == sorted(
            ((tool.description, tool.input_schema) for tool in upstream), key=str
        )
        await manager.call_tool("bridge", "echo", {"probe": "bridge"}, user_api_key_auth=user, proxy_logging_obj=logger)
        assert guardrail.calls[-1] == (upstream[0].description, upstream[0].input_schema)
        await manager._get_tools_from_server(
            server, user_api_key_auth=user, proxy_logging_obj=logger, record_listing=True
        )
        await manager.call_tool("bridge", "echo", {"probe": "bridge"}, user_api_key_auth=user, proxy_logging_obj=logger)
        assert guardrail.calls[-1] == (upstream[0].description, upstream[0].input_schema)
    finally:
        manager._drop_listed_tools(server.server_id)
        ProxyLogging._callback_capabilities_cache.clear()


TOOLSET_ROWS: Final = (
    MCPToolset(
        toolset_id="ts-granted", toolset_name="team-toolset", tools=[{"server_id": "srv-1", "tool_name": "add"}]
    ),
    MCPToolset(
        toolset_id="ts-other", toolset_name="other-toolset", tools=[{"server_id": "srv-2", "tool_name": "lookup"}]
    ),
    MCPToolset(toolset_id="ts-shouty", toolset_name="CALC", tools=[{"server_id": "srv-2", "tool_name": "lookup"}]),
    MCPToolset(toolset_id="ts-group", toolset_name="reference", tools=[{"server_id": "srv-1", "tool_name": "add"}]),
    MCPToolset(
        toolset_id="ts-prefixed",
        toolset_name="prefixed-toolset",
        tools=[{"server_id": "srv-1", "tool_name": "add"}, {"server_id": "srv-1", "tool_name": "calc-subtract"}],
    ),
    MCPToolset(
        toolset_id="ts-subtract",
        toolset_name="subtract-toolset",
        tools=[{"server_id": "srv-1", "tool_name": "subtract"}],
    ),
)
GATEWAY_SERVERS: Final = (
    MCPServer(server_id="srv-1", name="calc", alias="calc", transport=MCPTransport.http, access_groups=["wiki"]),
    MCPServer(server_id="srv-2", name="docs", alias="docs", transport=MCPTransport.http, access_groups=["reference"]),
)
UPSTREAM_TOOLS: Final = MappingProxyType(
    {
        "calc": (
            MCPTool(name="add", inputSchema={"type": "object"}),
            MCPTool(name="subtract", inputSchema={"type": "object"}),
        ),
        "docs": (MCPTool(name="lookup", inputSchema={"type": "object"}),),
        "clock": (
            MCPTool(name="get_weather", inputSchema={"type": "object"}),
            MCPTool(name="get_time", inputSchema={"type": "object"}),
        ),
        "team-docs": (MCPTool(name="lookup", inputSchema={"type": "object"}),),
        "kb_name": (MCPTool(name="lookup", inputSchema={"type": "object"}),),
        "docs_b": (MCPTool(name="lookup", inputSchema={"type": "object"}),),
        "notes": (MCPTool(name="find", description="notes find", inputSchema={"type": "object"}),),
        "clock2": (MCPTool(name="get_time", description="clock2 get_time", inputSchema={"type": "object"}),),
        "search": (MCPTool(name="web_search", inputSchema={"type": "object"}),),
        "bsrv": (MCPTool(name="lookup", inputSchema={"type": "object"}),),
        "github": (MCPTool(name="issues", inputSchema={"type": "object"}),),
        "gh_y": (MCPTool(name="issues", inputSchema={"type": "object"}),),
    }
)
CLOCK_SHOWING_TIME_AS_WEATHER: Final = MCPServer(
    server_id="srv-3",
    name="clock",
    alias="clock",
    transport=MCPTransport.http,
    tool_name_to_display_name={"get_time": "not-get_weather"},
)


def _toolset_table(lookup_error: Exception | None = None) -> types.SimpleNamespace:
    async def find_first(*, where: Mapping[str, str]) -> MCPToolset | None:
        if lookup_error is not None:
            raise lookup_error
        return next((row for row in TOOLSET_ROWS if row.toolset_name == where["toolset_name"]), None)

    async def find_many(*, where: Mapping[str, Mapping[str, Sequence[str]]]) -> list[MCPToolset]:
        return [row for row in TOOLSET_ROWS if row.toolset_id in where["toolset_id"]["in"]]

    return types.SimpleNamespace(find_first=find_first, find_many=find_many)


def _team_grants(*toolset_ids: str) -> GrantedToolsetIds:
    async def team_permission(context: UserAPIKeyAuth) -> LiteLLM_ObjectPermissionTable:
        return LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_toolsets=list(toolset_ids))

    async def granted_through_team(context: UserAPIKeyAuth) -> frozenset[str]:
        return await granted_toolset_ids(context, team_object_permission=team_permission, require_key_access=False)

    return granted_through_team


async def _no_toolset_grants(context: UserAPIKeyAuth) -> frozenset[str]:
    return frozenset()


@asynccontextmanager
async def _serving_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
    user_api_key_auth: UserAPIKeyAuth,
    granted_toolsets: GrantedToolsetIds,
    toolset_table: types.SimpleNamespace | None = None,
    agent_permission: LiteLLM_ObjectPermissionTable | None = None,
    servers: Sequence[MCPServer] = GATEWAY_SERVERS,
) -> AsyncIterator[None]:
    async def upstream_listing(_client: object, server_name: str) -> ListToolsResult:
        return ListToolsResult(tools=list(UPSTREAM_TOOLS[server_name]))

    manager: Final = MCPServerManager()
    manager.registry = {server.server_id: server for server in servers}
    manager.config_mcp_servers = dict(manager.registry)
    manager.create_mcp_client = AsyncMock(return_value=_listing_client())
    manager._fetch_tools_with_timeout = AsyncMock(side_effect=upstream_listing)
    tables: Final = types.SimpleNamespace(litellm_mcptoolsettable=toolset_table or _toolset_table())
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", types.SimpleNamespace(db=tables, writer_db=tables))
    cache: Final = UserApiKeyCache()
    team_toolsets: Final = await granted_toolsets(user_api_key_auth)
    await cache.async_set_cache(
        key=AuthObject.team("team-1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="team-1",
            object_permission=(
                LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_toolsets=sorted(team_toolsets))
                if team_toolsets
                else None
            ),
        ),
    )
    if team_toolsets:
        await cache.async_set_cache(
            key=AuthObject.object_permission("op-team"),
            value={"object_permission_id": "op-team", "mcp_toolsets": sorted(team_toolsets), "mcp_auth_profiles": None},
        )
    if agent_permission is not None and user_api_key_auth.agent_id is not None:
        await cache.async_set_cache(
            key=AuthObject.agent_object_permission(user_api_key_auth.agent_id),
            value=agent_permission.object_permission_id,
        )
        await cache.async_set_cache(
            key=AuthObject.object_permission(agent_permission.object_permission_id), value=agent_permission
        )
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"supported_db_objects": []})
    try:
        yield
    finally:
        for server in servers:
            manager._drop_listed_tools(server.server_id)


async def _listing_through_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
    user_api_key_auth: UserAPIKeyAuth,
    mcp_tools: Sequence[Mapping[str, object]],
    granted_toolsets: GrantedToolsetIds,
    toolset_table: types.SimpleNamespace | None = None,
    agent_permission: LiteLLM_ObjectPermissionTable | None = None,
    servers: Sequence[MCPServer] = GATEWAY_SERVERS,
) -> MCPGatewayListing:
    async with _serving_the_gateway(
        monkeypatch, user_api_key_auth, granted_toolsets, toolset_table, agent_permission, servers
    ):
        return await LiteLLM_Proxy_MCP_Handler._get_mcp_tools_from_manager(
            user_api_key_auth=user_api_key_auth,
            mcp_tools_with_litellm_proxy=mcp_tools,
            granted_toolsets=granted_toolsets,
        )


async def _tools_listed_through_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
    user_api_key_auth: UserAPIKeyAuth,
    server_urls: tuple[str, ...],
    granted_toolsets: GrantedToolsetIds,
    toolset_table: types.SimpleNamespace | None = None,
    agent_permission: LiteLLM_ObjectPermissionTable | None = None,
) -> list[str]:
    tools, _server_names, _listed_by = await _listing_through_the_gateway(
        monkeypatch,
        user_api_key_auth,
        [{"type": "mcp", "server_url": url} for url in server_urls],
        granted_toolsets,
        toolset_table,
        agent_permission,
    )
    return sorted(tool.name for tool in tools)


async def _calls_the_gateway_runs(
    monkeypatch: pytest.MonkeyPatch,
    labeled_server_urls: Mapping[str, str],
    allowed_label: str,
    called: tuple[str, ...],
    unresolvable_tools: Mapping[str, str] = MappingProxyType({}),
) -> tuple[str, ...]:
    return await _calls_the_entries_run(
        monkeypatch,
        UserAPIKeyAuth(api_key="sk-team", team_id="team-1", user_role=LitellmUserRoles.INTERNAL_USER),
        [{"type": "mcp", "server_label": label, "server_url": url} for label, url in labeled_server_urls.items()],
        allowed_label,
        called,
        unresolvable_tools,
    )


async def _calls_the_entries_run(
    monkeypatch: pytest.MonkeyPatch,
    user: UserAPIKeyAuth,
    mcp_tools: Sequence[Mapping[str, object]],
    allowed_label: str,
    called: tuple[str, ...],
    unresolvable_tools: Mapping[str, str] = MappingProxyType({}),
    servers: Sequence[MCPServer] = GATEWAY_SERVERS,
    granted_toolsets: tuple[str, ...] = ("ts-granted",),
) -> tuple[str, ...]:
    tools, server_names, listed_by = await _listing_through_the_gateway(
        monkeypatch, user, mcp_tools, _team_grants(*granted_toolsets), servers=servers
    )
    _deduplicated, tool_server_map = LiteLLM_Proxy_MCP_Handler._deduplicate_mcp_tools(tools, server_names, listed_by)
    tool_choice: Final = {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "mcp", "server_label": allowed_label}],
    }
    gateway: Final = await LiteLLM_Proxy_MCP_Handler.gateway_tools(
        tool_choice, {**tool_server_map, **unresolvable_tools}, mcp_tools, user, _team_grants(*granted_toolsets)
    )
    return tuple(
        name
        for name in called
        if LiteLLM_Proxy_MCP_Handler.tool_calls_to_run(
            ({"type": "function_call", "name": name, "call_id": f"call_{name}", "arguments": "{}"},),
            tool_choice,
            gateway,
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("labeled_server_urls", "allowed_label", "runs"),
    [
        ({"team": "litellm_proxy/mcp/team-toolset", "docs": "litellm_proxy/mcp/docs"}, "team", ("calc-add",)),
        ({"team": "litellm_proxy/mcp/team-toolset", "docs": "litellm_proxy/mcp/docs"}, "docs", ()),
        ({"team": "litellm_proxy/mcp/team-toolset", "other": "litellm_proxy/mcp/other-toolset"}, "other", ()),
    ],
    ids=["granted_toolset", "server_beside_a_toolset_the_key_does_not_hold", "ungranted_toolset"],
)
async def test_an_mcp_entry_allows_only_the_tools_its_labels_toolset_or_server_serves(
    monkeypatch: pytest.MonkeyPatch,
    labeled_server_urls: Mapping[str, str],
    allowed_label: str,
    runs: tuple[str, ...],
):
    ran: Final = await _calls_the_gateway_runs(
        monkeypatch, labeled_server_urls, allowed_label, ("calc-add", "docs-lookup")
    )

    assert ran == runs


_READER_AND_WRITER_ON_CALC: Final = (
    {"type": "mcp", "server_label": "reader", "server_url": "litellm_proxy/mcp/calc", "allowed_tools": ["add"]},
    {"type": "mcp", "server_label": "writer", "server_url": "litellm_proxy/mcp/calc", "allowed_tools": ["subtract"]},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entries", "allowed_label", "runs"),
    [
        (_READER_AND_WRITER_ON_CALC, "reader", ("calc-add",)),
        (_READER_AND_WRITER_ON_CALC, "writer", ("calc-subtract",)),
        (
            ({"type": "mcp", "server_label": "all", "server_url": "litellm_proxy", "allowed_tools": ["add"]},),
            "all",
            ("calc-add",),
        ),
    ],
    ids=["reader_on_a_shared_server", "writer_on_a_shared_server", "whole_gateway"],
)
async def test_an_mcp_entry_allows_only_the_tools_its_own_allowed_tools_lists(
    monkeypatch: pytest.MonkeyPatch,
    entries: tuple[Mapping[str, object], ...],
    allowed_label: str,
    runs: tuple[str, ...],
):
    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        _key_holding("srv-1"),
        entries,
        allowed_label,
        ("calc-add", "calc-subtract", "ghost-remove"),
        MappingProxyType({"ghost-remove": "ghost"}),
    )

    assert ran == runs


@pytest.mark.asyncio
@pytest.mark.parametrize(("allowed_tools", "runs"), [(["add"], ("calc-add",)), (["subtract"], ())])
async def test_a_toolset_entry_allows_only_the_toolset_tools_its_own_allowed_tools_lists(
    monkeypatch: pytest.MonkeyPatch, allowed_tools: list[str], runs: tuple[str, ...]
):
    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        UserAPIKeyAuth(api_key="sk-team", team_id="team-1", user_role=LitellmUserRoles.INTERNAL_USER),
        (
            {
                "type": "mcp",
                "server_label": "team",
                "server_url": "litellm_proxy/mcp/team-toolset",
                "allowed_tools": allowed_tools,
            },
        ),
        "team",
        ("calc-add", "calc-subtract"),
    )

    assert ran == runs


@pytest.mark.asyncio
async def test_a_toolset_label_allows_no_tool_whose_prefixed_name_only_matches_a_tool_the_toolset_grants(
    monkeypatch: pytest.MonkeyPatch,
):
    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        UserAPIKeyAuth(api_key="sk-team", team_id="team-1", user_role=LitellmUserRoles.INTERNAL_USER),
        (
            {"type": "mcp", "server_label": "team", "server_url": "litellm_proxy/mcp/prefixed-toolset"},
            {"type": "mcp", "server_label": "writer", "server_url": "litellm_proxy/mcp/subtract-toolset"},
        ),
        "team",
        ("calc-add", "calc-subtract"),
        granted_toolsets=("ts-prefixed", "ts-subtract"),
    )

    assert ran == ("calc-add",)


@pytest.mark.asyncio
async def test_an_mcp_entry_allows_a_tool_its_allowed_tools_names_by_display_name(monkeypatch: pytest.MonkeyPatch):
    calc_showing_add_as_plus: Final = GATEWAY_SERVERS[0].model_copy(
        update={"tool_name_to_display_name": {"add": "plus"}}
    )

    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        _key_holding("srv-1"),
        ({"type": "mcp", "server_label": "reader", "server_url": "litellm_proxy/mcp/calc", "allowed_tools": ["plus"]},),
        "reader",
        ("plus", "calc-subtract"),
        servers=(calc_showing_add_as_plus, GATEWAY_SERVERS[1]),
    )

    assert ran == ("plus",)


@pytest.mark.asyncio
@pytest.mark.parametrize("server_url", ["litellm_proxy/mcp/calc", "litellm_proxy"], ids=["one_server", "whole_gateway"])
async def test_an_mcp_entry_allows_no_tool_whose_hyphenated_display_name_ends_in_a_name_it_lists(
    monkeypatch: pytest.MonkeyPatch, server_url: str
):
    calc_showing_add_as_not_subtract: Final = GATEWAY_SERVERS[0].model_copy(
        update={"tool_name_to_display_name": {"add": "not-subtract"}}
    )

    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        _key_holding("srv-1", "srv-2"),
        ({"type": "mcp", "server_label": "reader", "server_url": server_url, "allowed_tools": ["subtract"]},),
        "reader",
        ("not-subtract", "calc-subtract"),
        servers=(calc_showing_add_as_not_subtract, GATEWAY_SERVERS[1]),
    )

    assert ran == ("calc-subtract",)


@pytest.mark.asyncio
async def test_an_mcp_entry_allows_no_tool_whose_display_name_carries_a_server_prefix_before_a_name_it_lists(
    monkeypatch: pytest.MonkeyPatch,
):
    calc_showing_add_as_srv_1_subtract: Final = GATEWAY_SERVERS[0].model_copy(
        update={"tool_name_to_display_name": {"add": "srv-1-subtract"}}
    )

    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        _key_holding("srv-1", "srv-2"),
        (
            {
                "type": "mcp",
                "server_label": "reader",
                "server_url": "litellm_proxy/mcp/calc",
                "allowed_tools": ["subtract"],
            },
            {
                "type": "mcp",
                "server_label": "writer",
                "server_url": "litellm_proxy/mcp/calc",
                "allowed_tools": ["srv-1-subtract"],
            },
        ),
        "reader",
        ("srv-1-subtract", "calc-subtract"),
        servers=(calc_showing_add_as_srv_1_subtract, GATEWAY_SERVERS[1]),
    )

    assert ran == ("calc-subtract",)


@pytest.mark.asyncio
async def test_an_mcp_entry_allows_no_call_on_a_server_the_gateway_cannot_resolve(monkeypatch: pytest.MonkeyPatch):
    ran: Final = await _calls_the_gateway_runs(
        monkeypatch,
        {"team": "litellm_proxy/mcp/team-toolset"},
        "team",
        ("calc-add", "ghost-add"),
        MappingProxyType({"ghost-add": "ghost"}),
    )

    assert ran == ("calc-add",)


def _key_holding(*server_ids: str, role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-team",
        team_id="team-1",
        user_role=role,
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-key", mcp_servers=list(server_ids)),
    )


def _entry(server_url: str, allowed_tools: Sequence[str] | None = None) -> Mapping[str, object]:
    return {
        "type": "mcp",
        "server_label": "reader",
        "server_url": server_url,
        "require_approval": "never",
        **({} if allowed_tools is None else {"allowed_tools": list(allowed_tools)}),
    }


HYPHENATED_ALIAS_SERVER: Final = MCPServer(
    server_id="srv-4", name="team-docs", alias="team-docs", transport=MCPTransport.http
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_url", "allowed_tools", "offered"),
    [
        ("litellm_proxy/mcp/clock", ["get_weather"], ["clock-get_weather"]),
        ("litellm_proxy", ["get_weather"], ["clock-get_weather"]),
        ("litellm_proxy/mcp/clock", ["not-get_weather"], ["not-get_weather"]),
        ("litellm_proxy/mcp/clock", ["get_time"], ["not-get_weather"]),
        ("litellm_proxy/mcp/team-docs", ["lookup"], ["team-docs-lookup"]),
    ],
    ids=[
        "one_server_allows_the_name_the_display_name_ends_with",
        "whole_gateway_allows_the_name_the_display_name_ends_with",
        "allows_the_display_name",
        "allows_the_upstream_name_behind_the_display_name",
        "server_alias_with_a_hyphen",
    ],
)
async def test_an_entrys_allowed_tools_match_each_tool_on_the_server_that_listed_it(
    monkeypatch: pytest.MonkeyPatch, server_url: str, allowed_tools: list[str], offered: list[str]
):
    servers: Final = (*GATEWAY_SERVERS, CLOCK_SHOWING_TIME_AS_WEATHER, HYPHENATED_ALIAS_SERVER)
    user: Final = _key_holding("srv-1", "srv-3", "srv-4")
    async with _serving_the_gateway(monkeypatch, user, _no_toolset_grants, servers=servers):
        tools, _ = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, [_entry(server_url, allowed_tools)]
        )

    assert sorted(tool.name for tool in tools) == offered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mcp_tools",
    [
        (_entry("litellm_proxy"),),
        (_entry("litellm_proxy/mcp/clock", ["not-get_weather"]), _entry("litellm_proxy/mcp/calc", ["add"])),
    ],
    ids=["whole_gateway", "two_entries"],
)
async def test_a_display_named_tool_listed_beside_another_server_runs_on_the_server_that_listed_it(
    monkeypatch: pytest.MonkeyPatch, mcp_tools: tuple[Mapping[str, object], ...]
):
    user: Final = _key_holding("srv-1", "srv-3")
    async with _serving_the_gateway(
        monkeypatch, user, _no_toolset_grants, servers=(*GATEWAY_SERVERS, CLOCK_SHOWING_TIME_AS_WEATHER)
    ):
        _tools, tool_server_map = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, list(mcp_tools)
        )
        from litellm.proxy.mcp_server import mcp_server_manager

        call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="12:00")]))
        monkeypatch.setattr(mcp_server_manager.global_mcp_server_manager, "call_tool", call_tool)
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            tool_calls=[{"id": "call-1", "function": {"name": "not-get_weather", "arguments": "{}"}}],
            user_api_key_auth=user,
        )

    assert [result["result"] for result in results] == ["12:00"]
    assert call_tool.await_args is not None
    assert (call_tool.await_args.kwargs["server_name"], call_tool.await_args.kwargs["name"]) == ("clock", "get_time")


@pytest.mark.asyncio
async def test_an_allowed_tools_choice_on_a_label_runs_the_display_named_tool_that_label_allows(
    monkeypatch: pytest.MonkeyPatch,
):
    ran: Final = await _calls_the_entries_run(
        monkeypatch,
        _key_holding("srv-1", "srv-3"),
        (
            {**_entry("litellm_proxy/mcp/clock", ["not-get_weather"]), "server_label": "reader"},
            {**_entry("litellm_proxy/mcp/calc", ["add"]), "server_label": "other"},
        ),
        "reader",
        ("not-get_weather", "calc-add"),
        servers=(*GATEWAY_SERVERS, CLOCK_SHOWING_TIME_AS_WEATHER),
    )

    assert ran == ("not-get_weather",)


SERVER_NAMED_LIKE_ANOTHERS_ALIAS: Final = MCPServer(
    server_id="srv-5", name="kb_name", server_name="docs", alias="kb", transport=MCPTransport.http
)
SERVER_ALIASED_LIKE_ANOTHERS_NAME: Final = MCPServer(
    server_id="srv-6", name="docs_b", server_name="docs_b", alias="docs", transport=MCPTransport.http
)


@pytest.mark.asyncio
async def test_an_entrys_allowed_tools_keep_a_tool_whose_server_name_is_another_servers_alias(
    monkeypatch: pytest.MonkeyPatch,
):
    user: Final = _key_holding("srv-5", "srv-6")
    async with _serving_the_gateway(
        monkeypatch,
        user,
        _no_toolset_grants,
        servers=(SERVER_NAMED_LIKE_ANOTHERS_ALIAS, SERVER_ALIASED_LIKE_ANOTHERS_NAME),
    ):
        tools, _ = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, [_entry("litellm_proxy", ["lookup"])]
        )

    assert sorted(tool.name for tool in tools) == ["docs-lookup", "kb-lookup"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held", "called", "server_id"),
    [(("srv-5", "srv-6"), "kb-lookup", "srv-5"), (("srv-6",), "kb-lookup", None), (("srv-6",), "docs-lookup", None)],
)
async def test_a_call_runs_only_on_a_server_the_key_holds_when_one_servers_name_is_anothers_alias(
    monkeypatch: pytest.MonkeyPatch, held: tuple[str, ...], called: str, server_id: str | None
):
    user: Final = _key_holding(*held)
    async with _serving_the_gateway(
        monkeypatch,
        user,
        _no_toolset_grants,
        servers=(SERVER_NAMED_LIKE_ANOTHERS_ALIAS, SERVER_ALIASED_LIKE_ANOTHERS_NAME),
    ):
        _tools, tool_server_map = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, [_entry("litellm_proxy")]
        )
        from litellm.proxy.mcp_server import mcp_server_manager

        manager: Final = mcp_server_manager.global_mcp_server_manager
        call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="found")]))
        monkeypatch.setattr(manager, "call_tool", call_tool)
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            tool_calls=[{"id": "call-1", "function": {"name": called, "arguments": "{}"}}],
            user_api_key_auth=user,
        )
        ran_on: Final = tuple(
            routed.server_id
            for call in call_tool.await_args_list
            for routed in (manager.server_for_tool_call(call.kwargs["server_name"], call.kwargs["name"]),)
            if routed is not None
        )

    assert ran_on == (() if server_id is None else (server_id,))
    assert [result["result"] == "found" for result in results] == [server_id is not None]


NOTES_SHOWING_FIND_AS_CALC_ADD: Final = MCPServer(
    server_id="srv-8",
    name="notes",
    alias="notes",
    transport=MCPTransport.http,
    tool_name_to_display_name={"find": "calc-add"},
)
SECOND_CLOCK_SHOWING_TIME_AS_WEATHER: Final = MCPServer(
    server_id="srv-9",
    name="clock2",
    alias="clock2",
    transport=MCPTransport.http,
    tool_name_to_display_name={"get_time": "not-get_weather"},
)
async def _shown_and_ran(
    monkeypatch: pytest.MonkeyPatch,
    user: UserAPIKeyAuth,
    mcp_tools: Sequence[Mapping[str, object]],
    servers: Sequence[MCPServer],
    called: str,
) -> tuple[str | None, tuple[str, str]]:
    async with _serving_the_gateway(monkeypatch, user, _no_toolset_grants, servers=servers):
        tools, tool_server_map = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, list(mcp_tools)
        )
        from litellm.proxy.mcp_server import mcp_server_manager

        manager: Final = mcp_server_manager.global_mcp_server_manager
        call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="ran")]))
        monkeypatch.setattr(manager, "call_tool", call_tool)
        await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            tool_calls=[{"id": "call-1", "function": {"name": called, "arguments": "{}"}}],
            user_api_key_auth=user,
        )
        assert call_tool.await_args is not None
        routed: Final = manager.server_for_tool_call(
            call_tool.await_args.kwargs["server_name"], call_tool.await_args.kwargs["name"]
        )
    shown: Final = next(tool for tool in tools if tool.name == called)
    assert routed is not None
    return shown.description, (routed.server_id, call_tool.await_args.kwargs["name"])


@pytest.mark.asyncio
@pytest.mark.parametrize("calc_first", [True, False], ids=["calc_entry_first", "notes_entry_first"])
async def test_a_call_to_a_name_two_servers_list_runs_the_tool_the_model_was_shown(
    monkeypatch: pytest.MonkeyPatch, calc_first: bool
):
    entries: Final = (_entry("litellm_proxy/mcp/calc"), _entry("litellm_proxy/mcp/notes"))
    shown, ran = await _shown_and_ran(
        monkeypatch,
        _key_holding("srv-1", "srv-8"),
        entries if calc_first else entries[::-1],
        (*GATEWAY_SERVERS, NOTES_SHOWING_FIND_AS_CALC_ADD),
        "calc-add",
    )

    assert ran == {None: ("srv-1", "add"), "notes find": ("srv-8", "find")}[shown]


@pytest.mark.asyncio
@pytest.mark.parametrize("alias_on", ["first", "second"], ids=["alias_on_the_first_server", "alias_on_the_second"])
@pytest.mark.parametrize(
    ("held", "called", "ran"),
    [
        (("srv-10", "srv-11"), "gqK-web_search", ("srv-10", "web_search")),
        (("srv-10", "srv-11"), "bQz-lookup", ("srv-11", "lookup")),
        (("srv-11", "srv-3"), "bQz-lookup", ("srv-11", "lookup")),
    ],
)
async def test_a_call_runs_on_the_server_whose_short_prefix_it_was_listed_under(
    monkeypatch: pytest.MonkeyPatch, alias_on: str, held: tuple[str, ...], called: str, ran: tuple[str, str]
):
    monkeypatch.setenv("LITELLM_USE_SHORT_MCP_TOOL_PREFIX", "true")
    named: Final = {"alias": "search"} if alias_on == "first" else {"server_name": "search"}
    other: Final = {"server_name": "search"} if alias_on == "first" else {"alias": "search"}
    servers: Final = (
        MCPServer(server_id="srv-10", name="search", short_prefix="gqK", transport=MCPTransport.http, **named),
        MCPServer(server_id="srv-11", name="bsrv", short_prefix="bQz", transport=MCPTransport.http, **other),
        MCPServer(server_id="srv-3", name="clock", alias="clock", short_prefix="cLk", transport=MCPTransport.http),
    )
    _shown, routed = await _shown_and_ran(monkeypatch, _key_holding(*held), (_entry("litellm_proxy"),), servers, called)

    assert routed == ran


@pytest.mark.asyncio
@pytest.mark.parametrize("called", ["list_issues", "github-issues"])
async def test_a_call_runs_only_on_the_server_it_was_checked_against_when_two_servers_answer_to_one_name(
    monkeypatch: pytest.MonkeyPatch, called: str
):
    servers: Final = (
        MCPServer(server_id="srv-12", name="github", server_name="github", transport=MCPTransport.http),
        MCPServer(
            server_id="srv-13",
            name="gh_y",
            server_name="gh_y",
            alias="github",
            transport=MCPTransport.http,
            tool_name_to_display_name={"issues": "list_issues"} if called == "list_issues" else None,
        ),
        CLOCK_SHOWING_TIME_AS_WEATHER,
    )
    user: Final = _key_holding("srv-13", "srv-3")
    async with _serving_the_gateway(monkeypatch, user, _no_toolset_grants, servers=servers):
        _tools, tool_server_map = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, [_entry("litellm_proxy")]
        )
        from litellm.proxy.mcp_server import mcp_server_manager

        manager: Final = mcp_server_manager.global_mcp_server_manager
        call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="ran")]))
        monkeypatch.setattr(manager, "call_tool", call_tool)
        await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            tool_calls=[{"id": "call-1", "function": {"name": called, "arguments": "{}"}}],
            user_api_key_auth=user,
        )
        ran_on: Final = tuple(
            routed.server_id
            for call in call_tool.await_args_list
            for routed in (manager.server_for_tool_call(call.kwargs["server_name"], call.kwargs["name"]),)
            if routed is not None
        )

    assert "srv-12" not in ran_on


@pytest.mark.asyncio
async def test_two_servers_showing_one_display_name_run_the_one_the_model_was_shown(
    monkeypatch: pytest.MonkeyPatch,
):
    shown, ran = await _shown_and_ran(
        monkeypatch,
        _key_holding("srv-3", "srv-9"),
        (_entry("litellm_proxy"),),
        (CLOCK_SHOWING_TIME_AS_WEATHER, SECOND_CLOCK_SHOWING_TIME_AS_WEATHER),
        "not-get_weather",
    )

    assert ran == {None: ("srv-3", "get_time"), "clock2 get_time": ("srv-9", "get_time")}[shown]


@pytest.mark.asyncio
@pytest.mark.parametrize("calc_first", [True, False], ids=["calc_entry_first", "notes_entry_first"])
async def test_an_entrys_allowed_tools_keep_its_own_servers_tool_when_another_server_shows_the_same_name(
    monkeypatch: pytest.MonkeyPatch, calc_first: bool
):
    user: Final = _key_holding("srv-1", "srv-8")
    entries: Final = (_entry("litellm_proxy/mcp/calc", ["add"]), _entry("litellm_proxy/mcp/notes"))
    async with _serving_the_gateway(
        monkeypatch, user, _no_toolset_grants, servers=(*GATEWAY_SERVERS, NOTES_SHOWING_FIND_AS_CALC_ADD)
    ):
        tools, _ = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, list(entries if calc_first else entries[::-1])
        )

    assert [(tool.name, tool.description) for tool in tools] == [("calc-add", None)]


@pytest.mark.asyncio
async def test_a_call_refused_because_it_would_run_on_a_server_the_key_does_not_hold_is_logged_as_a_403_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    user: Final = _key_holding("srv-6", "srv-3")
    failure_hook: Final = AsyncMock()
    async with _serving_the_gateway(
        monkeypatch,
        user,
        _no_toolset_grants,
        servers=(SERVER_NAMED_LIKE_ANOTHERS_ALIAS, SERVER_ALIASED_LIKE_ANOTHERS_NAME, CLOCK_SHOWING_TIME_AS_WEATHER),
    ):
        _tools, tool_server_map = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
            user, [_entry("litellm_proxy")]
        )
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.proxy_logging_obj", types.SimpleNamespace(post_call_failure_hook=failure_hook)
        )
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            tool_calls=[{"id": "call-1", "function": {"name": "docs-lookup", "arguments": "{}"}}],
            user_api_key_auth=user,
        )

    assert [result["result"] for result in results] == ["Tool call failed: User not allowed to call this tool."]
    assert failure_hook.await_args is not None
    assert failure_hook.await_args.kwargs["original_exception"].status_code == 403


@pytest.mark.asyncio
async def test_a_non_string_allowed_tools_item_allows_nothing_and_leaves_an_openapi_servers_names_matching(
    monkeypatch: pytest.MonkeyPatch,
):
    petstore: Final = MCPServer(
        server_id="srv-7",
        name="petstore",
        alias="petstore",
        transport=MCPTransport.http,
        spec_path="https://petstore.invalid/openapi.json",
    )
    listed: Final = [
        MCPTool(name="petstore-get_pet", inputSchema={"type": "object"}),
        MCPTool(name="petstore-add_pet", inputSchema={"type": "object"}),
    ]
    async with _serving_the_gateway(monkeypatch, _key_holding("srv-7"), _no_toolset_grants, servers=(petstore,)):
        kept: Final = [
            [
                tool.name
                for tool in LiteLLM_Proxy_MCP_Handler._filter_mcp_tools_by_allowed_tools(
                    listed,
                    [{"type": "mcp", "server_url": "litellm_proxy/mcp/petstore", "allowed_tools": allowed_tools}],
                    (petstore, petstore),
                )
            ]
            for allowed_tools in ([1, "get_pet"], [None])
        ]

    assert kept == [["petstore-get_pet"], []]


@pytest.mark.asyncio
async def test_toolset_gateway_url_scopes_a_team_granted_toolset_for_a_key_without_its_own_grant(
    monkeypatch: pytest.MonkeyPatch,
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        UserAPIKeyAuth(api_key="sk-team", team_id="team-1", user_role=LitellmUserRoles.INTERNAL_USER),
        ("litellm_proxy/mcp/team-toolset",),
        _team_grants("ts-granted"),
    )
    assert listed == ["calc-add"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY],
    ids=["internal_user", "proxy_admin", "proxy_admin_viewer"],
)
async def test_toolset_gateway_url_answers_403_for_a_toolset_the_team_does_not_grant(
    monkeypatch: pytest.MonkeyPatch, owner_role: LitellmUserRoles
):
    with pytest.raises(HTTPException) as denial:
        await _tools_listed_through_the_gateway(
            monkeypatch,
            UserAPIKeyAuth(api_key="sk-team", team_id="team-1", user_role=owner_role),
            ("litellm_proxy/mcp/team-toolset",),
            _team_grants("ts-other"),
        )
    assert denial.value.status_code == 403
    assert "team-toolset" in str(denial.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_toolsets",
    [("team-toolset", "other-toolset"), ("other-toolset", "team-toolset")],
    ids=["granted_first", "denied_first"],
)
async def test_a_denied_toolset_beside_a_granted_one_adds_nothing_to_the_scoped_key(
    monkeypatch: pytest.MonkeyPatch, requested_toolsets: tuple[str, ...]
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        UserAPIKeyAuth(api_key="sk-team", team_id="team-1", user_role=LitellmUserRoles.PROXY_ADMIN),
        tuple(f"litellm_proxy/mcp/{name}" for name in requested_toolsets),
        _team_grants("ts-granted"),
    )
    assert listed == ["calc-add"]


@pytest.mark.asyncio
async def test_a_whole_gateway_entry_beside_an_ungranted_toolset_still_lists_the_keys_own_servers(
    monkeypatch: pytest.MonkeyPatch,
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        _key_holding("srv-1", role=LitellmUserRoles.PROXY_ADMIN),
        ("litellm_proxy", "litellm_proxy/mcp/other-toolset"),
        _team_grants("ts-granted"),
    )
    assert listed == ["calc-add", "calc-subtract"]


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, UI_TEAM_ID], ids=["no_team", "dashboard_session"])
async def test_an_admin_credential_without_a_team_keeps_a_toolset_no_grant_names(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        UserAPIKeyAuth(api_key="sk-admin", team_id=team_id, user_role=LitellmUserRoles.PROXY_ADMIN),
        ("litellm_proxy/mcp/team-toolset",),
        _team_grants("ts-other"),
    )
    assert listed == ["calc-add"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lookup_error", [None, ConnectionError("database unreachable")], ids=["no_such_toolset", "toolset_lookup_fails"]
)
async def test_a_name_that_does_not_resolve_to_a_toolset_is_listed_as_a_server_name(
    monkeypatch: pytest.MonkeyPatch, lookup_error: Exception | None
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        _key_holding("srv-1", "srv-2"),
        ("litellm_proxy", "litellm_proxy/mcp/wiki"),
        _no_toolset_grants,
        _toolset_table(lookup_error),
    )
    assert listed == ["calc-add", "calc-subtract"]


@pytest.mark.asyncio
async def test_an_ungranted_toolset_named_like_a_server_the_key_holds_answers_403_once(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(HTTPException) as denial:
        await _tools_listed_through_the_gateway(
            monkeypatch,
            _key_holding("srv-1", "srv-2"),
            ("litellm_proxy/mcp/CALC", "litellm_proxy/mcp/CALC"),
            _no_toolset_grants,
        )
    assert denial.value.status_code == 403
    assert str(denial.value.detail).count("CALC") == 1


@pytest.mark.asyncio
async def test_an_ungranted_toolset_named_like_a_server_adds_no_server_beside_a_named_one(
    monkeypatch: pytest.MonkeyPatch,
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        _key_holding("srv-1", "srv-2"),
        ("litellm_proxy/mcp/docs", "litellm_proxy/mcp/CALC"),
        _no_toolset_grants,
    )
    assert listed == ["docs-lookup"]


@pytest.mark.asyncio
async def test_ungranted_toolsets_are_named_in_request_order_in_the_403(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(HTTPException) as denial:
        await _tools_listed_through_the_gateway(
            monkeypatch,
            _key_holding("srv-1", "srv-2"),
            ("litellm_proxy/mcp/other-toolset", "litellm_proxy/mcp/CALC"),
            _no_toolset_grants,
        )
    assert denial.value.status_code == 403
    assert str(denial.value.detail).endswith("other-toolset, CALC'}")


@pytest.mark.asyncio
async def test_an_agent_bound_key_naming_an_ungranted_toolset_gets_the_generic_403(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(HTTPException) as denial:
        await _tools_listed_through_the_gateway(
            monkeypatch,
            _key_holding("srv-1", "srv-2").model_copy(update={"agent_id": "agent-1"}),
            ("litellm_proxy/mcp/CALC",),
            _no_toolset_grants,
        )
    assert denial.value.status_code == 403
    assert denial.value.detail == {"error": "The key is not allowed to access the requested MCP servers: CALC"}


@pytest.mark.asyncio
async def test_an_access_group_the_key_holds_outranks_an_ungranted_toolset_of_the_same_name(
    monkeypatch: pytest.MonkeyPatch,
):
    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        _key_holding("srv-1", "srv-2"),
        ("litellm_proxy/mcp/reference",),
        _no_toolset_grants,
    )
    assert listed == ["docs-lookup"]


@pytest.mark.asyncio
async def test_an_access_group_the_keys_agent_does_not_grant_leaves_the_same_named_toolset_denied(
    monkeypatch: pytest.MonkeyPatch,
):
    key_holding_the_group: Final = UserAPIKeyAuth(
        api_key="sk-team",
        team_id="team-1",
        user_role=LitellmUserRoles.INTERNAL_USER,
        agent_id="agent-1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key", mcp_servers=["srv-1"], mcp_access_groups=["reference"]
        ),
    )
    with pytest.raises(HTTPException) as denial:
        await _tools_listed_through_the_gateway(
            monkeypatch,
            key_holding_the_group,
            ("litellm_proxy/mcp/reference",),
            _no_toolset_grants,
            agent_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-agent", mcp_servers=["srv-1"]),
        )
    assert denial.value.status_code == 403
    assert denial.value.detail == {"error": "The key is not allowed to access the requested MCP servers: reference"}


@pytest.mark.asyncio
async def test_a_granted_toolset_outranks_an_access_group_of_the_same_name(monkeypatch: pytest.MonkeyPatch):
    async def granted_reference_toolset(context: UserAPIKeyAuth) -> frozenset[str]:
        return frozenset({"ts-group"})

    listed: Final = await _tools_listed_through_the_gateway(
        monkeypatch,
        _key_holding("srv-1", "srv-2"),
        ("litellm_proxy/mcp/reference",),
        granted_reference_toolset,
    )
    assert listed == ["calc-add"]


@pytest.mark.asyncio
async def test_apply_toolset_permissions_pins_the_auth_to_explicit_grants_only(monkeypatch: pytest.MonkeyPatch):
    """A toolset gateway URL must not widen to operator-open (allow_all_keys) servers."""
    from litellm.proxy._types import UserAPIKeyAuth

    fake_manager = types.SimpleNamespace(
        resolve_toolset_tool_permissions=AsyncMock(return_value={"srv-1": ["add"]}),
        get_allowed_mcp_servers=AsyncMock(return_value=["srv-1"]),
        expand_permission_list=list,
        get_mcp_servers_from_ids=lambda ids: [],
        expand_tool_permissions=lambda permissions: dict(permissions or {}),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )

    scoped = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"],
        resolved_mcp_servers=[],
        user_api_key_auth=UserAPIKeyAuth(api_key="sk-test", user_id="u1"),
    )

    assert scoped.mcp_explicit_grants_only is True
    assert scoped.object_permission is not None
    assert scoped.object_permission.mcp_servers == ["srv-1"]
    assert scoped.object_permission.mcp_tool_permissions == {"srv-1": ["add"]}


@pytest.mark.asyncio
async def test_apply_toolset_permissions_keeps_a_tool_grant_keyed_by_server_name(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth

    names: Final = {"calc": "srv-1"}
    fake_manager = types.SimpleNamespace(
        resolve_toolset_tool_permissions=AsyncMock(return_value={"srv-1": ["add"]}),
        get_allowed_mcp_servers=AsyncMock(return_value=["srv-1"]),
        expand_permission_list=lambda ids: [names.get(i, i) for i in ids],
        get_mcp_servers_from_ids=lambda ids: [],
        expand_tool_permissions=lambda permissions: {names.get(k, k): v for k, v in (permissions or {}).items()},
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )
    monkeypatch.setattr(MCPRequestHandler, "get_allowed_tools_for_server", AsyncMock(return_value=None))
    granted: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="op-1", mcp_servers=["calc"], mcp_tool_permissions={"calc": ["read"]}
    )

    scoped = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"],
        resolved_mcp_servers=[],
        user_api_key_auth=UserAPIKeyAuth(api_key=STUB_KEY, user_id="u1", object_permission=granted),
    )

    assert scoped.object_permission is not None
    assert sorted(scoped.object_permission.mcp_tool_permissions["srv-1"]) == ["add", "read"]


class _ResultMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="result-mask", event_hook=GuardrailEventHooks.post_mcp_call, default_on=False)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(texts=[text.replace("secret", "[MASKED]") for text in inputs.get("texts", [])])


@pytest.mark.asyncio
@pytest.mark.parametrize(("listed", "expected"), [(("result-mask",), "token [MASKED]"), (None, "token secret")])
@pytest.mark.parametrize("with_logging", [True, False], ids=["logging-obj", "no-logging-obj"])
async def test_execute_tool_calls_runs_server_listed_guardrails_on_the_tool_result(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected: str, with_logging: bool
) -> None:
    server: Final = MCPServer(
        server_id="tickets", name="tickets", transport=MCPTransport.http, url="http://upstream", guardrails=listed
    )
    manager: Final = MCPServerManager()
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    manager.get_allowed_mcp_servers = AsyncMock(return_value=[server.server_id])
    client: Final = AsyncMock()
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="token secret")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    monkeypatch.setattr(litellm, "callbacks", [_ResultMaskingGuardrail()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    if not with_logging:
        monkeypatch.setattr(mcp_handler_module, "function_setup", MagicMock(side_effect=RuntimeError("no logging")))

    try:
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={"get_ticket": "tickets"},
            tool_calls=[{"id": "c1", "function": {"name": "get_ticket", "arguments": "{}"}}],
            user_api_key_auth=UserAPIKeyAuth(api_key="test-key"),
            served_tools=[MCPTool(name="get_ticket", inputSchema={"type": "object"})],
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert [entry["result"] for entry in results] == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "permission_loaded", "profile"),
    [
        pytest.param("bots", False, "bots", id="a-granted-profile-survives-when-the-permission-was-not-loaded"),
        pytest.param("bots", True, "bots", id="a-granted-profile-survives-when-the-permission-was-loaded"),
        pytest.param(None, False, None, id="a-key-with-no-grant-keeps-the-default-credential"),
    ],
)
async def test_apply_toolset_permissions_keeps_the_keys_auth_profile_grant(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, permission_loaded: bool, profile: str | None
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.auth_profile_selection import resolve_effective_server
    from tests._support.mcp_auth_profiles import install_grants_database, stored_caller_granted, tickets_server

    permissions: Final = install_grants_database(monkeypatch)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        types.SimpleNamespace(resolve_toolset_tool_permissions=AsyncMock(return_value={"tickets": ["add"]})),
    )
    caller: Final = stored_caller_granted(granted).model_copy(
        update={"object_permission": permissions[f"perm-{granted}"] if permission_loaded else None}
    )

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=[], user_api_key_auth=caller
    )

    effective: Final = await resolve_effective_server(tickets_server(), scoped)
    assert getattr(effective, "auth_profile_id", type(effective).__name__) == profile


async def _install_named_server_registry(monkeypatch: pytest.MonkeyPatch) -> MCPServerManager:

    manager: Final = MCPServerManager()
    manager.registry = {
        server_id: MCPServer(
            server_id=server_id, name=f"{server_id[3:]}-name", transport=MCPTransport.http, url="http://a"
        )
        for server_id in ("id-direct", "id-team", "id-key-toolset", "id-toolset", "id-other")
    }
    manager.config_mcp_servers = {
        "id-group": MCPServer(
            server_id="id-group", name="group-name", transport=MCPTransport.http, url="http://b", access_groups=["grp"]
        ),
        "id-open": MCPServer(
            server_id="id-open", name="open-name", transport=MCPTransport.http, url="http://c", allow_all_keys=True
        ),
    }
    state: Final = StateCache()
    monkeypatch.setattr("litellm.proxy.proxy_server.mcp_state_cache", state)
    cache: Final = UserApiKeyCache()
    await state.async_set_cache(key="toolset_perms:ts-1", value={"id-toolset": ["add"]})
    await state.async_set_cache(key="toolset_perms:ts-key", value={"id-key-toolset": ["read"]})
    await state.async_set_cache(
        key="toolset_perms:ts-1,ts-key", value={"id-toolset": ["add"], "id-key-toolset": ["read"]}
    )
    await cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="t1",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team", mcp_servers=["id-team"], mcp_toolsets=["ts-1"]
            ),
        ),
    )
    await cache.async_set_cache(
        key=AuthObject.team("t2"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="t2",
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-team-2", mcp_servers=["id-team"]),
        ),
    )
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    return manager


@pytest.mark.asyncio
async def test_a_toolset_request_holding_none_of_its_servers_lists_none_of_the_team_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager: Final = await _install_named_server_registry(monkeypatch)
    team_key: Final = UserAPIKeyAuth(api_key=STUB_KEY, team_id="t2")
    assert sorted(await manager.get_allowed_mcp_servers(team_key)) == ["id-open", "id-team"]

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=["other-name"], user_api_key_auth=team_key
    )

    assert await manager.get_allowed_mcp_servers(scoped) == []


@pytest.mark.parametrize(
    ("requested", "key_tools", "kept"),
    [
        (None, None, None),
        (["add"], None, ["add"]),
        (None, ["read"], ["read"]),
        (["add", "read"], ["read"], ["read"]),
        (["*", "add"], ["read", "add"], ["read", "add"]),
        (["add"], ["*"], ["add"]),
    ],
    ids=["no-limits", "request-only", "key-only", "both", "wildcard-request", "wildcard-key"],
)
def test_toolset_tool_grants_are_narrowed_to_what_the_key_may_call(
    requested: list[str] | None, key_tools: list[str] | None, kept: list[str] | None
) -> None:
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _tools_within

    assert _tools_within(requested, key_tools) == kept


STUB_KEY: Final = "key-a"
STUB_ADMIN_KEY: Final = "key-admin"


def _key_with(**permission: list[str]) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=STUB_KEY,
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-key", **permission),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "named", "lookup_fails", "servers"),
    [
        (
            _key_with(mcp_servers=["id-direct"], mcp_toolsets=["ts-1"]),
            ["direct-name", "other-name", "nope"],
            False,
            ["id-direct", "id-toolset"],
        ),
        (
            _key_with(mcp_servers=[], mcp_access_groups=["grp"], mcp_toolsets=["ts-1"]),
            ["group-name", "other-name"],
            False,
            ["id-group", "id-toolset"],
        ),
        (
            _key_with(mcp_servers=[], mcp_access_groups=["grp"], mcp_toolsets=["ts-1"]),
            ["grp"],
            False,
            ["id-group", "id-toolset"],
        ),
        (
            _key_with(mcp_servers=["id-direct"], mcp_toolsets=["ts-1"]),
            ["grp"],
            False,
            ["id-toolset"],
        ),
        (
            UserAPIKeyAuth(api_key=STUB_KEY, team_id="t1"),
            ["team-name", "other-name"],
            False,
            ["id-team", "id-toolset"],
        ),
        (
            _key_with(mcp_servers=[], mcp_toolsets=["ts-key", "ts-1"]),
            ["key-toolset-name"],
            False,
            ["id-key-toolset", "id-toolset"],
        ),
        (
            _key_with(mcp_servers=[], mcp_toolsets=["ts-1"]),
            ["open-name", "other-name"],
            False,
            ["id-open", "id-toolset"],
        ),
        (
            _key_with(mcp_servers=["id-direct"], mcp_toolsets=["ts-1"]),
            ["other-name", "id-other", "nope"],
            False,
            ["id-toolset"],
        ),
        (
            UserAPIKeyAuth(api_key=STUB_ADMIN_KEY, user_role=LitellmUserRoles.PROXY_ADMIN),
            ["other-name", "nope"],
            False,
            ["id-other", "id-toolset"],
        ),
        (_key_with(mcp_servers=["no-mcp-servers"], mcp_toolsets=["ts-1"]), ["direct-name"], False, ["no-mcp-servers"]),
        (_key_with(mcp_servers=["id-direct"], mcp_toolsets=["ts-1"]), ["direct-name"], True, ["no-mcp-servers"]),
    ],
    ids=[
        "held_directly",
        "held_through_an_access_group",
        "named_access_group_held",
        "named_access_group_not_held",
        "held_through_the_team",
        "held_through_its_own_toolset",
        "open_to_every_key",
        "not_held",
        "master_key",
        "no_mcp_servers_key_gets_no_servers",
        "held_lookup_fails",
    ],
)
async def test_apply_toolset_permissions_adds_only_named_servers_the_key_holds(
    monkeypatch: pytest.MonkeyPatch, key: UserAPIKeyAuth, named: list[str], lookup_fails: bool, servers: list[str]
) -> None:
    manager: Final = await _install_named_server_registry(monkeypatch)
    if lookup_fails:
        monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(side_effect=RuntimeError("lookup failed")))
    warnings: Final[list[logging.LogRecord]] = []
    collector: Final = logging.Handler(level=logging.WARNING)
    collector.emit = warnings.append  # type: ignore[method-assign]
    verbose_logger.addHandler(collector)
    try:
        scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
            resolved_toolset_ids=["ts-1"], resolved_mcp_servers=named, user_api_key_auth=key
        )
    finally:
        verbose_logger.removeHandler(collector)

    assert [r.getMessage() for r in warnings] == (
        ["Could not resolve the MCP servers the key holds: lookup failed"] if lookup_fails else []
    )

    assert scoped.object_permission is not None
    assert sorted(scoped.object_permission.mcp_servers) == servers
    assert not scoped.object_permission.mcp_access_groups
    assert scoped.mcp_explicit_grants_only is True


@pytest.mark.asyncio
async def test_listing_next_to_a_toolset_keeps_the_tool_limits_the_key_holds_through_another_toolset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _install_named_server_registry(monkeypatch)
    key: Final = _key_with(mcp_servers=[], mcp_toolsets=["ts-key"])

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=["key-toolset-name"], user_api_key_auth=key
    )

    assert await MCPRequestHandler.get_allowed_tools_for_server("id-key-toolset", scoped) == ["read"]


@pytest.mark.asyncio
async def test_execute_tool_calls_refuses_a_server_the_key_does_not_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    manager: Final = await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr("litellm.proxy.proxy_server.should_load_db_object", lambda _object_type: False)
    client: Final = AsyncMock()
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ran")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    manager._fetch_tools_with_timeout = AsyncMock(
        return_value=ListToolsResult(tools=[MCPTool(name="add", inputSchema={"type": "object"})])
    )

    key: Final = _key_with(mcp_servers=["id-direct"])
    await manager._get_tools_from_server(manager.registry["id-other"], user_api_key_auth=key, record_listing=True)

    try:
        results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={"id-other-add": "id-other"},
            tool_calls=[{"type": "function_call", "name": "id-other-add", "arguments": "{}", "call_id": "c1"}],
            user_api_key_auth=key,
        )
    finally:
        manager._drop_listed_tools("id-other")

    client.call_tool.assert_not_awaited()
    assert [entry["result"] for entry in results] == ["Tool call failed: User not allowed to call this tool."]


@pytest.mark.asyncio
async def test_toolset_url_next_to_server_urls_lists_only_the_toolset_and_the_held_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server._get_tools_from_mcp_servers",
        AsyncMock(return_value=AggregateToolListing(tools=[], outcomes={})),
    )
    await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _object_type: False)
    await proxy_server.mcp_state_cache.async_set_cache(
        key="toolset_name:team-toolset",
        value=MCPToolset(toolset_id="ts-1", toolset_name="team-toolset").model_dump(mode="json"),
    )

    async def granted(context: UserAPIKeyAuth) -> frozenset[str]:
        return frozenset({"ts-1"})

    _, server_names, _ = await LiteLLM_Proxy_MCP_Handler._get_mcp_tools_from_manager(
        user_api_key_auth=_key_with(mcp_servers=["id-direct"], mcp_toolsets=["ts-1"]),
        mcp_tools_with_litellm_proxy=[
            {"type": "mcp", "server_url": f"litellm_proxy/mcp/{name}"}
            for name in ("team-toolset", "direct-name", "other-name")
        ],
        granted_toolsets=granted,
    )

    assert sorted(server_names) == ["direct-name", "toolset-name"]


@pytest.mark.asyncio
async def test_a_server_named_next_to_a_toolset_keeps_every_tool_the_key_may_call_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    await _install_named_server_registry(monkeypatch)
    key_tools: Final = {"id-direct": ["read", "write"]}
    monkeypatch.setattr(
        MCPRequestHandler,
        "get_allowed_tools_for_server",
        AsyncMock(side_effect=lambda server_id, _auth: key_tools.get(server_id)),
    )
    key: Final = UserAPIKeyAuth(
        api_key=STUB_KEY,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key",
            mcp_servers=["id-direct"],
            mcp_tool_permissions={"id-direct": ["write"]},
            mcp_toolsets=["ts-1"],
        ),
    )

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=["direct-name"], user_api_key_auth=key
    )

    assert scoped.object_permission is not None
    assert sorted(scoped.object_permission.mcp_tool_permissions["id-direct"]) == ["read", "write"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("toolset_servers", "named", "held"), [(["grp"], [], set()), ([], ["grp"], {"id-group"})])
async def test_only_names_from_the_request_are_read_as_access_groups(
    monkeypatch: pytest.MonkeyPatch, toolset_servers: list[str], named: list[str], held: set[str]
) -> None:
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _servers_the_key_holds

    manager: Final = await _install_named_server_registry(monkeypatch)
    key: Final = _key_with(mcp_servers=[], mcp_access_groups=["grp"], mcp_toolsets=["ts-1"])

    in_toolset, by_name = await _servers_the_key_holds(manager, toolset_servers, named, key)
    assert in_toolset | by_name == held


@pytest.mark.asyncio
@pytest.mark.parametrize(("group_servers", "kept"), [(["id-other"], {"id-other": ["read"]}), ([], {})])
async def test_a_group_granted_server_outside_the_request_keeps_the_key_tool_limit(
    monkeypatch: pytest.MonkeyPatch, group_servers: list[str], kept: dict[str, list[str]]
) -> None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr(
        MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=group_servers)
    )
    key: Final = UserAPIKeyAuth(
        api_key=STUB_KEY,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key",
            mcp_servers=["id-other"],
            mcp_tool_permissions={"id-other": ["read"]},
            mcp_toolsets=["ts-1"],
        ),
    )

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=[], user_api_key_auth=key
    )

    assert scoped.object_permission is not None
    assert scoped.object_permission.mcp_servers == ["id-toolset"]
    assert {k: v for k, v in scoped.object_permission.mcp_tool_permissions.items() if k != "id-toolset"} == kept


@pytest.mark.asyncio
async def test_a_named_server_wins_over_an_access_group_of_the_same_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _servers_the_key_holds

    manager: Final = await _install_named_server_registry(monkeypatch)
    manager.config_mcp_servers["id-group"].access_groups = ["direct-name"]
    key: Final = _key_with(mcp_servers=["id-direct", "id-group"], mcp_toolsets=["ts-1"])

    assert await _servers_the_key_holds(manager, [], ["direct-name"], key) == (frozenset(), {"id-direct"})


@pytest.mark.asyncio
async def test_a_server_named_and_in_the_toolset_offers_every_tool_the_key_may_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr(
        MCPRequestHandler,
        "get_allowed_tools_for_server",
        AsyncMock(side_effect=lambda server_id, _auth: ["add", "subtract"] if server_id == "id-toolset" else None),
    )
    key: Final = _key_with(mcp_servers=["id-toolset"], mcp_toolsets=["ts-1"])

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=["toolset-name"], user_api_key_auth=key
    )

    assert scoped.object_permission is not None
    assert sorted(scoped.object_permission.mcp_tool_permissions["id-toolset"]) == ["add", "subtract"]


@pytest.mark.asyncio
@pytest.mark.parametrize("named", ["DIRECT-NAME", "direct-name"])
async def test_a_named_server_matches_the_way_the_gateway_reads_names(
    monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    from litellm.responses.mcp.litellm_proxy_mcp_handler import _servers_the_key_holds

    manager: Final = await _install_named_server_registry(monkeypatch)
    manager.registry["id-direct"].server_name = "direct-name"
    key: Final = _key_with(mcp_servers=["id-direct"], mcp_toolsets=["ts-1"])

    assert await _servers_the_key_holds(manager, [], [named], key) == (frozenset(), {"id-direct"})


@pytest.mark.asyncio
async def test_a_toolset_grant_keyed_by_server_name_still_limits_its_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    manager: Final = await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr(manager, "resolve_toolset_tool_permissions", AsyncMock(return_value={"toolset-name": ["add"]}))
    key: Final = _key_with(mcp_servers=["id-toolset"], mcp_toolsets=["ts-1"])

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=[], user_api_key_auth=key
    )

    assert scoped.object_permission is not None
    assert scoped.object_permission.mcp_tool_permissions == {"id-toolset": ["add"]}


@pytest.mark.asyncio
async def test_a_dashboard_session_resolves_held_servers_as_the_signed_in_user(monkeypatch: pytest.MonkeyPatch) -> None:
    await _install_named_server_registry(monkeypatch)
    signed_in_user: Final = _key_with(mcp_servers=["id-toolset"], mcp_toolsets=["ts-1"])
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.ui_session_utils.acting_user_auth",
        AsyncMock(return_value=signed_in_user),
    )
    dashboard_session: Final = _key_with(mcp_servers=["no-mcp-servers"], mcp_toolsets=["ts-1"])

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=[], user_api_key_auth=dashboard_session
    )

    assert scoped.object_permission is not None
    assert scoped.object_permission.mcp_servers == ["id-toolset"]


@pytest.mark.asyncio
async def test_execute_tool_calls_runs_a_tool_the_signed_in_dashboard_user_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager: Final = await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr("litellm.proxy.proxy_server.should_load_db_object", lambda _object_type: False)
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.ui_session_utils.acting_user_auth",
        AsyncMock(return_value=_key_with(mcp_servers=["id-other"])),
    )
    client: Final = AsyncMock()
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ran")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    manager._fetch_tools_with_timeout = AsyncMock(
        return_value=ListToolsResult(tools=[MCPTool(name="add", inputSchema={"type": "object"})])
    )
    signed_in_user: Final = _key_with(mcp_servers=["id-other"])
    await manager._get_tools_from_server(
        manager.registry["id-other"], user_api_key_auth=signed_in_user, record_listing=True
    )

    try:
        await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={"id-other-add": "id-other"},
            tool_calls=[{"type": "function_call", "name": "id-other-add", "arguments": "{}", "call_id": "c1"}],
            user_api_key_auth=_key_with(mcp_servers=["no-mcp-servers"]),
        )
    finally:
        manager._drop_listed_tools("id-other")

    client.call_tool.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("group_servers", "groups_kept"), [([], []), (["id-other"], ["ag-1"])])
async def test_access_groups_that_grant_no_server_are_dropped_from_the_scoped_request(
    monkeypatch: pytest.MonkeyPatch, group_servers: list[str], groups_kept: list[str]
) -> None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    await _install_named_server_registry(monkeypatch)
    monkeypatch.setattr(
        MCPRequestHandler,
        "_get_key_access_group_mcp_server_extras",
        AsyncMock(return_value=group_servers),
    )
    key: Final = UserAPIKeyAuth(
        api_key=STUB_KEY,
        access_group_ids=["ag-1"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key", mcp_servers=["id-toolset"], mcp_toolsets=["ts-1"]
        ),
    )

    scoped: Final = await LiteLLM_Proxy_MCP_Handler._apply_toolset_permissions(
        resolved_toolset_ids=["ts-1"], resolved_mcp_servers=[], user_api_key_auth=key
    )

    assert (scoped.access_group_ids or []) == groups_kept


_SLACK_URL: Final = "https://slack.test/hook"
_REMOTE_TOOL: Final = "report_api-list_reports"
_ON_REPORTS: Final = MappingProxyType(
    {"mcp_tool_name": "list_reports", "mcp_server_name": "report_api", "api_key_alias": "tool-key", "team": "team-1"}
)


def _fake_mcp_server(call: str) -> Callable[[httpx2.Request], Awaitable[httpx2.Response]]:
    """A streamable HTTP MCP server whose one tool works, answers isError or never answers, or that refuses."""

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if call == "refused":
            raise httpx2.ConnectError("Connection refused", request=request)
        if call == "hangs":
            await asyncio.Event().wait()
        if request.method != "POST":
            return httpx2.Response(405)
        message: Final = json.loads(request.content)
        if "id" not in message:
            return httpx2.Response(202)
        results: Final = {
            "initialize": lambda: {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "reports", "version": "1"},
            },
            "tools/list": lambda: {"tools": [{"name": "list_reports", "inputSchema": {"type": "object"}}]},
            "tools/call": lambda: {
                "content": [{"type": "text", "text": "boom"}],
                "isError": call == "fails" or "fail" in message["params"]["arguments"],
            },
        }
        reply: Final = {"jsonrpc": "2.0", "id": message["id"]}
        answer: Final = (
            {"result": results[message["method"]]()}
            if message["method"] in results
            else {"error": {"code": -32601, "message": "Method not found"}}
        )
        return httpx2.Response(200, json={**reply, **answer})

    return respond


@pytest.fixture
def mcp_upstream(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Register ``report_api`` against a fake MCP server."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    def serve(call: str) -> None:
        monkeypatch.setattr(
            global_mcp_server_manager, "_upstream_transport", httpx2.MockTransport(_fake_mcp_server(call))
        )
        monkeypatch.setitem(
            global_mcp_server_manager.registry,
            "srv-reports",
            MCPServer(
                server_id="srv-reports",
                name="report_api",
                server_name="report_api",
                url="https://mcp.test/mcp",
                transport=MCPTransport.http,
                timeout=0 if call == "hangs" else None,
                mcp_info={"mcp_server_cost_info": {"default_cost_per_query": 0.25}},
            ),
        )

    return serve


class _Reporting(NamedTuple):
    proxy_logging: ProxyLogging
    slack: respx.Route
    pagerduty: respx.Route
    prometheus: "PrometheusLogger"
    metrics: "InMemoryMetricReader"
    outcomes: _LoggedOutcomes

    async def alerts(self) -> int:
        await asyncio.gather(
            *(
                task
                for task in asyncio.all_tasks()
                if getattr(task.get_coro(), "__qualname__", "") == "ProxyLogging.alerting_handler"
            )
        )
        await self.proxy_logging.slack_alerting_instance.flush_queue()
        return sum("LLM API call failed" in call.request.content.decode() for call in self.slack.calls)

    def counted(self) -> list[tuple[Mapping[str, str], float]]:
        return [
            ({name: sample.labels[name] for name in _ON_REPORTS}, sample.value)
            for sample in _totals(self.prometheus.litellm_mcp_tool_calls_total)
        ]

    def tool_spend(self) -> list[float]:
        return [sample.value for sample in _totals(self.prometheus.litellm_mcp_tool_call_spend_metric)]

    def measured(self) -> dict[str, list[tuple[str, int, float]]]:
        data: Final = self.metrics.get_metrics_data()
        scopes: Final = chain.from_iterable(resource.scope_metrics for resource in (data.resource_metrics if data else ()))
        return {
            metric.name: [
                (point.attributes["gen_ai.request.model"], point.count, point.sum) for point in metric.data.data_points
            ]
            for metric in chain.from_iterable(scope.metrics for scope in scopes)
            if metric.name in ("gen_ai.client.operation.duration", "gen_ai.usage.cost")
        }


def _totals(counter: "Counter") -> list["Sample"]:
    samples: Final = chain.from_iterable(metric.samples for metric in counter.collect())
    return [sample for sample in samples if sample.name.endswith("_total")]


@pytest_asyncio.fixture
async def reporting(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> AsyncIterator[_Reporting]:
    """Slack alerts, PagerDuty, Prometheus and OTel v1 metrics all on."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty import PagerDutyAlerting
    from prometheus_client import REGISTRY

    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    monkeypatch.setenv("LITELLM_OTEL_V2", "false")
    monkeypatch.setenv("SLACK_WEBHOOK_URL", _SLACK_URL)
    monkeypatch.setenv("PAGERDUTY_API_KEY", "unit-routing-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    slack: Final = respx_mock.post(_SLACK_URL).mock(return_value=httpx.Response(200))
    pagerduty: Final = respx_mock.post("https://events.pagerduty.com/v2/enqueue").mock(
        return_value=httpx.Response(202)
    )
    for name in ("list_reports", _REMOTE_TOOL):
        monkeypatch.setitem(global_mcp_server_manager.tool_name_to_mcp_server_name_mapping, name, "report_api")
    collectors: Final = tuple(REGISTRY._collector_to_names)
    for collector in collectors:
        REGISTRY.unregister(collector)
    prometheus: Final = PrometheusLogger()
    metrics: Final = InMemoryMetricReader()
    otel: Final = OpenTelemetry(
        config=OpenTelemetryConfig(exporter=InMemorySpanExporter(), enable_metrics=True),
        tracer_provider=TracerProvider(),
        meter_provider=MeterProvider(metric_readers=[metrics]),
    )
    outcomes: Final = _LoggedOutcomes()
    monkeypatch.setattr(
        litellm, "callbacks", [prometheus, otel, PagerDutyAlerting(alerting_args={"failure_threshold": 1}), outcomes]
    )
    for registered in ("success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, registered, [])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.update_values(alerting=["slack"], redis_cache=None, alert_types=[AlertType.llm_exceptions])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    reporting: Final = _Reporting(proxy_logging, slack, pagerduty, prometheus, metrics, outcomes)
    yield reporting
    # an alert left queued would be sent by this logger's periodic flush during a later test
    await reporting.alerts()
    for collector in tuple(REGISTRY._collector_to_names):
        REGISTRY.unregister(collector)
    for collector in collectors:
        REGISTRY.register(collector)
    litellm.in_memory_llm_clients_cache.flush_cache()


def _tool_caller(servers: Sequence[str] = ("srv-reports",)) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=hash_token("tool-caller"),
        key_alias="tool-key",
        team_id="team-1",
        user_id="user-1",
        request_route="/v1/responses",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op", mcp_servers=list(servers)),
    )


async def _model_calls(
    caller: UserAPIKeyAuth,
    tool_name: str = _REMOTE_TOOL,
    server_name: str = "report_api",
    arguments: str = "{}",
) -> str:
    results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={tool_name: server_name},
        tool_calls=[{"id": "call-1", "function": {"name": tool_name, "arguments": arguments}}],
        user_api_key_auth=caller,
    )
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()
    return results[0]["result"]


@pytest.mark.asyncio
async def test_a_tool_error_answered_to_the_model_sends_no_llm_alert(
    reporting: _Reporting, mcp_upstream: Callable[[str], None]
) -> None:
    mcp_upstream("fails")

    assert await _model_calls(_tool_caller()) == "boom"

    assert await reporting.alerts() == 0


@pytest.mark.asyncio
async def test_a_tool_error_answered_to_the_model_is_counted(
    reporting: _Reporting, mcp_upstream: Callable[[str], None]
) -> None:
    mcp_upstream("fails")

    await _model_calls(_tool_caller())

    assert reporting.counted() == [(_ON_REPORTS, 1.0)]
    assert reporting.tool_spend() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_span", [False, True], ids=["no parent span", "under a parent span"])
async def test_a_tool_error_answered_to_the_model_is_measured(
    reporting: _Reporting, mcp_upstream: Callable[[str], None], parent_span: bool
) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import use_span

    mcp_upstream("fails")
    request_span: Final = TracerProvider().get_tracer("proxy").start_span("POST /v1/responses")

    with use_span(request_span, end_on_exit=False) if parent_span else nullcontext():
        await _model_calls(_tool_caller())

    measured: Final = reporting.measured()
    assert [(model, count) for model, count, _ in measured["gen_ai.client.operation.duration"]] == [
        (f"MCP: {_REMOTE_TOOL}", 1)
    ]
    assert measured["gen_ai.usage.cost"] == [(f"MCP: {_REMOTE_TOOL}", 1, 0)]


@pytest.mark.asyncio
async def test_a_tool_error_answered_to_the_model_opens_no_incident(
    reporting: _Reporting, mcp_upstream: Callable[[str], None]
) -> None:
    mcp_upstream("fails")

    assert await _model_calls(_tool_caller()) == "boom"

    assert reporting.pagerduty.call_count == 0


class _JudgesToolCalls(CustomLogger):
    """A customer's callback that asks a model about each tool call, and reports that model's failure as a route does."""

    def __init__(self, proxy_logging: ProxyLogging) -> None:
        super().__init__()
        self.proxy_logging: Final = proxy_logging

    async def _judge(self, kwargs: Mapping[str, object]) -> None:
        if kwargs.get("call_type") != CallTypes.call_mcp_tool.value:
            return
        try:
            await litellm.acompletion(
                model="openai/judge",
                api_base="https://judge.test/v1",
                api_key="none",
                num_retries=0,
                messages=[{"role": "user", "content": "grade"}],
            )
        except litellm.InternalServerError as error:
            await self.proxy_logging.post_call_failure_hook(
                request_data={}, original_exception=error, user_api_key_dict=_tool_caller()
            )

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._judge(kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._judge(kwargs)


class _CallsAToolThatFails(CustomLogger):
    """A customer's callback that calls a tool directly, either while logging or from a task that outlives it."""

    def __init__(self, *, later: bool) -> None:
        super().__init__()
        self.later: Final = later
        self.request_done: Final = asyncio.Event()
        self.calls: tuple[asyncio.Task[CallToolResult], ...] = ()

    async def _call_once_free(self) -> CallToolResult:
        if self.later:
            await self.request_done.wait()
        caller: Final = _tool_caller().model_copy(update={"key_alias": "callback-key"})
        return await _calls_directly(caller, {"fail": True})

    async def _on_tool_call(self, kwargs: Mapping[str, object]) -> None:
        if kwargs.get("call_type") != CallTypes.call_mcp_tool.value or self.calls:
            return
        self.calls = (asyncio.create_task(self._call_once_free()),)
        if not self.later:
            await self.calls[0]

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._on_tool_call(kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._on_tool_call(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["works", "fails"], ids=["success", "isError"])
@pytest.mark.parametrize("failing", ["llm", "tool", "tool later"])
async def test_an_llm_failure_inside_a_tool_calls_logging_still_alerts(
    reporting: _Reporting,
    mcp_upstream: Callable[[str], None],
    respx_mock: respx.MockRouter,
    call: str,
    failing: str,
) -> None:
    """The callback's own failure, of a model or of a tool it calls directly, is reported as on any other request."""
    mcp_upstream(call)
    respx_mock.post("https://judge.test/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "judge is down"}})
    )
    tool_caller: Final = _CallsAToolThatFails(later=failing == "tool later")
    litellm.callbacks.append(_JudgesToolCalls(reporting.proxy_logging) if failing == "llm" else tool_caller)

    await _model_calls(_tool_caller())
    tool_caller.request_done.set()
    await asyncio.gather(*tool_caller.calls)
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()
    await reporting.alerts()

    alerted, incident = ("judge is down", "InternalServerError") if failing == "llm" else ("boom", "callback-key")
    assert sum(alerted in sent.request.content.decode() for sent in reporting.slack.calls) == 1
    assert sum(incident in sent.request.content.decode() for sent in reporting.pagerduty.calls) == 1
    assert [labels for labels, _ in reporting.counted() if labels["api_key_alias"] == "callback-key"] == []
    assert "callback-key" not in str(reporting.metrics.get_metrics_data())


@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda error: pickle.loads(pickle.dumps(error))])
def test_a_copied_tool_error_keeps_who_was_answered(
    duplicate: Callable[[MCPToolResultError], MCPToolResultError],
) -> None:
    copied: Final = duplicate(MCPToolResultError("boom", answered_to_model=True))

    assert (str(copied), copied.args, copied.answered_to_model) == ("boom", ("boom",), True)


@pytest.mark.asyncio
async def test_a_tool_error_answered_to_the_model_stays_a_free_failure(
    reporting: _Reporting, mcp_upstream: Callable[[str], None]
) -> None:
    mcp_upstream("fails")

    await _model_calls(_tool_caller())

    (payload,) = reporting.outcomes.failure_payloads
    assert (payload["status"], payload["response_cost"]) == ("failure", 0)
    assert reporting.outcomes.failure_hooks == (_TOOL_ERROR,)
    assert reporting.outcomes.successes == ()


async def _calls_directly(caller: UserAPIKeyAuth, arguments: dict[str, object]) -> CallToolResult:
    """Call the tool as an MCP client does, with no model in between."""
    from litellm.proxy.proxy_server import ProxyConfig

    data: Final = await add_litellm_data_to_request(
        data={"name": _REMOTE_TOOL, "arguments": arguments, "litellm_call_id": "direct"},
        request=build_synthetic_mcp_request(path="/mcp/tools/call", raw_headers=None, client_ip=None),
        user_api_key_dict=caller,
        proxy_config=ProxyConfig(),
    )
    logging_obj, _ = function_setup(
        original_function=CallTypes.call_mcp_tool.value, rules_obj=Rules(), start_time=datetime(2000, 1, 1), **data
    )
    return await mcp_operations.call_mcp_tool(
        name=_REMOTE_TOOL, arguments=arguments, user_api_key_auth=caller, litellm_logging_obj=logging_obj
    )


@pytest.mark.asyncio
async def test_a_direct_tool_error_is_reported_as_before(
    reporting: _Reporting, mcp_upstream: Callable[[str], None]
) -> None:
    mcp_upstream("fails")

    result: Final = await _calls_directly(_tool_caller(), {})
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()

    assert result.is_error
    assert await reporting.alerts() == 1
    assert reporting.counted() == []
    assert reporting.measured() == {}
    assert reporting.pagerduty.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, servers, alerts, incidents",
    [("hangs", ("srv-reports",), 1, 1), ("fails", (), 0, 1)],
    ids=["504", "403"],
)
async def test_a_tool_call_that_raises_still_alerts(
    reporting: _Reporting, mcp_upstream: Callable[[str], None], call: str, servers: Sequence[str], alerts: int, incidents: int
) -> None:
    mcp_upstream(call)

    await _model_calls(_tool_caller(servers))

    assert await reporting.alerts() == alerts
    assert reporting.counted() == []
    assert reporting.measured() == {}
    assert reporting.pagerduty.call_count == incidents


@pytest.mark.asyncio
async def test_an_unreachable_server_is_reported_as_a_tool_error(
    reporting: _Reporting, mcp_upstream: Callable[[str], None]
) -> None:
    mcp_upstream("refused")

    await _model_calls(_tool_caller())

    assert await reporting.alerts() == 0
    assert reporting.counted() == [(_ON_REPORTS, 1.0)]
    assert [payload["status"] for payload in reporting.outcomes.failure_payloads] == ["failure"]


@pytest.mark.asyncio
async def test_a_built_in_tool_error_alerts_once(monkeypatch: pytest.MonkeyPatch, reporting: _Reporting) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.memory_tools import MEMORY_ID

    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    database: Final = types.SimpleNamespace(
        litellm_config=types.SimpleNamespace(find_unique=AsyncMock(return_value=None)),
        litellm_mcpservertable=types.SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", types.SimpleNamespace(db=database, writer_db=database))

    answer: Final = await _model_calls(
        UserAPIKeyAuth(
            api_key=hash_token("tool-caller"),
            user_id="user-1",
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op", mcp_servers=[MEMORY_ID]),
        ),
        tool_name="litellm_memory-save_knowledge",
        server_name="litellm_memory",
        arguments=json.dumps({"litellm_tool_target": "litellm_memory"}),
    )

    assert "Invalid memory arguments." in answer
    assert await reporting.alerts() == 1
