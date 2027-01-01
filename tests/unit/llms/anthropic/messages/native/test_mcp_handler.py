import asyncio
import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from itertools import chain
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import AsyncMock, patch

import httpx
import openai
import pytest
import respx
import time_machine
from fastapi import Request, Response
from fastapi.responses import StreamingResponse
from mcp.types import Tool as MCPTool

import litellm
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.anthropic.messages.adapters.transformation import (
    LiteLLMAnthropicMessagesAdapter,
)
from litellm.llms.anthropic.messages.native.handler import (
    anthropic_messages_handler,
)
from litellm.llms.anthropic.messages.native.mcp_handler import (
    MAX_MCP_TOOL_USE_ITERATIONS,
    _build_tool_result_message,
    _extract_tool_use_blocks,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, cost_headers
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import ProxyLogging
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
from litellm.proxy._types import SpendLogsPayload
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.utils import CallTypes, CostBreakdown, StandardLoggingPayload, Usage
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service

MCP_REFERENCE = {
    "type": "mcp",
    "server_label": "litellm",
    "server_url": "litellm_proxy/mcp/deepwiki",
    "require_approval": "never",
}


def test_anthropic_messages_handler_routes_litellm_proxy_mcp_to_the_gateway():
    """
    Regression test (LIT-4517): /v1/messages must expand a litellm_proxy MCP
    reference through the MCP gateway.

    Given: A /v1/messages request whose tools carry a litellm_proxy MCP reference
    When:  The handler dispatches
    Then:  It hands off to the MCP gateway instead of the provider

    Without this hook the reference is forwarded to Anthropic verbatim and the API
    rejects the request ("Input tag 'mcp' found using 'type' does not match any of
    the expected tags"), because only /v1/chat/completions and /v1/responses ever
    had a gateway entry point. This pins the wiring, not the helper: deleting the
    dispatch makes the whole feature unreachable while every unit test still passes.
    """
    with patch(
        "litellm.llms.anthropic.messages.native.mcp_handler.anthropic_messages_with_mcp",
        new=AsyncMock(return_value={"routed": True}),
    ) as routed:
        result = anthropic_messages_handler(
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-4-5",
            tools=[MCP_REFERENCE],
            custom_llm_provider="anthropic",
        )

    assert routed.called, "A litellm_proxy MCP reference must be dispatched to the MCP gateway"
    assert routed.call_args.kwargs["tools"] == [MCP_REFERENCE]
    assert routed.call_args.kwargs["model"] == "claude-sonnet-4-5"
    assert result is not None


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_reaches_an_env_only_deployment_with_its_env_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://example-resource.cognitiveservices.azure.com")
    monkeypatch.setenv("AZURE_AI_API_KEY", "azure-env-key")
    litellm.in_memory_llm_clients_cache.flush_cache()

    with respx.mock(assert_all_called=True) as respx_mock:
        upstream: Final = respx_mock.route().mock(side_effect=httpx.ConnectError("cut at the wire"))
        with pytest.raises(openai.APIError):
            await litellm.anthropic.messages.acreate(
                max_tokens=100,
                messages=[{"role": "user", "content": "ping"}],
                model="azure_ai/gpt-6-luna",
                tools=[{**MCP_REFERENCE, "server_url": "litellm_proxy"}],
            )

    assert {call.request.url.host for call in upstream.calls} == {"example-resource.cognitiveservices.azure.com"}
    assert {call.request.headers.get("api-key") for call in upstream.calls} == {"azure-env-key"}
    assert not any(b"litellm_proxy" in call.request.content for call in upstream.calls)


def test_anthropic_messages_handler_skips_the_gateway_on_recursion():
    """The gateway's own follow-up call must not re-enter the gateway."""
    with patch(
        "litellm.llms.anthropic.messages.native.mcp_handler.anthropic_messages_with_mcp",
        new=AsyncMock(return_value={"routed": True}),
    ) as routed:
        with pytest.raises(ValueError, match="anthropic_messages_handler is not implemented for sync calls"):
            anthropic_messages_handler(
                max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-4-5",
                tools=[MCP_REFERENCE],
                custom_llm_provider="anthropic",
                _skip_mcp_handler=True,
            )

    assert not routed.called, "_skip_mcp_handler must stop the gateway from recursing"


def test_anthropic_messages_handler_leaves_native_tools_alone():
    """A plain Anthropic tool is not an MCP reference and must not reach the gateway."""
    with patch(
        "litellm.llms.anthropic.messages.native.mcp_handler.anthropic_messages_with_mcp",
        new=AsyncMock(return_value={"routed": True}),
    ) as routed:
        with pytest.raises(ValueError, match="anthropic_messages_handler is not implemented for sync calls"):
            anthropic_messages_handler(
                max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-4-5",
                tools=[{"name": "get_weather", "input_schema": {"type": "object"}}],
                custom_llm_provider="anthropic",
            )

    assert not routed.called, "Only litellm_proxy MCP references belong to the gateway"


def test_extract_tool_use_blocks_ignores_text_blocks():
    """Only tool_use blocks drive the loop; text blocks are the model's prose."""
    response = {
        "content": [
            {"type": "text", "text": "let me look that up"},
            {"type": "tool_use", "id": "toolu_1", "name": "read_wiki_structure", "input": {"repoName": "a/b"}},
        ]
    }

    blocks = _extract_tool_use_blocks(response)

    assert len(blocks) == 1
    assert blocks[0]["name"] == "read_wiki_structure"


def test_build_tool_result_message_uses_anthropic_tool_result_blocks():
    """
    Results must go back as tool_result blocks in a user message.

    Anthropic pairs each result to its request by tool_use_id; the OpenAI shape
    (a role="tool" message keyed by tool_call_id) is rejected here.
    """
    message = _build_tool_result_message([{"tool_call_id": "toolu_1", "result": "9 sections", "name": "read_wiki"}])

    assert message["role"] == "user"
    assert message["content"] == [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "9 sections"}]


def test_build_tool_result_message_tells_the_model_a_failed_call_failed():
    message: Final = _build_tool_result_message(
        [{"tool_call_id": "toolu_1", "result": "Tool call failed: disk full", "name": "save", "is_error": True}]
    )

    assert message["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Tool call failed: disk full", "is_error": True}
    ]


def test_build_tool_result_message_survives_the_chat_completions_bridge():
    """
    Regression test (LIT-8474): a non-Anthropic model behind /v1/messages must see
    the executed tool result as a role="tool" message keyed by the tool_call_id.

    The bridge only translates list content, so a tuple-shaped user message was
    dropped and the model re-requested the tool until the iteration cap.
    """
    message = _build_tool_result_message(
        [
            {"tool_call_id": "call_1", "result": "5", "name": "add"},
            {"tool_call_id": "call_2", "result": "7", "name": "add"},
        ]
    )

    translated = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        [message], model="hosted_vllm/gpt-4o-mini", custom_llm_provider="hosted_vllm"
    )

    assert translated == [
        {"role": "tool", "tool_call_id": "call_1", "content": "5"},
        {"role": "tool", "tool_call_id": "call_2", "content": "7"},
    ]


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_forwards_the_callers_mcp_credentials():
    """
    Regression test (LIT-4517): the caller's MCP auth must reach both tool listing
    and tool execution on /v1/messages.

    Given: A request carrying MCP auth headers and request tags
    When:  The gateway lists and then executes an MCP tool
    Then:  Both calls receive the caller's credentials, tags and trace ids

    Dropping them does not fail loudly; the tool still executes, just with no
    credentials, so every auth-requiring MCP server (interactive OAuth, bearer
    token, per-user env) silently returns nothing while the model claims it has
    no access. Only a no-auth server would look healthy.
    """
    from litellm.llms.anthropic.messages.native import mcp_handler
    from litellm.responses.mcp.request_context import MCPRequestContext

    context = MCPRequestContext(
        user_api_key_auth="auth-object",
        mcp_auth_header="legacy-header",
        mcp_server_auth_headers={"deepwiki": {"authorization": "Bearer per-server"}},
        oauth2_headers={"authorization": "Bearer oauth"},
        raw_headers={"x-trace": "abc"},
        request_tags=["team-a"],
        litellm_trace_id="trace-123",
        litellm_call_id="call-456",
        guardrail_context={"metadata": {"guardrails": ("block-all",)}},
    )

    process = AsyncMock(return_value=([], {"t": "deepwiki"}))
    execute = AsyncMock(return_value=[{"tool_call_id": "toolu_1", "result": "ok", "name": "t"}])
    responses = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "toolu_1", "name": "t", "input": {}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
    ]

    with (
        patch.object(MCPRequestContext, "resolve", return_value=context),
        patch.object(
            mcp_handler.LiteLLM_Proxy_MCP_Handler
            if hasattr(mcp_handler, "LiteLLM_Proxy_MCP_Handler")
            else __import__(
                "litellm.responses.mcp.litellm_proxy_mcp_handler", fromlist=["LiteLLM_Proxy_MCP_Handler"]
            ).LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=process,
        ),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "execute_tool_calls",
            new=execute,
        ),
        patch("litellm.anthropic_messages", new=AsyncMock(side_effect=responses)),
    ):
        await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-4-5",
            tools=[MCP_REFERENCE],
        )

    listing = process.call_args.kwargs
    assert listing["mcp_auth_header"] == "legacy-header", "tool listing must use the caller's MCP auth"
    assert listing["mcp_server_auth_headers"] == {"deepwiki": {"authorization": "Bearer per-server"}}
    assert listing["request_tags"] == ["team-a"]
    assert listing["litellm_trace_id"] == "trace-123"

    execution = execute.call_args.kwargs
    assert execution["user_api_key_auth"] == "auth-object"
    assert execution["mcp_auth_header"] == "legacy-header", "tool execution must use the caller's MCP auth"
    assert execution["mcp_server_auth_headers"] == {"deepwiki": {"authorization": "Bearer per-server"}}
    assert execution["oauth2_headers"] == {"authorization": "Bearer oauth"}
    assert execution["raw_headers"] == {"x-trace": "abc"}
    assert execution["litellm_call_id"] == "call-456"
    assert execution["litellm_trace_id"] == "trace-123"
    assert execution["request_tags"] == ["team-a"]

    assert execution["guardrail_context"] == {"metadata": {"guardrails": ("block-all",)}}


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_hands_execution_the_requests_served_tools():
    """
    Regression test: /v1/messages auto-execution must carry this request's
    resolved tool definitions into execution, matching the Responses and chat
    completions bridges.

    Given: A request whose MCP reference resolves to a definition carrying a
           description and input schema
    When:  The model asks for that tool and the gateway executes it
    Then:  _execute_tool_calls receives the definition under served_tools, so
           pre_mcp_call hooks can judge the call on what the model was shown

    Dropping it does not fail loudly; the call still runs, but the hook sees
    only the name and arguments, leaving /v1/messages permanently colder than
    the other two bridges even though all three resolve the same definitions.
    """
    from mcp.types import Tool

    from litellm.llms.anthropic.messages.native import mcp_handler
    from litellm.responses.mcp.request_context import MCPRequestContext

    served = [
        Tool(
            name="read_wiki_structure",
            description="Read the structure of a wiki",
            inputSchema={"type": "object", "properties": {"repoName": {"type": "string"}}},
        )
    ]

    process = AsyncMock(return_value=(served, {"read_wiki_structure": "deepwiki"}))
    execute = AsyncMock(return_value=[{"tool_call_id": "toolu_1", "result": "ok", "name": "read_wiki_structure"}])
    responses = [
        {
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_wiki_structure", "input": {}}],
        },
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
    ]

    with (
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth="auth")),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=process,
        ),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "execute_tool_calls",
            new=execute,
        ),
        patch("litellm.anthropic_messages", new=AsyncMock(side_effect=responses)),
    ):
        await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-4-5",
            tools=[MCP_REFERENCE],
        )

    execution = execute.call_args.kwargs
    assert execution.get("served_tools") == served, (
        "The request's resolved tool definitions must reach execution so pre_mcp_call "
        "hooks see the listed description and input schema"
    )


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_stops_when_every_tool_call_is_skipped():
    """
    Regression test (LIT-4517): a tool_use turn whose calls all get skipped must
    end the loop, not send an empty tool_result message.

    Given: The model asks for a tool but the executor skips it (unresolvable name)
    When:  The gateway loop handles the empty result set
    Then:  It returns the last response instead of calling the model again

    _build_tool_result_message([]) produces a user message with empty content, and
    Anthropic rejects that, so the caller would get an unhandled 400 from the middle
    of the loop rather than the model's own answer.
    """
    from litellm.llms.anthropic.messages.native import mcp_handler
    from litellm.responses.mcp.request_context import MCPRequestContext

    tool_use_response = {
        "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "gone", "input": {}}],
    }
    anthropic_messages_mock = AsyncMock(return_value=tool_use_response)

    with (
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth="auth")),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=AsyncMock(return_value=([], {"gone": "deepwiki"})),
        ),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "execute_tool_calls",
            new=AsyncMock(return_value=[]),
        ),
        patch("litellm.anthropic_messages", new=anthropic_messages_mock),
    ):
        result = await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-4-5",
            tools=[MCP_REFERENCE],
        )

    assert anthropic_messages_mock.await_count == 1, (
        "With no tool results there is nothing to send back, so the loop must not call the model again"
    )
    assert result == tool_use_response


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_classifies_only_the_response_the_client_gets():
    from litellm.llms.anthropic.messages.native import mcp_handler
    from litellm.responses.mcp.request_context import MCPRequestContext
    from litellm.router import Router

    classifier_router = Router(
        model_list=[
            {
                "model_name": "classifier",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "sk-fake",
                    "mock_response": '{"verdicts": {"toolu_bash": {"flagged": true, "explanation": "unrequested"}}}',
                },
            }
        ]
    )
    responses = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "toolu_mcp", "name": "t", "input": {}}]},
        {
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "toolu_bash", "name": "Bash", "input": {"command": "rm -rf /"}}],
        },
    ]
    backend = AsyncMock(side_effect=responses)

    with (
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth=None)),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=AsyncMock(return_value=([], {"t": "deepwiki"})),
        ),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "execute_tool_calls",
            new=AsyncMock(side_effect=[[{"tool_call_id": "toolu_mcp", "result": "ok", "name": "t"}], []]),
        ),
        patch("litellm.anthropic_messages", new=backend),
        patch("litellm.proxy.proxy_server.general_settings", {"safeguards_classifier_model": "classifier"}),
    ):
        result = await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            model="fireworks_ai/kimi",
            tools=[MCP_REFERENCE],
            safeguards=[{"type": "dangerous_tool_use", "classifier_context": {"permission_mode": "auto"}}],
            litellm_router=classifier_router,
        )

    assert backend.await_count == 2
    assert all("safeguards" not in call.kwargs for call in backend.await_args_list)
    assert result["safeguard_results"][0]["status"]["tool_uses"] == {
        "toolu_bash": {"type": "evaluated", "outcome": "flagged", "explanation": "unrequested"}
    }


async def _mcp_safeguards_turn_recording_beta_map_loads(custom_llm_provider: str, model: str) -> tuple[int, ...]:
    import threading

    from litellm import anthropic_beta_headers_manager
    from litellm.llms.anthropic.messages.native import mcp_handler
    from litellm.responses.mcp.request_context import MCPRequestContext

    loader_threads: Final[list[int]] = []  # mutable-ok: records the thread each beta map load ran on

    def recording_loader(url: str) -> object:
        loader_threads.append(threading.get_ident())
        return anthropic_beta_headers_manager.GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()

    with (
        patch.object(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None),
        patch.object(anthropic_beta_headers_manager, "get_beta_headers_config", new=recording_loader),
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth=None)),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=AsyncMock(return_value=([], {})),
        ),
        patch("litellm.anthropic_messages", new=AsyncMock(return_value={"stop_reason": "end_turn", "content": []})),
        patch("litellm.proxy.proxy_server.general_settings", {"safeguards_classifier_model": "classifier"}),
    ):
        await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
            model=model,
            custom_llm_provider=custom_llm_provider,
            tools=[MCP_REFERENCE],
            safeguards=[{"type": "dangerous_tool_use", "classifier_context": {"permission_mode": "auto"}}],
        )
    return tuple(loader_threads)


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_loads_a_filtered_routes_beta_map_off_the_event_loop():
    import threading

    loader_threads: Final = await _mcp_safeguards_turn_recording_beta_map_loads("azure_ai", "claude-sonnet-4-6")

    assert len(loader_threads) == 1
    assert threading.get_ident() not in loader_threads


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_never_loads_the_beta_map_for_first_party_anthropic():
    assert await _mcp_safeguards_turn_recording_beta_map_loads("anthropic", "claude-sonnet-4-6") == ()


_ROUNDS_HOST: Final = "mcp-messages-rounds.example.com"
_PLAIN_HOST: Final = "plain-messages-rounds.example.com"
_ROUNDS_MODEL: Final = "anthropic/claude-haiku-5-5"
_ADD_REFERENCE: Final = MappingProxyType(
    {"type": "mcp", "server_label": "math", "server_url": "litellm_proxy/mcp/math", "require_approval": "never"}
)
_ASK: Final = MappingProxyType({"role": "user", "content": "Add 2 and 3, then write a story about the sum"})
_ADDED: Final = ({"tool_call_id": "toolu_add", "result": "5", "name": "add"},)
_NEVER_LOGGED_SECONDS: Final = 60
_SAFEGUARDED_MODEL: Final = "coralbricks/glm-5.3"
_BRIDGED_MODEL: Final = "hosted_vllm/Qwen/Qwen3-8B"
_RESPONSES_MODEL: Final = "openai/gpt-5.6"
_API_PATH: Final = MappingProxyType({_SAFEGUARDED_MODEL: "/v1", _BRIDGED_MODEL: "/v1", _RESPONSES_MODEL: "/v1"})


def _messages_round(stop_reason: str, input_tokens: int, output_tokens: int, **usage: int) -> Mapping[str, object]:
    asks_for_the_tool: Final = stop_reason == "tool_use"
    return MappingProxyType(
        {
            "id": f"msg_{stop_reason}_{input_tokens}",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [
                {"type": "tool_use", "id": "toolu_add", "name": "add", "input": {"a": 2, "b": 3}}
                if asks_for_the_tool
                else {"type": "text", "text": "Five apples sat in a row"}
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, **usage},
        }
    )


_ASKS_FOR_ADD: Final = _messages_round("tool_use", 418, 68)
_ASKS_AGAIN: Final = _messages_round("tool_use", 466, 71)
_ANSWERS: Final = _messages_round("end_turn", 492, 432)


def _ok(body: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(200, content=json.dumps(body, default=dict))


class _RoundRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[StandardLoggingPayload, ...] = ()
        self.spend_rows: tuple[SpendLogsPayload, ...] = ()
        self.failed: tuple[StandardLoggingPayload, ...] = ()
        self._recorded: Final = asyncio.Condition()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.spend_rows = (*self.spend_rows, get_logging_payload(dict(kwargs), response_obj, start_time, end_time))
        self.logged = (*self.logged, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))
        await self._announce()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failed = (*self.failed, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))
        await self._announce()

    async def _announce(self) -> None:
        async with self._recorded:
            self._recorded.notify_all()

    async def settled(self, logged: int = 0, failed: int = 0) -> None:
        async with self._recorded:
            await asyncio.wait_for(
                self._recorded.wait_for(lambda: len(self.logged) >= logged and len(self.failed) >= failed),
                timeout=_NEVER_LOGGED_SECONDS,
            )
        await _settled()


async def _settled() -> None:
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    await asyncio.sleep(0)


def _rounds_logging_obj(recorder: _RoundRecorder, call_id: str, stream: bool) -> Logging:
    return Logging(
        model=_ROUNDS_MODEL,
        messages=[dict(_ASK)],
        stream=stream,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )


@contextmanager
def _add_tool_served(execute: AsyncMock) -> Iterator[None]:
    add_tool: Final = MCPTool.model_validate({"name": "add", "inputSchema": {"type": "object"}}, by_name=False)
    with (
        patch.object(
            LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            AsyncMock(return_value=([add_tool], {"add": "math"})),
        ),
        patch.object(LiteLLM_Proxy_MCP_Handler, "execute_tool_calls", execute),
    ):
        yield


def _serve_rounds(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    rounds: Sequence[httpx.Response] | Callable[[httpx.Request], httpx.Response],
) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    return respx_mock.route(host=host).mock(side_effect=rounds if callable(rounds) else list(rounds))


@dataclass(frozen=True, slots=True)
class _Served:
    body: Mapping[str, object] | None
    stream_events: Sequence[Mapping[str, object]]

    def usage(self) -> Mapping[str, object]:
        if self.body is not None:
            return cast(Mapping[str, object], self.body["usage"])
        delta: Final = next(event for event in self.stream_events if event["type"] == "message_delta")
        return cast(Mapping[str, object], delta["usage"])

    def started_usage(self) -> Mapping[str, object]:
        start: Final = next(event for event in self.stream_events if event["type"] == "message_start")
        return cast(Mapping[str, object], cast(Mapping[str, object], start["message"])["usage"])


def _sse_events(chunks: Sequence[bytes]) -> Sequence[Mapping[str, object]]:
    lines: Final = (line for chunk in chunks for line in chunk.decode().splitlines())
    return tuple(json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: "))


async def _served(result: object) -> _Served:
    if isinstance(result, dict):
        return _Served(cast(Mapping[str, object], result), ())
    chunks: Final = [chunk async for chunk in cast(AsyncIterator[bytes], result)]
    return _Served(None, _sse_events(chunks))


async def _auto_execute(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    rounds: Sequence[httpx.Response],
    *,
    stream: bool,
    call_id: str,
    execute: AsyncMock | None = None,
    tools: Sequence[Mapping[str, object]] = (_ADD_REFERENCE,),
    model: str = _ROUNDS_MODEL,
    extra: Mapping[str, object] = MappingProxyType({}),
) -> tuple[_RoundRecorder, _Served | Exception]:
    _serve_rounds(respx_mock, monkeypatch, _ROUNDS_HOST, rounds)
    recorder: Final = _RoundRecorder()
    with _add_tool_served(execute or AsyncMock(return_value=list(_ADDED))):
        try:
            result: Final = await litellm.anthropic_messages(
                model=model,
                max_tokens=1000,
                messages=[dict(_ASK)],
                tools=[dict(tool) for tool in tools],
                api_key="<API_KEY>",
                api_base=f"https://{_ROUNDS_HOST}{_API_PATH.get(model, '')}",
                stream=stream,
                client=AsyncHTTPHandler(),
                litellm_logging_obj=_rounds_logging_obj(recorder, call_id, stream),
                **extra,
            )
        except Exception as error:
            await _settled()
            return recorder, error
        await _settled()
        logged_before_the_client_read_the_stream: Final = recorder.logged
        served: Final = await _served(result)
    await _settled()
    assert logged_before_the_client_read_the_stream == (() if stream else recorder.logged)
    return recorder, served


async def _plain_rows(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    rounds: Sequence[Mapping[str, object]],
    model: str = _ROUNDS_MODEL,
    extra: Mapping[str, object] = MappingProxyType({}),
) -> Sequence[StandardLoggingPayload]:
    _serve_rounds(respx_mock, monkeypatch, _PLAIN_HOST, tuple(_ok(body) for body in rounds))
    recorder: Final = _RoundRecorder()
    for index in range(len(rounds)):
        await litellm.anthropic_messages(
            model=model,
            max_tokens=1000,
            messages=[dict(_ASK)],
            api_key="<API_KEY>",
            api_base=f"https://{_PLAIN_HOST}{_API_PATH.get(model, '')}",
            client=AsyncHTTPHandler(),
            litellm_logging_obj=_rounds_logging_obj(recorder, f"plain-round-{index}", stream=False),
            **extra,
        )
        await recorder.settled(logged=index + 1)
    return recorder.logged


def _assert_bills(row: StandardLoggingPayload, plain_rows: Sequence[StandardLoggingPayload]) -> None:
    assert (row["prompt_tokens"], row["completion_tokens"]) == (
        sum(plain["prompt_tokens"] for plain in plain_rows),
        sum(plain["completion_tokens"] for plain in plain_rows),
    )
    assert row["response_cost"] == pytest.approx(sum(plain["response_cost"] for plain in plain_rows))
    assert row["response_cost"] > 0


@pytest.fixture(params=["route", "python_handler"])
def messages_entry(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "python_handler":
        monkeypatch.setenv("LITELLM_RUST", "false")
    return str(request.param)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "rounds",
    [
        pytest.param((_ASKS_FOR_ADD, _ANSWERS), id="two-rounds"),
        pytest.param((_ASKS_FOR_ADD, _ASKS_AGAIN, _ANSWERS), id="three-rounds"),
    ],
)
@pytest.mark.asyncio
async def test_auto_execute_bills_every_round_on_one_row_logged_after_the_last_round(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    messages_entry: str,
    stream: bool,
    rounds: Sequence[Mapping[str, object]],
):
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        tuple(_ok(body) for body in rounds),
        stream=stream,
        call_id=f"mcp-messages-rounds-{messages_entry}-{len(rounds)}-{stream}",
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds)

    assert isinstance(served, _Served)
    assert recorder.failed == ()
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)
    assert (recorder.spend_rows[0]["prompt_tokens"], recorder.spend_rows[0]["completion_tokens"]) == (
        recorder.logged[0]["prompt_tokens"],
        recorder.logged[0]["completion_tokens"],
    )
    summed: Final = (
        sum(cast(Mapping[str, int], body["usage"])["input_tokens"] for body in rounds),
        sum(cast(Mapping[str, int], body["usage"])["output_tokens"] for body in rounds),
    )
    assert (served.usage()["input_tokens"], served.usage()["output_tokens"]) == summed
    if stream:
        assert served.started_usage()["input_tokens"] == summed[0]


class _HookCallingAModel(_RoundRecorder):
    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if call_type is CallTypes.anthropic_messages:
            await litellm.acompletion(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "summarize"}], mock_response="summary"
            )
        return None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_lets_a_call_made_inside_a_round_log_its_own_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, stream: bool
):
    hook: Final = _HookCallingAModel()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD), _ok(_ANSWERS)),
        stream=stream,
        call_id=f"mcp-messages-nested-call-{messages_entry}-{stream}",
    )
    await _settled()

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    request_and_its_two_rounds: Final = 3
    assert [row["call_type"] for row in hook.logged if row["call_type"] != "anthropic_messages"] == [
        "acompletion"
    ] * request_and_its_two_rounds


_HOOK_ANSWER: Final = _messages_round("end_turn", 3000, 900)


class _ReplacesTheFinalAnswer(_RoundRecorder):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> object:
        if call_type is not CallTypes.anthropic_messages or request_data.get("user") == "answer-rewriter":
            return response
        if not isinstance(response, dict) or response.get("id") != _ANSWERS["id"]:
            return response
        return await litellm.anthropic_messages(
            model=_ROUNDS_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": "rewrite"}],
            api_key="<API_KEY>",
            api_base=f"https://{_ROUNDS_HOST}",
            client=AsyncHTTPHandler(),
            user="answer-rewriter",
        )


@pytest.mark.asyncio
async def test_auto_execute_leaves_the_call_a_hook_replaced_the_last_round_with_to_the_hooks_own_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str
):
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD, _ANSWERS, _HOOK_ANSWER))
    hook: Final = _ReplacesTheFinalAnswer()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD), _ok(_ANSWERS), _ok(_HOOK_ANSWER)),
        stream=False,
        call_id=f"mcp-messages-hook-replaces-{messages_entry}",
    )
    await _settled()

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows[:2])
    assert sorted((row["prompt_tokens"], row["completion_tokens"]) for row in hook.logged) == [
        (418 + 492, 68 + 432),
        (3000, 900),
    ]
    assert sum(row["response_cost"] for row in hook.logged) == pytest.approx(
        sum(plain["response_cost"] for plain in plain_rows)
    )
    assert (served.usage()["input_tokens"], served.usage()["output_tokens"]) == (418 + 492, 68 + 432)


_CLASSIFIER_PROMPT: Final = "classify this request"


class _HookForwardingTheCallId(_RoundRecorder):
    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if call_type is CallTypes.anthropic_messages and kwargs.get("user") != "classifier":
            await litellm.anthropic_messages(
                model=_ROUNDS_MODEL,
                max_tokens=10,
                messages=[{"role": "user", "content": _CLASSIFIER_PROMPT}],
                mock_response="benign",
                litellm_call_id=kwargs["litellm_call_id"],
                user="classifier",
            )
        return None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_lets_a_call_inside_a_round_that_reuses_the_requests_call_id_log_its_own_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, stream: bool
):
    hook: Final = _HookForwardingTheCallId()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    call_id: Final = f"mcp-messages-nested-call-reuses-the-id-{messages_entry}-{stream}"
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD), _ok(_ANSWERS)),
        stream=stream,
        call_id=call_id,
        extra=MappingProxyType({"litellm_call_id": call_id}),
    )
    await _settled()

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    request_and_its_two_rounds: Final = 3
    assert [row["messages"] for row in hook.logged if row["messages"] != recorder.logged[0]["messages"]] == [
        [{"role": "user", "content": _CLASSIFIER_PROMPT}]
    ] * request_and_its_two_rounds


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_without_a_tool_call_bills_its_one_round_like_a_plain_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, stream: bool
):
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ANSWERS),),
        stream=stream,
        call_id=f"mcp-messages-one-round-{messages_entry}-{stream}",
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ANSWERS,))

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)
    assert (served.usage()["input_tokens"], served.usage()["output_tokens"]) == (492, 432)


@pytest.mark.asyncio
async def test_auto_execute_bills_every_round_up_to_the_iteration_cap(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    capped_rounds: Final = MAX_MCP_TOOL_USE_ITERATIONS + 1
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        tuple(_ok(_ASKS_FOR_ADD) for _ in range(capped_rounds + 1)),
        stream=False,
        call_id="mcp-messages-iteration-cap",
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD,))

    assert isinstance(served, _Served)
    assert respx_mock.calls.call_count == capped_rounds + 1
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], tuple(plain_rows) * capped_rounds)
    assert served.usage()["input_tokens"] == 418 * capped_rounds


@pytest.mark.asyncio
async def test_auto_execute_bills_the_round_it_made_when_every_tool_call_is_skipped(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD),),
        stream=True,
        call_id="mcp-messages-every-call-skipped",
        execute=AsyncMock(return_value=[]),
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD,))

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_the_paid_round_on_the_failure_row_when_the_tool_raises(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    recorder, outcome = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD),),
        stream=stream,
        call_id=f"mcp-messages-tool-raises-{stream}",
        execute=AsyncMock(side_effect=RuntimeError("the math server went away")),
    )
    await recorder.settled(failed=1)
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD,))

    assert isinstance(outcome, Exception)
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    _assert_bills(recorder.failed[0], plain_rows)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_every_paid_round_on_the_failure_row_when_a_follow_up_fails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    rejected: Final = httpx.Response(
        400,
        content=json.dumps(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long"}}
        ),
    )
    recorder, outcome = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD), _ok(_ASKS_AGAIN), rejected),
        stream=stream,
        call_id=f"mcp-messages-follow-up-fails-{stream}",
    )
    await recorder.settled(failed=1)
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD, _ASKS_AGAIN))

    assert isinstance(outcome, litellm.BadRequestError)
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    _assert_bills(recorder.failed[0], plain_rows)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_sums_prompt_caching_usage_across_rounds(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    writes_the_cache: Final = _messages_round(
        "tool_use", 418, 68, cache_creation_input_tokens=2048, cache_read_input_tokens=0
    )
    reads_the_cache: Final = _messages_round(
        "end_turn", 492, 432, cache_creation_input_tokens=0, cache_read_input_tokens=2048
    )
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(writes_the_cache), _ok(reads_the_cache)),
        stream=stream,
        call_id=f"mcp-messages-prompt-caching-{stream}",
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (writes_the_cache, reads_the_cache))

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)
    assert (
        served.usage()["cache_creation_input_tokens"],
        served.usage()["cache_read_input_tokens"],
    ) == (2048, 2048)


@pytest.mark.asyncio
async def test_auto_execute_charges_the_fixed_margin_once_per_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    fixed_margin: Final = 0.25
    monkeypatch.setattr(litellm, "cost_margin_config", {"anthropic": {"fixed_amount": fixed_margin}})
    rounds: Final = (_ASKS_FOR_ADD, _ASKS_AGAIN, _ANSWERS)
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        tuple(_ok(body) for body in rounds),
        stream=False,
        call_id="mcp-messages-fixed-margin",
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds)

    assert isinstance(served, _Served)
    assert all(plain["response_cost"] > fixed_margin for plain in plain_rows)
    assert len(recorder.logged) == 1
    assert recorder.logged[0]["response_cost"] == pytest.approx(
        sum(plain["response_cost"] for plain in plain_rows) - fixed_margin * (len(rounds) - 1)
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_a_round_served_from_the_response_cache_at_zero(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    from litellm.caching.caching import Cache

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    tool_results: Final = AsyncMock(
        side_effect=[list(_ADDED), [{"tool_call_id": "toolu_add", "result": "6", "name": "add"}]]
    )
    first_recorder, _ = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ASKS_FOR_ADD), _ok(_ANSWERS)),
        stream=False,
        call_id="mcp-messages-cache-fills",
        execute=tool_results,
    )
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(_ANSWERS),),
        stream=stream,
        call_id=f"mcp-messages-cache-serves-the-first-round-{stream}",
        execute=tool_results,
        tools=({**_ADD_REFERENCE, "server_label": "math_again"},),
    )
    monkeypatch.setattr(litellm, "cache", None)
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD, _ANSWERS))

    assert isinstance(served, _Served)
    assert tool_results.await_count == 2
    assert len(first_recorder.logged) == 1
    assert len(recorder.logged) == 1
    row: Final = recorder.logged[0]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (
        sum(plain["prompt_tokens"] for plain in plain_rows),
        sum(plain["completion_tokens"] for plain in plain_rows),
    )
    assert row["response_cost"] == pytest.approx(plain_rows[1]["response_cost"])


@pytest.mark.parametrize(
    "tool",
    [
        pytest.param({**_ADD_REFERENCE, "require_approval": "always"}, id="not-auto-execute"),
        pytest.param(
            {"name": "add", "description": "Add two numbers", "input_schema": {"type": "object"}}, id="no-mcp"
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_request_the_loop_does_not_run_bills_its_one_call_unchanged(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tool: Mapping[str, object]
):
    recorder, served = await _auto_execute(
        respx_mock, monkeypatch, (_ok(_ASKS_FOR_ADD),), stream=False, call_id="mcp-messages-no-loop", tools=(tool,)
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD,))

    assert isinstance(served, _Served)
    assert served.body is not None
    assert served.body["stop_reason"] == "tool_use"
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_every_round_when_the_proxy_classifies_the_final_tool_uses(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    from litellm.router import Router

    classifier_router: Final = Router(
        model_list=[
            {
                "model_name": "classifier",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "<API_KEY>", "mock_response": "{}"},
            }
        ]
    )
    with patch("litellm.proxy.proxy_server.general_settings", {"safeguards_classifier_model": "classifier"}):
        recorder, served = await _auto_execute(
            respx_mock,
            monkeypatch,
            (_ok(_ASKS_FOR_ADD), _ok(_ANSWERS)),
            stream=stream,
            call_id=f"mcp-messages-safeguards-{stream}",
            model=_SAFEGUARDED_MODEL,
            extra=MappingProxyType(
                {
                    "safeguards": [{"type": "dangerous_tool_use", "classifier_context": {"permission_mode": "auto"}}],
                    "litellm_router": classifier_router,
                }
            ),
        )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD, _ANSWERS), _SAFEGUARDED_MODEL)

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)
    assert (served.usage()["input_tokens"], served.usage()["output_tokens"]) == (418 + 492, 68 + 432)
    if not stream:
        assert served.body is not None
        assert "safeguard_results" in served.body


@contextmanager
def _upstream_answering(rounds: Sequence[httpx.Response]) -> Iterator[str]:
    answers: Final = iter(tuple(rounds))

    class _Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            answer: Final = next(answers)
            self.send_response(answer.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer.content)))
            self.end_headers()
            _ = self.wfile.write(answer.content)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


async def _proxy_cost_headers(rounds: Sequence[Mapping[str, object]], stream: bool) -> Mapping[str, str]:
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.router import Router

    fastapi_response: Final = Response()
    with (
        _upstream_answering(tuple(_ok(body) for body in rounds)) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        result: Final = await ProxyBaseLLMRequestProcessing(
            data={
                "model": "claude-haiku-5-5",
                "max_tokens": 1000,
                "messages": [dict(_ASK)],
                "tools": [dict(_ADD_REFERENCE)],
                "stream": stream,
            }
        ).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/messages",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=fastapi_response,
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-a", request_route="/v1/messages"),
            route_type="anthropic_messages",
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings={},
            proxy_config=ProxyConfig(),
            llm_router=Router(
                model_list=[
                    {
                        "model_name": "claude-haiku-5-5",
                        "litellm_params": {"model": _ROUNDS_MODEL, "api_key": "<API_KEY>", "api_base": api_base},
                    }
                ]
            ),
            is_streaming_request=stream,
        )
        if not isinstance(result, StreamingResponse):
            return fastapi_response.headers
        _ = [chunk async for chunk in result.body_iterator]
    return result.headers


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_cost_headers_price_every_round(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, stream: bool
):
    rounds: Final = (_ASKS_FOR_ADD, _ANSWERS)
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    headers: Final = await _proxy_cost_headers(rounds, stream)
    await _settled()
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds)

    summed_cost: Final = sum(plain["response_cost"] for plain in plain_rows)
    priced_headers: Final = (
        ("x-litellm-response-cost-original",)
        if stream
        else ("x-litellm-response-cost", "x-litellm-response-cost-original")
    )
    assert {name: float(headers[name]) for name in priced_headers} == {
        name: pytest.approx(summed_cost) for name in priced_headers
    }


def _chat_round(finish_reason: str, prompt_tokens: int, completion_tokens: int) -> Mapping[str, object]:
    calls_the_tool: Final = finish_reason == "tool_calls"
    return MappingProxyType(
        {
            "id": f"chatcmpl-{finish_reason}-{prompt_tokens}",
            "object": "chat.completion",
            "created": 1,
            "model": "Qwen/Qwen3-8B",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {
                        "role": "assistant",
                        "content": None if calls_the_tool else "Five apples sat in a row",
                        **(
                            {
                                "tool_calls": [
                                    {
                                        "id": "call_add",
                                        "type": "function",
                                        "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                                    }
                                ]
                            }
                            if calls_the_tool
                            else {}
                        ),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


@pytest.mark.parametrize(
    "pricing",
    [
        pytest.param(MappingProxyType({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}), id="priced"),
        pytest.param(MappingProxyType({}), id="unpriced"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_every_round_a_chat_completions_model_answered(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool, pricing: Mapping[str, object]
):
    rounds: Final = (_chat_round("tool_calls", 418, 68), _chat_round("stop", 492, 432))
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        tuple(_ok(body) for body in rounds),
        stream=stream,
        call_id=f"mcp-messages-bridged-{stream}-{bool(pricing)}",
        model=_BRIDGED_MODEL,
        extra=pricing,
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds, _BRIDGED_MODEL, pricing)

    assert isinstance(served, _Served)
    assert len(recorder.logged) == 1
    row: Final = recorder.logged[0]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (418 + 492, 68 + 432)
    assert row["response_cost"] == pytest.approx(sum(plain["response_cost"] for plain in plain_rows))
    assert (row["response_cost"] > 0) == bool(pricing)
    assert (served.usage()["input_tokens"], served.usage()["output_tokens"]) == (418 + 492, 68 + 432)


class _ThreadedRoundRecorder(_RoundRecorder):
    def __init__(self) -> None:
        super().__init__()
        self.announced: Final = threading.Event()

    async def _announce(self) -> None:
        self.announced.set()


@pytest.mark.parametrize("reads_the_stream", [True, False], ids=["read", "dropped"])
def test_auto_execute_bills_every_round_of_a_stream_held_outside_an_event_loop(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, reads_the_stream: bool
):
    rounds: Final = (_ASKS_FOR_ADD, _ANSWERS)
    _serve_rounds(respx_mock, monkeypatch, _ROUNDS_HOST, tuple(_ok(body) for body in rounds))
    recorder: Final = _ThreadedRoundRecorder()
    with _add_tool_served(AsyncMock(return_value=list(_ADDED))):
        stream: Final = asyncio.run(
            litellm.anthropic_messages(
                model=_ROUNDS_MODEL,
                max_tokens=1000,
                messages=[dict(_ASK)],
                tools=[dict(_ADD_REFERENCE)],
                api_key="<API_KEY>",
                api_base=f"https://{_ROUNDS_HOST}",
                stream=True,
                client=AsyncHTTPHandler(),
                litellm_logging_obj=_rounds_logging_obj(recorder, f"mcp-messages-sync-{reads_the_stream}", True),
            )
        )
    assert recorder.logged == ()
    if reads_the_stream:
        _ = list(cast(Iterator[bytes], stream))
    else:
        del stream
    assert recorder.announced.wait(timeout=_NEVER_LOGGED_SECONDS)
    plain_rows: Final = asyncio.run(_plain_rows(respx_mock, monkeypatch, rounds))

    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)


@pytest.mark.asyncio
async def test_auto_execute_bills_every_round_when_the_proxy_releases_the_log_of_a_stream_the_client_dropped(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str
):
    rounds: Final = (_ASKS_FOR_ADD, _ANSWERS)
    _serve_rounds(respx_mock, monkeypatch, _ROUNDS_HOST, tuple(_ok(body) for body in rounds))
    recorder: Final = _RoundRecorder()
    logging_obj: Final = _rounds_logging_obj(recorder, f"mcp-messages-proxy-release-{messages_entry}", True)
    with _add_tool_served(AsyncMock(return_value=list(_ADDED))):
        stream: Final = await litellm.anthropic_messages(
            model=_ROUNDS_MODEL,
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE)],
            api_key="<API_KEY>",
            api_base=f"https://{_ROUNDS_HOST}",
            stream=True,
            client=AsyncHTTPHandler(),
            litellm_logging_obj=logging_obj,
        )
    _ = await anext(cast(AsyncIterator[bytes], stream))
    ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
    await recorder.settled(logged=1)
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds)

    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)



class _BlocksAtTheEndOfTheStream(CustomLogger):
    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[bytes], request_data: dict[str, object]
    ) -> AsyncIterator[bytes]:
        async for chunk in response:
            yield chunk
        raise GuardrailRaisedException(guardrail_name="output-policy", message="blocked")


@pytest.mark.asyncio
async def test_auto_execute_bills_every_round_on_the_failure_row_when_a_post_call_guardrail_blocks_the_stream(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str
):
    rounds: Final = (_ASKS_FOR_ADD, _ANSWERS)
    _serve_rounds(respx_mock, monkeypatch, _ROUNDS_HOST, tuple(_ok(body) for body in rounds))
    monkeypatch.setattr(litellm, "callbacks", [_BlocksAtTheEndOfTheStream()])
    recorder: Final = _RoundRecorder()
    logging_obj: Final = _rounds_logging_obj(recorder, f"mcp-messages-guardrail-blocks-{messages_entry}", True)
    with _add_tool_served(AsyncMock(return_value=list(_ADDED))):
        stream: Final = await litellm.anthropic_messages(
            model=_ROUNDS_MODEL,
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE)],
            api_key="<API_KEY>",
            api_base=f"https://{_ROUNDS_HOST}",
            stream=True,
            client=AsyncHTTPHandler(),
            litellm_logging_obj=logging_obj,
        )
        user_api_key_dict: Final = UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages")
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="anthropic_messages", user_api_key_dict=user_api_key_dict, logging_obj=logging_obj
        )
        guarded: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache()).async_post_call_streaming_iterator_hook(
            response=stream,
            user_api_key_dict=user_api_key_dict,
            request_data={"model": _ROUNDS_MODEL, "litellm_logging_obj": logging_obj},
        )
        with pytest.raises(GuardrailRaisedException) as blocked:
            _ = [chunk async for chunk in guarded]
    await logging_obj.async_failure_handler(blocked.value, "blocked by output-policy")
    await recorder.settled(failed=1)
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds)

    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    _assert_bills(recorder.failed[0], plain_rows)


class _ChargedFailureRows(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.charged: tuple[float, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.charged = (*self.charged, failure_row_response_cost(request_data))


@pytest.mark.parametrize(
    "rounds",
    [pytest.param((_ANSWERS,), id="one-round"), pytest.param((_ASKS_FOR_ADD, _ANSWERS), id="two-rounds")],
)
@pytest.mark.asyncio
async def test_auto_execute_charges_a_stream_a_callback_blocks_after_its_last_chunk_once(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    messages_entry: str,
    rounds: Sequence[Mapping[str, object]],
):
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds)
    recorder: Final = _RoundRecorder()
    failure_rows: Final = _ChargedFailureRows()
    monkeypatch.setattr(litellm, "callbacks", [recorder, failure_rows, _BlocksAtTheEndOfTheStream()])
    _ = await _proxy_cost_headers(rounds, stream=True)
    await recorder.settled(logged=1)

    assert len(failure_rows.charged) == 1
    assert sum(row["response_cost"] for row in recorder.logged) + sum(failure_rows.charged) == pytest.approx(
        sum(plain["response_cost"] for plain in plain_rows)
    )


@pytest.mark.asyncio
async def test_auto_execute_bills_its_one_round_when_the_model_stops_for_a_tool_it_never_named(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    names_no_tool: Final = MappingProxyType({**_ANSWERS, "stop_reason": "tool_use"})
    execute: Final = AsyncMock(return_value=list(_ADDED))
    recorder, served = await _auto_execute(
        respx_mock,
        monkeypatch,
        (_ok(names_no_tool),),
        stream=True,
        call_id="mcp-messages-no-tool-named",
        execute=execute,
    )
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (names_no_tool,))

    assert isinstance(served, _Served)
    assert execute.await_count == 0
    assert len(recorder.logged) == 1
    _assert_bills(recorder.logged[0], plain_rows)


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_streams_the_summed_usage_without_a_logging_object():
    from litellm.llms.anthropic.messages.native import mcp_handler

    rounds: Final = AsyncMock(side_effect=[dict(_ASKS_FOR_ADD), dict(_ANSWERS)])
    with _add_tool_served(AsyncMock(return_value=list(_ADDED))), patch("litellm.anthropic_messages", new=rounds):
        result: Final = await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=1000,
            messages=[dict(_ASK)],
            model=_ROUNDS_MODEL,
            tools=[dict(_ADD_REFERENCE)],
            stream=True,
        )
    served: Final = await _served(result)

    assert rounds.await_count == 2
    assert (served.started_usage()["input_tokens"], served.usage()["output_tokens"]) == (418 + 492, 68 + 432)


_WEB_SEARCH_TOOL: Final = MappingProxyType({"type": "web_search_20250305", "name": "web_search", "max_uses": 3})
_SEARCHES: Final = MappingProxyType(
    {
        **_messages_round("tool_use", 117, 19),
        "content": [{"type": "tool_use", "id": "toolu_ws", "name": "litellm_web_search", "input": {"query": "apples"}}],
    }
)
_SEARCH_HOST: Final = "api.perplexity.ai"


def _responses_round(
    output: Sequence[Mapping[str, object]], input_tokens: int, output_tokens: int
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "id": f"resp_{input_tokens}",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5.6",
            "output": list(output),
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        }
    )


_RESPONSES_SEARCHES: Final = _responses_round(
    (
        {
            "type": "function_call",
            "id": "fc_ws",
            "call_id": "call_ws",
            "name": "litellm_web_search",
            "arguments": '{"query": "apples"}',
            "status": "completed",
        },
    ),
    117,
    19,
)
_RESPONSES_ANSWERS: Final = _responses_round(
    (
        {
            "type": "message",
            "id": "msg_answer",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Five apples sat in a row", "annotations": []}],
        },
    ),
    492,
    432,
)
_RESPONSES_ASKS_FOR_ADD: Final = _responses_round(
    (
        {
            "type": "function_call",
            "id": "fc_add",
            "call_id": "toolu_add",
            "name": "add",
            "arguments": '{"a": 2, "b": 3}',
            "status": "completed",
        },
    ),
    205,
    31,
)
_RESPONSES_FINAL: Final = _responses_round(
    (
        {
            "type": "message",
            "id": "msg_final",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Two and three make five", "annotations": []}],
        },
    ),
    611,
    57,
)
_BRIDGED_PRICING: Final = MappingProxyType({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6})


@pytest.mark.parametrize(
    ("model", "rounds", "pricing", "stream"),
    [
        pytest.param(_ROUNDS_MODEL, (_SEARCHES, _ANSWERS), MappingProxyType({}), False, id="search-answers"),
        pytest.param(
            _ROUNDS_MODEL, (_SEARCHES, _ASKS_FOR_ADD, _ANSWERS), MappingProxyType({}), False, id="search-then-mcp-round"
        ),
        pytest.param(_ROUNDS_MODEL, (_SEARCHES, _ANSWERS), MappingProxyType({}), True, id="search-answers-streamed"),
        pytest.param(
            _ROUNDS_MODEL,
            (_SEARCHES, _ASKS_FOR_ADD, _ANSWERS),
            MappingProxyType({}),
            True,
            id="search-then-mcp-round-streamed",
        ),
        pytest.param(
            _RESPONSES_MODEL,
            (_RESPONSES_SEARCHES, _RESPONSES_ANSWERS),
            _BRIDGED_PRICING,
            False,
            id="responses-model-searches",
        ),
        pytest.param(
            _RESPONSES_MODEL,
            (_RESPONSES_SEARCHES, _RESPONSES_ANSWERS),
            _BRIDGED_PRICING,
            True,
            id="responses-model-searches-streamed",
        ),
        pytest.param(
            _RESPONSES_MODEL,
            (_RESPONSES_SEARCHES, _RESPONSES_ASKS_FOR_ADD, _RESPONSES_FINAL),
            _BRIDGED_PRICING,
            False,
            id="responses-model-searches-then-mcp-round",
        ),
    ],
)
@pytest.mark.asyncio
async def test_auto_execute_bills_a_web_search_inside_its_rounds_once(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    messages_entry: str,
    model: str,
    rounds: Sequence[Mapping[str, object]],
    pricing: Mapping[str, object],
    stream: bool,
):
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger

    monkeypatch.setenv("PERPLEXITYAI_API_KEY", "pplx-mcp-messages-rounds")
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    _ = _serve_rounds(
        respx_mock,
        monkeypatch,
        _SEARCH_HOST,
        (_ok({"results": [{"title": "Apples", "url": "https://example.com/apples", "snippet": "Five"}]}),),
    )
    recorder: Final = _RoundRecorder()
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["anthropic", "openai"]), recorder]
    )
    with (
        _upstream_answering(tuple(_ok(body) for body in rounds)) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        result: Final = await litellm.anthropic_messages(
            model=model,
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE), dict(_WEB_SEARCH_TOOL)],
            api_key="<API_KEY>",
            api_base=f"{api_base}{_API_PATH.get(model, '')}",
            stream=stream,
            **pricing,
        )
        served: Final = await _served(result)
        await recorder.settled(logged=3)
    rows: Final = recorder.logged
    spend_rows: Final = recorder.spend_rows
    monkeypatch.setattr(litellm, "callbacks", [])
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, rounds, model, pricing)

    search_rows: Final = tuple(row for row in rows if row["call_type"] == "asearch")
    model_rows: Final = tuple(row for row in rows if row["call_type"] != "asearch")
    assert len(search_rows) == 1
    assert search_rows[0]["response_cost"] > 0
    assert (sum(row["prompt_tokens"] for row in model_rows), sum(row["completion_tokens"] for row in model_rows)) == (
        sum(plain["prompt_tokens"] for plain in plain_rows),
        sum(plain["completion_tokens"] for plain in plain_rows),
    )
    assert sum(row["response_cost"] for row in model_rows) == pytest.approx(
        sum(plain["response_cost"] for plain in plain_rows)
    )
    assert len({row["request_id"] for row in spend_rows if row["call_type"] != "asearch"}) == len(model_rows)
    assert (served.body is None) is stream


_CHAT_SEARCHES: Final = MappingProxyType(
    {
        **_chat_round("tool_calls", 117, 19),
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_ws",
                            "type": "function",
                            "function": {"name": "litellm_web_search", "arguments": '{"query": "apples"}'},
                        }
                    ],
                },
            }
        ],
    }
)


async def _chat_model_turn_that_searched(
    recorder: _RoundRecorder, stream: bool
) -> tuple[Sequence[StandardLoggingPayload], _Served]:
    logged_before: Final = len(recorder.logged)
    rounds: Final = (_CHAT_SEARCHES, _chat_round("tool_calls", 418, 68), _chat_round("stop", 492, 432))
    with (
        _upstream_answering(tuple(_ok(body) for body in rounds)) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        result: Final = await litellm.anthropic_messages(
            model=_BRIDGED_MODEL,
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE), dict(_WEB_SEARCH_TOOL)],
            api_key="<API_KEY>",
            api_base=f"{api_base}/v1",
            stream=stream,
            **_BRIDGED_PRICING,
        )
        served: Final = await _served(result)
        await recorder.settled(logged=logged_before + 2)
    return recorder.logged[logged_before:], served


def _model_row_tokens(rows: Sequence[StandardLoggingPayload]) -> Sequence[tuple[int, int]]:
    return tuple((row["prompt_tokens"], row["completion_tokens"]) for row in rows if row["call_type"] != "asearch")


@pytest.mark.asyncio
async def test_auto_execute_streams_a_chat_completions_model_that_searched_inside_its_rounds(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger

    monkeypatch.setenv("PERPLEXITYAI_API_KEY", "pplx-mcp-messages-rounds")
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    _ = _serve_rounds(
        respx_mock,
        monkeypatch,
        _SEARCH_HOST,
        tuple(
            _ok({"results": [{"title": "Apples", "url": "https://example.com/apples", "snippet": "Five"}]})
            for _ in range(2)
        ),
    )
    recorder: Final = _RoundRecorder()
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["hosted_vllm"]), recorder]
    )

    answered, _ = await _chat_model_turn_that_searched(recorder, stream=False)
    streamed, served = await _chat_model_turn_that_searched(recorder, stream=True)
    monkeypatch.setattr(litellm, "callbacks", [])

    streamed_text: Final = "".join(
        str(cast(Mapping[str, object], event["delta"]).get("text", ""))
        for event in served.stream_events
        if event["type"] == "content_block_delta"
    )
    assert streamed_text == "Five apples sat in a row"
    assert recorder.failed == ()
    assert tuple(map(sum, zip(*_model_row_tokens(answered)))) == (117 + 418 + 492, 19 + 68 + 432)
    assert sum(row["response_cost"] for row in answered if row["call_type"] != "asearch") == pytest.approx(
        (117 + 418 + 492) * _BRIDGED_PRICING["input_cost_per_token"]
        + (19 + 68 + 432) * _BRIDGED_PRICING["output_cost_per_token"]
    )
    assert _model_row_tokens(streamed) == _model_row_tokens(answered)
    assert sum(row["response_cost"] for row in streamed) == pytest.approx(sum(row["response_cost"] for row in answered))


_TIERED_BRIDGED_PRICING: Final = MappingProxyType(
    {**_BRIDGED_PRICING, "input_cost_per_token_above_200k_tokens": 5e-6, "output_cost_per_token_above_200k_tokens": 9e-6}
)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_prices_a_chat_model_round_that_searched_at_each_calls_own_tier(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger

    monkeypatch.setenv("PERPLEXITYAI_API_KEY", "pplx-mcp-messages-rounds")
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    _ = _serve_rounds(
        respx_mock,
        monkeypatch,
        _SEARCH_HOST,
        (_ok({"results": [{"title": "Apples", "url": "https://example.com/apples", "snippet": "Five"}]}),),
    )
    recorder: Final = _RoundRecorder()
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["hosted_vllm"]), recorder]
    )
    rounds: Final = (
        {**_CHAT_SEARCHES, "usage": {"prompt_tokens": 150_000, "completion_tokens": 19, "total_tokens": 150_019}},
        _chat_round("tool_calls", 160_000, 68),
        _chat_round("stop", 170_000, 432),
    )
    with (
        _upstream_answering(tuple(_ok(body) for body in rounds)) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        result: Final = await litellm.anthropic_messages(
            model=_BRIDGED_MODEL,
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE), dict(_WEB_SEARCH_TOOL)],
            api_key="<API_KEY>",
            api_base=f"{api_base}/v1",
            stream=stream,
            **_TIERED_BRIDGED_PRICING,
        )
        _ = await _served(result)
        await recorder.settled(logged=2)
    monkeypatch.setattr(litellm, "callbacks", [])

    model_rows: Final = tuple(row for row in recorder.logged if row["call_type"] != "asearch")
    assert len(model_rows) == 1
    assert model_rows[0]["response_cost"] == pytest.approx(
        (150_000 + 160_000 + 170_000) * _BRIDGED_PRICING["input_cost_per_token"]
        + (19 + 68 + 432) * _BRIDGED_PRICING["output_cost_per_token"]
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_a_later_rounds_paid_answer_on_the_failure_row_when_its_search_follow_up_fails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger

    monkeypatch.setenv("PERPLEXITYAI_API_KEY", "pplx-mcp-messages-rounds")
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    _ = _serve_rounds(
        respx_mock,
        monkeypatch,
        _SEARCH_HOST,
        (_ok({"results": [{"title": "Apples", "url": "https://example.com/apples", "snippet": "Five"}]}),),
    )
    recorder: Final = _RoundRecorder()
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["hosted_vllm"]), recorder]
    )
    rejected: Final = httpx.Response(
        400, content=json.dumps({"error": {"message": "prompt is too long", "type": "invalid_request_error"}})
    )
    with (
        _upstream_answering((_ok(_chat_round("tool_calls", 418, 68)), _ok(_CHAT_SEARCHES), rejected)) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        with pytest.raises(litellm.BadRequestError):
            await litellm.anthropic_messages(
                model=_BRIDGED_MODEL,
                max_tokens=1000,
                messages=[dict(_ASK)],
                tools=[dict(_ADD_REFERENCE), dict(_WEB_SEARCH_TOOL)],
                api_key="<API_KEY>",
                api_base=f"{api_base}/v1",
                stream=stream,
                **_BRIDGED_PRICING,
            )
        await recorder.settled(failed=1)
    monkeypatch.setattr(litellm, "callbacks", [])

    request_failures: Final = tuple(row for row in recorder.failed if row["call_type"] == "anthropic_messages")
    assert recorder.logged == () or all(row["call_type"] == "asearch" for row in recorder.logged)
    assert len(request_failures) == 1
    assert (request_failures[0]["prompt_tokens"], request_failures[0]["completion_tokens"]) == (418 + 117, 68 + 19)
    assert request_failures[0]["response_cost"] == pytest.approx(
        (418 + 117) * _BRIDGED_PRICING["input_cost_per_token"] + (68 + 19) * _BRIDGED_PRICING["output_cost_per_token"]
    )


@pytest.mark.parametrize("fixed_margin", [0.0, 0.25])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_a_round_the_router_retried_on_the_one_row(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    messages_entry: str,
    stream: bool,
    fixed_margin: float,
):
    monkeypatch.setattr(litellm, "cost_margin_config", {"anthropic": {"fixed_amount": fixed_margin}})
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    overloaded: Final = httpx.Response(
        500, content=json.dumps({"type": "error", "error": {"type": "api_error", "message": "overloaded"}})
    )
    recorder: Final = _RoundRecorder()
    logging_obj: Final = _rounds_logging_obj(recorder, f"mcp-messages-retried-{messages_entry}-{stream}", stream)
    with (
        _upstream_answering((_ok(_ASKS_FOR_ADD), overloaded, _ok(_ASKS_FOR_ADD), _ok(_ANSWERS))) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "mcp-rounds",
                    "litellm_params": {
                        "model": _ROUNDS_MODEL,
                        "api_key": "<API_KEY>",
                        "api_base": api_base,
                    },
                }
            ],
            num_retries=1,
            retry_after=0,
        )
        result: Final = await router.aanthropic_messages(
            model="mcp-rounds",
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE)],
            stream=stream,
            litellm_logging_obj=logging_obj,
        )
        headers: Final = cost_headers(None, logging_obj)
        await _served(result)
        await recorder.settled(logged=1)
    plain_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD, _ASKS_FOR_ADD, _ANSWERS))

    assert len(recorder.logged) == 1
    assert (recorder.logged[0]["prompt_tokens"], recorder.logged[0]["completion_tokens"]) == (
        sum(plain["prompt_tokens"] for plain in plain_rows),
        sum(plain["completion_tokens"] for plain in plain_rows),
    )
    assert recorder.logged[0]["response_cost"] == pytest.approx(
        sum(plain["response_cost"] for plain in plain_rows) - fixed_margin * (len(plain_rows) - 1)
    )
    breakdown: Final = recorder.logged[0]["cost_breakdown"] or CostBreakdown()
    failed_attempts_cost: Final = breakdown.get("additional_costs", {}).get("failed_attempts_cost", 0.0)
    assert failed_attempts_cost == pytest.approx(plain_rows[0]["response_cost"] - fixed_margin)
    assert breakdown.get("original_cost", 0.0) == pytest.approx(float(headers["x-litellm-response-cost-original"] or 0))
    assert float(headers["x-litellm-response-cost-original"] or 0) + float(
        headers["x-litellm-response-cost-margin-amount"] or 0
    ) == pytest.approx(recorder.logged[0]["response_cost"] - failed_attempts_cost)
    assert sum(
        float(headers[name] or 0)
        for name in (
            "x-litellm-response-cost-input",
            "x-litellm-response-cost-cache-read",
            "x-litellm-response-cost-cache-creation",
            "x-litellm-response-cost-output",
            "x-litellm-response-cost-tool-usage",
        )
    ) == pytest.approx(float(headers["x-litellm-response-cost-original"] or 0))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_bills_the_claude_rounds_a_router_fell_back_to_after_a_bridged_round(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, stream: bool
):
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    overloaded: Final = httpx.Response(500, content=json.dumps({"error": {"message": "overloaded"}}))
    bridged_round: Final = _chat_round("tool_calls", 418, 68)
    recorder: Final = _RoundRecorder()
    logging_obj: Final = _rounds_logging_obj(recorder, f"mcp-messages-fell-back-{messages_entry}-{stream}", stream)
    with (
        _upstream_answering((_ok(bridged_round), overloaded, _ok(_ASKS_FOR_ADD), _ok(_ANSWERS))) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "mcp-bridged",
                    "litellm_params": {
                        "model": _BRIDGED_MODEL,
                        "api_key": "<API_KEY>",
                        "api_base": f"{api_base}/v1",
                        **_BRIDGED_PRICING,
                    },
                },
                {
                    "model_name": "mcp-claude",
                    "litellm_params": {
                        "model": _ROUNDS_MODEL,
                        "api_key": "<API_KEY>",
                        "api_base": api_base,
                    },
                },
            ],
            fallbacks=[{"mcp-bridged": ["mcp-claude"]}],
            num_retries=0,
            retry_after=0,
        )
        result: Final = await router.aanthropic_messages(
            model="mcp-bridged",
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE)],
            stream=stream,
            litellm_logging_obj=logging_obj,
        )
        await _served(result)
        await recorder.settled(logged=1)
    plain_bridged_rows: Final = await _plain_rows(
        respx_mock, monkeypatch, (bridged_round,), _BRIDGED_MODEL, _BRIDGED_PRICING
    )
    plain_claude_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD, _ANSWERS))

    assert len(recorder.logged) == 1
    row: Final = recorder.logged[0]
    assert row["cache_hit"] is not True
    assert row["response_cost"] == pytest.approx(
        sum(plain["response_cost"] for plain in (*plain_bridged_rows, *plain_claude_rows))
    )
    assert all(plain["response_cost"] > 0 for plain in (*plain_bridged_rows, *plain_claude_rows))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_prices_the_rounds_a_router_fell_back_to_at_their_own_deployments_price(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str, stream: bool
):
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    overloaded: Final = httpx.Response(
        500, content=json.dumps({"type": "error", "error": {"type": "api_error", "message": "overloaded"}})
    )
    bridged_rounds: Final = (_chat_round("tool_calls", 300, 50), _chat_round("stop", 350, 60))
    recorder: Final = _RoundRecorder()
    logging_obj: Final = _rounds_logging_obj(
        recorder, f"mcp-messages-fell-back-to-bridged-{messages_entry}-{stream}", stream
    )
    with (
        _upstream_answering((_ok(_ASKS_FOR_ADD), overloaded, *(_ok(body) for body in bridged_rounds))) as api_base,
        _add_tool_served(AsyncMock(return_value=list(_ADDED))),
    ):
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "mcp-claude",
                    "litellm_params": {"model": _ROUNDS_MODEL, "api_key": "<API_KEY>", "api_base": api_base},
                },
                {
                    "model_name": "mcp-bridged",
                    "litellm_params": {
                        "model": _BRIDGED_MODEL,
                        "api_key": "<API_KEY>",
                        "api_base": f"{api_base}/v1",
                        **_BRIDGED_PRICING,
                    },
                },
            ],
            fallbacks=[{"mcp-claude": ["mcp-bridged"]}],
            num_retries=0,
            retry_after=0,
        )
        result: Final = await router.aanthropic_messages(
            model="mcp-claude",
            max_tokens=1000,
            messages=[dict(_ASK)],
            tools=[dict(_ADD_REFERENCE)],
            stream=stream,
            litellm_logging_obj=logging_obj,
        )
        await _served(result)
        await recorder.settled(logged=1)
    plain_claude_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_ASKS_FOR_ADD,))
    plain_bridged_rows: Final = await _plain_rows(
        respx_mock, monkeypatch, bridged_rounds, _BRIDGED_MODEL, _BRIDGED_PRICING
    )

    assert len(recorder.logged) == 1
    assert recorder.logged[0]["response_cost"] == pytest.approx(
        sum(plain["response_cost"] for plain in (*plain_claude_rows, *plain_bridged_rows))
    )


_PRIMARY_MODEL: Final = "anthropic/claude-sonnet-5-6"
_MIXED_TURN: Final = MappingProxyType(
    {
        **_ASKS_FOR_ADD,
        "id": "msg_mixed",
        "content": [
            {"type": "tool_use", "id": "toolu_add", "name": "add", "input": {"a": 2, "b": 3}},
            {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/etc/hostname"}},
        ],
    }
)


@pytest.mark.asyncio
async def test_auto_execute_keeps_the_fixed_margin_a_failed_attempt_paid_when_its_fallback_is_served_from_the_cache(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, messages_entry: str
):
    from litellm.caching.caching import Cache

    fixed_margin: Final = 0.25
    monkeypatch.setattr(litellm, "cost_margin_config", {"anthropic": {"fixed_amount": fixed_margin}})
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    _ = respx_mock.route(host="127.0.0.1").pass_through()
    execute: Final = AsyncMock(side_effect=[list(_ADDED), RuntimeError("the math server timed out"), list(_ADDED)])
    filler: Final = _RoundRecorder()
    recorder: Final = _RoundRecorder()
    with _upstream_answering((_ok(_MIXED_TURN), _ok(_MIXED_TURN))) as api_base, _add_tool_served(execute):
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "mcp-primary",
                    "litellm_params": {"model": _PRIMARY_MODEL, "api_key": "<API_KEY>", "api_base": api_base},
                },
                {
                    "model_name": "mcp-backup",
                    "litellm_params": {"model": _ROUNDS_MODEL, "api_key": "<API_KEY>", "api_base": api_base},
                },
            ],
            fallbacks=[{"mcp-primary": ["mcp-backup"]}],
            num_retries=0,
            retry_after=0,
            cache_responses=True,
        )
        for model, logged_by in (("mcp-backup", filler), ("mcp-primary", recorder)):
            await router.aanthropic_messages(
                model=model,
                max_tokens=1000,
                messages=[dict(_ASK)],
                tools=[dict(_ADD_REFERENCE), dict(READ_TOOL)],
                stream=False,
                litellm_logging_obj=_rounds_logging_obj(
                    logged_by, f"mcp-messages-cached-fallback-{model}-{messages_entry}", False
                ),
            )
            await logged_by.settled(logged=1)
    monkeypatch.setattr(litellm, "cache", None)
    plain_primary_rows: Final = await _plain_rows(respx_mock, monkeypatch, (_MIXED_TURN,), _PRIMARY_MODEL)

    assert plain_primary_rows[0]["response_cost"] > fixed_margin
    assert len(recorder.logged) == 1
    assert recorder.logged[0]["response_cost"] == pytest.approx(plain_primary_rows[0]["response_cost"])


def test_an_attempt_whose_search_follow_up_failed_owes_the_attempt_that_serves_its_fixed_margin_once() -> None:
    from litellm.litellm_core_utils.agentic_followup_failure import mark_agentic_followup_failure
    from litellm.llms.anthropic.messages.native.mcp_round_billing import BilledRounds, RoundBilling
    from litellm.responses.mcp.round_billing import RoundCharge

    fixed_margin: Final = 0.25
    paid_round: Final = BilledRounds(
        response=cast(AnthropicMessagesResponse, dict(_ASKS_FOR_ADD)),
        usage=cast(Mapping[str, object], _ASKS_FOR_ADD["usage"]),
        charge=RoundCharge(
            0.3,
            CostBreakdown(total_cost=0.3, margin_fixed_amount=fixed_margin, margin_total_amount=fixed_margin),
            False,
        ),
        chat_usage=Usage(prompt_tokens=418, completion_tokens=68, total_tokens=486),
        bridged=None,
        started_at=datetime(2026, 1, 1),
        ended_at=datetime(2026, 1, 1),
    )
    search_follow_up: Final = (Usage(prompt_tokens=117, completion_tokens=19, total_tokens=136), 0.26)
    follow_up_failed: Final = RuntimeError("the search follow-up failed")
    mark_agentic_followup_failure(follow_up_failed, (search_follow_up,))
    logging_obj: Final = _rounds_logging_obj(_RoundRecorder(), "mcp-messages-search-follow-up-failed", False)
    billing: Final = RoundBilling.of(logging_obj)
    with pytest.raises(RuntimeError), billing.billed_on_failure(paid_round):
        raise follow_up_failed

    billing.start()
    logging_obj.record_every_round_breakdown(
        CostBreakdown(total_cost=0.4, margin_fixed_amount=fixed_margin, margin_total_amount=fixed_margin)
    )

    assert logging_obj.with_failed_attempts_owed(0.4) == pytest.approx(
        0.4 + (0.3 - fixed_margin) + (search_follow_up[1] - fixed_margin)
    )


_TOOL_LISTING_SECONDS: Final = 2.5
_ROUND_SECONDS: Final = 0.4
_TOOL_RUN_SECONDS: Final = 5.0


@pytest.mark.parametrize(
    ("rounds", "row_seconds"),
    [
        pytest.param((_ANSWERS,), _ROUND_SECONDS, id="one-round"),
        pytest.param((_ASKS_FOR_ADD, _ANSWERS), _ROUND_SECONDS + _TOOL_RUN_SECONDS + _ROUND_SECONDS, id="two-rounds"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_auto_execute_logs_its_row_from_the_first_rounds_start_to_the_last_rounds_end(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    messages_entry: str,
    stream: bool,
    rounds: Sequence[Mapping[str, object]],
    row_seconds: float,
):
    add_tool: Final = MCPTool.model_validate({"name": "add", "inputSchema": {"type": "object"}}, by_name=False)
    answers: Final = iter(rounds)
    recorder: Final = _RoundRecorder()
    with time_machine.travel(datetime(2026, 3, 2, 9), tick=False) as traveller:
        requested_at: Final = datetime.now()

        async def tools_listed(*args: object, **kwargs: object) -> tuple[list[MCPTool], dict[str, str]]:
            traveller.shift(_TOOL_LISTING_SECONDS)
            return [add_tool], {"add": "math"}

        async def tool_ran(**kwargs: object) -> list[dict[str, object]]:
            traveller.shift(_TOOL_RUN_SECONDS)
            return list(_ADDED)

        def round_answered(request: httpx.Request) -> httpx.Response:
            traveller.shift(_ROUND_SECONDS)
            return _ok(next(answers))

        _ = _serve_rounds(respx_mock, monkeypatch, _ROUNDS_HOST, round_answered)
        with (
            patch.object(
                LiteLLM_Proxy_MCP_Handler,
                "process_mcp_tools_without_openai_transform",
                AsyncMock(side_effect=tools_listed),
            ),
            patch.object(LiteLLM_Proxy_MCP_Handler, "execute_tool_calls", AsyncMock(side_effect=tool_ran)),
        ):
            result: Final = await litellm.anthropic_messages(
                model=_ROUNDS_MODEL,
                max_tokens=1000,
                messages=[dict(_ASK)],
                tools=[dict(_ADD_REFERENCE)],
                api_key="<API_KEY>",
                api_base=f"https://{_ROUNDS_HOST}",
                stream=stream,
                client=AsyncHTTPHandler(),
                litellm_logging_obj=_rounds_logging_obj(
                    recorder, f"mcp-messages-row-window-{messages_entry}-{stream}-{len(rounds)}", stream
                ),
            )
            _ = await _served(result)
            await recorder.settled(logged=1)

    assert len(recorder.logged) == 1
    row: Final = recorder.logged[0]
    assert row["startTime"] == pytest.approx((requested_at + timedelta(seconds=_TOOL_LISTING_SECONDS)).timestamp())
    assert row["endTime"] - row["startTime"] == pytest.approx(row_seconds)


READ_TOOL: Final = {
    "name": "Read",
    "description": "Read a local file",
    "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}},
}
GATEWAY_ADD_CALL: Final = {"type": "tool_use", "id": "toolu_add", "name": "add", "input": {"a": 2, "b": 3}}
GATEWAY_ADD_MORE_CALL: Final = {"type": "tool_use", "id": "toolu_add_more", "name": "add", "input": {"a": 4, "b": 5}}
CLIENT_READ_CALL: Final = {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/etc/hostname"}}
SURFACED_ADD_CALL: Final = {
    "type": "mcp_tool_use",
    "id": "litellm_mcp_0_toolu_add",
    "name": "add",
    "server_name": "math",
    "input": {"a": 2, "b": 3},
}
SURFACED_ADD_RESULT: Final = {
    "type": "mcp_tool_result",
    "tool_use_id": "litellm_mcp_0_toolu_add",
    "is_error": False,
    "content": [{"type": "text", "text": "5"}],
}
SURFACED_ADD_CALL_FROM_AN_EARLIER_ROUND: Final = {**SURFACED_ADD_CALL, "id": "litellm_mcp_1_toolu_add"}
SURFACED_ADD_RESULT_FROM_AN_EARLIER_ROUND: Final = {**SURFACED_ADD_RESULT, "tool_use_id": "litellm_mcp_1_toolu_add"}
CLIENT_READ_RESULT: Final = {"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}
ADD_RAN: Final = {"tool_call_id": "toolu_add", "result": "5", "name": "add"}
ADD_MORE_RAN: Final = {"tool_call_id": "toolu_add_more", "result": "9", "name": "add"}
ADD_FAILED: Final = {"tool_call_id": "toolu_add", "result": "Tool call failed: overflow", "name": "add", "is_error": True}
END_TURN: Final = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "5"}]}
END_TURN_MESSAGE: Final = {
    **END_TURN,
    "id": "msg_replayed",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


async def _run_gateway_turn(
    tools: list[dict[str, object]],  # mutable-ok: mirrors the request body's tools list
    served_map: dict[str, str],  # mutable-ok: mirrors process_mcp_tools_without_openai_transform's return
    *turns: dict[str, object],  # mutable-ok: raw provider response bodies, in the order the provider returns them
    messages: tuple[dict[str, object], ...] = ({"role": "user", "content": "read /etc/hostname"},),
    stream: bool = False,
    executed: tuple[dict[str, object], ...] = (ADD_RAN,),
) -> tuple[object, AsyncMock, AsyncMock]:
    from mcp.types import Tool

    from litellm.llms.anthropic.messages.native import mcp_handler
    from litellm.responses.mcp.request_context import MCPRequestContext

    served: Final = [Tool(name=name, description="Add two integers", inputSchema={"type": "object"}) for name in served_map]
    execute: Final = AsyncMock(return_value=list(executed))
    backend: Final = AsyncMock(side_effect=[*turns, END_TURN])

    with (
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth="auth")),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=AsyncMock(return_value=(served, served_map)),
        ),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "execute_tool_calls",
            new=execute,
        ),
        patch("litellm.anthropic_messages", new=backend),
    ):
        result: Final = await mcp_handler.anthropic_messages_with_mcp(
            max_tokens=100,
            messages=list(messages),
            model="claude-haiku-5-5",
            tools=tools,
            stream=stream,
        )
    return result, execute, backend


@pytest.mark.asyncio
@pytest.mark.parametrize("served_map", [{"add": "math"}, {}], ids=["gateway-serves-add", "gateway-serves-nothing"])
async def test_anthropic_messages_with_mcp_hands_a_client_tool_use_back_untouched(
    served_map: dict[str, str],  # mutable-ok: mirrors process_mcp_tools_without_openai_transform's return
) -> None:
    turn: Final = {"stop_reason": "tool_use", "content": [CLIENT_READ_CALL]}

    result, execute, backend = await _run_gateway_turn([MCP_REFERENCE, READ_TOOL], served_map, turn)

    assert not execute.called, "A tool the client declared has no MCP server, so the gateway must not run it"
    assert backend.await_count == 1
    assert result == turn


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_runs_its_own_call_in_a_mixed_turn_and_shows_it_to_the_client() -> None:
    text: Final = {"type": "text", "text": "Adding and reading."}
    turn: Final = {"stop_reason": "tool_use", "content": [text, CLIENT_READ_CALL, GATEWAY_ADD_CALL]}

    result, execute, backend = await _run_gateway_turn([MCP_REFERENCE, READ_TOOL], {"add": "math"}, turn)

    assert [call["name"] for call in execute.call_args.kwargs["tool_calls"]] == ["add"]
    assert backend.await_count == 1, "The turn still waits on the client's Read, so the model is not called again"
    assert result["content"] == [text, CLIENT_READ_CALL, SURFACED_ADD_CALL, SURFACED_ADD_RESULT]
    assert result["stop_reason"] == "tool_use"


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_shows_the_client_a_failed_call_it_ran_as_an_error() -> None:
    turn: Final = {"stop_reason": "tool_use", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL]}

    result, _, _ = await _run_gateway_turn(
        [MCP_REFERENCE, READ_TOOL], {"add": "math"}, turn, executed=(ADD_FAILED,)
    )

    assert result["content"][-1] == {
        **SURFACED_ADD_RESULT,
        "is_error": True,
        "content": [{"type": "text", "text": "Tool call failed: overflow"}],
    }


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_shows_the_client_the_calls_it_ran_before_handing_a_turn_back() -> None:
    gateway_turn: Final = {"stop_reason": "tool_use", "content": [GATEWAY_ADD_CALL]}
    client_turn: Final = {"stop_reason": "tool_use", "content": [CLIENT_READ_CALL]}

    result, execute, backend = await _run_gateway_turn(
        [MCP_REFERENCE, READ_TOOL], {"add": "math"}, gateway_turn, client_turn
    )

    assert execute.await_count == 1
    assert backend.await_count == 2
    assert result["content"] == [
        SURFACED_ADD_CALL_FROM_AN_EARLIER_ROUND,
        SURFACED_ADD_RESULT_FROM_AN_EARLIER_ROUND,
        CLIENT_READ_CALL,
    ]


async def _history_the_model_gets(
    tools: list[dict[str, object]],  # mutable-ok: mirrors the request body's tools list
    history: tuple[dict[str, object], ...],
) -> object:
    from mcp.types import Tool

    from litellm.responses.mcp.request_context import MCPRequestContext

    served: Final = [Tool(name="add", description="Add two integers", inputSchema={"type": "object"})]
    with (
        recording_service() as upstream,
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth="auth")),
        patch.object(
            import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            new=AsyncMock(return_value=(served, {"add": "math"})),
        ),
    ):
        upstream.enqueue(ResponseSpec(body=END_TURN_MESSAGE))
        await litellm.anthropic.messages.acreate(
            max_tokens=100,
            messages=list(history),
            model="anthropic/claude-haiku-5-5",
            api_base=upstream.base_url,
            api_key="test-api-key",
            tools=tools,
        )
    sent: Final = upstream.requests[-1].body
    assert isinstance(sent, dict)
    return sent["messages"]


def _result_for_the_model(tool_use_id: str, text: str) -> dict[str, object]:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": [{"type": "text", "text": text}], "is_error": False}


def _as_returned(content: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    return list(content)


def _with_its_result(
    block: dict[str, object], results: dict[object, dict[str, object]]
) -> tuple[dict[str, object], ...]:
    return (block, results[block["id"]]) if block["type"] == "mcp_tool_use" else (block,)


def _as_claude_code_stores_it(content: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    results: Final = {block["tool_use_id"]: block for block in content if block["type"] == "mcp_tool_result"}
    return list(
        chain.from_iterable(
            _with_its_result(block, results) for block in content if block["type"] != "mcp_tool_result"
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [[MCP_REFERENCE, READ_TOOL], [READ_TOOL]],
    ids=["model-with-the-mcp-server", "model-without-the-mcp-server"],
)
@pytest.mark.parametrize(
    "stored", [_as_returned, _as_claude_code_stores_it], ids=["kept-as-returned", "reordered-by-claude-code"]
)
@pytest.mark.parametrize(
    ("turns", "executed", "turns_the_model_gets"),
    [
        pytest.param(
            (
                {"stop_reason": "tool_use", "content": [GATEWAY_ADD_CALL]},
                {"stop_reason": "tool_use", "content": [CLIENT_READ_CALL]},
            ),
            (ADD_RAN,),
            (
                {"role": "assistant", "content": [GATEWAY_ADD_CALL]},
                {"role": "user", "content": [_result_for_the_model("toolu_add", "5")]},
                {"role": "assistant", "content": [CLIENT_READ_CALL]},
                {"role": "user", "content": [CLIENT_READ_RESULT]},
            ),
            id="call-from-an-earlier-round",
        ),
        pytest.param(
            (
                {"stop_reason": "tool_use", "content": [GATEWAY_ADD_CALL, GATEWAY_ADD_MORE_CALL]},
                {"stop_reason": "tool_use", "content": [CLIENT_READ_CALL]},
            ),
            (ADD_RAN, ADD_MORE_RAN),
            (
                {"role": "assistant", "content": [GATEWAY_ADD_CALL, GATEWAY_ADD_MORE_CALL]},
                {
                    "role": "user",
                    "content": [_result_for_the_model("toolu_add", "5"), _result_for_the_model("toolu_add_more", "9")],
                },
                {"role": "assistant", "content": [CLIENT_READ_CALL]},
                {"role": "user", "content": [CLIENT_READ_RESULT]},
            ),
            id="calls-made-together-in-an-earlier-round",
        ),
        pytest.param(
            ({"stop_reason": "tool_use", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL]},),
            (ADD_RAN,),
            (
                {"role": "assistant", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL]},
                {"role": "user", "content": [_result_for_the_model("toolu_add", "5"), CLIENT_READ_RESULT]},
            ),
            id="call-made-beside-the-clients-call",
        ),
        pytest.param(
            ({"stop_reason": "tool_use", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL, GATEWAY_ADD_MORE_CALL]},),
            (ADD_RAN, ADD_MORE_RAN),
            (
                {"role": "assistant", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL, GATEWAY_ADD_MORE_CALL]},
                {
                    "role": "user",
                    "content": [
                        _result_for_the_model("toolu_add", "5"),
                        _result_for_the_model("toolu_add_more", "9"),
                        CLIENT_READ_RESULT,
                    ],
                },
            ),
            id="calls-made-together-beside-the-clients-call",
        ),
        pytest.param(
            ({"stop_reason": "tool_use", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL]},),
            (ADD_FAILED,),
            (
                {"role": "assistant", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL]},
                {
                    "role": "user",
                    "content": [
                        {
                            **_result_for_the_model("toolu_add", "Tool call failed: overflow"),
                            "is_error": True,
                        },
                        CLIENT_READ_RESULT,
                    ],
                },
            ),
            id="failed-call-beside-the-clients-call",
        ),
    ],
)
async def test_a_replayed_turn_gives_the_model_back_every_call_the_gateway_ran_as_the_model_made_it(
    turns: tuple[dict[str, object], ...],
    executed: tuple[dict[str, object], ...],
    turns_the_model_gets: tuple[dict[str, object], ...],
    stored: Callable[[Sequence[dict[str, object]]], list[dict[str, object]]],
    tools: list[dict[str, object]],  # mutable-ok: mirrors the request body's tools list
) -> None:
    prompt: Final = {"role": "user", "content": "add 2 and 3, then read /etc/hostname"}
    first, _, _ = await _run_gateway_turn(
        [MCP_REFERENCE, READ_TOOL], {"add": "math"}, *turns, messages=(prompt,), executed=executed
    )
    replayed: Final = (
        prompt,
        {"role": "assistant", "content": stored(first["content"])},
        {"role": "user", "content": [CLIENT_READ_RESULT]},
    )

    assert await _history_the_model_gets(tools, replayed) == [prompt, *turns_the_model_gets]


@pytest.mark.asyncio
async def test_a_replayed_turn_leaves_mcp_blocks_the_gateway_did_not_run_untouched() -> None:
    connector_call: Final = {**SURFACED_ADD_CALL, "id": "mcptoolu_add"}
    connector_result: Final = {**SURFACED_ADD_RESULT, "tool_use_id": "mcptoolu_add"}
    history: Final = (
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [connector_call, connector_result, CLIENT_READ_CALL]},
        {"role": "user", "content": [CLIENT_READ_RESULT]},
    )

    assert await _history_the_model_gets([MCP_REFERENCE, READ_TOOL], history) == list(history)


def _mixed_turn_with_surfaced_add_id(surfaced_id: str) -> tuple[dict[str, object], ...]:
    return (
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {**SURFACED_ADD_CALL, "id": surfaced_id},
                {**SURFACED_ADD_RESULT, "tool_use_id": surfaced_id},
                CLIENT_READ_CALL,
            ],
        },
        {"role": "user", "content": [CLIENT_READ_RESULT]},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("round_digits", [str(2**64), "9" * 5000])
async def test_a_round_too_big_for_u64_replays_as_round_zero_like_the_rust_path(round_digits: str) -> None:
    tagged: Final = f"{round_digits}_toolu_add"

    sent: Final = await _history_the_model_gets(
        [MCP_REFERENCE, READ_TOOL], _mixed_turn_with_surfaced_add_id(f"litellm_mcp_{tagged}")
    )

    assert isinstance(sent, list)
    assert sent[1:] == [
        {"role": "assistant", "content": [{**GATEWAY_ADD_CALL, "id": tagged}, CLIENT_READ_CALL]},
        {"role": "user", "content": [_result_for_the_model(tagged, "5"), CLIENT_READ_RESULT]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("round_", ["0", "1"])
async def test_a_zero_padded_round_replays_like_the_round_it_names(round_: str) -> None:
    padded: Final = await _history_the_model_gets(
        [MCP_REFERENCE, READ_TOOL], _mixed_turn_with_surfaced_add_id(f"litellm_mcp_{'0' * 5000}{round_}_toolu_add")
    )
    plain: Final = await _history_the_model_gets(
        [MCP_REFERENCE, READ_TOOL], _mixed_turn_with_surfaced_add_id(f"litellm_mcp_{round_}_toolu_add")
    )

    assert padded == plain


@pytest.mark.asyncio
async def test_a_replayed_turn_keeps_the_clients_cache_breakpoints_on_the_gateway_call() -> None:
    breakpoint: Final = {"type": "ephemeral"}
    history: Final = (
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {**SURFACED_ADD_CALL, "cache_control": breakpoint},
                {**SURFACED_ADD_RESULT, "cache_control": breakpoint},
                CLIENT_READ_CALL,
            ],
        },
        {"role": "user", "content": [CLIENT_READ_RESULT]},
    )

    sent: Final = await _history_the_model_gets([MCP_REFERENCE, READ_TOOL], history)

    assert isinstance(sent, list)
    assert sent[1:] == [
        {"role": "assistant", "content": [{**GATEWAY_ADD_CALL, "cache_control": breakpoint}, CLIENT_READ_CALL]},
        {
            "role": "user",
            "content": [{**_result_for_the_model("toolu_add", "5"), "cache_control": breakpoint}, CLIENT_READ_RESULT],
        },
    ]


@pytest.mark.asyncio
async def test_a_replayed_turn_drops_a_gateway_call_that_lost_its_result() -> None:
    history: Final = (
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [SURFACED_ADD_CALL, CLIENT_READ_CALL]},
        {"role": "user", "content": [CLIENT_READ_RESULT]},
    )

    sent: Final = await _history_the_model_gets([MCP_REFERENCE, READ_TOOL], history)

    assert isinstance(sent, list)
    assert sent[1] == {"role": "assistant", "content": [CLIENT_READ_CALL]}


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_streams_each_call_it_ran_whole_in_its_content_block_start() -> None:
    import json

    turn: Final = {"stop_reason": "tool_use", "content": [CLIENT_READ_CALL, GATEWAY_ADD_CALL]}

    result, _, _ = await _run_gateway_turn([MCP_REFERENCE, READ_TOOL], {"add": "math"}, turn, stream=True)

    events: Final = [json.loads(chunk.decode().split("data: ", 1)[1]) async for chunk in result]
    starts: Final = {event["index"]: event["content_block"] for event in events if event["type"] == "content_block_start"}
    deltas: Final = {event["index"] for event in events if event["type"] == "content_block_delta"}
    assert list(starts.values()) == [{**CLIENT_READ_CALL, "input": {}}, SURFACED_ADD_CALL, SURFACED_ADD_RESULT]
    assert deltas == {0}, "Claude Code rejects the stream when an mcp_tool_use input arrives as a delta"


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_leaves_a_tool_the_client_also_declares_to_the_client() -> None:
    client_add: Final = {"name": "add", "description": "The client's own add", "input_schema": {"type": "object"}}
    turn: Final = {"stop_reason": "tool_use", "content": [GATEWAY_ADD_CALL]}

    result, execute, backend = await _run_gateway_turn([MCP_REFERENCE, client_add], {"add": "math"}, turn)

    assert not execute.called, "An MCP tool must never take over a call to a tool of the same name the client declared"
    assert backend.await_count == 1
    assert result == turn


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_still_runs_a_turn_of_only_its_own_tools() -> None:
    turn: Final = {"stop_reason": "tool_use", "content": [GATEWAY_ADD_CALL]}

    result, execute, backend = await _run_gateway_turn([MCP_REFERENCE, READ_TOOL], {"add": "math"}, turn)

    assert [call["name"] for call in execute.call_args.kwargs["tool_calls"]] == ["add"]
    assert backend.await_count == 2
    assert result["content"] == [{"type": "text", "text": "5"}]
