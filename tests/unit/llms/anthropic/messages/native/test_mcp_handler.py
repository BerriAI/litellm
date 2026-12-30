from collections.abc import Callable, Sequence
from importlib import import_module
from itertools import chain
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx2 as httpx
import openai
import pytest
import respx

import litellm
from litellm.llms.anthropic.messages.adapters.transformation import (
    LiteLLMAnthropicMessagesAdapter,
)
from litellm.llms.anthropic.messages.native.handler import (
    anthropic_messages_handler,
)
from litellm.llms.anthropic.messages.native.mcp_handler import (
    _build_tool_result_message,
    _extract_tool_use_blocks,
)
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
    execute = AsyncMock(
        return_value=[{"tool_call_id": "toolu_1", "result": "ok", "name": "read_wiki_structure"}]
    )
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
