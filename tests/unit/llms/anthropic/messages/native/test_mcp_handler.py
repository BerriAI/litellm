import json
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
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
from tests.unit.llms.anthropic.messages.conftest import (
    DROP_MISMATCHED_THINKING,
    THINKING_BINDING_BETA,
    ClaudeReply,
    ClaudeTurn,
    ClaudeUpstream,
    returning_a_bad_request,
)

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

    process = AsyncMock(return_value=([], {}))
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
            new=AsyncMock(return_value=([], {})),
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
            new=AsyncMock(return_value=([], {})),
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


_THINKING_HISTORY: Final = (
    {"role": "user", "content": "What does the wiki cover?"},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "The wiki tool lists it.", "signature": "signed-for-an-earlier-prefix"},
            {"type": "text", "text": "It covers the API."},
        ],
    },
    {"role": "user", "content": "And the SDK?"},
)


def _wiki_turn(request: Mapping[str, object]) -> ClaudeTurn:
    if "tool_result" in json.dumps(request["messages"]):
        return "end_turn", ({"type": "text", "text": "done"},)
    return "tool_use", ({"type": "tool_use", "id": "toolu_1", "name": "read_wiki_structure", "input": {}},)


async def _ask_the_wiki_through_mcp(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
    thinking: dict[str, object] | None,
    model: str = "anthropic/claude-fable-5-2",
) -> tuple[ClaudeUpstream, object]:
    from litellm.responses.mcp.request_context import MCPRequestContext

    upstream: Final = claude_binding_thinking(_wiki_turn)
    proxy_mcp_handler: Final = import_module("litellm.responses.mcp.litellm_proxy_mcp_handler").LiteLLM_Proxy_MCP_Handler
    with (
        patch.object(MCPRequestContext, "resolve", return_value=MCPRequestContext(user_api_key_auth="auth")),
        patch.object(proxy_mcp_handler, "process_mcp_tools_without_openai_transform", AsyncMock(return_value=([], {}))),
        patch.object(
            proxy_mcp_handler,
            "execute_tool_calls",
            AsyncMock(return_value=[{"tool_call_id": "toolu_1", "result": "ok", "name": "read_wiki_structure"}]),
        ),
    ):
        result: Final = await returning_a_bad_request(
            litellm.anthropic.messages.acreate(
                max_tokens=2048,
                messages=list(_THINKING_HISTORY),
                model=model,
                tools=[{**MCP_REFERENCE, "server_url": "litellm_proxy"}],
                thinking=thinking,
            )
        )
    return upstream, result


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_lets_the_provider_drop_thinking_bound_to_an_earlier_turn(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    upstream, result = await _ask_the_wiki_through_mcp(claude_binding_thinking, thinking={"type": "adaptive"})

    assert [request.body.get("thinking") for request in upstream.requests] == [
        {"type": "adaptive", "block_binding": DROP_MISMATCHED_THINKING}
    ] * 2
    assert all(THINKING_BINDING_BETA in request.beta for request in upstream.requests)
    assert isinstance(result, dict)
    assert result["content"] == [{"type": "text", "text": "done"}]


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_lets_a_model_thinking_by_default_drop_thinking_with_no_thinking_setting(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    upstream, result = await _ask_the_wiki_through_mcp(claude_binding_thinking, thinking=None)

    assert [request.body.get("thinking") for request in upstream.requests] == [
        {"type": "adaptive", "block_binding": DROP_MISMATCHED_THINKING}
    ] * 2
    assert all("signature" in json.dumps(request.body) for request in upstream.requests)
    assert isinstance(result, dict)
    assert result["content"] == [{"type": "text", "text": "done"}]


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_resends_a_turn_without_thinking_when_no_thinking_setting_can_carry_the_drop(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    upstream, result = await _ask_the_wiki_through_mcp(
        claude_binding_thinking, thinking=None, model="anthropic/claude-sonnet-4-6"
    )

    assert ["signature" in json.dumps(request.body) for request in upstream.requests] == [True, False, True, False]
    assert isinstance(result, dict)
    assert result["content"] == [{"type": "text", "text": "done"}]


@pytest.mark.asyncio
async def test_anthropic_messages_with_mcp_returns_a_binding_mismatch_when_the_caller_pinned_error(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    pinned: Final = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}

    upstream, result = await _ask_the_wiki_through_mcp(claude_binding_thinking, thinking=pinned)

    assert [request.body.get("thinking") for request in upstream.requests] == [pinned]
    assert isinstance(result, litellm.BadRequestError)
    assert "bound to a different conversation" in str(result)
