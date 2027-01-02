"""
Integration tests for WebSearch interception with chat completions API.

Tests the end-to-end flow of websearch_interception callback with
litellm.acompletion() for transparent server-side web search execution.
"""

import asyncio
import base64
import binascii
import datetime
import json
import struct
import threading
from collections.abc import AsyncIterator, Mapping
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception.handler import (
    WebSearchInterceptionLogger,
)
from litellm.integrations.websearch_interception.tools import get_litellm_web_search_tool_openai
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.tool_permission import ToolPermissionGuardrail
from litellm.router_api import RouterSettings
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import CallTypes, LlmProviders, ModelResponse

from .conftest import FINAL_ANSWER, OPENAI_CHAT_URL, offered_tool_names, request_bodies


@pytest.fixture
def mock_search_response():
    """Mock search response from litellm.asearch()"""
    mock_response = MagicMock()
    mock_response.results = [
        MagicMock(
            title="Weather in San Francisco",
            url="https://weather.com/sf",
            snippet="Current weather: 65°F, partly cloudy",
        )
    ]
    return mock_response


@pytest.fixture
def websearch_logger():
    """Create a WebSearchInterceptionLogger instance"""
    return WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI, LlmProviders.MINIMAX])


@pytest.mark.asyncio
async def test_websearch_chat_completion_hook_detection():
    """Test that websearch hook correctly detects tool calls in response."""
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
    )

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    # Mock response with litellm_web_search tool call
    mock_response = ModelResponse(
        id="test-123",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_123",
                            type="function",
                            function=Function(
                                name="litellm_web_search",
                                arguments='{"query": "weather in SF"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    # Test should_run_chat_completion_agentic_loop
    should_run, tools_dict = await websearch_logger.async_should_run_chat_completion_agentic_loop(
        response=mock_response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "litellm_web_search"},
            }
        ],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    # Verify hook detected the tool call
    assert should_run is True
    assert "tool_calls" in tools_dict
    assert len(tools_dict["tool_calls"]) == 1
    assert tools_dict["tool_calls"][0]["name"] == "litellm_web_search"
    assert tools_dict["response_format"] == "openai"


@pytest.mark.asyncio
async def test_websearch_not_triggered_without_tool():
    """Test that websearch hook is NOT triggered when no web search tool in request."""
    from litellm.types.utils import Choices, Message

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    mock_response = ModelResponse(
        id="test-123",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    role="assistant",
                    content="Here's the answer",
                    tool_calls=None,
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    # Test without web search tool
    should_run, tools_dict = await websearch_logger.async_should_run_chat_completion_agentic_loop(
        response=mock_response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "some_other_tool"},
            }
        ],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    # Verify hook did NOT trigger
    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_websearch_not_triggered_for_disabled_provider():
    """Test that websearch hook is NOT triggered for providers not in enabled_providers."""
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
    )

    # Only enable bedrock
    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.BEDROCK])

    mock_response = ModelResponse(
        id="test-123",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_123",
                            type="function",
                            function=Function(
                                name="litellm_web_search",
                                arguments='{"query": "test"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    # Test with OpenAI provider (not enabled)
    should_run, tools_dict = await websearch_logger.async_should_run_chat_completion_agentic_loop(
        response=mock_response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "test"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "litellm_web_search"},
            }
        ],
        stream=False,
        custom_llm_provider="openai",  # Not in enabled_providers
        kwargs={},
    )

    # Verify hook did NOT trigger
    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_websearch_json_serialization_fix():
    """Test that tool call arguments are properly JSON serialized.

    Regression test for the bug where arguments were converted to Python
    string representation instead of proper JSON, causing providers like
    MiniMax to reject requests with 'invalid function arguments json string'.
    """
    from litellm.integrations.websearch_interception.transformation import (
        WebSearchTransformation,
    )

    # Mock tool calls with dict input
    tool_calls = [
        {
            "id": "call_123",
            "name": "litellm_web_search",
            "input": {"query": "weather in SF"},  # Dict input
        }
    ]

    search_results = ["Weather: 65°F, partly cloudy"]

    # Transform to OpenAI format
    assistant_message, tool_messages = WebSearchTransformation.transform_response(
        tool_calls=tool_calls,
        search_results=search_results,
        response_format="openai",
    )

    # Verify arguments are properly JSON serialized
    import json

    arguments_str = assistant_message["tool_calls"][0]["function"]["arguments"]

    # Should be valid JSON
    parsed_args = json.loads(arguments_str)
    assert parsed_args == {"query": "weather in SF"}

    # Should NOT be Python string representation like "{'query': 'weather in SF'}"
    assert arguments_str == '{"query": "weather in SF"}'
    assert arguments_str != "{'query': 'weather in SF'}"


@pytest.mark.asyncio
async def test_maybe_run_chat_completion_agentic_loop_calls_chat_completion_hook():
    """Regression test: maybe_run_chat_completion_agentic_loop must call
    async_should_run_chat_completion_agentic_loop, not async_should_run_agentic_loop.

    Before the fix, the function used the wrong gate check and wrong hook,
    causing WebSearchInterceptionLogger to never intercept chat completion requests
    even when the LLM returned a litellm_web_search tool call.
    """
    from litellm.litellm_core_utils.chat_completion_agentic_loop import (
        maybe_run_chat_completion_agentic_loop,
    )
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
    )

    mock_response = ModelResponse(
        id="test-regression-123",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_abc",
                            type="function",
                            function=Function(
                                name="litellm_web_search",
                                arguments='{"query": "latest news"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    sentinel = ModelResponse(
        id="sentinel-final",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(role="assistant", content="Here is the news."),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    chat_completion_hook_called = False

    async def fake_should_run_chat_completion(response, model, messages, tools, stream, custom_llm_provider, kwargs):
        nonlocal chat_completion_hook_called
        chat_completion_hook_called = True
        return True, {
            "tool_calls": [{"id": "call_abc", "name": "litellm_web_search", "input": {"query": "latest news"}}],
            "tool_type": "websearch",
            "provider": "openai",
            "response_format": "openai",
        }

    async def fake_build_plan(tools, model, messages, response, optional_params, logging_obj, stream, kwargs):
        from litellm.types.integrations.custom_logger import AgenticLoopPlan

        return AgenticLoopPlan(run_agentic_loop=False, response_override=sentinel)

    websearch_logger.async_should_run_chat_completion_agentic_loop = fake_should_run_chat_completion
    websearch_logger.async_build_chat_completion_agentic_loop_plan = fake_build_plan

    import litellm as _litellm

    original_callbacks = _litellm.callbacks[:]
    _litellm.callbacks = [websearch_logger]

    mock_logging_obj = MagicMock()
    mock_logging_obj.dynamic_success_callbacks = None

    try:
        result = await maybe_run_chat_completion_agentic_loop(
            response=mock_response,
            model="gpt-4o",
            messages=[{"role": "user", "content": "Latest news?"}],
            optional_params={
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "litellm_web_search"},
                    }
                ]
            },
            kwargs={},
            logging_obj=mock_logging_obj,
            custom_llm_provider="openai",
            stream=False,
        )
    finally:
        _litellm.callbacks = original_callbacks

    assert chat_completion_hook_called, (
        "async_should_run_chat_completion_agentic_loop was never called; "
        "maybe_run_chat_completion_agentic_loop used the wrong hook"
    )
    assert result is sentinel, "Expected agentic loop to return sentinel final response"


@pytest.mark.asyncio
async def test_execute_chat_completion_agentic_loop_strips_tool_choice():
    """Regression: _execute_chat_completion_agentic_loop must not forward tool_choice
    from the original request into the follow-up synthesis call.

    When the original request forces tool_choice to litellm_web_search, merging
    optional_params into the follow-up params without explicit removal causes the
    model to call the search tool again instead of synthesizing an answer.
    """

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    captured_kwargs: dict = {}

    async def fake_acompletion(**kwargs):
        captured_kwargs.update(kwargs)
        return ModelResponse(id="followup", model="gpt-4o", object="chat.completion")

    async def fake_search(query):
        return ("Bitcoin price is $60,000", None)

    with patch.object(websearch_logger, "_execute_search", side_effect=fake_search):
        with patch("litellm.acompletion", side_effect=fake_acompletion):
            await websearch_logger._execute_chat_completion_agentic_loop(
                model="gpt-4o",
                messages=[{"role": "user", "content": "What is Bitcoin price?"}],
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "litellm_web_search",
                        "input": {"query": "bitcoin price"},
                    }
                ],
                optional_params={
                    "tools": [{"type": "function", "function": {"name": "litellm_web_search"}}],
                    "tool_choice": {"type": "function", "function": {"name": "litellm_web_search"}},
                    "max_tokens": 512,
                },
                logging_obj=MagicMock(),
                stream=False,
                kwargs={},
            )

    assert "tool_choice" not in captured_kwargs, (
        "tool_choice must not appear in follow-up acompletion kwargs; "
        "it would force the model to call the search tool again instead of synthesizing"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "required"])
async def test_execute_chat_completion_agentic_loop_keeps_an_allowed_tools_choice_without_forcing_another_call(
    mode: str,
    perplexity_search: respx.Route,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    litellm.in_memory_llm_clients_cache.flush_cache()
    followup: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        json={
            "id": "followup",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
        }
    )
    tool_choice: Final = {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": mode,
            "tools": [{"type": "function", "function": {"name": "litellm_web_search"}}],
        },
    }

    await WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])._execute_chat_completion_agentic_loop(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What is Bitcoin price?"}],
        tool_calls=[{"id": "call_1", "name": "litellm_web_search", "input": {"query": "bitcoin price"}}],
        optional_params={
            "tools": [
                {"type": "function", "function": {"name": "litellm_web_search"}},
                {"type": "function", "function": {"name": "get_time"}},
            ],
            "tool_choice": tool_choice,
        },
        logging_obj=MagicMock(),
        stream=False,
        kwargs={},
    )

    assert perplexity_search.call_count == 1
    assert json.loads(followup.calls.last.request.content)["tool_choice"] == {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "litellm_web_search"}}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "followup_tool_choice"),
    [
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "function", "function": {"name": "get_time"}}],
                },
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "get_time"}}]},
            },
        ),
        ({"type": "function", "function": {"name": "litellm_web_search"}}, None),
        ("required", None),
    ],
)
async def test_chat_followup_plan_keeps_only_an_allowed_tools_choice(
    tool_choice: object, followup_tool_choice: object, perplexity_search: respx.Route
) -> None:
    plan: Final = await WebSearchInterceptionLogger().async_build_chat_completion_agentic_loop_plan(
        tools={
            "tool_calls": [{"id": "call_abc", "name": "litellm_web_search", "input": {"query": "latest ai news"}}],
            "tool_type": "websearch",
            "provider": "openai",
            "response_format": "openai",
        },
        model="gpt-4o",
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        response=MagicMock(),
        optional_params={"tool_choice": tool_choice, "max_tokens": 512},
        logging_obj=None,
        stream=False,
        kwargs={"custom_llm_provider": "openai"},
    )

    assert plan.request_patch is not None
    assert plan.request_patch.optional_params.get("tool_choice") == followup_tool_choice


if __name__ == "__main__":
    # Run with: pytest test_websearch_chat_completion.py -v -s
    pytest.main([__file__, "-v", "-s"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_model,handler_model,custom_llm_provider",
    [
        ("openrouter/openrouter/free", "openrouter/free", "openrouter"),
        ("bedrock/converse_like/my-endpoint-model", "my-endpoint-model", "bedrock"),
    ],
)
async def test_chat_followup_reuses_the_model_the_caller_requested(
    requested_model: str, handler_model: str, custom_llm_provider: str, perplexity_search: respx.Route
) -> None:
    """The provider handler sees the model after its routing prefixes are stripped, which
    re-qualifying with the provider alone cannot restore."""
    logging_obj: Final = Logging(
        model=requested_model,
        messages=[],
        stream=False,
        call_type=CallTypes.completion.value,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-chat-followup",
        function_id="fn-chat-followup",
    )
    litellm.completion(
        model=requested_model,
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        mock_response="searching",
        litellm_logging_obj=logging_obj,
    )
    logger: Final = WebSearchInterceptionLogger()

    plan: Final = await logger.async_build_chat_completion_agentic_loop_plan(
        tools={
            "tool_calls": [{"id": "call_abc", "name": "litellm_web_search", "input": {"query": "latest ai news"}}],
            "tool_type": "websearch",
            "provider": custom_llm_provider,
            "response_format": "openai",
        },
        model=handler_model,
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        response=MagicMock(),
        optional_params={},
        logging_obj=logging_obj,
        stream=False,
        kwargs={"custom_llm_provider": custom_llm_provider},
    )

    assert plan.request_patch is not None
    assert plan.request_patch.model == requested_model
    assert perplexity_search.call_count == 1


WEATHER_FUNCTION_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
SEARCH_TOOL_NAME = "litellm_web_search"
NEWS_QUESTION = [{"role": "user", "content": "What's the latest AI news?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("feature_max_loops", "deployment_max_loops", "searches"),
    [(None, 4, 4), (4, None, 3), (1, None, 3)],
    ids=["deployment cap above the default", "feature cap above the default", "feature cap below the default"],
)
async def test_anthropic_chat_turn_stops_at_the_deployment_cap_with_the_model_answer(
    feature_max_loops: int | None,
    deployment_max_loops: int | None,
    searches: int,
    monkeypatch: pytest.MonkeyPatch,
    anthropic_model: respx.Route,
    perplexity_search: respx.Route,
):
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [WebSearchInterceptionLogger(enabled_providers=["anthropic"], max_agentic_loops=feature_max_loops)],
    )

    response = await litellm.acompletion(
        model="anthropic/claude-sonnet-5-5",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai(), WEATHER_FUNCTION_TOOL],
        max_agentic_loops=deployment_max_loops,
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert not response.choices[0].message.tool_calls
    assert [offered_tool_names(body) for body in request_bodies(anthropic_model)] == [
        *[[SEARCH_TOOL_NAME, "get_weather"]] * (searches + 1),
        ["get_weather"],
    ]
    assert perplexity_search.call_count == searches


@pytest.mark.asyncio
async def test_anthropic_chat_last_follow_up_blocks_tool_calls_when_search_was_the_only_tool(
    monkeypatch, anthropic_model, perplexity_search
):
    """Claude can call a tool it saw earlier in the history even when the request offers none, so the call is blocked."""
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["anthropic"])])

    response = await litellm.acompletion(
        max_agentic_loops=1,
        model="anthropic/claude-sonnet-5-5",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai()],
    )

    last_request = request_bodies(anthropic_model)[-1]
    assert response.choices[0].message.content == FINAL_ANSWER
    assert SEARCH_TOOL_NAME not in offered_tool_names(last_request)
    assert last_request["tool_choice"] == {"type": "none"}


@pytest.mark.asyncio
async def test_openai_chat_turn_at_the_cap_ends_with_the_model_answer(
    monkeypatch, openai_chat_model, perplexity_search
):
    """reasoning_effort none keeps the request on /v1/chat/completions, where the loop runs inside the OpenAI handler."""
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    response = await litellm.acompletion(
        max_agentic_loops=2,
        model="openai/gpt-5.6",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai(), WEATHER_FUNCTION_TOOL],
        reasoning_effort="none",
        api_key="test-openai-key-capped-chat",
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [offered_tool_names(body) for body in request_bodies(openai_chat_model)] == [
        *[[SEARCH_TOOL_NAME, "get_weather"]] * 3,
        ["get_weather"],
    ]
    assert perplexity_search.call_count == 2


@pytest.mark.asyncio
async def test_openai_chat_bridged_to_responses_at_the_cap_ends_with_the_model_answer(
    monkeypatch, openai_responses_model, perplexity_search
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    response = await litellm.acompletion(
        max_agentic_loops=2,
        model="openai/gpt-5.6",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai(), WEATHER_FUNCTION_TOOL],
        api_key="test-openai-key-bridged-chat",
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [offered_tool_names(body) for body in request_bodies(openai_responses_model)] == [
        *[[SEARCH_TOOL_NAME, "get_weather"]] * 3,
        ["get_weather"],
    ]
    assert perplexity_search.call_count == 2


@pytest.mark.asyncio
async def test_openai_chat_last_follow_up_sends_no_tools_when_search_was_the_only_one(
    monkeypatch, openai_chat_model, perplexity_search
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    response = await litellm.acompletion(
        max_agentic_loops=1,
        model="openai/gpt-5.6",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai()],
        tool_choice="required",
        reasoning_effort="none",
        api_key="test-openai-key-search-only-chat",
    )

    last_request = request_bodies(openai_chat_model)[-1]
    assert response.choices[0].message.content == FINAL_ANSWER
    assert "tools" not in last_request
    assert "tool_choice" not in last_request
    assert len(request_bodies(openai_chat_model)) == 3


@pytest.mark.asyncio
async def test_a_search_call_without_a_query_runs_no_search_and_says_so(perplexity_search):
    plan = await WebSearchInterceptionLogger().async_build_chat_completion_agentic_loop_plan(
        tools={
            "tool_calls": [
                {"id": "call_with_query", "name": SEARCH_TOOL_NAME, "input": {"query": "latest ai news"}},
                {"id": "call_without_query", "name": SEARCH_TOOL_NAME, "input": {}},
            ],
            "response_format": "openai",
        },
        model="gpt-5.6",
        messages=NEWS_QUESTION,
        response=MagicMock(),
        optional_params={},
        logging_obj=None,
        stream=False,
        kwargs={"custom_llm_provider": "openai"},
    )

    assert plan.request_patch is not None
    tool_results = {
        message["tool_call_id"]: message["content"]
        for message in plan.request_patch.messages
        if message.get("role") == "tool"
    }
    assert tool_results["call_without_query"] == "No search query provided"
    assert "AI news" in tool_results["call_with_query"]
    assert perplexity_search.call_count == 1


_CONVERSE_CLAUDE: Final = "bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0"
_INVOKE_CLAUDE: Final = "bedrock/invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0"
_HOSTED_SEARCH: Final = {"type": "web_search"}


def _bedrock_replies(
    content_of_each_turn: tuple[tuple[str, Mapping[str, object]], ...], converse: bool
) -> list[httpx.Response]:
    def reply(stop_reason: str, block: Mapping[str, object]) -> httpx.Response:
        if converse:
            return httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": [block]}},
                    "stopReason": stop_reason,
                    "usage": {"inputTokens": 5, "outputTokens": 5, "totalTokens": 10},
                    "metrics": {"latencyMs": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [block],
                "stop_reason": stop_reason,
                "usage": {"input_tokens": 5, "output_tokens": 5},
            },
        )

    return [reply(stop_reason, block) for stop_reason, block in content_of_each_turn]


def _bedrock_event_frame(event_type: str, payload: Mapping[str, object]) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    body: Final = json.dumps(payload).encode()
    headers: Final = b"".join(
        header(name, value)
        for name, value in (
            (":event-type", event_type),
            (":content-type", "application/json"),
            (":message-type", "event"),
        )
    )
    prelude: Final = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    frame: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + body
    return frame + struct.pack(">I", binascii.crc32(frame))


def _streamed_turn(stop_reason: str, answer: str | None, converse: bool) -> tuple[bytes, ...]:
    query: Final = json.dumps({"query": "latest ai news"})
    if converse:
        start: Final = {"toolUse": {"toolUseId": "tool_1", "name": SEARCH_TOOL_NAME}} if answer is None else {}
        delta: Final = {"toolUse": {"input": query}} if answer is None else {"text": answer}
        return tuple(
            _bedrock_event_frame(event_type, payload)
            for event_type, payload in (
                ("messageStart", {"role": "assistant"}),
                ("contentBlockStart", {"contentBlockIndex": 0, "start": start}),
                ("contentBlockDelta", {"contentBlockIndex": 0, "delta": delta}),
                ("contentBlockStop", {"contentBlockIndex": 0}),
                ("messageStop", {"stopReason": stop_reason}),
                (
                    "metadata",
                    {
                        "usage": {"inputTokens": 5, "outputTokens": 5, "totalTokens": 10},
                        "metrics": {"latencyMs": 1},
                    },
                ),
            )
        )
    block: Final = (
        {"type": "tool_use", "id": "tool_1", "name": SEARCH_TOOL_NAME, "input": {}}
        if answer is None
        else {"type": "text", "text": ""}
    )
    block_delta: Final = (
        {"type": "input_json_delta", "partial_json": query}
        if answer is None
        else {"type": "text_delta", "text": answer}
    )
    message: Final = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5", "content": []}
    return tuple(
        _bedrock_event_frame("chunk", {"bytes": base64.b64encode(json.dumps(event).encode()).decode()})
        for event in (
            {"type": "message_start", "message": {**message, "usage": {"input_tokens": 5, "output_tokens": 0}}},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": block_delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        )
    )


def _claude_streaming_on_bedrock(respx_mock: respx.MockRouter, model: str) -> respx.Route:
    converse: Final = "/converse/" in model
    return respx_mock.post(
        url__regex=r"^https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/.*"
        r"(/converse-stream|/invoke-with-response-stream)$"
    ).mock(
        side_effect=[
            httpx.Response(200, content=b"".join(_streamed_turn(stop_reason, answer, converse)))
            for stop_reason, answer in (("tool_use", None), ("end_turn", FINAL_ANSWER))
        ]
    )


def _claude_on_bedrock(respx_mock: respx.MockRouter, model: str, searches: bool = True) -> respx.Route:
    converse: Final = "/converse/" in model
    search_input: Final = {"name": SEARCH_TOOL_NAME, "input": {"query": "latest ai news"}}
    search: Final = (
        {"toolUse": {"toolUseId": "tool_1", **search_input}}
        if converse
        else {"type": "tool_use", "id": "tool_1", **search_input}
    )
    answer: Final = {"text": FINAL_ANSWER} if converse else {"type": "text", "text": FINAL_ANSWER}
    turns: Final = (("tool_use", search), ("end_turn", answer)) if searches else (("end_turn", answer),)
    return respx_mock.post(url__regex=r"^https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/").mock(
        side_effect=_bedrock_replies(turns, converse)
    )


def _bedrock_tools_and_choice(body: Mapping[str, object]) -> tuple[list[str], object]:
    if "toolConfig" in body:
        config = body["toolConfig"]
        choice = config.get("toolChoice") or {}
        return [tool["toolSpec"]["name"] for tool in config["tools"]], choice.get("tool", {}).get("name")
    return [tool.get("name") for tool in body.get("tools") or []], (body.get("tool_choice") or {}).get("name")


@pytest.fixture
def bedrock_search_interception(monkeypatch: pytest.MonkeyPatch, perplexity_search: respx.Route) -> respx.Route:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "unit-test")
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["bedrock"])])
    litellm.in_memory_llm_clients_cache.flush_cache()
    return perplexity_search


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_CONVERSE_CLAUDE, _INVOKE_CLAUDE], ids=["converse", "invoke"])
@pytest.mark.parametrize(
    ("search_ask", "offered", "forced"),
    [
        ({"web_search_options": {}}, [SEARCH_TOOL_NAME], None),
        ({"web_search_options": {}, "tools": [WEATHER_FUNCTION_TOOL]}, ["get_weather", SEARCH_TOOL_NAME], None),
        ({"web_search_options": {}, "tools": [_HOSTED_SEARCH]}, [SEARCH_TOOL_NAME], None),
        ({"web_search_options": {}, "tool_choice": _HOSTED_SEARCH}, [SEARCH_TOOL_NAME], SEARCH_TOOL_NAME),
        ({"tools": [_HOSTED_SEARCH], "tool_choice": _HOSTED_SEARCH}, [SEARCH_TOOL_NAME], SEARCH_TOOL_NAME),
        (
            {"tools": [{"type": "web_search_preview"}], "tool_choice": {"type": "web_search_preview"}},
            [SEARCH_TOOL_NAME],
            SEARCH_TOOL_NAME,
        ),
    ],
    ids=[
        "options",
        "options beside a client function",
        "options beside a hosted tool",
        "options with a forced search",
        "forced search",
        "forced search preview",
    ],
)
async def test_bedrock_claude_chat_runs_the_search_the_client_asked_for_and_forces_it_only_once(
    model: str,
    search_ask: dict[str, object],
    offered: list[str],
    forced: str | None,
    bedrock_search_interception: respx.Route,
    respx_mock: respx.MockRouter,
):
    claude: Final = _claude_on_bedrock(respx_mock, model)

    response: Final = await litellm.acompletion(
        model=model, messages=NEWS_QUESTION, aws_region_name="us-east-1", **search_ask
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [_bedrock_tools_and_choice(body) for body in request_bodies(claude)] == [(offered, forced), (offered, None)]
    assert bedrock_search_interception.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_CONVERSE_CLAUDE, _INVOKE_CLAUDE], ids=["converse", "invoke"])
@pytest.mark.parametrize("drops_globally", [False, True], ids=["drop_params on the request", "litellm.drop_params"])
async def test_bedrock_claude_chat_searches_for_web_search_options_with_drop_params_on(
    model: str,
    drops_globally: bool,
    monkeypatch: pytest.MonkeyPatch,
    bedrock_search_interception: respx.Route,
    respx_mock: respx.MockRouter,
):
    claude: Final = _claude_on_bedrock(respx_mock, model)
    monkeypatch.setattr(litellm, "drop_params", drops_globally)
    request_drop_params: Final = {} if drops_globally else {"drop_params": True}

    response: Final = await litellm.acompletion(
        model=model, messages=NEWS_QUESTION, aws_region_name="us-east-1", web_search_options={}, **request_drop_params
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [_bedrock_tools_and_choice(body) for body in request_bodies(claude)] == [([SEARCH_TOOL_NAME], None)] * 2
    assert bedrock_search_interception.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_CONVERSE_CLAUDE, _INVOKE_CLAUDE], ids=["converse", "invoke"])
@pytest.mark.parametrize("request_params", [{}, {"drop_params": True}], ids=["streamed", "streamed with drop_params"])
async def test_bedrock_claude_chat_streams_the_answer_to_the_search_web_search_options_asked_for(
    model: str,
    request_params: dict[str, object],
    bedrock_search_interception: respx.Route,
    respx_mock: respx.MockRouter,
):
    claude: Final = _claude_streaming_on_bedrock(respx_mock, model)

    stream: Final = await litellm.acompletion(
        model=model,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        stream=True,
        **request_params,
    )
    streamed_text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])

    assert streamed_text == FINAL_ANSWER
    assert [_bedrock_tools_and_choice(body) for body in request_bodies(claude)] == [([SEARCH_TOOL_NAME], None)] * 2
    assert bedrock_search_interception.call_count == 1


class _OutcomeRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[list[tuple[str, int, float]]] = []  # mutable-ok: collects logged chat calls

    def _record(self, kwargs: Mapping[str, object]) -> None:
        payload: Final = kwargs.get("standard_logging_object")
        if kwargs.get("call_type") == "acompletion" and isinstance(payload, Mapping):
            self.logged.append((payload["status"], payload["total_tokens"], payload["response_cost"]))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)


@pytest.fixture
def outcome_recorder(monkeypatch: pytest.MonkeyPatch, bedrock_search_interception: respx.Route) -> _OutcomeRecorder:
    recorder: Final = _OutcomeRecorder()
    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, recorder])
    return recorder


async def _settled(recorder: _OutcomeRecorder) -> list[tuple[str, int, float]]:
    for _ in range(100):
        await GLOBAL_LOGGING_WORKER.flush()
        if recorder.logged:
            break
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.1)
    return recorder.logged


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_CONVERSE_CLAUDE, _INVOKE_CLAUDE], ids=["converse", "invoke"])
@pytest.mark.parametrize("stream", [False, True], ids=["not streamed", "streamed"])
async def test_a_web_search_options_request_bills_the_call_that_asked_for_the_search_and_the_one_that_answered(
    model: str, stream: bool, outcome_recorder: _OutcomeRecorder, respx_mock: respx.MockRouter
):
    claude: Final = (_claude_streaming_on_bedrock if stream else _claude_on_bedrock)(respx_mock, model)
    response: Final = await litellm.acompletion(
        model=model,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        drop_params=True,
        stream=stream,
    )
    if stream:
        assert [chunk async for chunk in response]
    prices: Final = litellm.get_model_info(model)
    one_call: Final = 5 * prices["input_cost_per_token"] + 5 * prices["output_cost_per_token"]

    assert await _settled(outcome_recorder) == [("success", 20, pytest.approx(2 * one_call))]
    assert claude.call_count == 2


@pytest.mark.asyncio
async def test_a_streamed_web_search_options_request_bills_the_usage_the_provider_reports_when_the_caller_asks_for_none(
    outcome_recorder: _OutcomeRecorder, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["groq"]), outcome_recorder]
    )
    chunk: Final = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3.8-27b"}
    events: Final = (
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": FINAL_ANSWER}}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": {"prompt_tokens": 700, "completion_tokens": 50, "total_tokens": 750}},
    )
    provider: Final = respx_mock.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
        )
    )

    response: Final = await litellm.acompletion(
        model="groq/qwen/qwen3.8-27b",
        messages=NEWS_QUESTION,
        api_key="fake",
        web_search_options={},
        stream=True,
    )

    assert "".join([chunk.choices[0].delta.content or "" async for chunk in response]) == FINAL_ANSWER
    assert [(status, tokens) for status, tokens, _ in await _settled(outcome_recorder)] == [("success", 750)]
    body: Final = request_bodies(provider)[0]
    assert (body["stream"], body["stream_options"]) == (True, {"include_usage": True})


@pytest.mark.asyncio
async def test_a_provider_stream_that_goes_silent_during_a_search_request_times_out_and_logs_one_failure(
    outcome_recorder: _OutcomeRecorder, respx_mock: respx.MockRouter
):
    async def silent_after_the_first_words() -> AsyncIterator[bytes]:
        for frame in _streamed_turn("end_turn", FINAL_ANSWER, converse=True)[:3]:
            yield frame
        raise httpx.ReadTimeout("no bytes within the timeout")

    respx_mock.post(url__regex=r"^https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/").mock(
        return_value=httpx.Response(200, content=silent_after_the_first_words())
    )

    with pytest.raises(litellm.Timeout):
        await litellm.acompletion(
            model=_CONVERSE_CLAUDE,
            messages=NEWS_QUESTION,
            aws_region_name="us-east-1",
            web_search_options={},
            stream=True,
        )

    assert [status for status, _, _ in await _settled(outcome_recorder)] == ["failure"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [
        {"additional_drop_params": ["web_search_options"]},
        {"drop_params": True, "tool_choice": "none"},
        {"drop_params": True, "tools": [WEATHER_FUNCTION_TOOL], "tool_choice": "required"},
    ],
    ids=["named drop", "drop_params and no tools", "drop_params and a forced function"],
)
async def test_bedrock_claude_chat_does_not_add_a_search_to_a_request_that_drops_web_search_options(
    request_params: dict[str, object], bedrock_search_interception: respx.Route, respx_mock: respx.MockRouter
):
    claude: Final = _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE, searches=False)

    response: Final = await litellm.acompletion(
        model=_CONVERSE_CLAUDE,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        **request_params,
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert SEARCH_TOOL_NAME not in claude.calls.last.request.content.decode()
    assert (claude.call_count, bedrock_search_interception.call_count) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [
        {"tool_choice": "none"},
        {"tools": [WEATHER_FUNCTION_TOOL], "tool_choice": "required"},
        {
            "tools": [WEATHER_FUNCTION_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        },
    ],
    ids=["no tools", "any client function", "one client function"],
)
async def test_web_search_options_stay_refused_when_the_request_leaves_no_room_for_a_search(
    request_params: dict[str, object], bedrock_search_interception: respx.Route
):
    with pytest.raises(litellm.UnsupportedParamsError, match="web_search_options"):
        await litellm.acompletion(
            model=_CONVERSE_CLAUDE,
            messages=NEWS_QUESTION,
            aws_region_name="us-east-1",
            web_search_options={},
            **request_params,
        )

    assert bedrock_search_interception.call_count == 0


async def _web_search_options_request_after_tool_permission(
    rules: list[dict[str, str]], on_disallowed_action: Literal["block", "rewrite"]
) -> dict[str, object]:
    guardrail: Final = ToolPermissionGuardrail(
        guardrail_name="tools",
        rules=rules,
        default_action="deny",
        on_disallowed_action=on_disallowed_action,
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    return await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data={"model": _CONVERSE_CLAUDE, "messages": NEWS_QUESTION, "web_search_options": {}, "metadata": {}},
        call_type="acompletion",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("on_disallowed_action", ["block", "rewrite"])
@pytest.mark.parametrize(
    "rules",
    [
        [{"id": "no_search", "tool_type": "^web_search$", "decision": "deny"}],
        [{"id": "own_function", "tool_name": "^get_weather$", "decision": "allow"}],
    ],
    ids=["denied by rule", "denied by default"],
)
async def test_web_search_options_stay_refused_when_the_tool_permission_guardrail_denies_web_search(
    rules: list[dict[str, str]],
    on_disallowed_action: Literal["block", "rewrite"],
    bedrock_search_interception: respx.Route,
):
    request: Final = await _web_search_options_request_after_tool_permission(rules, on_disallowed_action)

    with pytest.raises(litellm.UnsupportedParamsError, match="web_search_options"):
        await litellm.acompletion(**request, aws_region_name="us-east-1")

    assert bedrock_search_interception.call_count == 0


@pytest.mark.asyncio
async def test_web_search_options_search_when_the_tool_permission_guardrail_allows_web_search(
    bedrock_search_interception: respx.Route, respx_mock: respx.MockRouter
):
    _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE)
    request: Final = await _web_search_options_request_after_tool_permission(
        [{"id": "search", "tool_type": "^web_search$", "decision": "allow"}], "block"
    )

    response: Final = await litellm.acompletion(**request, aws_region_name="us-east-1")

    assert response.choices[0].message.content == FINAL_ANSWER
    assert bedrock_search_interception.call_count == 1


@pytest.mark.asyncio
async def test_a_forced_search_is_refused_rather_than_dropped_when_the_model_takes_no_tool_choice(
    bedrock_search_interception: respx.Route,
):
    with pytest.raises(litellm.BadRequestError, match="web_search"):
        await litellm.acompletion(
            model="bedrock/converse/us.deepseek.r1-v1:0",
            messages=NEWS_QUESTION,
            aws_region_name="us-east-1",
            tools=[_HOSTED_SEARCH],
            tool_choice=_HOSTED_SEARCH,
            drop_params=True,
        )

    assert bedrock_search_interception.call_count == 0


_TOOLLESS_BEDROCK_MODELS: Final = ("bedrock/converse/us.deepseek.r1-v1:0", "bedrock/amazon.titan-text-express-v1")


@pytest.mark.asyncio
@pytest.mark.parametrize("model", _TOOLLESS_BEDROCK_MODELS)
async def test_a_streamed_web_search_options_request_stays_refused_on_a_model_that_cannot_call_the_search_tool(
    model: str, bedrock_search_interception: respx.Route
):
    with pytest.raises(litellm.UnsupportedParamsError, match="web_search_options"):
        await litellm.acompletion(
            model=model, messages=NEWS_QUESTION, aws_region_name="us-east-1", web_search_options={}, stream=True
        )

    assert bedrock_search_interception.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        *((model, "bedrock") for model in _TOOLLESS_BEDROCK_MODELS),
        ("bedrock/converse/mistral.mistral-7b-instruct-v0:2", "bedrock"),
        ("watsonx/ibm/granite-13b-chat-v2", "watsonx"),
    ],
)
async def test_a_model_that_cannot_call_tools_keeps_its_live_stream_when_drop_params_drops_web_search_options(
    model: str, custom_llm_provider: str
):
    converted: Final = await WebSearchInterceptionLogger(
        enabled_providers=[custom_llm_provider]
    ).async_pre_call_deployment_hook(
        {
            "model": model,
            "custom_llm_provider": custom_llm_provider,
            "messages": NEWS_QUESTION,
            "web_search_options": {},
            "stream": True,
            "drop_params": True,
        },
        CallTypes.acompletion,
    )

    assert converted is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [("crusoe/deepseek-ai/DeepSeek-V3-0324", "crusoe"), ("aihubmix/claude-haiku-4-5", "aihubmix")],
)
async def test_a_plain_web_search_options_request_still_searches_where_litellm_lists_no_params_for_the_model(
    model: str, custom_llm_provider: str
):
    converted: Final = await WebSearchInterceptionLogger(
        enabled_providers=[custom_llm_provider]
    ).async_pre_call_deployment_hook(
        {
            "model": model,
            "custom_llm_provider": custom_llm_provider,
            "messages": NEWS_QUESTION,
            "web_search_options": {},
        },
        CallTypes.acompletion,
    )

    assert converted is not None
    assert offered_tool_names(converted) == [SEARCH_TOOL_NAME]
    assert "web_search_options" not in converted


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/wso-test"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "searches"),
    [({"base_model": "us.anthropic.claude-sonnet-5-6"}, True), ({}, False)],
    ids=["base_model names a tool-calling model", "no base_model"],
)
async def test_a_streamed_drop_params_request_to_an_inference_profile_searches_only_when_its_base_model_calls_tools(
    model_info: dict[str, str], searches: bool
):
    converted: Final = await WebSearchInterceptionLogger(enabled_providers=["bedrock"]).async_pre_call_deployment_hook(
        {
            "model": f"bedrock/converse/{_PROFILE_ARN}",
            "custom_llm_provider": "bedrock",
            "messages": NEWS_QUESTION,
            "web_search_options": {},
            "stream": True,
            "drop_params": True,
            "model_info": model_info,
        },
        CallTypes.acompletion,
    )

    assert (converted is not None) is searches


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_by_default", [False, True], ids=["fallback allowed", "deny by default"])
async def test_drop_params_web_search_options_skip_the_search_when_the_unregistered_fallback_is_denied(
    deny_by_default: bool,
    monkeypatch: pytest.MonkeyPatch,
    perplexity_search: respx.Route,
    respx_mock: respx.MockRouter,
):
    from litellm.proxy import proxy_server

    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "unit-test")
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(search_tools=[])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "general_settings", {"search_tool_deny_by_default": deny_by_default})
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["bedrock"])])
    litellm.in_memory_llm_clients_cache.flush_cache()
    searches: Final = not deny_by_default
    claude: Final = _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE, searches=searches)

    response: Final = await litellm.acompletion(
        model=_CONVERSE_CLAUDE,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        drop_params=True,
        metadata={"user_api_key_auth": UserAPIKeyAuth(api_key="virtual-key-hash")},
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert (SEARCH_TOOL_NAME in claude.calls[0].request.content.decode()) is searches
    assert (claude.call_count, perplexity_search.call_count) == ((2, 1) if searches else (1, 0))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_search_tools", "searches"),
    [(["router-search"], True), (["another-search"], False)],
    ids=["key may search", "key may not search"],
)
async def test_drop_params_web_search_options_search_only_for_a_key_allowed_the_search_tool(
    key_search_tools: list[str],
    searches: bool,
    monkeypatch: pytest.MonkeyPatch,
    perplexity_search: respx.Route,
    respx_mock: respx.MockRouter,
):
    from litellm.proxy import proxy_server

    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "unit-test")
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[{"search_tool_name": "router-search", "litellm_params": {"search_provider": "perplexity"}}]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="router-search")],
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    claude: Final = _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE, searches=searches)
    key: Final = UserAPIKeyAuth(
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key-search", search_tools=key_search_tools
        )
    )

    response: Final = await litellm.acompletion(
        model=_CONVERSE_CLAUDE,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        drop_params=True,
        metadata={"user_api_key_auth": key},
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert (SEARCH_TOOL_NAME in claude.calls[0].request.content.decode()) is searches
    assert (claude.call_count, perplexity_search.call_count) == ((2, 1) if searches else (1, 0))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_format", "offered"),
    [
        ({"type": "json_object"}, []),
        ({"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}}, []),
        ({"type": "text"}, [SEARCH_TOOL_NAME]),
    ],
    ids=["json_object", "json_schema", "text"],
)
async def test_drop_params_web_search_options_add_no_search_to_a_groq_request_for_json(
    response_format: dict[str, object],
    offered: list[str],
    bedrock_search_interception: respx.Route,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["groq"])])
    provider: Final = respx_mock.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen3.8-27b",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": FINAL_ANSWER}, "finish_reason": "stop"}
                ],
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="groq/qwen/qwen3.8-27b",
        messages=NEWS_QUESTION,
        api_key="fake",
        web_search_options={},
        drop_params=True,
        response_format=response_format,
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [offered_tool_names(body) for body in request_bodies(provider)] == [offered]


@pytest.mark.asyncio
async def test_drop_params_web_search_options_answer_without_a_search_for_a_team_the_database_does_not_hold(
    monkeypatch: pytest.MonkeyPatch, bedrock_search_interception: respx.Route, respx_mock: respx.MockRouter
):
    from litellm.proxy import proxy_server

    async def team_not_found(**_: object) -> None:
        raise HTTPException(status_code=404, detail={"error": "Team doesn't exist in db. Team=team-in-our-idp"})

    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[{"search_tool_name": "router-search", "litellm_params": {"search_provider": "perplexity"}}]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", team_not_found)
    claude: Final = _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE, searches=False)

    response: Final = await litellm.acompletion(
        model=_CONVERSE_CLAUDE,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        drop_params=True,
        metadata={"user_api_key_auth": UserAPIKeyAuth(team_id="team-in-our-idp")},
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert SEARCH_TOOL_NAME not in claude.calls[0].request.content.decode()
    assert (claude.call_count, bedrock_search_interception.call_count) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["bedrock/claude_platform/claude-haiku-4-5", "bedrock/converse/us.amazon.nova-premier-v1:0"]
)
async def test_bedrock_routes_that_search_on_their_own_keep_web_search_options(model: str):
    converted: Final = await WebSearchInterceptionLogger(enabled_providers=["bedrock"]).async_pre_call_deployment_hook(
        {"model": model, "custom_llm_provider": "bedrock", "messages": NEWS_QUESTION, "web_search_options": {}},
        CallTypes.acompletion,
    )

    assert converted is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("perplexity/sonar", "aiml"),
        ("sonar", "aihubmix"),
        ("gpt-4o-search-preview", "aihubmix"),
        ("aihubmix/gemini-3-flash-preview-search", "aihubmix"),
        ("crusoe/moonshotai/Kimi-K2-Thinking", "crusoe"),
    ],
    ids=["unmapped on aiml", "unmapped sonar", "unmapped search preview", "mapped as searching", "mapped as toolless"],
)
async def test_a_provider_with_no_listed_params_keeps_web_search_options_for_its_own_search(model: str, provider: str):
    assert litellm.get_supported_openai_params(model=model, custom_llm_provider=provider) is None

    converted: Final = await WebSearchInterceptionLogger(enabled_providers=[provider]).async_pre_call_deployment_hook(
        {
            "model": model,
            "custom_llm_provider": provider,
            "messages": NEWS_QUESTION,
            "web_search_options": {"search_context_size": "low"},
        },
        CallTypes.acompletion,
    )

    assert converted is None


class _SuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.litellm_params_by_call_type: Final[dict[object, Mapping[str, object]]] = {}  # mutable-ok: collects logged calls
        self.completion_logged: Final = threading.Event()

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger signature
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        params: Final = kwargs.get("litellm_params")
        if isinstance(params, Mapping):
            self.litellm_params_by_call_type[kwargs.get("call_type")] = params
        if kwargs.get("call_type") == "acompletion":
            self.completion_logged.set()


@pytest.mark.asyncio
async def test_the_chat_follow_up_logs_under_its_own_record_id_beside_the_request(
    perplexity_search: respx.Route,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The follow-up logs as its own record, so it keeps the request's trace and identity but none of the log
    record ids or names the request was sent with, in either metadata bucket or in a Langfuse request header."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post(OPENAI_CHAT_URL).respond(
        json={
            "id": "followup",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": FINAL_ANSWER}, "finish_reason": "stop"}],
        }
    )
    recorder: Final = _SuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    await WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])._execute_chat_completion_agentic_loop(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What is Bitcoin price?"}],
        tool_calls=[{"id": "call_1", "name": "litellm_web_search", "input": {"query": "bitcoin price"}}],
        optional_params={"tools": [{"type": "function", "function": {"name": "litellm_web_search"}}]},
        logging_obj=None,
        stream=False,
        kwargs={
            "metadata": {
                "generation_id": "gen-1",
                "generation_name": "caller-generation",
                "trace_id": "trace-1",
                "user_api_key_team_id": "team-a",
            },
            "proxy_server_request": {
                "headers": {"langfuse_generation_id": "gen-header", "langfuse_trace_id": "trace-header"}
            },
        },
    )
    await GLOBAL_LOGGING_WORKER.flush()
    assert await asyncio.to_thread(recorder.completion_logged.wait, 30)

    assert perplexity_search.call_count == 1
    followup: Final = recorder.litellm_params_by_call_type["acompletion"]
    followup_metadata: Final = followup["metadata"]
    assert isinstance(followup_metadata, Mapping)
    assert {key: followup_metadata.get(key) for key in ("generation_id", "generation_name", "trace_id")} == {
        "generation_id": None,
        "generation_name": None,
        "trace_id": "trace-1",
    }
    assert followup["proxy_server_request"] == {"headers": {"langfuse_trace_id": "trace-header"}}
