"""
Integration tests for WebSearch interception with the Responses API.

Tests that the websearch_interception callback intercepts litellm_web_search
tool calls returned by /v1/responses, executes the search server-side, and
builds a Responses-format follow-up request.
"""

import asyncio
import datetime
import importlib
import json
import math
from collections.abc import AsyncIterable, Callable, Iterable
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from pydantic import BaseModel

import litellm

from litellm.integrations.websearch_interception.handler import (
    WebSearchInterceptionLogger,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception.tools import (
    get_litellm_web_search_tool_openai,
    get_litellm_web_search_tool_responses,
)
from litellm.types.integrations.custom_logger import (
    RESPONSES_AGENTIC_SURFACE,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import tool_calls_the_choice_excludes
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.utils import CallTypes, LlmProviders

from .conftest import (
    FINAL_ANSWER,
    OPENAI_RESPONSES_URL,
    _openai_responses_reply,
    _searching_model,
    offered_tool_names,
    request_bodies,
)


def _responses_output_with_web_search(call_id: str = "fc_1", query: str = "latest ai news"):
    return SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                name="litellm_web_search",
                call_id=call_id,
                arguments='{"query": "%s"}' % query,
            )
        ]
    )


@pytest.mark.asyncio
async def test_responses_hook_detects_function_call():
    """async_should_run_responses_agentic_loop detects a litellm_web_search function_call."""
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    should_run, tools_dict = await logger.async_should_run_responses_agentic_loop(
        response=_responses_output_with_web_search(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        tools=[{"type": "function", "name": "litellm_web_search"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is True
    assert tools_dict["response_format"] == "responses"
    assert len(tools_dict["tool_calls"]) == 1
    assert tools_dict["tool_calls"][0]["name"] == "litellm_web_search"
    assert tools_dict["tool_calls"][0]["call_id"] == "fc_1"
    assert tools_dict["tool_calls"][0]["input"] == {"query": "latest ai news"}


@pytest.mark.asyncio
async def test_responses_hook_not_triggered_without_tool():
    """No web search tool in the request -> hook must not run."""
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    should_run, tools_dict = await logger.async_should_run_responses_agentic_loop(
        response=_responses_output_with_web_search(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "name": "get_weather"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_responses_hook_not_triggered_for_disabled_provider():
    """Provider not in enabled_providers -> hook must not run."""
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.BEDROCK])

    should_run, tools_dict = await logger.async_should_run_responses_agentic_loop(
        response=_responses_output_with_web_search(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "name": "litellm_web_search"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_responses_hook_ignores_non_websearch_function_call():
    """A function_call for a different tool must not be intercepted."""
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])
    response = SimpleNamespace(
        output=[SimpleNamespace(type="function_call", name="get_weather", call_id="c1", arguments="{}")]
    )

    should_run, tools_dict = await logger.async_should_run_responses_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "name": "litellm_web_search"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_responses_hook_ignores_bare_web_search_function_call():
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])
    response = SimpleNamespace(
        output=[SimpleNamespace(type="function_call", name="web_search", call_id="c1", arguments="{}")]
    )

    should_run, tools_dict = await logger.async_should_run_responses_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "name": "litellm_web_search"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_surface_marker_routes_should_run_to_responses_branch():
    """async_should_run_agentic_loop must dispatch to the responses branch when the
    surface marker says responses.

    Without the marker the default anthropic branch runs and never detects the
    Responses-format function_call, so interception silently no-ops on /v1/responses.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    should_run, tools_dict = await logger.async_should_run_agentic_loop(
        response=_responses_output_with_web_search(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        tools=[{"type": "function", "name": "litellm_web_search"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={"_agentic_loop_api_surface": RESPONSES_AGENTIC_SURFACE},
    )

    assert should_run is True
    assert tools_dict["response_format"] == "responses"


@pytest.mark.asyncio
async def test_default_branch_does_not_detect_responses_output():
    """Regression guard: the default (anthropic) branch must not detect a
    Responses-format function_call, proving the responses branch is required.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    should_run, tools_dict = await logger.async_should_run_agentic_loop(
        response=_responses_output_with_web_search(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "name": "litellm_web_search"}],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False


@pytest.mark.asyncio
async def test_build_responses_plan_produces_responses_input():
    """async_build_responses_agentic_loop_plan builds a Responses-format follow-up:
    the user input followed by function_call + function_call_output items, with
    the web search tool preserved and tool_choice stripped.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    tools_dict = {
        "tool_calls": [
            {
                "id": "fc_1",
                "call_id": "fc_1",
                "type": "function_call",
                "name": "litellm_web_search",
                "arguments": '{"query": "latest ai news"}',
                "input": {"query": "latest ai news"},
            }
        ],
        "tool_type": "websearch",
        "provider": "openai",
        "response_format": "responses",
    }

    with patch.object(
        logger,
        "_execute_search",
        new=AsyncMock(return_value=("OpenAI shipped a new model", None)),
    ):
        plan = await logger.async_build_responses_agentic_loop_plan(
            tools=tools_dict,
            model="gpt-4o",
            messages=[{"role": "user", "content": "What's the latest AI news?"}],
            response=_responses_output_with_web_search(),
            optional_params={
                "tools": [{"type": "function", "name": "litellm_web_search"}],
                "tool_choice": {"type": "function", "name": "litellm_web_search"},
            },
            logging_obj=MagicMock(),
            stream=False,
            kwargs={
                "custom_llm_provider": "openai",
                "_agentic_loop_api_surface": RESPONSES_AGENTIC_SURFACE,
            },
        )

    assert plan.run_agentic_loop is True
    patch_obj = plan.request_patch
    assert patch_obj is not None
    input_items = patch_obj.messages
    assert input_items is not None

    assert input_items[0] == {"role": "user", "content": "What's the latest AI news?"}
    assert input_items[1] == {
        "type": "function_call",
        "call_id": "fc_1",
        "name": "litellm_web_search",
        "arguments": '{"query": "latest ai news"}',
    }
    assert input_items[2] == {
        "type": "function_call_output",
        "call_id": "fc_1",
        "output": "OpenAI shipped a new model",
    }

    assert patch_obj.tools == [{"type": "function", "name": "litellm_web_search"}]
    assert patch_obj.optional_params["tool_choice"] == "auto"
    assert "_agentic_loop_api_surface" not in patch_obj.kwargs
    assert patch_obj.model == "openai/gpt-4o"


_WEB_SEARCH_FUNCTION_CALL: Final = {
    "tool_calls": [
        {
            "id": "fc_1",
            "call_id": "fc_1",
            "type": "function_call",
            "name": "litellm_web_search",
            "arguments": '{"query": "latest ai news"}',
            "input": {"query": "latest ai news"},
        }
    ],
    "tool_type": "websearch",
    "response_format": "responses",
}


async def _responses_followup_model(model: str, custom_llm_provider: str, logging_obj: Logging | None) -> str | None:
    logger: Final = WebSearchInterceptionLogger()
    plan: Final = await logger.async_build_responses_agentic_loop_plan(
        tools={**_WEB_SEARCH_FUNCTION_CALL, "provider": custom_llm_provider},
        model=model,
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        response=_responses_output_with_web_search(),
        optional_params={"tools": [{"type": "function", "name": "litellm_web_search"}]},
        logging_obj=logging_obj,
        stream=False,
        kwargs={
            "custom_llm_provider": custom_llm_provider,
            "_agentic_loop_api_surface": RESPONSES_AGENTIC_SURFACE,
        },
    )
    assert plan.request_patch is not None
    return plan.request_patch.model


@pytest.mark.asyncio
@pytest.mark.usefixtures("perplexity_search")
async def test_build_responses_plan_keeps_the_provider_on_a_sub_path_model() -> None:
    """#38829 on the Responses surface: a provider-stripped model whose remainder still holds a
    slash was left unqualified, so the follow-up could not resolve a provider."""
    followup_model: Final = await _responses_followup_model("mantle/anthropic.claude-sonnet-5", "bedrock", None)

    assert followup_model == "bedrock/mantle/anthropic.claude-sonnet-5"


@pytest.mark.asyncio
@pytest.mark.usefixtures("perplexity_search")
async def test_responses_followup_reuses_the_model_the_caller_requested() -> None:
    """An OpenRouter model whose own id starts with "openrouter/" reaches the handler as
    "openrouter/free", which re-qualifying alone cannot tell apart from a request for model "free"."""
    requested_model: Final = "openrouter/openrouter/free"
    logging_obj: Final = Logging(
        model=requested_model,
        messages=[],
        stream=False,
        call_type=CallTypes.responses.value,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-responses-followup",
        function_id="fn-responses-followup",
    )
    litellm.responses(
        model=requested_model,
        input="What's the latest AI news?",
        mock_response="searching",
        litellm_logging_obj=logging_obj,
    )

    followup_model: Final = await _responses_followup_model("openrouter/free", "openrouter", logging_obj)

    assert followup_model == requested_model


@pytest.mark.asyncio
@pytest.mark.usefixtures("perplexity_search")
async def test_responses_followup_keeps_the_caller_model_across_the_chat_completions_bridge() -> None:
    """A Responses request bridged to chat completions re-enters completion() with the stripped model."""
    requested_model: Final = "openrouter/openrouter/free"
    logging_obj: Final = Logging(
        model=requested_model,
        messages=[],
        stream=False,
        call_type=CallTypes.responses.value,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-bridged-followup",
        function_id="fn-bridged-followup",
    )
    litellm.responses(
        model=requested_model,
        input="What's the latest AI news?",
        mock_response="searching",
        litellm_logging_obj=logging_obj,
    )
    litellm.completion(
        model="openrouter/free",
        custom_llm_provider="openrouter",
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        mock_response="searching",
        litellm_logging_obj=logging_obj,
        _skip_responses_api_bridge=True,
    )

    followup_model: Final = await _responses_followup_model("openrouter/free", "openrouter", logging_obj)

    assert followup_model == requested_model


@pytest.mark.asyncio
@pytest.mark.usefixtures("perplexity_search")
@pytest.mark.parametrize(
    ("tool_choice", "followup_tool_choice"),
    [
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "litellm_web_search"}]},
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "litellm_web_search"}]},
        ),
        ({"type": "function", "name": "litellm_web_search"}, "auto"),
        ("required", "auto"),
        ({"type": "function", "name": "get_weather"}, None),
        ("auto", None),
    ],
)
async def test_responses_followup_stops_forcing_a_search_once_one_ran(
    tool_choice: object, followup_tool_choice: object
) -> None:
    plan: Final = await WebSearchInterceptionLogger().async_build_responses_agentic_loop_plan(
        tools={**_WEB_SEARCH_FUNCTION_CALL, "provider": "azure"},
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        response=_responses_output_with_web_search(),
        optional_params={"tools": [{"type": "function", "name": "litellm_web_search"}], "tool_choice": tool_choice},
        logging_obj=None,
        stream=False,
        kwargs={"custom_llm_provider": "azure", "_agentic_loop_api_surface": RESPONSES_AGENTIC_SURFACE},
    )

    assert plan.request_patch is not None
    assert plan.request_patch.optional_params.get("tool_choice") == followup_tool_choice


@pytest.mark.asyncio
async def test_deployment_hook_converts_native_responses_web_search_tool():
    """async_pre_call_deployment_hook converts a native Responses web_search tool
    into the flat litellm_web_search function tool (Responses shape, not the
    nested Chat Completions {"function": {...}} wrapper).
    """
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    result = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "gpt-4o",
            "custom_llm_provider": "openai",
            "tools": [{"type": "web_search"}],
        },
        call_type=CallTypes.aresponses,
    )

    assert result is not None
    converted_tools = result["tools"]
    assert len(converted_tools) == 1
    tool = converted_tools[0]
    assert tool["type"] == "function"
    assert tool["name"] == "litellm_web_search"
    assert "function" not in tool
    assert tool["parameters"]["required"] == ["query"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "tool_choice"),
    [
        (CallTypes.aresponses, {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "web_search"}]}),
        (CallTypes.acompletion, {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "web_search"}]}),
        (
            CallTypes.acompletion,
            {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "web_search"}]}},
        ),
    ],
)
async def test_deployment_hook_lets_an_allowed_tools_choice_listing_web_search_allow_the_search(
    call_type: CallTypes, tool_choice: dict[str, object]
):
    logger: Final = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    result: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "gpt-4o",
            "custom_llm_provider": "openai",
            "tools": [{"type": "web_search"}, {"type": "function", "name": "get_weather"}],
            "tool_choice": tool_choice,
        },
        call_type=call_type,
    )

    assert result is not None
    assert tool_calls_the_choice_excludes(result["tool_choice"], ("litellm_web_search", "get_weather")) == (
        "get_weather",
    )


@pytest.mark.asyncio
async def test_deployment_hook_responses_returns_none_without_web_search():
    """No web search tool in a responses request -> deployment hook makes no change."""
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    result = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "gpt-4o",
            "custom_llm_provider": "openai",
            "tools": [{"type": "function", "name": "get_weather"}],
        },
        call_type=CallTypes.aresponses,
    )

    assert result is None


@pytest.mark.asyncio
async def test_deployment_hook_responses_converts_stream_to_non_stream():
    """Streaming responses requests are converted to non-streaming so the agentic
    loop can run, and flagged for re-wrapping afterwards.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    result = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "gpt-4o",
            "custom_llm_provider": "openai",
            "tools": [{"type": "web_search_preview"}],
            "stream": True,
        },
        call_type=CallTypes.aresponses,
    )

    assert result is not None
    assert result["stream"] is False
    assert result["_websearch_interception_converted_stream"] is True


WEATHER_RESPONSES_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


def _output_text(response) -> list[str]:
    messages = [item for item in response.model_dump()["output"] if item["type"] == "message"]
    return [part["text"] for message in messages for part in message["content"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("feature_max_loops", "deployment_max_loops", "searches"),
    [(None, 4, 4), (4, None, 3), (1, None, 3)],
    ids=["deployment cap above the default", "feature cap above the default", "feature cap below the default"],
)
async def test_responses_turn_stops_at_the_deployment_cap_with_the_model_answer(
    feature_max_loops: int | None,
    deployment_max_loops: int | None,
    searches: int,
    monkeypatch: pytest.MonkeyPatch,
    openai_responses_model: respx.Route,
    perplexity_search: respx.Route,
):
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [WebSearchInterceptionLogger(enabled_providers=["openai"], max_agentic_loops=feature_max_loops)],
    )

    response = await litellm.aresponses(
        model="openai/gpt-5.6",
        input="What's the latest AI news?",
        tools=[get_litellm_web_search_tool_responses(), WEATHER_RESPONSES_TOOL],
        tool_choice="auto",
        api_key="test-openai-key-capped-responses",
        max_agentic_loops=deployment_max_loops,
    )

    bodies = request_bodies(openai_responses_model)
    assert _output_text(response) == [FINAL_ANSWER]
    assert [offered_tool_names(body) for body in bodies] == [
        *[["litellm_web_search", "get_weather"]] * (searches + 1),
        ["get_weather"],
    ]
    assert [body.get("tool_choice") for body in bodies] == ["auto"] * (searches + 2)
    assert perplexity_search.call_count == searches


@pytest.mark.asyncio
async def test_responses_last_follow_up_blocks_tool_calls_when_search_was_the_only_tool(
    monkeypatch, openai_responses_model, perplexity_search
):
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])]
    )

    response = await litellm.aresponses(
        max_agentic_loops=1,
        model="openai/gpt-5.6",
        input="What's the latest AI news?",
        tools=[get_litellm_web_search_tool_responses()],
        tool_choice="required",
        api_key="test-openai-key-search-only-responses",
    )

    last_request = request_bodies(openai_responses_model)[-1]
    assert _output_text(response) == [FINAL_ANSWER]
    assert "tools" not in last_request
    assert last_request["tool_choice"] == "none"


def _model_obeying_tool_choice(request: httpx.Request) -> httpx.Response:
    body: Final = json.loads(request.content)
    tool_choice: Final = body.get("tool_choice", "auto")
    offered: Final = offered_tool_names(body)
    if isinstance(tool_choice, dict) and tool_choice.get("name") not in offered:
        return httpx.Response(400, json={"error": {"message": f"tool_choice {tool_choice} names no offered tool"}})
    items: Final = [item for item in body["input"] if isinstance(item, dict)]
    searched: Final = any(item.get("type") == "function_call_output" for item in items)
    call_number: Final = sum(item.get("type") == "function_call" for item in items) + 1
    return httpx.Response(
        200,
        json=_openai_responses_reply(body, call_number, tool_choice != "auto" or not searched, FINAL_ANSWER),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "tool_choice", "first_tool_choice"),
    [
        ([{"type": "web_search"}], "required", "required"),
        (
            [{"type": "web_search"}, WEATHER_RESPONSES_TOOL],
            {"type": "web_search"},
            {"type": "function", "name": "litellm_web_search"},
        ),
        (
            [{"type": "web_search"}, WEATHER_RESPONSES_TOOL],
            {"type": "web_search_preview"},
            {"type": "function", "name": "litellm_web_search"},
        ),
        (
            [{"type": "web_search"}, WEATHER_RESPONSES_TOOL],
            {"type": "function", "name": "litellm_web_search"},
            {"type": "function", "name": "litellm_web_search"},
        ),
    ],
    ids=["required with only search", "hosted web_search", "hosted web_search_preview", "the search function"],
)
async def test_responses_forced_search_answers_after_one_search(
    tools: list[dict[str, object]],
    tool_choice: object,
    first_tool_choice: object,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    fresh_http_clients: None,
    perplexity_search: respx.Route,
) -> None:
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])
    model: Final = respx_mock.post(OPENAI_RESPONSES_URL).mock(side_effect=_model_obeying_tool_choice)

    response: Final = await litellm.aresponses(
        model="openai/gpt-5.6",
        input="What's the latest AI news?",
        tools=tools,
        tool_choice=tool_choice,
        api_key="test-openai-key-forced-search-responses",
    )

    assert _output_text(response) == [FINAL_ANSWER]
    assert [body.get("tool_choice") for body in request_bodies(model)] == [first_tool_choice, "auto"]
    assert perplexity_search.call_count == 1


def _model_calling_get_weather_once_it_searched(request: httpx.Request) -> httpx.Response:
    body: Final = json.loads(request.content)
    items: Final = [item for item in body["input"] if isinstance(item, dict)]
    if not any(item.get("type") == "function_call_output" for item in items):
        return httpx.Response(200, json=_openai_responses_reply(body, 1, True, FINAL_ANSWER))
    if body.get("tool_choice") != "required":
        return httpx.Response(200, json=_openai_responses_reply(body, 2, False, FINAL_ANSWER))
    weather_call: Final = {
        "type": "function_call",
        "id": "fc_weather",
        "call_id": "call_weather",
        "name": "get_weather",
        "arguments": json.dumps({"city": "Paris"}),
        "status": "completed",
    }
    return httpx.Response(200, json={**_openai_responses_reply(body, 2, False, FINAL_ANSWER), "output": [weather_call]})


@pytest.mark.asyncio
async def test_responses_required_still_forces_the_clients_own_tool_after_the_search(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    fresh_http_clients: None,
    perplexity_search: respx.Route,
) -> None:
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])
    model: Final = respx_mock.post(OPENAI_RESPONSES_URL).mock(side_effect=_model_calling_get_weather_once_it_searched)

    response: Final = await litellm.aresponses(
        model="openai/gpt-5.6",
        input="What's the latest AI news?",
        tools=[{"type": "web_search"}, WEATHER_RESPONSES_TOOL],
        tool_choice="required",
        api_key="test-openai-key-required-second-tool-responses",
    )

    reported: Final = json.loads(response.model_dump_json())
    assert [body.get("tool_choice") for body in request_bodies(model)] == ["required", "required"]
    assert [(item["type"], item.get("name")) for item in reported["output"]] == [("function_call", "get_weather")]
    assert reported["tool_choice"] == "required"
    assert perplexity_search.call_count == 1


def _responses_function_tool(name: str) -> dict:
    return {"type": "function", "name": name, "parameters": {"type": "object", "properties": {}}}


def _responses_allowed_tools(*names: str) -> dict:
    return {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": name} for name in names]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_client_tools", "last_call_tools", "last_call_tool_choice"),
    [
        ((), [], "none"),
        (("get_weather",), ["get_weather", "delete_records"], _responses_allowed_tools("get_weather")),
    ],
    ids=["only search allowed", "a client tool allowed"],
)
async def test_responses_last_follow_up_keeps_the_allowed_tools_limit(
    allowed_client_tools, last_call_tools, last_call_tool_choice, monkeypatch, openai_responses_model, perplexity_search
):
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])]
    )

    response = await litellm.aresponses(
        max_agentic_loops=1,
        model="openai/gpt-5.6",
        input="What's the latest AI news?",
        tools=[
            get_litellm_web_search_tool_responses(),
            _responses_function_tool("get_weather"),
            _responses_function_tool("delete_records"),
        ],
        tool_choice=_responses_allowed_tools("litellm_web_search", *allowed_client_tools),
        api_key="test-openai-key-allowed-tools-responses",
    )

    last_request = request_bodies(openai_responses_model)[-1]
    assert _output_text(response) == [FINAL_ANSWER]
    assert offered_tool_names(last_request) == last_call_tools
    assert last_request["tool_choice"] == last_call_tool_choice


@pytest.mark.asyncio
async def test_streamed_responses_turn_echoes_the_allowed_tools_choice_the_provider_received(
    monkeypatch: pytest.MonkeyPatch, openai_responses_model: respx.Route, perplexity_search: respx.Route
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    stream: Final = await litellm.aresponses(
        max_agentic_loops=1,
        model="openai/gpt-5.6",
        input="What's the latest AI news?",
        tools=[get_litellm_web_search_tool_responses(), _responses_function_tool("get_weather")],
        tool_choice=_responses_allowed_tools("litellm_web_search", "get_weather"),
        stream=True,
        api_key="test-openai-key-streamed-allowed-tools-responses",
    )
    completed: Final = [event async for event in stream if event.type == "response.completed"]

    last_request: Final = request_bodies(openai_responses_model)[-1]
    assert [json.loads(event.model_dump_json())["response"]["tool_choice"] for event in completed] == [
        last_request["tool_choice"]
    ]


_HANDLED_ON: Final = {"completion": "sync", "responses": "sync", "aresponses": "async"}


class _LoggedSpend(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: list[tuple[str, str, int, int, float]] = []  # mutable-ok: test recorder of success-callback events

    def _record(self, handler: str, kwargs: dict[str, object]) -> None:
        payload: Final = kwargs.get("standard_logging_object")
        if isinstance(payload, dict) and payload.get("call_type") in _HANDLED_ON:
            self.logged.append(
                (
                    handler,
                    payload["call_type"],
                    payload["prompt_tokens"],
                    payload["completion_tokens"],
                    payload["response_cost"],
                )
            )

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record("sync", kwargs)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record("async", kwargs)

    def rows_for(self, call_type: str) -> list[tuple[int, int, float]]:
        return [row[2:] for row in self.logged if row[:2] == (_HANDLED_ON[call_type], call_type)]


_PROMPT: Final = "What's the latest AI news?"
_ROUND_INPUT_TOKENS: Final = 200_000
_ROUND_OUTPUT_TOKENS: Final = 1_000


def _large_round_reply(body: dict[str, object], call_number: int, searches: bool, answer: str) -> dict[str, object]:
    return {
        **_openai_responses_reply(body, call_number, searches, answer),
        "usage": {
            "input_tokens": _ROUND_INPUT_TOKENS,
            "output_tokens": _ROUND_OUTPUT_TOKENS,
            "total_tokens": _ROUND_INPUT_TOKENS + _ROUND_OUTPUT_TOKENS,
        },
    }


@pytest.fixture
def large_round_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, fresh_http_clients: None
) -> respx.Route:
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    return respx_mock.post(OPENAI_RESPONSES_URL).mock(side_effect=_searching_model(_large_round_reply))


def _drained(response: object) -> object:
    return list(response) if isinstance(response, Iterable) and not isinstance(response, BaseModel) else response


def _sync_bridged_completion(stream: bool) -> object:
    return _drained(
        litellm.completion(
            model="openai/gpt-5.6",
            messages=[{"role": "user", "content": _PROMPT}],
            tools=[get_litellm_web_search_tool_openai()],
            api_key="test-openai-key-sync-bridged-billing",
            stream=stream,
        )
    )


def _sync_responses(stream: bool) -> object:
    return _drained(
        litellm.responses(
            model="openai/gpt-5.6",
            input=_PROMPT,
            tools=[get_litellm_web_search_tool_responses()],
            api_key="test-openai-key-sync-responses-billing",
            stream=stream,
        )
    )


async def _async_responses_drained(stream: bool) -> object:
    response: Final = await litellm.aresponses(
        model="openai/gpt-5.6",
        input=_PROMPT,
        tools=[get_litellm_web_search_tool_responses()],
        api_key="test-openai-key-async-responses-billing",
        stream=stream,
    )
    drained: Final = [event async for event in response] if isinstance(response, AsyncIterable) else response
    await drain_logging_tasks(timeout=math.inf)
    await GLOBAL_LOGGING_WORKER.flush()
    return drained


def _async_responses(stream: bool) -> object:
    return asyncio.run(_async_responses_drained(stream))


class _InlineExecutor:
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final = Future[object]()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.fixture
def inline_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("litellm.utils", "litellm.litellm_core_utils.streaming_handler", "litellm.responses.streaming_iterator"):
        monkeypatch.setattr(importlib.import_module(module), "executor", _InlineExecutor())


@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    ("call", "call_type"),
    [(_sync_bridged_completion, "completion"), (_sync_responses, "responses"), (_async_responses, "aresponses")],
    ids=["sync completion bridged to responses", "sync responses", "async responses"],
)
def test_intercepted_search_turn_bills_every_model_round_it_served(
    call: Callable[[bool], object],
    call_type: str,
    stream: bool,
    monkeypatch: pytest.MonkeyPatch,
    large_round_model: respx.Route,
    perplexity_search: respx.Route,
    inline_logging: None,
) -> None:
    spend: Final = _LoggedSpend()
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"]), spend])

    call(stream)

    served: Final = [route_call.response.json()["usage"] for route_call in large_round_model.calls]
    priced_rounds: Final = [
        sum(
            litellm.cost_per_token(
                model="gpt-5.6",
                custom_llm_provider="openai",
                prompt_tokens=usage["input_tokens"],
                completion_tokens=usage["output_tokens"],
            )
        )
        for usage in served
    ]
    assert len(served) > 1
    assert spend.rows_for(call_type) == [
        (
            sum(usage["input_tokens"] for usage in served),
            sum(usage["output_tokens"] for usage in served),
            pytest.approx(sum(priced_rounds)),
        )
    ]
