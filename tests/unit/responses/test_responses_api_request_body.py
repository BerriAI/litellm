"""
Test that litellm.responses() / litellm.aresponses() send the expected request body
over the wire and surface provider errors correctly. Expected JSON bodies are stored
in expected_responses_api_request/.
"""

import asyncio
import copy
import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from openai.types.responses import ResponseFunctionToolCall
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.openai import ResponsesAPIResponse
from tests.unit.llms.bedrock.slow_upstream import (
    STREAM_TIMEOUT_SECONDS,
    UPSTREAM_FIRST_BYTE_SECONDS,
    slow_upstream_sync_client,
)


def _expected_dir() -> Path:
    """Path to expected_responses_api_request folder (sibling of tests/unit/responses)."""
    return Path(__file__).resolve().parent.parent / "expected_responses_api_request"


def _load_expected_body(filename: str) -> dict:
    expected_path = _expected_dir() / filename
    assert expected_path.exists(), f"Expected file not found: {expected_path}"
    with open(expected_path) as f:
        return json.load(f)


def _minimal_responses_api_payload(response_id: str, model: str) -> dict:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1734366691,
        "status": "completed",
        "model": model,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": None,
        "truncation": None,
        "user": None,
    }


class MockResponse:
    def __init__(self, json_data, status_code=200):
        self._json_data = json_data
        self.status_code = status_code
        self.text = json.dumps(json_data)
        self.headers = httpx.Headers({})

    def json(self):
        return self._json_data


def _assert_request_body_matches(request_body: dict, expected_body: dict) -> None:
    for key, expected_value in expected_body.items():
        assert key in request_body, f"Missing key in request body: {key}"
        assert request_body[key] == expected_value, (
            f"Mismatch for key {key}: got {request_body[key]!r}, expected {expected_value!r}"
        )


@pytest.mark.asyncio
async def test_aresponses_context_management_and_shell_request_body_matches_expected():
    """
    Call litellm.aresponses() with context_management and shell tool;
    assert the httpx POST request body matches the expected JSON.
    """
    expected_body = _load_expected_body("context_management_and_shell.json")

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_ctx_shell_test", "gpt-4o"), 200)

        await litellm.aresponses(
            model="openai/gpt-4o",
            input=expected_body["input"],
            context_management=expected_body["context_management"],
            tools=expected_body["tools"],
            tool_choice=expected_body["tool_choice"],
            max_output_tokens=expected_body["max_output_tokens"],
        )

        mock_post.assert_called_once()
        _assert_request_body_matches(mock_post.call_args.kwargs["json"], expected_body)


@pytest.mark.asyncio
async def test_aresponses_azure_shell_tool_request_body_matches_expected():
    """
    Call litellm.aresponses() on the Azure route with the shell tool;
    assert the httpx POST request body carries the shell tool verbatim.
    """
    expected_body = _load_expected_body("azure_shell_tool.json")

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(
            _minimal_responses_api_payload("resp_azure_shell_test", "gpt-5-mini"), 200
        )

        await litellm.aresponses(
            model="azure/gpt-5-mini",
            api_base="https://fake-resource.openai.azure.com",
            api_key="fake-api-key",
            api_version="2025-03-01-preview",
            input=expected_body["input"],
            tools=expected_body["tools"],
            tool_choice=expected_body["tool_choice"],
            max_output_tokens=expected_body["max_output_tokens"],
        )

        mock_post.assert_called_once()
        _assert_request_body_matches(mock_post.call_args.kwargs["json"], expected_body)


@pytest.mark.asyncio
async def test_aresponses_azure_shell_tool_400_maps_to_bad_request_error():
    """
    Azure rejects the shell tool for unsupported deployments with a 400;
    litellm must surface that as litellm.BadRequestError carrying the provider message.
    """
    error_body = {
        "error": {
            "message": "Tool of type 'shell' is not supported with this model.",
            "type": "invalid_request_error",
            "param": "tools",
            "code": None,
        }
    }

    def _raise_azure_400(*args, **kwargs):
        response = httpx.Response(
            status_code=400,
            json=error_body,
            request=httpx.Request(
                "POST",
                kwargs.get(
                    "url",
                    "https://fake-resource.openai.azure.com/openai/responses",
                ),
            ),
        )
        response.raise_for_status()

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.side_effect = _raise_azure_400

        with pytest.raises(litellm.BadRequestError) as excinfo:
            await litellm.aresponses(
                model="azure/gpt-5-mini",
                api_base="https://fake-resource.openai.azure.com",
                api_key="fake-api-key",
                api_version="2025-03-01-preview",
                input="List files in /mnt/data and run python --version.",
                tools=[{"type": "shell", "environment": {"type": "container_auto"}}],
                tool_choice="auto",
                max_output_tokens=256,
            )

    assert excinfo.value.status_code == 400
    assert "shell" in str(excinfo.value).lower()
    assert "not supported" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_aresponses_drops_stream_options():
    """The Responses API rejects include_usage, so include_usage-only stream_options must never reach the wire."""
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(
            _minimal_responses_api_payload("resp_stream_options_test", "gpt-5.5"), 200
        )

        await litellm.aresponses(
            model="openai/gpt-5.5",
            api_key="fake-api-key",
            input="hi",
            stream_options={"include_usage": True},
        )

        mock_post.assert_called_once()
        post_kwargs = mock_post.call_args.kwargs
        request_body = post_kwargs["json"] if "json" in post_kwargs else json.loads(post_kwargs["data"])
        assert "stream_options" not in request_body


@pytest.mark.asyncio
async def test_aresponses_forwards_non_enum_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_effort_int", "gpt-5.4"))
    )

    response: Final = await litellm.aresponses(model="openai/gpt-5.4", input="hi", reasoning_effort=5)

    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == {"effort": 5}
    assert response.output[0].content[0].text == "Done."


_PERSISTENT_REASONING: Final = {"experimental": {"persistent": {"deadline": "24h"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_params", "persistent_fields", "expected_tool_types", "expected_reasoning"),
    [
        (True, {"reasoning": _PERSISTENT_REASONING}, ["function"], None),
        (True, {"extra_body": {"reasoning": _PERSISTENT_REASONING}}, ["function"], None),
        (False, {"reasoning": _PERSISTENT_REASONING}, ["clock", "function"], _PERSISTENT_REASONING),
    ],
)
async def test_aresponses_drops_the_clock_tool_with_persistent_reasoning_a_model_lacks(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    drop_params: bool,
    persistent_fields: dict[str, object],
    expected_tool_types: list[str],
    expected_reasoning: dict[str, object] | None,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-6.3-transient",
        {"litellm_provider": "openai", "mode": "responses", "supports_reasoning": True},
    )
    monkeypatch.setattr(
        litellm, "open_ai_chat_completion_models", {*litellm.open_ai_chat_completion_models, "gpt-6.3-transient"}
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_clock", "gpt-6.3-transient"))
    )

    await litellm.aresponses(
        model="openai/gpt-6.3-transient",
        input="hi",
        tools=[{"type": "clock"}, {"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        drop_params=drop_params,
        **persistent_fields,
    )

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert [tool["type"] for tool in request_body["tools"]] == expected_tool_types
    assert request_body.get("reasoning") == expected_reasoning


@pytest.mark.asyncio
async def test_aresponses_forwards_persistent_reasoning_to_a_backend_that_ignores_unknown_reasoning_fields(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "fake-api-key")
    monkeypatch.delenv("XAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.x.ai/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_xai", "grok-4.7-latest"))
    )

    await litellm.aresponses(model="xai/grok-4.7-latest", input="hi", reasoning=_PERSISTENT_REASONING)

    assert json.loads(upstream.calls[0].request.read())["reasoning"] == _PERSISTENT_REASONING


_LOOKUP_TOOL: Final = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
_WEB_SEARCH_TOOL: Final = {"type": "web_search"}
_DOCS_MCP_TOOL: Final = {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com/sse"}
_TOOL_SEARCH_TOOL: Final = {"type": "tool_search"}
_DEFERRED_LOOKUP_TOOL: Final = {**_LOOKUP_TOOL, "defer_loading": True}
_CRM_NAMESPACE_TOOL: Final = {"type": "namespace", "name": "crm", "description": "CRM tools", "tools": [_LOOKUP_TOOL]}


def _persistent_reasoning_router(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, deployment_params: Mapping[str, object]
) -> tuple[litellm.Router, respx.Route]:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-6.3-persistent",
        {
            "litellm_provider": "openai",
            "mode": "responses",
            "supports_reasoning": True,
            "supports_persistent_reasoning": True,
        },
    )
    monkeypatch.setattr(
        litellm, "open_ai_chat_completion_models", {*litellm.open_ai_chat_completion_models, "gpt-6.3-persistent"}
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_clock", "gpt-6.3-persistent"))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "astra",
                "litellm_params": {"model": "openai/gpt-6.3-persistent", **deployment_params},
            }
        ]
    )
    return router, upstream


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "request_params", "expected_tools", "expected_tool_choice"),
    [
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"tools": [_LOOKUP_TOOL], "tool_choice": "required"},
            [_LOOKUP_TOOL, {"type": "clock"}],
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "lookup"}]},
        ),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"tools": [_LOOKUP_TOOL, _WEB_SEARCH_TOOL, _DOCS_MCP_TOOL], "tool_choice": "required"},
            [_LOOKUP_TOOL, _WEB_SEARCH_TOOL, _DOCS_MCP_TOOL, {"type": "clock"}],
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "lookup"},
                    {"type": "web_search"},
                    {"type": "mcp", "server_label": "docs"},
                ],
            },
        ),
        ({"reasoning_effort": _PERSISTENT_REASONING}, {}, [{"type": "clock"}], None),
        ({"reasoning_effort": _PERSISTENT_REASONING}, {"reasoning": {"effort": "low"}}, [{"type": "clock"}], None),
        ({}, {"reasoning": _PERSISTENT_REASONING, "tools": [_LOOKUP_TOOL]}, [_LOOKUP_TOOL], None),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"extra_body": {"tools": [_LOOKUP_TOOL]}},
            [_LOOKUP_TOOL, {"type": "clock"}],
            None,
        ),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"extra_body": {"tools": [_LOOKUP_TOOL]}, "tool_choice": "required"},
            [_LOOKUP_TOOL, {"type": "clock"}],
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "lookup"}]},
        ),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"tools": [_LOOKUP_TOOL], "extra_body": {"tool_choice": "required"}},
            [_LOOKUP_TOOL, {"type": "clock"}],
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "lookup"}]},
        ),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {
                "tools": [{**_LOOKUP_TOOL, "parameters": json.dumps(_LOOKUP_TOOL["parameters"])}],
                "extra_body": {"tool_choice": "required"},
            },
            [_LOOKUP_TOOL, {"type": "clock"}],
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "lookup"}]},
        ),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"tools": [_TOOL_SEARCH_TOOL, _DEFERRED_LOOKUP_TOOL], "tool_choice": "required"},
            [_TOOL_SEARCH_TOOL, _DEFERRED_LOOKUP_TOOL, {"type": "clock"}],
            "required",
        ),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"tools": [_CRM_NAMESPACE_TOOL], "tool_choice": "required"},
            [_CRM_NAMESPACE_TOOL, {"type": "clock"}],
            "required",
        ),
    ],
    ids=[
        "deployment-with-tool-choice",
        "deployment-with-hosted-tools",
        "deployment-without-tools",
        "deployment-over-client-effort",
        "client-reasoning-as-sent",
        "deployment-with-tools-in-extra-body",
        "deployment-with-tools-in-extra-body-and-tool-choice",
        "deployment-with-tool-choice-in-extra-body",
        "deployment-with-tool-choice-in-extra-body-and-json-string-parameters",
        "deployment-with-tool-search-and-a-deferred-tool",
        "deployment-with-a-namespace",
    ],
)
async def test_aresponses_adds_the_clock_only_for_persistent_reasoning_litellm_translated(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_params: dict[str, object],
    request_params: dict[str, object],
    expected_tools: list[dict[str, object]],
    expected_tool_choice: object,
) -> None:
    router, upstream = _persistent_reasoning_router(monkeypatch, respx_mock, deployment_params)

    await router.aresponses(model="astra", input="hi", **request_params)

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == _PERSISTENT_REASONING
    assert request_body["tools"] == expected_tools
    assert request_body.get("tool_choice") == expected_tool_choice


@pytest.mark.asyncio
async def test_aresponses_keeps_the_client_effort_when_a_model_lacks_the_deployments_persistent_reasoning(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-6.3-transient",
        {"litellm_provider": "openai", "mode": "responses", "supports_reasoning": True},
    )
    monkeypatch.setattr(
        litellm, "open_ai_chat_completion_models", {*litellm.open_ai_chat_completion_models, "gpt-6.3-transient"}
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_effort", "gpt-6.3-transient"))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "transient",
                "litellm_params": {
                    "model": "openai/gpt-6.3-transient",
                    "reasoning_effort": _PERSISTENT_REASONING,
                    "drop_params": True,
                },
            }
        ]
    )

    await router.aresponses(model="transient", input="hi", reasoning={"effort": "low"})

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == {"effort": "low"}
    assert request_body.get("tools") in (None, [])


_TOOL_TURN_HISTORY: Final = (
    {"role": "user", "content": "Run date -u +%F"},
    {"type": "function_call", "call_id": "call_date", "name": "shell", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "call_date", "output": "2026-12-15"},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_params", "expected_reasoning"),
    [({}, _PERSISTENT_REASONING), ({"reasoning": {"effort": "low"}}, {"effort": "low"})],
    ids=["without-client-reasoning", "client-effort"],
)
async def test_aresponses_adds_no_clock_or_deadline_for_a_persistent_deployment_on_a_backend_that_ignores_it(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    request_params: dict[str, object],
    expected_reasoning: dict[str, object],
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "fake-api-key")
    monkeypatch.delenv("XAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.x.ai/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_xai", "grok-4.7-latest"))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "grok",
                "litellm_params": {"model": "xai/grok-4.7-latest", "reasoning_effort": _PERSISTENT_REASONING},
            }
        ]
    )

    await router.aresponses(model="grok", input=list(copy.deepcopy(_TOOL_TURN_HISTORY)), **request_params)

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == expected_reasoning
    assert request_body.get("tools") in (None, [])
    assert [item.get("type", "message") for item in request_body["input"]] == [
        "message",
        "function_call",
        "function_call_output",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "request_params", "expected_minted"),
    [
        ({"reasoning_effort": _PERSISTENT_REASONING}, {"reasoning": {"effort": "low", "summary": "auto"}}, True),
        ({}, {"reasoning": _PERSISTENT_REASONING}, False),
        (
            {"reasoning_effort": _PERSISTENT_REASONING},
            {"reasoning": {"effort": "low"}, "previous_response_id": "resp_stored"},
            False,
        ),
        ({"reasoning_effort": _PERSISTENT_REASONING}, {"extra_body": {"reasoning": {"effort": "low"}}}, False),
    ],
    ids=["deployment-over-client-effort", "client-reasoning-as-sent", "stored-continuation", "client-extra-body"],
)
async def test_aresponses_adds_a_deadline_to_history_sent_back_without_one_only_for_deployment_persistence(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_params: dict[str, object],
    request_params: dict[str, object],
    expected_minted: bool,
) -> None:
    router, upstream = _persistent_reasoning_router(monkeypatch, respx_mock, deployment_params)

    await router.aresponses(model="astra", input=list(copy.deepcopy(_TOOL_TURN_HISTORY)), **request_params)

    sent_input: Final = json.loads(upstream.calls[0].request.read())["input"]
    sent_types: Final = [item.get("type", "message") for item in sent_input]
    assert sent_types == (
        ["message", "reasoning_deadline", "current_time_reminder", "function_call", "function_call_output"]
        if expected_minted
        else ["message", "function_call", "function_call_output"]
    )
    minted: Final = [item for item in sent_input if item.get("type") in ("reasoning_deadline", "current_time_reminder")]
    assert all(item["id"].startswith(("rd_litellm_", "ctr_litellm_")) for item in minted)


@pytest.mark.asyncio
async def test_aresponses_forwards_moderation(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_moderation", "gpt-5.4"))
    )
    moderation: Final = {"model": "omni-moderation-latest"}

    await litellm.aresponses(model="openai/gpt-5.4", input="hi", moderation=moderation)

    request_body: Final = TypeAdapter(dict[str, object]).validate_python(
        cast(object, json.loads(upstream.calls[0].request.read()))
    )
    assert upstream.call_count == 1
    assert request_body.get("moderation") == moderation


@pytest.mark.asyncio
async def test_aresponses_omits_null_moderation(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_null_moderation", "gpt-5.4"))
    )

    await litellm.aresponses(model="openai/gpt-5.4", input="hi", moderation=None)

    request_body: Final = TypeAdapter(dict[str, object]).validate_python(
        cast(object, json.loads(upstream.calls[0].request.read()))
    )
    assert upstream.call_count == 1
    assert "moderation" not in request_body


@pytest.mark.asyncio
async def test_aresponses_stream_forwards_moderation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    received: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    payload: Final = _minimal_responses_api_payload("resp_stream_moderation", "gpt-5.4")
    moderation: Final = {"model": "omni-moderation-latest"}

    def respond(request: httpx.Request) -> httpx.Response:
        received.put_nowait(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(
                f"event: {kind}\ndata: {json.dumps({'type': kind, 'response': payload})}\n\n"
                for kind in ("response.created", "response.completed")
            ),
        )

    async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    try:
        response: Final = await litellm.aresponses(
            model="openai/gpt-5.4", input="hi", moderation=moderation, stream=True, client=async_client
        )
        events: Final = tuple([event.type async for event in response])
        assert "response.completed" in events
    finally:
        await async_client.close()

    request_body: Final = TypeAdapter(dict[str, object]).validate_python(
        cast(object, json.loads(received.get_nowait().content))
    )
    assert request_body.get("moderation") == moderation
    assert received.empty()


@pytest.mark.asyncio
async def test_acompletion_with_tools_forwards_non_enum_reasoning_effort_over_the_bridge(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_bridge_int", "gpt-5.4"))
    )

    response: Final = await litellm.acompletion(
        model="openai/gpt-5.4",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        reasoning_effort=5,
    )

    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == {"effort": 5}
    assert response.id == "resp_bridge_int"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, api_base",
    [
        ("hosted_vllm/my-kimi", "https://vllm.example.test/v1"),
        ("azure_ai/my-kimi", "https://kimi.services.ai.azure.com/openai/v1"),
    ],
)
async def test_aresponses_sends_the_declared_reasoning_effort_level_rounded_up(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    model: str,
    api_base: str,
):
    verbose_logger.addHandler(caplog.handler)
    verbose_logger.propagate = False
    verbose_logger.setLevel(logging.INFO)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(url__regex=rf"{api_base}/responses.*").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_declared_effort", "my-kimi"))
    )

    response: Final = await litellm.aresponses(
        model=model,
        api_base=api_base,
        api_key="fake-api-key",
        input="hi",
        reasoning={"effort": "minimal", "summary": "auto"},
        model_info={"id": "kimi-1", "reasoning_effort_levels": ["low", "high", "max", "none"]},
        litellm_metadata={"model_group": "kimi-k3"},
    )

    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == {"effort": "low", "summary": "auto"}
    assert response.output[0].content[0].text == "Done."
    assert [
        (
            getattr(record, "reasoning_effort_deployment_id"),
            getattr(record, "reasoning_effort_model_group"),
            getattr(record, "reasoning_effort_sent"),
        )
        for record in caplog.records
        if hasattr(record, "reasoning_effort_sent")
    ] == [("kimi-1", "kimi-k3", "low")]


def _effort_levels_disabled_by(entry: dict) -> tuple[str, ...]:
    return tuple(
        level for level in ("none", "minimal", "low") if entry.get(f"supports_{level}_reasoning_effort") is False
    )


def _gpt_5_row_disabling_a_level(provider: str) -> tuple[str, str]:
    return next(
        (key.removeprefix(f"{provider}/"), _effort_levels_disabled_by(entry)[0])
        for key, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == provider and "gpt-5" in key and _effort_levels_disabled_by(entry)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, api_base",
    [("openai", "https://gpt5-gateway.example.test/v1"), ("azure", "https://gpt5.openai.azure.com")],
)
async def test_aresponses_sends_a_declared_level_the_model_map_disables(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    provider: str,
    api_base: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    model, level = _gpt_5_row_disabling_a_level(provider)
    upstream: Final = respx_mock.post(url__regex=rf"{api_base}/.*responses.*").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_declared_disabled", model))
    )
    request: Final = {
        "model": f"{provider}/{model}",
        "api_base": api_base,
        "api_version": "2025-04-01-preview",
        "api_key": "fake-api-key",
        "input": "hi",
        "reasoning": {"effort": level},
    }

    with pytest.raises(litellm.UnsupportedParamsError):
        await litellm.aresponses(**request, model_info={"id": "undeclared"})
    await litellm.aresponses(**request, model_info={"id": "declared", "reasoning_effort_levels": [level, "high"]})

    assert upstream.call_count == 1
    assert json.loads(upstream.calls[0].request.read())["reasoning"] == {"effort": level}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment, base_model, reasoning, fields_reaching_azure",
    [
        ("responses-deployment", "azure/gpt-5.6-terra", {"effort": "low"}, {"reasoning": {"effort": "low"}}),
        (
            "responses-deployment",
            "azure/gpt-5.6-terra",
            {"effort": "none"},
            {"reasoning": {"effort": "none"}, "temperature": 0.5, "top_p": 0.9},
        ),
        ("responses-deployment", "azure/gpt-5.6-terra", {"effort": "minimal"}, {}),
        ("responses-deployment", "gpt-5.6-terra", {"effort": "low"}, {"reasoning": {"effort": "low"}}),
        (
            "responses-deployment",
            "custom-pricing-key",
            {"effort": "low"},
            {"reasoning": {"effort": "low"}, "temperature": 0.5, "top_p": 0.9},
        ),
        ("responses-deployment", "azure/eu/gpt-5.2", None, {"temperature": 0.5, "top_p": 0.9}),
        (
            "responses-deployment",
            "azure/us/gpt-5.4-mini",
            {"effort": "none"},
            {"reasoning": {"effort": "none"}, "temperature": 0.5, "top_p": 0.9},
        ),
        ("responses-deployment", "azure/eu/gpt-5.4-mini", {"effort": "low"}, {"reasoning": {"effort": "low"}}),
        (
            "responses-deployment",
            "custom-pricing/gpt-5.6-terra",
            {"effort": "low"},
            {"reasoning": {"effort": "low"}, "temperature": 0.5, "top_p": 0.9},
        ),
        ("responses-deployment", "azure/o3", None, {"temperature": 0.5, "top_p": 0.9}),
        (
            "gpt-5.6-terra",
            "azure/gpt-5",
            {"effort": "none"},
            {"reasoning": {"effort": "none"}, "temperature": 0.5, "top_p": 0.9},
        ),
        ("gpt-5-traffic-split", "azure/gpt-4.1", None, {}),
    ],
    ids=[
        "alias-of-gpt-5-reasoning",
        "alias-of-gpt-5-not-reasoning",
        "alias-of-gpt-5-with-an-effort-it-lacks",
        "alias-with-unprefixed-base-model",
        "alias-with-uncatalogued-base-model",
        "alias-of-regional-gpt-5-not-reasoning-by-default",
        "alias-of-regional-gpt-5-not-reasoning",
        "alias-of-regional-gpt-5-reasoning",
        "alias-with-uncatalogued-base-model-ending-in-a-model-name",
        "alias-of-o-series-keeps-the-name-rules",
        "gpt-5-name-keeps-its-own-effort-levels",
        "gpt-5-name-keeps-its-own-sampling-rules",
    ],
)
@pytest.mark.parametrize("base_model_from", ["model_info", "base_model"])
async def test_azure_responses_sampling_check_reads_the_deployment_base_model(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: str,
    base_model: str,
    reasoning: dict[str, str] | None,
    fields_reaching_azure: dict[str, object],
    base_model_from: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    api_base: Final = "https://sampling.openai.azure.com"
    upstream: Final = respx_mock.post(url__regex=rf"{api_base}/.*responses.*").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_azure_sampling", deployment))
    )
    await litellm.aresponses(
        model=f"azure/{deployment}",
        api_base=api_base,
        api_version="2025-04-01-preview",
        api_key="fake-api-key",
        input="hi",
        drop_params=True,
        temperature=0.5,
        top_p=0.9,
        **({} if reasoning is None else {"reasoning": reasoning}),
        **(
            {"model_info": {"base_model": base_model}}
            if base_model_from == "model_info"
            else {"base_model": base_model}
        ),
    )

    assert json.loads(upstream.calls[0].request.read()) == {
        "model": deployment,
        "input": "hi",
        **fields_reaching_azure,
    }


@pytest.mark.asyncio
async def test_foundry_responses_effort_check_reads_the_deployment_base_model(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    model, refused_level = _gpt_5_row_disabling_a_level("azure_ai")
    api_base: Final = "https://foundry-qa.services.ai.azure.com"
    upstream: Final = respx_mock.post(url__regex=rf"{api_base}/openai/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_foundry_alias", model))
    )
    request: Final = {
        "model": "azure_ai/responses-deployment",
        "api_base": api_base,
        "api_key": "fake-api-key",
        "input": "hi",
        "model_info": {"base_model": f"azure_ai/{model}"},
    }

    with pytest.raises(litellm.UnsupportedParamsError):
        await litellm.aresponses(**request, reasoning={"effort": refused_level})
    await litellm.aresponses(**request, reasoning={"effort": refused_level}, drop_params=True)
    await litellm.aresponses(**request, reasoning={"effort": "medium"})

    assert [json.loads(call.request.read()).get("reasoning") for call in upstream.calls] == [
        None,
        {"effort": "medium"},
    ]


@pytest.mark.asyncio
async def test_aresponses_forwards_prompt_managed_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    from litellm.responses.main import _AsyncPromptManagementOutcome

    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_prompt_effort", "gpt-5.4"))
    )

    response: Final = await litellm.aresponses(
        model="openai/gpt-5.4",
        input="hi",
        _async_prompt_merged_params=_AsyncPromptManagementOutcome(
            merged_optional_params={"reasoning_effort": 5}, deployment_model_info=None
        ),
    )

    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == {"effort": 5}
    assert "reasoning_effort" not in request_body
    assert response.output[0].content[0].text == "Done."


@pytest.mark.asyncio
async def test_aresponses_forwards_prompt_managed_reasoning_dict(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    from litellm.responses.main import _AsyncPromptManagementOutcome

    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_prompt_reasoning", "gpt-5.4"))
    )

    response: Final = await litellm.aresponses(
        model="openai/gpt-5.4",
        input="hi",
        _async_prompt_merged_params=_AsyncPromptManagementOutcome(
            merged_optional_params={"reasoning": {"effort": "high", "summary": "detailed"}}, deployment_model_info=None
        ),
    )

    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["reasoning"] == {"effort": "high", "summary": "detailed"}
    assert response.output[0].content[0].text == "Done."


@pytest.mark.asyncio
async def test_aresponses_keeps_include_obfuscation_in_stream_options():
    """include_obfuscation is a valid Responses API stream option and must survive the include_usage strip."""
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(
            _minimal_responses_api_payload("resp_stream_options_obfuscation", "gpt-5.5"), 200
        )

        await litellm.aresponses(
            model="openai/gpt-5.5",
            api_key="fake-api-key",
            input="hi",
            stream_options={"include_usage": True, "include_obfuscation": False},
        )

        mock_post.assert_called_once()
        post_kwargs = mock_post.call_args.kwargs
        request_body = post_kwargs["json"] if "json" in post_kwargs else json.loads(post_kwargs["data"])
        assert request_body["stream_options"] == {"include_obfuscation": False}


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [True, "true"])
async def test_aresponses_request_level_drop_params_drops_bedrock_mantle_service_tier(
    monkeypatch,
    drop_params,
):
    """
    Request-level drop_params=True (as the proxy injects for agentic CLIs) must
    reach the provider config so bedrock_mantle strips the unsupported
    service_tier before the request hits the wire.
    """
    monkeypatch.setattr(litellm, "drop_params", False)

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(
            _minimal_responses_api_payload("resp_mantle_tier_test", "openai.gpt-5.5"),
            200,
        )

        await litellm.aresponses(
            model="bedrock_mantle/openai.gpt-5.5",
            api_key="fake-bearer-token",
            aws_region_name="us-east-1",
            input="hi",
            service_tier="priority",
            drop_params=drop_params,
        )

        mock_post.assert_called_once()
        post_kwargs = mock_post.call_args.kwargs
        request_body = post_kwargs["json"] if "json" in post_kwargs else json.loads(post_kwargs["data"])
        assert "service_tier" not in request_body


@pytest.mark.asyncio
async def test_aresponses_bedrock_mantle_service_tier_raises_without_drop_params(
    monkeypatch,
):
    """
    Without drop_params, an unsupported service_tier must fail fast with an
    error that names drop_params instead of sending a request Mantle rejects.
    """
    monkeypatch.setattr(litellm, "drop_params", False)

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        with pytest.raises(litellm.BadRequestError) as excinfo:
            await litellm.aresponses(
                model="bedrock_mantle/openai.gpt-5.5",
                api_key="fake-bearer-token",
                aws_region_name="us-east-1",
                input="hi",
                service_tier="priority",
            )

        mock_post.assert_not_called()
        assert "drop_params" in str(excinfo.value)
        assert "priority" in str(excinfo.value)


async def _aresponses_and_get_request_headers(**request_kwargs) -> dict:
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_headers_test", "gpt-4o"), 200)

        await litellm.aresponses(
            model="openai/gpt-4o",
            api_key="fake-api-key",
            input="hi",
            **request_kwargs,
        )

        mock_post.assert_called_once()
        return dict(mock_post.call_args.kwargs["headers"])


@pytest.mark.asyncio
async def test_aresponses_forwards_client_headers_kwarg_to_provider():
    """
    The proxy passes client headers it forwards (`forward_client_headers_to_llm_api`)
    as a `headers` kwarg; those must reach the provider request.
    """
    request_headers = await _aresponses_and_get_request_headers(headers={"x-my-new-header": "hello-from-client"})

    assert request_headers["x-my-new-header"] == "hello-from-client"


@pytest.mark.asyncio
async def test_aresponses_merges_client_headers_with_extra_headers():
    """
    A `headers` kwarg and an explicit `extra_headers` are merged, with
    `extra_headers` winning on conflicts.
    """
    request_headers = await _aresponses_and_get_request_headers(
        headers={"x-my-new-header": "hello-from-client", "x-shared": "from-client"},
        extra_headers={"x-explicit": "from-caller", "x-shared": "from-caller"},
    )

    assert request_headers["x-my-new-header"] == "hello-from-client"
    assert request_headers["x-explicit"] == "from-caller"
    assert request_headers["x-shared"] == "from-caller"


@pytest.mark.asyncio
async def test_aresponses_client_header_conflict_is_case_insensitive():
    """
    HTTP header names are case-insensitive, so a differently cased client header
    must not survive alongside the explicit `extra_headers` value.
    """
    request_headers = await _aresponses_and_get_request_headers(
        headers={"X-Shared": "from-client"},
        extra_headers={"x-shared": "from-caller"},
    )

    assert [name for name in request_headers if name.lower() == "x-shared"] == ["x-shared"]
    assert request_headers["x-shared"] == "from-caller"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("openai/responses/gpt-5.6", None),
        ("responses/gpt-5.6", "openai"),
    ],
)
async def test_aresponses_strips_responses_routing_prefix_from_openai_model(model, custom_llm_provider):
    """
    `responses/` is LiteLLM routing sugar, never part of the provider model id.
    Deployments configured as openai/responses/<model> reach this path directly via
    /v1/responses and via the /v1/messages adapter (which passes responses/<model>
    with custom_llm_provider="openai"), so both shapes must hit OpenAI as <model>.
    """
    injected_client = AsyncHTTPHandler()
    mock_post = AsyncMock(return_value=MockResponse(_minimal_responses_api_payload("resp_prefix_test", "gpt-5.6"), 200))
    injected_client.post = mock_post

    await litellm.aresponses(
        model=model,
        custom_llm_provider=custom_llm_provider,
        input="ping",
        api_key="sk-test",
        client=injected_client,
    )

    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["url"].endswith("/responses")
    assert mock_post.call_args.kwargs["json"]["model"] == "gpt-5.6"


@pytest.mark.asyncio
async def test_aresponses_websocket_strips_responses_routing_prefix_from_openai_model():
    from unittest.mock import MagicMock

    from litellm.responses.main import _aresponses_websocket

    with patch.object(
        import_module("litellm.responses.main").base_llm_http_handler,
        "async_responses_websocket",
        new_callable=AsyncMock,
    ) as mock_ws:
        await _aresponses_websocket(
            model="openai/responses/gpt-5.6",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
        )

        mock_ws.assert_awaited_once()
        assert mock_ws.call_args.kwargs["model"] == "gpt-5.6"
        assert mock_ws.call_args.kwargs["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_aresponses_websocket_keeps_routing_hints_out_of_the_relay_kwargs():  # test-quality-ok: the relay kwargs are the only place a dropped key is observable; the provider socket behind them is the boundary
    from unittest.mock import MagicMock

    from litellm.responses.main import _aresponses_websocket

    with patch.object(
        import_module("litellm.responses.main").base_llm_http_handler,
        "async_responses_websocket",
        new_callable=AsyncMock,
    ) as mock_ws:
        await _aresponses_websocket(
            model="openai/gpt-5.6",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
            input=[{"type": "message", "role": "user", "content": "hi"}],
            previous_response_id="resp_prev",
            generate=False,
        )

        mock_ws.assert_awaited_once()
        assert "input" not in mock_ws.call_args.kwargs
        assert "previous_response_id" not in mock_ws.call_args.kwargs
        assert "generate" not in mock_ws.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider"),
    (("openai/provider-label-model", "openai"), ("azure/provider-label-model", "azure")),
    ids=("openai", "azure"),
)
async def test_aresponses_websocket_logs_the_provider_inferred_from_the_model(model: str, provider: str) -> None:
    from unittest.mock import MagicMock

    from litellm.responses.main import (
        _aresponses_websocket,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # the private entry is what the proxy calls
        base_llm_http_handler,
    )

    logging_obj: Final = LiteLLMLogging(
        model=model,
        messages=[],
        stream=True,
        call_type="_aresponses_websocket",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="websocket-provider-label",
        function_id="websocket-provider-label",
    )

    with patch.object(base_llm_http_handler, "async_responses_websocket", new_callable=AsyncMock):
        await _aresponses_websocket(
            model=model,
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=logging_obj,
        )

    assert logging_obj.model_call_details["litellm_params"]["custom_llm_provider"] == provider


_STRIPPED_WS_INPUT = [{"role": "user", "content": "hi"}]
_ORIGINAL_WS_INPUT = [
    {"type": "reasoning", "id": "rs_1", "encrypted_content": "blob-from-a-removed-deployment", "summary": []},
    *_STRIPPED_WS_INPUT,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_aresponses_websocket_forwards_the_routed_input_in_the_first_frame(
    nested: bool,
):  # test-quality-ok: the first frame handed to the relay is the only place the routed input is observable before the provider socket
    from unittest.mock import MagicMock

    from litellm.responses.main import _aresponses_websocket

    body = {"model": "gpt-5.6", "input": _ORIGINAL_WS_INPUT, "store": False}
    first_message = json.dumps(
        {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}
    )

    with patch.object(
        import_module("litellm.responses.main").base_llm_http_handler,
        "async_responses_websocket",
        new_callable=AsyncMock,
    ) as mock_ws:
        await _aresponses_websocket(
            model="openai/gpt-5.6",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
            input=list(_STRIPPED_WS_INPUT),
            first_message=first_message,
        )

    forwarded = json.loads(mock_ws.call_args.kwargs["first_message"])
    container = forwarded["response"] if nested else forwarded
    assert container["input"] == _STRIPPED_WS_INPUT
    assert container["store"] is False
    assert container["model"] == "gpt-5.6"
    assert forwarded["type"] == "response.create"


@pytest.mark.asyncio
async def test_aresponses_websocket_forwards_the_first_frame_verbatim_when_routing_left_the_input_alone():  # test-quality-ok: the relay kwargs are the boundary; byte-identical passthrough is only observable there
    from unittest.mock import MagicMock

    from litellm.responses.main import _aresponses_websocket

    first_message = '{"type": "response.create", "model": "gpt-5.6",  "input": [{"role": "user", "content": "hi"}]}'

    with patch.object(
        import_module("litellm.responses.main").base_llm_http_handler,
        "async_responses_websocket",
        new_callable=AsyncMock,
    ) as mock_ws:
        await _aresponses_websocket(
            model="openai/gpt-5.6",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
            input=list(_STRIPPED_WS_INPUT),
            first_message=first_message,
        )

    assert mock_ws.call_args.kwargs["first_message"] == first_message


_INJECTION_POINT_INPUT = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "hi"}]
_SYSTEM_POINT = {"location": "message", "role": "system"}
_USER_POINT = {"location": "message", "role": "user"}
_SYSTEM_INJECTION_POINT = [_SYSTEM_POINT]
_ANTHROPIC_MESSAGES_PAYLOAD = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5",
    "content": [{"type": "text", "text": "Done."}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


def _sent_body(mock_post) -> dict:
    kwargs = mock_post.call_args.kwargs
    return kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])


@pytest.mark.asyncio
async def test_aresponses_injection_point_marks_input_text_on_gpt_5_6():
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_pcb_async", "gpt-5.6"), 200)

        await litellm.aresponses(
            model="openai/gpt-5.6",
            api_key="fake-api-key",
            input=copy.deepcopy(_INJECTION_POINT_INPUT),
            cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        )

        body = _sent_body(mock_post)
        assert body["input"][0]["content"][0] == {
            "type": "input_text",
            "text": "You are terse.",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }
        assert body["input"][1] == {"role": "user", "content": "hi"}
        assert body["prompt_cache_options"] == {"mode": "implicit"}


def test_responses_injection_point_marks_input_text_on_gpt_5_6():
    with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post") as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_pcb_sync", "gpt-5.6"), 200)

        litellm.responses(
            model="openai/gpt-5.6",
            api_key="fake-api-key",
            input=copy.deepcopy(_INJECTION_POINT_INPUT),
            cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        )

        body = _sent_body(mock_post)
        assert body["input"][0]["content"][0] == {
            "type": "input_text",
            "text": "You are terse.",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }
        assert body["input"][1] == {"role": "user", "content": "hi"}
        assert body["prompt_cache_options"] == {"mode": "implicit"}


@pytest.mark.asyncio
async def test_aresponses_injection_point_sends_nothing_extra_below_gpt_5_6():
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_pcb_old", "gpt-4.1"), 200)

        await litellm.aresponses(
            model="openai/gpt-4.1",
            api_key="fake-api-key",
            input=copy.deepcopy(_INJECTION_POINT_INPUT),
            cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        )

        body = _sent_body(mock_post)
        assert body["input"] == _INJECTION_POINT_INPUT
        assert "prompt_cache_options" not in body
        assert "cache_control" not in json.dumps(body)


@pytest.mark.asyncio
async def test_aresponses_ignores_a_client_sent_base_model_stamp_on_an_injection_point(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    api_base: Final = "https://example.databricks.test/serving-endpoints"
    upstream: Final = respx_mock.post(f"{api_base}/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_forged", "databricks-gpt-oss-20b"))
    )

    for point in (_SYSTEM_POINT, {**_SYSTEM_POINT, "_litellm_base_model": "databricks/databricks-claude-sonnet-4-5"}):
        await litellm.aresponses(
            model="databricks/databricks-gpt-oss-20b",
            api_base=api_base,
            api_key="fake-databricks-api-key",
            input=[
                {"role": "system", "content": [{"type": "input_text", "text": "You are terse."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit"}}
                    ],
                },
            ],
            cache_control_injection_points=[point],
        )

    plain_request, stamped_request = (json.loads(call.request.read())["input"] for call in upstream.calls)
    assert stamped_request == plain_request


@pytest.fixture
def _no_openai_api_base_override(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)


_CUSTOM_API_BASE = "http://127.0.0.1:9/v1"


async def _aresponses_body_with_system_point(**request_kwargs) -> dict:
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_pcb_gate", "gpt-5.6"), 200)
        await litellm.aresponses(
            api_key="fake-api-key",
            input=copy.deepcopy(_INJECTION_POINT_INPUT),
            cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
            **request_kwargs,
        )
        return _sent_body(mock_post)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_openai_api_base_override")
async def test_aresponses_litellm_proxy_target_sends_no_openai_markers():
    body = await _aresponses_body_with_system_point(model="litellm_proxy/gpt-5.6", api_base=_CUSTOM_API_BASE)
    assert body["input"] == _INJECTION_POINT_INPUT
    assert "prompt_cache_options" not in body


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_openai_api_base_override")
async def test_aresponses_custom_api_base_sends_no_openai_markers():
    body = await _aresponses_body_with_system_point(model="gpt-5.6", api_base=_CUSTOM_API_BASE)
    assert body["input"] == _INJECTION_POINT_INPUT
    assert "prompt_cache_options" not in body


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_openai_api_base_override")
async def test_aresponses_custom_api_base_opts_in_through_prompt_cache_options():
    body = await _aresponses_body_with_system_point(
        model="gpt-5.6", api_base=_CUSTOM_API_BASE, prompt_cache_options={"mode": "explicit"}
    )
    assert body["input"][0]["content"][0] == {
        "type": "input_text",
        "text": "You are terse.",
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }
    assert body["prompt_cache_options"] == {"mode": "explicit"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_openai_api_base_override")
async def test_aresponses_regional_openai_api_base_marks_input_text():
    body = await _aresponses_body_with_system_point(model="gpt-5.6", api_base="https://eu.api.openai.com/v1")
    assert body["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert body["prompt_cache_options"] == {"mode": "implicit"}


@pytest.mark.usefixtures("_no_openai_api_base_override")
def test_responses_custom_base_url_sends_no_openai_markers():
    with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post") as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_pcb_gate_base_url", "gpt-5.6"), 200)

        litellm.responses(
            model="gpt-5.6",
            api_key="fake-api-key",
            base_url=_CUSTOM_API_BASE,
            input=copy.deepcopy(_INJECTION_POINT_INPUT),
            cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        )

        body = _sent_body(mock_post)
        assert body["input"] == _INJECTION_POINT_INPUT
        assert "prompt_cache_options" not in body


@pytest.mark.usefixtures("_no_openai_api_base_override")
def test_responses_custom_api_base_sends_no_openai_markers():
    with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post") as mock_post:
        mock_post.return_value = MockResponse(_minimal_responses_api_payload("resp_pcb_gate_sync", "gpt-5.6"), 200)

        litellm.responses(
            model="gpt-5.6",
            api_key="fake-api-key",
            api_base=_CUSTOM_API_BASE,
            input=copy.deepcopy(_INJECTION_POINT_INPUT),
            cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        )

        body = _sent_body(mock_post)
        assert body["input"] == _INJECTION_POINT_INPUT
        assert "prompt_cache_options" not in body


@pytest.mark.asyncio
async def test_injection_points_still_reach_a_native_responses_provider():
    """Providers that serve Responses natively never reach the chat-completions bridge,
    so this layer is their only chance to inject and must keep doing so."""
    injected_client = AsyncHTTPHandler()
    mock_post = AsyncMock(return_value=MockResponse(_minimal_responses_api_payload("resp_native", "gpt-5.6"), 200))
    injected_client.post = mock_post

    await litellm.aresponses(
        model="openai/gpt-5.6",
        api_key="fake-api-key",
        input=copy.deepcopy(_INJECTION_POINT_INPUT),
        cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        client=injected_client,
    )

    body = _sent_body(mock_post)
    assert body["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "cache_control_injection_points" not in body


@pytest.mark.asyncio
async def test_injection_points_reach_a_provider_prefixed_native_responses_model():
    """Bedrock Mantle resolves its Responses config from the price map by bare model name,
    so predicting the bridge with the ``bedrock_mantle/``-prefixed name read as bridged and
    deferred the system point to a chat-completions pass this native path never runs."""
    injected_client = AsyncHTTPHandler()
    mock_post = AsyncMock(
        return_value=MockResponse(_minimal_responses_api_payload("resp_mantle", "openai.gpt-5.6-sol"), 200)
    )
    injected_client.post = mock_post

    await litellm.aresponses(
        model="bedrock_mantle/openai.gpt-5.6-sol",
        api_key="fake-bearer-token",
        aws_region_name="us-east-1",
        input=copy.deepcopy(_INJECTION_POINT_INPUT),
        cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        client=injected_client,
    )

    assert mock_post.call_args.kwargs["url"].endswith("/openai/v1/responses")
    body = _sent_body(mock_post)
    assert body["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert body["prompt_cache_options"] == {"mode": "implicit"}
    assert "cache_control_injection_points" not in body


@pytest.mark.asyncio
async def test_injection_points_reach_a_foundry_deployment_of_an_openai_model(monkeypatch):
    """The router hands this layer the provider it resolved with the deployment's api_base, but the
    hook reads the provider from the request kwargs, which never carry it, and resolving
    ``azure_ai/gpt-6-astra`` by name alone reads the ambient ``AZURE_AI_API_BASE``, so next to an
    Azure OpenAI one the Foundry deployment got Anthropic marks the Responses transform then stripped."""
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://other-deployment.openai.azure.com")
    injected_client = AsyncHTTPHandler()
    mock_post = AsyncMock(return_value=MockResponse(_minimal_responses_api_payload("resp_foundry", "gpt-6-astra"), 200))
    injected_client.post = mock_post

    await litellm.aresponses(
        model="azure_ai/gpt-6-astra",
        custom_llm_provider="azure_ai",
        api_key="fake-api-key",
        api_base="https://foundry.services.ai.azure.com",
        input=copy.deepcopy(_INJECTION_POINT_INPUT),
        cache_control_injection_points=copy.deepcopy(_SYSTEM_INJECTION_POINT),
        client=injected_client,
    )

    body = _sent_body(mock_post)
    assert body["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert body["prompt_cache_options"] == {"mode": "implicit"}
    assert "cache_control_injection_points" not in body


async def _bridged_body(mock_post, *, points, input, instructions="You are a documentation assistant."):
    injected_client = AsyncHTTPHandler()
    injected_client.post = mock_post

    await litellm.aresponses(
        model="anthropic/claude-sonnet-4-5",
        api_key="fake-api-key",
        instructions=instructions,
        input=copy.deepcopy(input),
        cache_control_injection_points=copy.deepcopy(points),
        client=injected_client,
    )
    return _sent_body(mock_post)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        pytest.param("hi", id="string-content"),
        pytest.param([{"type": "input_text", "text": "hi there friend"}], id="list-content"),
    ],
)
@pytest.mark.parametrize(
    "points",
    [
        pytest.param([_SYSTEM_POINT], id="system-only"),
        pytest.param([_USER_POINT, _SYSTEM_POINT], id="mixed-user-and-system"),
    ],
)
async def test_instructions_are_marked_when_the_bridge_builds_the_system_message(points, content):
    """The system prompt lives in `instructions`, which is not a message until the bridge
    builds one, so the point targeting it matches nothing at the Responses layer.

    Carrying it forward is what marks it at all. Carrying it *stamped* is what keeps a
    second point that did match from stranding it: without the stamp the next pass reads
    litellm's own marks as client breakpoints and stands the whole configuration down.
    """
    mock_post = AsyncMock(return_value=MockResponse(_ANTHROPIC_MESSAGES_PAYLOAD, 200))
    body = await _bridged_body(mock_post, points=points, input=[{"role": "user", "content": content}])

    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
@pytest.mark.parametrize("instructions", [None, "You are a documentation assistant."])
async def test_positional_points_address_the_input_item_the_caller_indexed(instructions):
    """`index` counts the caller's `input` items, and the Responses layer is where that
    list still is, so a matched positional point must be spent there and never re-resolved
    against the bridge's list, where the system message shifts every ordinal by one."""
    mock_post = AsyncMock(return_value=MockResponse(_ANTHROPIC_MESSAGES_PAYLOAD, 200))
    body = await _bridged_body(
        mock_post,
        points=[{"location": "message", "index": 0}],
        input=[{"role": "user", "content": [{"type": "input_text", "text": "hi there friend"}]}],
        instructions=instructions,
    )

    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    if instructions:
        assert "cache_control" not in json.dumps(body["system"])


@pytest.mark.asyncio
async def test_out_of_bounds_positional_points_are_not_revived_by_a_longer_list():
    """An ordinal addresses the list in front of the pass that reads it.

    Carrying one forward would re-resolve it against the bridge's longer list, where an
    index that named nothing in the caller's `input` can land on a real message -- the
    system prompt included. Positional points are resolved where they were written or not
    at all.
    """
    mock_post = AsyncMock(return_value=MockResponse(_ANTHROPIC_MESSAGES_PAYLOAD, 200))
    body = await _bridged_body(
        mock_post,
        points=[{"location": "message", "index": 1}],
        input=[{"role": "user", "content": [{"type": "input_text", "text": "only item"}]}],
    )

    assert "cache_control" not in json.dumps(body["system"])
    assert "cache_control" not in json.dumps(body["messages"])


def _four_user_turns() -> list:
    return [
        item
        for i in range(4)
        for item in (
            {"role": "user", "content": [{"type": "input_text", "text": f"msg{i}"}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": f"reply{i}", "annotations": []}]},
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "points,instructions,system_marked,marked_messages",
    [
        pytest.param([_SYSTEM_POINT, _USER_POINT], "You are terse.", True, [0, 2, 4], id="earlier-point-wins"),
        pytest.param([_USER_POINT, _SYSTEM_POINT], "You are terse.", False, [0, 2, 4, 6], id="reversed-order-reverses"),
        pytest.param([_USER_POINT, _SYSTEM_POINT], None, False, [0, 2, 4, 6], id="target-never-built-costs-nothing"),
    ],
)
async def test_config_order_decides_who_wins_the_shared_breakpoint_budget(
    points, instructions, system_marked, marked_messages
):
    """Injection points are honoured in config order, earlier ones winning scarce slots.

    A role-targeted point is placed a pass later than a positional one, so the four
    breakpoints it competes for are shared across both passes. Every role point being
    settled in the pass that holds the final list -- rather than the earlier pass holding
    a slot for one it cannot place -- is what keeps that competition ordered in both
    directions, and what stops a point whose target is never built from costing anything.
    """
    mock_post = AsyncMock(return_value=MockResponse(_ANTHROPIC_MESSAGES_PAYLOAD, 200))
    body = await _bridged_body(mock_post, points=points, input=_four_user_turns(), instructions=instructions)

    assert ("cache_control" in json.dumps(body.get("system", []))) is system_marked
    assert [i for i, msg in enumerate(body["messages"]) if "cache_control" in json.dumps(msg)] == marked_messages


@pytest.mark.asyncio
async def test_a_native_responses_provider_places_every_point_itself():
    """A provider serving Responses natively gets no second pass.

    This layer is the last one that can place anything, so handing a point forward here
    drops it -- and an unmatchable point must not cost a matching one its slot either.
    The request has to be known to be bridged before anything is deferred.
    """
    input_items = _four_user_turns()

    async def _marked_indices(points):
        injected_client = AsyncHTTPHandler()
        mock_post = AsyncMock(return_value=MockResponse(_minimal_responses_api_payload("resp_native", "gpt-5.6"), 200))
        injected_client.post = mock_post
        await litellm.aresponses(
            model="openai/gpt-5.6",
            api_key="fake-api-key",
            input=copy.deepcopy(input_items),
            cache_control_injection_points=copy.deepcopy(points),
            client=injected_client,
        )
        body = _sent_body(mock_post)
        return [i for i, item in enumerate(body["input"]) if "prompt_cache_breakpoint" in json.dumps(item)]

    user_only = await _marked_indices([_USER_POINT])
    # The system point can never match here: nothing turns `instructions` into a message
    # on the native path, so it must not cost the user point a slot.
    with_unmatchable_system = await _marked_indices([_SYSTEM_POINT, _USER_POINT])

    assert user_only == [0, 2, 4, 6]
    assert with_unmatchable_system == user_only


_CLAUDE_COMPACTION_ITEM: Final = {
    "type": "compaction",
    "id": "cmp_claude",
    "encrypted_content": json.dumps({"type": "compaction", "content": "The user's cat is named Biscuit."}),
}
_OPENAI_COMPACTION_ITEM: Final = {"type": "compaction", "id": "cmp_openai", "encrypted_content": "gAAAAABopaque"}
_HISTORY: Final = (
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "My cat is named Biscuit."},
    {"role": "assistant", "content": "Noted."},
)
_NEXT_TURN: Final = {"role": "user", "content": "What is my cat's name?"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "upstream_url"),
    [
        pytest.param(litellm.aresponses, "https://api.openai.com/v1/responses", id="create"),
        pytest.param(litellm.acompact_responses, "https://api.openai.com/v1/responses/compact", id="compact"),
    ],
)
@pytest.mark.parametrize(
    ("compaction_item", "sent_input"),
    [
        (
            _CLAUDE_COMPACTION_ITEM,
            [
                _HISTORY[0],
                {"role": "user", "content": "The user's cat is named Biscuit.", "type": "message"},
                _NEXT_TURN,
            ],
        ),
        (_OPENAI_COMPACTION_ITEM, [*_HISTORY, _OPENAI_COMPACTION_ITEM, _NEXT_TURN]),
    ],
)
async def test_aresponses_sends_a_claude_compaction_item_to_openai_as_its_summary(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    call: Callable[..., Awaitable[object]],
    upstream_url: str,
    compaction_item: dict[str, str],
    sent_input: list[dict[str, str]],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(upstream_url).mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_compacted", "gpt-5.6"))
    )

    await call(model="openai/gpt-5.6", api_key="fake-api-key", input=[*_HISTORY, compaction_item, _NEXT_TURN])

    assert json.loads(upstream.calls[0].request.read())["input"] == sent_input


_THOUGHT_SIGNATURE: Final = "CsEBAXLI2nwGemini0signature+b64/" * 12
_SIGNED_CALL_ID: Final = f"call_7__thought__{_THOUGHT_SIGNATURE}"
_WEATHER_QUESTION: Final = {"role": "user", "content": "What is the weather in Tokyo?"}
_GEMINI_CALL_FIELDS: Final = {
    "type": "function_call",
    "name": "get_weather",
    "arguments": '{"city": "Tokyo"}',
    "status": "completed",
}


def _gemini_call(call_id: str, provider_fields: Mapping[str, str] | None) -> Mapping[str, object]:
    return {
        **_GEMINI_CALL_FIELDS,
        "id": f"fc_{call_id}",
        "call_id": call_id,
        **({} if provider_fields is None else {"provider_specific_fields": dict(provider_fields)}),
    }


def _weather_result(call_id: str) -> Mapping[str, str]:
    return {"type": "function_call_output", "call_id": call_id, "output": '{"temp_c": 18}'}


_UNSIGNED_REPLAY: Final = [
    _WEATHER_QUESTION,
    {**_GEMINI_CALL_FIELDS, "id": "fc_call_7", "call_id": "call_7"},
    _weather_result("call_7"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "upstream_url"),
    [
        pytest.param(litellm.aresponses, "https://api.openai.com/v1/responses", id="create"),
        pytest.param(litellm.acompact_responses, "https://api.openai.com/v1/responses/compact", id="compact"),
    ],
)
@pytest.mark.parametrize(
    ("gemini_call", "result_call_id"),
    [
        pytest.param(
            _gemini_call(_SIGNED_CALL_ID, {"thought_signature": _THOUGHT_SIGNATURE}),
            _SIGNED_CALL_ID,
            id="gemini-output-item",
        ),
        pytest.param(_gemini_call(_SIGNED_CALL_ID, None), _SIGNED_CALL_ID, id="client-dropped-provider-fields"),
        pytest.param(
            _gemini_call("call_7", {"thought_signature": _THOUGHT_SIGNATURE}),
            "call_7",
            id="signature-kept-out-of-tool-call-id",
        ),
        pytest.param(
            ResponseFunctionToolCall.model_validate(
                _gemini_call(_SIGNED_CALL_ID, {"thought_signature": _THOUGHT_SIGNATURE})
            ),
            _SIGNED_CALL_ID,
            id="sdk-output-item",
        ),
    ],
)
async def test_aresponses_sends_a_gemini_function_call_to_openai_without_its_thought_signature(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    call: Callable[..., Awaitable[object]],
    upstream_url: str,
    gemini_call: object,
    result_call_id: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(upstream_url).mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_replayed", "gpt-6.2-sol"))
    )
    replay: Final = [_WEATHER_QUESTION, gemini_call, _weather_result(result_call_id)]
    replay_before_call: Final = copy.deepcopy(replay)

    await call(model="openai/gpt-6.2-sol", api_key="fake-api-key", input=replay)

    assert json.loads(upstream.calls[0].request.read())["input"] == _UNSIGNED_REPLAY
    assert replay == replay_before_call


@pytest.mark.asyncio
async def test_aresponses_sends_a_gemini_function_call_in_an_input_tuple_to_openai_without_its_thought_signature(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_replayed", "gpt-6.2-sol"))
    )

    await litellm.aresponses(
        model="openai/gpt-6.2-sol",
        api_key="fake-api-key",
        input=(
            _WEATHER_QUESTION,
            _gemini_call(_SIGNED_CALL_ID, {"thought_signature": _THOUGHT_SIGNATURE}),
            _weather_result(_SIGNED_CALL_ID),
        ),
    )

    assert json.loads(upstream.calls[0].request.read())["input"] == _UNSIGNED_REPLAY


@pytest.mark.asyncio
async def test_aresponses_drops_every_provider_field_of_a_gemini_function_call_sent_to_openai(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_replayed", "gpt-6.2-sol"))
    )
    gemini_call: Final = _gemini_call(_SIGNED_CALL_ID, {"thought_signature": _THOUGHT_SIGNATURE, "region": "eu"})

    await litellm.aresponses(
        model="openai/gpt-6.2-sol",
        api_key="fake-api-key",
        input=[_WEATHER_QUESTION, gemini_call, _weather_result(_SIGNED_CALL_ID)],
    )

    assert json.loads(upstream.calls[0].request.read())["input"][1] == _UNSIGNED_REPLAY[1]


@pytest.mark.asyncio
async def test_aresponses_leaves_a_malformed_item_for_openai_to_reject_while_unsigning_the_rest(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            400, json={"error": {"message": "Invalid 'input[1]'", "type": "invalid_request_error", "code": None}}
        )
    )

    with pytest.raises(litellm.BadRequestError, match="Invalid 'input\\[1\\]'"):
        await litellm.aresponses(
            model="openai/gpt-6.2-sol",
            api_key="fake-api-key",
            input=[_WEATHER_QUESTION, "stray text", _weather_result(_SIGNED_CALL_ID)],
        )

    assert json.loads(upstream.calls[0].request.read())["input"] == [
        _WEATHER_QUESTION,
        "stray text",
        _weather_result("call_7"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        pytest.param("litellm_proxy/gemini-3.8-flash", id="gemini-name"),
        pytest.param("litellm_proxy/team-fast-model", id="alias-without-gemini-in-its-name"),
    ],
)
async def test_aresponses_replays_the_thought_signature_to_a_litellm_proxy_target(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://gateway.example.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_gemini", "gemini-3.8-flash"))
    )
    replay: Final = [
        _WEATHER_QUESTION,
        _gemini_call(_SIGNED_CALL_ID, {"thought_signature": _THOUGHT_SIGNATURE}),
        _weather_result(_SIGNED_CALL_ID),
    ]

    await litellm.aresponses(
        model=model,
        api_base="https://gateway.example.com/v1",
        api_key="fake-api-key",
        input=replay,
    )

    sent_input: Final = json.loads(upstream.calls[0].request.read())["input"]
    assert [item.get("call_id") for item in sent_input] == [None, _SIGNED_CALL_ID, _SIGNED_CALL_ID]
    assert sent_input[1]["provider_specific_fields"] == {"thought_signature": _THOUGHT_SIGNATURE}


def test_non_streamed_response_ignores_a_stream_timeout_it_never_uses() -> None:
    answer: Final = json.dumps(_minimal_responses_api_payload("resp_unstreamed", "gpt-5.6")).encode()
    client: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=answer)))
    )

    response: Final = litellm.responses(
        model="openai/gpt-5.6", input="hi", stream_timeout="unset", api_key="fake-key", client=client
    )

    assert response.output[0].content[0].text == "Done."


def test_faked_stream_accepts_a_text_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "slow-faked-responses-model",
        {"litellm_provider": "openai", "mode": "responses", "supports_native_streaming": False},
    )
    answer: Final = json.dumps(_minimal_responses_api_payload("resp_faked", "slow-faked-responses-model")).encode()

    response: Final = litellm.responses(
        model="openai/slow-faked-responses-model",
        input="hi",
        stream=True,
        timeout=str(UPSTREAM_FIRST_BYTE_SECONDS * 2),
        stream_timeout=STREAM_TIMEOUT_SECONDS,
        api_key="fake-key",
        client=slow_upstream_sync_client(answer),
    )

    assert [event.response.output[0].content[0].text for event in response if event.type == "response.completed"] == [
        "Done."
    ]


async def _invoke_responses(sync_mode: bool, model: str, pricing: Mapping[str, float]) -> ResponsesAPIResponse:
    response: Final = (
        litellm.responses(model=model, input="hi", **pricing)
        if sync_mode
        else await litellm.aresponses(model=model, input="hi", **pricing)
    )
    assert isinstance(response, ResponsesAPIResponse)
    return response


def _response_cost(response: ResponsesAPIResponse) -> float:
    hidden_params: Final[dict[str, float]] = getattr(response, "_hidden_params")
    return hidden_params["response_cost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", (True, False))
@pytest.mark.parametrize("model", ("openai/gpt-5.4-nano", "openai/custom-priced-model-not-in-cost-map"))
async def test_responses_bills_per_call_custom_pricing_from_usage(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, sync_mode: bool, model: str
):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model_cost: Final[dict[str, object]] = getattr(litellm, "model_cost")
    monkeypatch.setattr(litellm, "model_cost", dict(model_cost))
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_custom_price", model.split("/")[1]))
    )
    pricing: Final = {"input_cost_per_token": 1e-5, "output_cost_per_token": 2e-5}

    response: Final = await _invoke_responses(sync_mode, model, pricing)

    assert response.usage is not None
    expected: Final = (
        response.usage.input_tokens * pricing["input_cost_per_token"]
        + response.usage.output_tokens * pricing["output_cost_per_token"]
    )
    assert math.isclose(_response_cost(response), expected)


_REPORTED_RESPONSE_COST: Final = 0.0137
_PRICED_AT_DEPLOYMENT_PRICES: Final = 10 * 1e-5 + 5 * 2e-5


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", (True, False))
@pytest.mark.parametrize(
    ("bill_provider_reported_cost", "billed"),
    ((True, _REPORTED_RESPONSE_COST), (False, _PRICED_AT_DEPLOYMENT_PRICES)),
    ids=("opted-in", "not-opted-in"),
)
async def test_responses_bill_the_reported_usage_cost_over_deployment_prices_only_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    bill_provider_reported_cost: bool,
    billed: float,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    payload: Final = _minimal_responses_api_payload("resp_reported_cost", "custom-priced-model-not-in-cost-map")
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            200, json={**payload, "usage": {**payload["usage"], "cost": _REPORTED_RESPONSE_COST}}
        )
    )

    response: Final = await _invoke_responses(
        sync_mode,
        "openai/custom-priced-model-not-in-cost-map",
        {
            "input_cost_per_token": 1e-5,
            "output_cost_per_token": 2e-5,
            "bill_provider_reported_cost": bill_provider_reported_cost,
        },
    )

    assert math.isclose(_response_cost(response), billed)
    assert "bill_provider_reported_cost" not in json.loads(route.calls.last.request.content)


class _BilledResponseCost(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.response_cost: object = None
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: Mapping[str, Mapping[str, object]], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.response_cost = kwargs["standard_logging_object"]["response_cost"]
        self.logged.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("response", "stream"))
@pytest.mark.parametrize(
    ("bill_provider_reported_cost", "billed"),
    ((True, _REPORTED_RESPONSE_COST), (False, _PRICED_AT_DEPLOYMENT_PRICES)),
    ids=("opted-in", "not-opted-in"),
)
async def test_a_proxy_routed_responses_call_bills_the_reported_cost_only_when_the_deployment_opts_in(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    stream: bool,
    bill_provider_reported_cost: bool,
    billed: float,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    recorder: Final = _BilledResponseCost()
    proxy_logger, _ = litellm.utils.function_setup(
        "aresponses",
        litellm.utils.Rules(),
        datetime(2026, 1, 1),
        model="responses-router",
        input="hi",
        stream=stream,
        callbacks=[recorder],
        litellm_call_id="proxy-opened-call",
    )
    payload: Final = _minimal_responses_api_payload("resp_reported_cost", "gpt-6.3-astra")
    reported: Final = {**payload, "usage": {**payload["usage"], "cost": _REPORTED_RESPONSE_COST}}
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=(
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(
                    f"event: {kind}\ndata: {json.dumps({'type': kind, 'response': reported})}\n\n"
                    for kind in ("response.created", "response.completed")
                ),
            )
            if stream
            else httpx.Response(200, json=reported)
        )
    )

    result: Final = await litellm.aresponses(
        model="openai/gpt-6.3-astra",
        input="hi",
        stream=stream,
        input_cost_per_token=1e-5,
        output_cost_per_token=2e-5,
        bill_provider_reported_cost=bill_provider_reported_cost,
        litellm_logging_obj=proxy_logger,
    )
    if stream:
        async for _ in result:
            pass
    await asyncio.wait_for(recorder.logged.wait(), timeout=5)

    assert recorder.response_cost == pytest.approx(billed)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", (True, False))
@pytest.mark.parametrize(
    ("bill_provider_reported_cost", "billed"),
    ((True, _REPORTED_RESPONSE_COST), (False, _PRICED_AT_DEPLOYMENT_PRICES)),
    ids=("opted-in", "not-opted-in"),
)
async def test_responses_bridged_to_an_anthropic_deployment_bill_the_reported_usage_cost_only_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    bill_provider_reported_cost: bool,
    billed: float,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_bridged",
                "type": "message",
                "role": "assistant",
                "model": "model-the-router-picked",
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5, "cost": _REPORTED_RESPONSE_COST},
            },
        )
    )

    response: Final = await _invoke_responses(
        sync_mode,
        "anthropic/model-the-router-picked",
        {
            "api_key": "test-key",
            "input_cost_per_token": 1e-5,
            "output_cost_per_token": 2e-5,
            "bill_provider_reported_cost": bill_provider_reported_cost,
        },
    )

    assert math.isclose(_response_cost(response), billed)


@pytest.mark.asyncio
async def test_concurrent_responses_calls_keep_their_own_per_call_prices(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-api-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    model: Final = "openai/gpt-5.4-nano"
    model_cost: Final[dict[str, object]] = getattr(litellm, "model_cost")
    cost_map_row_before: Final = copy.deepcopy(model_cost.get(model))
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_concurrent", "gpt-5.4-nano"))
    )
    rates: Final = ((1e-5, 2e-5), (3e-5, 4e-5))

    responses: Final = await asyncio.gather(
        *(
            _invoke_responses(False, model, {"input_cost_per_token": in_rate, "output_cost_per_token": out_rate})
            for in_rate, out_rate in rates
        )
    )

    for response, (in_rate, out_rate) in zip(responses, rates, strict=True):
        assert response.usage is not None
        assert math.isclose(
            _response_cost(response), response.usage.input_tokens * in_rate + response.usage.output_tokens * out_rate
        )
    assert model_cost.get(model) == cost_map_row_before


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("api_base", "explicit_header", "expected_session"),
    [
        ("https://opencode.ai/inference/go/openai/v1", None, "conversation-123"),
        ("https://opencode.ai/inference/go/openai/v1", "caller-override", "caller-override"),
        ("https://other.example/v1", None, None),
    ],
)
@pytest.mark.asyncio
async def test_responses_opencode_session_header(
    asynchronous: bool, stream: bool, api_base: str, explicit_header: str | None, expected_session: str | None
) -> None:
    received: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    payload: Final = _minimal_responses_api_payload("resp_test", "gpt-6-luna")

    def respond(request: httpx.Request) -> httpx.Response:
        received.put_nowait(request)
        return (
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(
                    f"event: {kind}\ndata: {json.dumps({'type': kind, 'response': payload})}\n\n"
                    for kind in ("response.created", "response.completed")
                ),
            )
            if stream
            else httpx.Response(200, json=payload)
        )

    args: Final = {
        "model": "openai/gpt-6-luna",
        "input": "hello",
        "api_base": api_base,
        "api_key": "test-key",
        "litellm_session_id": "conversation-123",
        "stream": stream,
        "extra_headers": {"X-OpenCode-Session": explicit_header} if explicit_header else {"x-existing": "unchanged"},
    }
    if asynchronous:
        async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        try:
            response: Final = await litellm.aresponses(**args, client=async_client)
            if stream:
                events: Final = tuple([event.type async for event in response])
                assert "response.completed" in events
            else:
                assert response.output[0].content[0].text == "Done."
        finally:
            await async_client.close()
    else:
        sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
        try:
            result: Final = litellm.responses(**args, client=sync_client)
            if stream:
                assert "response.completed" in tuple(event.type for event in result)
            else:
                assert result.output[0].content[0].text == "Done."
        finally:
            sync_client.close()
    sent: Final = received.get_nowait()
    assert str(sent.url) == f"{api_base}/responses"
    assert sent.headers.get("x-opencode-session") == expected_session
    assert sent.headers["authorization"] == "Bearer test-key"
    assert json.loads(sent.content) == {"model": "gpt-6-luna", "input": "hello", "stream": stream}
    assert received.empty()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("source", ["OPENAI_BASE_URL", "OPENAI_API_BASE", "litellm.api_base"])
@pytest.mark.parametrize("explicit_base", [None, "https://other.example/v1"])
@pytest.mark.asyncio
async def test_responses_opencode_session_uses_effective_destination(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    asynchronous: bool,
    source: str,
    explicit_base: str | None,
) -> None:
    default_base: Final = "https://opencode.ai/inference/go/openai/v1"
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", default_base if source == "litellm.api_base" else None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    if source != "litellm.api_base":
        monkeypatch.setenv(source, default_base)
    endpoint: Final = respx_mock.post(f"{explicit_base or default_base}/responses").respond(
        json=_minimal_responses_api_payload("resp_test", "gpt-6-luna")
    )
    args: Final = {
        "model": "openai/gpt-6-luna",
        "input": "hello",
        "api_base": explicit_base,
        "api_key": "test-key",
        "litellm_session_id": "conversation-123",
    }
    response: Final = await litellm.aresponses(**args) if asynchronous else litellm.responses(**args)
    assert response.output[0].content[0].text == "Done."
    assert endpoint.call_count == 1
    sent: Final = endpoint.calls[0].request
    assert sent.headers.get("x-opencode-session") == (None if explicit_base else "conversation-123")
    assert sent.headers["authorization"] == "Bearer test-key"
    assert json.loads(sent.content) == {"model": "gpt-6-luna", "input": "hello"}


_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


@pytest.mark.asyncio
async def test_router_responses_deployment_pricing_keeps_inherited_cache_rates(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model_cost: Final[dict[str, object]] = getattr(litellm, "model_cost")
    monkeypatch.setattr(litellm, "model_cost", dict(model_cost))
    litellm.in_memory_llm_clients_cache.flush_cache()
    rates: Final = {"input_cost_per_token": 1e-5, "output_cost_per_token": 2e-5}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "nano",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "fake-api-key", **rates},
                "model_info": {"id": "nano-deployment"},
            }
        ]
    )
    payload: Final[dict[str, object]] = _minimal_responses_api_payload("resp_router_cache", "gpt-5.4-nano")
    usage: Final = _JSON_OBJECT.validate_python(payload["usage"])
    cached_tokens: Final = 8
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={**payload, "usage": {**usage, "input_tokens_details": {"cached_tokens": cached_tokens}}},
        )
    )

    response: Final = await router.aresponses(model="nano", input="hi")

    assert isinstance(response, ResponsesAPIResponse)
    assert response.usage is not None
    uncached_input: Final = response.usage.input_tokens - cached_tokens
    full_price: Final = (
        response.usage.input_tokens * rates["input_cost_per_token"]
        + response.usage.output_tokens * rates["output_cost_per_token"]
    )
    floor: Final = (
        uncached_input * rates["input_cost_per_token"] + response.usage.output_tokens * rates["output_cost_per_token"]
    )
    assert floor < _response_cost(response) < full_price


@pytest.mark.asyncio
async def test_router_responses_call_bills_the_rates_its_request_sent_over_the_deployments(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model_cost: Final[dict[str, object]] = getattr(litellm, "model_cost")
    monkeypatch.setattr(litellm, "model_cost", dict(model_cost))
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "nano",
                "litellm_params": {
                    "model": "openai/gpt-5.4-nano",
                    "api_key": "fake-api-key",
                    "input_cost_per_token": 1e-5,
                    "output_cost_per_token": 2e-5,
                },
                "model_info": {"id": "nano-request-rates"},
            }
        ]
    )
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_request_rates", "gpt-5.4-nano"))
    )
    request_rates: Final = {"input_cost_per_token": 3e-5, "output_cost_per_token": 4e-5}

    response: Final = await router.aresponses(model="nano", input="hi", **request_rates)

    assert isinstance(response, ResponsesAPIResponse)
    assert response.usage is not None
    assert math.isclose(
        _response_cost(response),
        response.usage.input_tokens * request_rates["input_cost_per_token"]
        + response.usage.output_tokens * request_rates["output_cost_per_token"],
    )


@pytest.mark.asyncio
async def test_router_responses_call_with_client_credentials_and_no_rates_bills_the_providers_total(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openrouter-mini",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-4o-mini",
                    "api_key": "fake-api-key",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                    "configurable_clientside_auth_params": ["api_base"],
                },
                "model_info": {"id": "openrouter-client-credentials"},
            }
        ]
    )
    provider_total: Final = 0.00000315
    payload: Final = _minimal_responses_api_payload("resp_client_credentials", "openai/gpt-4o-mini")
    respx_mock.post("https://client-gateway.example/api/v1/responses").mock(
        return_value=httpx.Response(200, json={**payload, "usage": {**payload["usage"], "cost": provider_total}})
    )

    response: Final = await router.aresponses(
        model="openrouter-mini", input="hi", api_base="https://client-gateway.example/api/v1"
    )

    assert math.isclose(_response_cost(response), provider_total)


@pytest.mark.parametrize(
    "deployment_rates",
    [
        pytest.param({}, id="unpriced_deployment"),
        pytest.param({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, id="priced_deployment"),
    ],
)
@pytest.mark.parametrize(
    "not_a_rate",
    [
        pytest.param({"output_vector_size": 3}, id="output_vector_size"),
        pytest.param({"regional_endpoint_uplift_multiplier": 1.1}, id="regional_endpoint_uplift"),
        pytest.param({"regional_processing_uplift_multiplier_eu": 1.1}, id="regional_processing_uplift_eu"),
        pytest.param({"regional_processing_uplift_multiplier_us": 1.1}, id="regional_processing_uplift_us"),
        pytest.param({"fedramp_uplift_multiplier": 1.1}, id="fedramp_uplift"),
        pytest.param({"background_completion_window_discount_multiplier_2h": 0.7}, id="completion_window_discount"),
    ],
)
@pytest.mark.asyncio
async def test_router_responses_call_sending_no_rate_bills_the_providers_total(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_rates: dict[str, float],
    not_a_rate: dict[str, float],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openrouter-llama",
                "litellm_params": {
                    "model": "openrouter/meta-llama/llama-3.1-8b-instruct",
                    "api_key": "fake-api-key",
                    **deployment_rates,
                },
                "model_info": {"id": "openrouter-no-rate-sent"},
            }
        ]
    )
    provider_total: Final = 0.0000027
    payload: Final = _minimal_responses_api_payload("resp_no_rate_sent", "meta-llama/llama-3.1-8b-instruct")
    respx_mock.post("https://openrouter.ai/api/v1/responses").mock(
        return_value=httpx.Response(200, json={**payload, "usage": {**payload["usage"], "cost": provider_total}})
    )

    response: Final = await router.aresponses(model="openrouter-llama", input="hi", **not_a_rate)

    assert math.isclose(_response_cost(response), provider_total)


@pytest.mark.parametrize(
    "sent_with_request",
    [
        pytest.param({}, id="nothing_sent"),
        pytest.param({"api_key": "callers-own-key"}, id="callers_own_key"),
        pytest.param({"regional_processing_uplift_multiplier_eu": 1.1}, id="uplift_only"),
        pytest.param(
            {"api_key": "callers-own-key", "regional_processing_uplift_multiplier_eu": 1.1},
            id="callers_own_key_and_uplift",
        ),
    ],
)
@pytest.mark.parametrize(
    ("model", "stated_cost", "provider_total"),
    [
        pytest.param("xai/grok-4-fast", {"cost_in_usd_ticks": 7116000}, 0.0007116, id="xai"),
        pytest.param(
            "perplexity/sonar", {"cost": {"total_cost": 0.00002, "currency": "USD"}}, 0.00002, id="perplexity"
        ),
    ],
)
@pytest.mark.asyncio
async def test_custom_priced_router_responses_call_sending_no_rate_bills_the_cost_xai_or_perplexity_stated(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    model: str,
    stated_cost: dict[str, object],
    provider_total: float,
    sent_with_request: dict[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "custom-priced",
                "litellm_params": {
                    "model": model,
                    "api_key": "fake-api-key",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                    "configurable_clientside_auth_params": ["api_key"],
                },
                "model_info": {"id": "custom-priced-stated-cost"},
            }
        ]
    )
    payload: Final = _minimal_responses_api_payload("resp_stated_cost", model.split("/", 1)[1])
    respx_mock.post(url__regex=r".*/responses").mock(
        return_value=httpx.Response(200, json={**payload, "usage": {**payload["usage"], **stated_cost}})
    )

    response: Final = await router.aresponses(model="custom-priced", input="hi", **sent_with_request)

    assert math.isclose(_response_cost(response), provider_total)


@pytest.mark.asyncio
async def test_custom_priced_router_responses_call_bills_its_deployments_rates_when_perplexity_states_a_negative_cost(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "custom-priced",
                "litellm_params": {
                    "model": "perplexity/sonar",
                    "api_key": "fake-api-key",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                    "configurable_clientside_auth_params": ["api_key"],
                },
                "model_info": {"id": "custom-priced-negative-stated-cost"},
            }
        ]
    )
    payload: Final = _minimal_responses_api_payload("resp_negative_stated_cost", "sonar")
    usage: Final = payload["usage"]
    respx_mock.post(url__regex=r".*/responses").mock(
        return_value=httpx.Response(
            200, json={**payload, "usage": {**usage, "cost": {"total_cost": -1000, "currency": "USD"}}}
        )
    )

    response: Final = await router.aresponses(model="custom-priced", input="hi", api_key="callers-own-key")

    assert math.isclose(_response_cost(response), usage["input_tokens"] * 0.001 + usage["output_tokens"] * 0.002)


@pytest.mark.asyncio
async def test_responses_call_no_router_served_bills_the_providers_total_when_its_model_info_has_the_price_mark(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    provider_total: Final = 0.0000027
    payload: Final = _minimal_responses_api_payload("resp_no_router", "meta-llama/llama-3.1-8b-instruct")
    respx_mock.post("https://openrouter.ai/api/v1/responses").mock(
        return_value=httpx.Response(200, json={**payload, "usage": {**payload["usage"], "cost": provider_total}})
    )

    response: Final = await litellm.aresponses(
        model="openrouter/meta-llama/llama-3.1-8b-instruct",
        input="hi",
        api_key="fake-api-key",
        model_info={"id": "abc123", "_request_set_prices": True},
    )

    assert math.isclose(_response_cost(response), provider_total)


@pytest.mark.parametrize("region", ["eu", "us"])
@pytest.mark.asyncio
async def test_router_responses_call_bills_the_regional_uplift_its_request_sent(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, region: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "regional-gpt",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{region}.api.openai.com/v1",
                    "api_key": "fake-api-key",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
                "model_info": {"id": f"regional-uplift-sent-{region}"},
            }
        ]
    )
    respx_mock.post(f"https://{region}.api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_uplift_sent", "gpt-4o-mini"))
    )
    uplift: Final = 2.0

    without_uplift: Final = await router.aresponses(model="regional-gpt", input="hi")
    with_uplift: Final = await router.aresponses(
        model="regional-gpt", input="hi", **{f"regional_processing_uplift_multiplier_{region}": uplift}
    )

    assert _response_cost(without_uplift) > 0
    assert math.isclose(_response_cost(with_uplift), uplift * _response_cost(without_uplift))


def test_responses_with_a_call_id_that_is_not_a_string_still_sends_the_request(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_wrong_typed_call_id", "gpt-4o"))
    )

    response: Final = litellm.responses(model="openai/gpt-4o", input="hi", api_key="sk-test", litellm_call_id=123)

    assert isinstance(response, ResponsesAPIResponse)
    assert json.loads(route.calls.last.request.content) == {"model": "gpt-4o", "input": "hi"}


def test_responses_with_litellm_metadata_that_is_not_a_mapping_raises_the_same_attribute_error(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_minimal_responses_api_payload("resp_wrong_typed_metadata", "gpt-4o"))
    )

    with pytest.raises(AttributeError, match="'str' object has no attribute 'get'"):
        litellm.responses(model="openai/gpt-4o", input="hi", api_key="sk-test", litellm_metadata="not-a-mapping")


@pytest.mark.asyncio
async def test_aresponses_websocket_refuses_a_user_api_key_dict_without_auth_attributes_before_the_relay() -> None:
    from unittest.mock import MagicMock

    from litellm.responses.main import (
        _aresponses_websocket,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # the private entry is what the proxy calls
    )

    with patch.object(
        import_module("litellm.responses.main").base_llm_http_handler,
        "async_responses_websocket",
        new_callable=AsyncMock,
    ) as relay:
        with pytest.raises(AttributeError, match="api_key"):
            await _aresponses_websocket(
                model="openai/gpt-5.6",
                websocket=MagicMock(),
                api_key="sk-test",
                litellm_logging_obj=MagicMock(async_failure_handler=AsyncMock()),
                user_api_key_dict={"user_id": "plain-dict"},
            )
        refused_relay_calls: Final = relay.await_count

        outcome: Final = await _aresponses_websocket(
            model="openai/gpt-5.6",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
            user_api_key_dict=None,
        )

    assert refused_relay_calls == 0
    assert outcome is relay.return_value
    assert relay.call_args.kwargs["user_api_key_dict"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("response", "stream"))
async def test_a_responses_fallback_from_an_opted_in_deployment_is_billed_at_its_own_prices(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    recorder: Final = _BilledResponseCost()
    proxy_logger, _ = litellm.utils.function_setup(
        "aresponses",
        litellm.utils.Rules(),
        datetime(2026, 1, 1),
        model="responses-router",
        input="hi",
        stream=stream,
        callbacks=[recorder],
        litellm_call_id="proxy-opened-call",
    )
    payload: Final = _minimal_responses_api_payload("resp_reported_cost", "gpt-6.3-astra")
    reported: Final = {**payload, "usage": {**payload["usage"], "cost": _REPORTED_RESPONSE_COST}}
    respx_mock.post("http://limited.test/v1/responses").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down", "type": "rate_limit_error"}})
    )
    respx_mock.post("http://priced.test/v1/responses").mock(
        return_value=(
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(
                    f"event: {kind}\ndata: {json.dumps({'type': kind, 'response': reported})}\n\n"
                    for kind in ("response.created", "response.completed")
                ),
            )
            if stream
            else httpx.Response(200, json=reported)
        )
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "responses-router",
                "litellm_params": {
                    "model": "openai/gpt-6.3-astra",
                    "api_base": "http://limited.test/v1",
                    "api_key": "test-key",
                    "bill_provider_reported_cost": True,
                },
            },
            {
                "model_name": "priced-fallback",
                "litellm_params": {
                    "model": "openai/gpt-6.3-astra",
                    "api_base": "http://priced.test/v1",
                    "api_key": "test-key",
                    "input_cost_per_token": 1e-5,
                    "output_cost_per_token": 2e-5,
                },
            },
        ],
        fallbacks=[{"responses-router": ["priced-fallback"]}],
        num_retries=0,
    )

    result: Final = await router.aresponses(
        model="responses-router", input="hi", stream=stream, litellm_logging_obj=proxy_logger
    )
    if stream:
        async for _ in result:
            pass
    await asyncio.wait_for(recorder.logged.wait(), timeout=5)

    assert recorder.response_cost == pytest.approx(_PRICED_AT_DEPLOYMENT_PRICES)


async def _billed_routed_compaction(*deployments: Mapping[str, object]) -> object:
    recorder: Final = _BilledResponseCost()
    proxy_logger, _ = litellm.utils.function_setup(
        "acompact_responses",
        litellm.utils.Rules(),
        datetime(2026, 1, 1),
        model="responses-router",
        input="hi",
        callbacks=[recorder],
        litellm_call_id="proxy-opened-call",
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": name, "litellm_params": dict(params)} for name, params in deployments],
        fallbacks=[{"responses-router": ["priced-fallback"]}],
        num_retries=0,
    )

    await router.acompact_responses(model="responses-router", input="hi", litellm_logging_obj=proxy_logger)
    await asyncio.wait_for(recorder.logged.wait(), timeout=5)

    return recorder.response_cost


def _compaction_reporting_a_cost(respx_mock: respx.MockRouter, api_base: str) -> None:
    payload: Final = _minimal_responses_api_payload("resp_compacted", "gpt-6.3-astra")
    respx_mock.post(f"{api_base}/responses/compact").mock(
        return_value=httpx.Response(
            200, json={**payload, "usage": {**payload["usage"], "cost": _REPORTED_RESPONSE_COST}}
        )
    )


_PRICED_DEPLOYMENT: Final = MappingProxyType(
    {
        "model": "openai/gpt-6.3-astra",
        "api_key": "test-key",
        "input_cost_per_token": 1e-5,
        "output_cost_per_token": 2e-5,
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bill_provider_reported_cost", "billed"),
    ((True, _REPORTED_RESPONSE_COST), (False, _PRICED_AT_DEPLOYMENT_PRICES)),
    ids=("opted-in", "not-opted-in"),
)
async def test_a_routed_compaction_bills_the_reported_cost_only_when_the_deployment_opts_in(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, bill_provider_reported_cost: bool, billed: float
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    _compaction_reporting_a_cost(respx_mock, "http://compact.test/v1")

    cost: Final = await _billed_routed_compaction(
        (
            "responses-router",
            {
                **_PRICED_DEPLOYMENT,
                "api_base": "http://compact.test/v1",
                "bill_provider_reported_cost": bill_provider_reported_cost,
            },
        )
    )

    assert cost == pytest.approx(billed)


@pytest.mark.asyncio
async def test_a_compaction_fallback_from_an_opted_in_deployment_is_billed_at_its_own_prices(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("http://limited.test/v1/responses/compact").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down", "type": "rate_limit_error"}})
    )
    _compaction_reporting_a_cost(respx_mock, "http://priced.test/v1")

    cost: Final = await _billed_routed_compaction(
        (
            "responses-router",
            {**_PRICED_DEPLOYMENT, "api_base": "http://limited.test/v1", "bill_provider_reported_cost": True},
        ),
        ("priced-fallback", {**_PRICED_DEPLOYMENT, "api_base": "http://priced.test/v1"}),
    )

    assert cost == pytest.approx(_PRICED_AT_DEPLOYMENT_PRICES)
