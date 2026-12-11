from __future__ import annotations

import json

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    APIError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_sse_bytes,
)

PERPLEXITY_CHAT_URL = "https://api.perplexity.ai/chat/completions"
PERPLEXITY_ORCHESTRATOR_CHAT_URL = "https://api.perplexity.ai/orchestrator/v1/chat/completions"
TEST_API_KEY = "test-perplexity-key"

WEATHER_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("perplexity/sonar", {}, "sonar"),
        ("sonar", {"custom_llm_provider": "perplexity"}, "sonar"),
    ],
)
def test_perplexity_completion_citations_and_headers(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", TEST_API_KEY)
    upstream = {
        **openai_chat_response(
            content="Paris is the capital of France [1].",
            model=expected_wire_model,
            prompt_tokens=11,
            completion_tokens=8,
        ),
        "citations": ["https://example.com/france"],
        "search_results": [
            {
                "title": "France Overview",
                "url": "https://example.com/france",
                "date": "2026-01-01",
            }
        ],
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(PERPLEXITY_CHAT_URL).mock(return_value=httpx.Response(200, json=upstream))

        response = litellm.completion(
            model=model_arg,
            messages=[
                {"role": "user", "content": "Capital of France?"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "Please cite a source."},
            ],
            max_tokens=128,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert request.headers["x-pplx-integration"] == "litellm"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["messages"][1]["content"] == [{"type": "text", "text": ""}]

    assert response.choices[0].message.content == "Paris is the capital of France [1]."
    assert response.citations == ["https://example.com/france"]
    assert response.search_results == [
        {
            "title": "France Overview",
            "url": "https://example.com/france",
            "date": "2026-01-01",
        }
    ]


@pytest.mark.asyncio
async def test_perplexity_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Sonar", " stream"), model="sonar")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(PERPLEXITY_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="perplexity/sonar",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="perplexity/sonar",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Sonar stream"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Sonar stream"


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("perplexity_orchestrator/anthropic/claude-sonnet-4-5", {}, "anthropic/claude-sonnet-4-5"),
        (
            "anthropic/claude-sonnet-4-5",
            {"custom_llm_provider": "perplexity_orchestrator"},
            "anthropic/claude-sonnet-4-5",
        ),
    ],
)
def test_perplexity_orchestrator_completion_and_tools(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", TEST_API_KEY)
    tool_resp = openai_chat_response(
        content="",
        model=expected_wire_model,
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_orch_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(PERPLEXITY_ORCHESTRATOR_CHAT_URL).mock(
            return_value=httpx.Response(200, json=tool_resp)
        )

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Weather in Rome?"}],
            tools=[WEATHER_TOOL],
            tool_choice="auto",
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["tools"] == [WEATHER_TOOL]
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"city": "Rome"}


@pytest.mark.asyncio
async def test_perplexity_orchestrator_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Orch", " reply"), model="anthropic/claude-sonnet-4-5")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(PERPLEXITY_ORCHESTRATOR_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="perplexity_orchestrator/anthropic/claude-sonnet-4-5",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="perplexity_orchestrator/anthropic/claude-sonnet-4-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Orch reply"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Orch reply"


@pytest.mark.parametrize(
    ("model_arg", "target_url"),
    [
        ("perplexity/sonar", PERPLEXITY_CHAT_URL),
        ("perplexity_orchestrator/anthropic/claude-sonnet-4-5", PERPLEXITY_ORCHESTRATOR_CHAT_URL),
    ],
)
@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, BadRequestError),
        (401, AuthenticationError),
        (403, PermissionDeniedError),
        (404, NotFoundError),
        (429, RateLimitError),
        (500, InternalServerError),
        (529, APIError),
    ],
)
def test_perplexity_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    target_url: str,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(target_url).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"perplexity {status_code}"}})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model=model_arg,
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
