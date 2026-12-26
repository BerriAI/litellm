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

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TEST_API_KEY = "test-groq-key"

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


def _groq_tool_sse_bytes() -> bytes:
    chunks = (
        {
            "id": "chatcmpl-groq-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_groq_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": '},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-groq-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Austin"}'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-groq-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "llama-3.3-70b-versatile",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    frames = tuple(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("groq/llama-3.3-70b-versatile", {}, "llama-3.3-70b-versatile"),
        ("llama-3.3-70b-versatile", {"custom_llm_provider": "groq"}, "llama-3.3-70b-versatile"),
    ],
)
def test_groq_completion_request_transform_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(GROQ_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="Fast Groq reply",
                    model=expected_wire_model,
                    prompt_tokens=9,
                    completion_tokens=4,
                ),
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "function_call": None},
                {"role": "user", "content": "How are you?"},
            ],
            max_tokens=64,
            temperature=0.2,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert "function_call" not in body["messages"][1]
    assert response.choices[0].message.content == "Fast Groq reply"
    assert response.usage.prompt_tokens == 9
    assert response.usage.completion_tokens == 4


def test_groq_tool_calls_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", TEST_API_KEY)
    tool_resp = openai_chat_response(
        content="",
        model="llama-3.3-70b-versatile",
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_groq_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Seattle"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(GROQ_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_resp),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_groq_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model="groq/llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Weather in Seattle?"}],
            tools=[WEATHER_TOOL],
            tool_choice="auto",
        )
        stream_chunks = list(
            litellm.completion(
                model="groq/llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "Weather in Austin?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [WEATHER_TOOL]
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"city": "Seattle"}

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Austin"}


@pytest.mark.asyncio
async def test_groq_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Fast", " stream"), model="llama-3.3-70b-versatile")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(GROQ_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="groq/llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="groq/llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Fast stream"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Fast stream"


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
def test_groq_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(GROQ_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"groq {status_code}"}})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model="groq/llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
