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

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/beta/chat/completions"
TEST_API_KEY = "test-deepseek-key"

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


def _deepseek_reasoning_sse_bytes() -> bytes:
    chunks = (
        {
            "id": "chatcmpl-ds-r1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-reasoner",
            "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "Think 1. "}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-ds-r1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-reasoner",
            "choices": [{"index": 0, "delta": {"reasoning_content": "Think 2."}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-ds-r1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-reasoner",
            "choices": [{"index": 0, "delta": {"content": "Answer is 42."}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-ds-r1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-reasoner",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    )
    frames = tuple(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


def _deepseek_tool_sse_bytes() -> bytes:
    chunks = (
        {
            "id": "chatcmpl-ds-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_ds_1",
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
            "id": "chatcmpl-ds-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Beijing"}'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-ds-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-chat",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    frames = tuple(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("deepseek/deepseek-chat", {}, "deepseek-chat"),
        ("deepseek-chat", {"custom_llm_provider": "deepseek"}, "deepseek-chat"),
    ],
)
def test_deepseek_completion_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(DEEPSEEK_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="DeepSeek reply",
                    model=expected_wire_model,
                    prompt_tokens=10,
                    completion_tokens=4,
                ),
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Hello DeepSeek"}],
            max_tokens=128,
            temperature=0.5,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["max_tokens"] == 128
    assert body["temperature"] == 0.5
    assert response.choices[0].message.content == "DeepSeek reply"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 4


def test_deepseek_reasoning_content_and_thinking_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_API_KEY)
    reasoner_response = {
        "id": "chatcmpl-ds-reason-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "42",
                    "reasoning_content": "6 times 7 equals 42.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30},
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(DEEPSEEK_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=reasoner_response),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_deepseek_reasoning_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model="deepseek/deepseek-reasoner",
            messages=[{"role": "user", "content": "What is 6 * 7?"}],
            reasoning_effort="high",
        )
        stream_chunks = list(
            litellm.completion(
                model="deepseek/deepseek-reasoner",
                messages=[{"role": "user", "content": "Stream reasoning"}],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "42"
    assert response.choices[0].message.reasoning_content == "6 times 7 equals 42."

    assert "".join(getattr(c.choices[0].delta, "reasoning_content", None) or "" for c in stream_chunks) == (
        "Think 1. Think 2."
    )
    assert "".join(c.choices[0].delta.content or "" for c in stream_chunks) == "Answer is 42."


def test_deepseek_tool_calls_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_API_KEY)
    tool_resp = openai_chat_response(
        content="",
        model="deepseek-chat",
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_ds_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Shanghai"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(DEEPSEEK_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_resp),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_deepseek_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model="deepseek/deepseek-chat",
            messages=[{"role": "user", "content": "Weather in Shanghai?"}],
            tools=[WEATHER_TOOL],
            tool_choice="auto",
        )
        stream_chunks = list(
            litellm.completion(
                model="deepseek/deepseek-chat",
                messages=[{"role": "user", "content": "Weather in Beijing?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [WEATHER_TOOL]
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"city": "Shanghai"}

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Beijing"}


@pytest.mark.asyncio
async def test_deepseek_acompletion_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Async", " DeepSeek"), model="deepseek-chat")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(DEEPSEEK_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=openai_chat_response(content="Async reply", model="deepseek-chat")),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        resp = await litellm.acompletion(
            model="deepseek/deepseek-chat",
            messages=[{"role": "user", "content": "Hi"}],
        )
        stream = await litellm.acompletion(
            model="deepseek/deepseek-chat",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        chunks = [chunk async for chunk in stream]

    assert resp.choices[0].message.content == "Async reply"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Async DeepSeek"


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
def test_deepseek_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(DEEPSEEK_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"deepseek {status_code}"}})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model="deepseek/deepseek-chat",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
