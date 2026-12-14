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

XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"
TEST_API_KEY = "test-xai-key"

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


def _xai_tool_sse_bytes() -> bytes:
    chunks = (
        {
            "id": "chatcmpl-xai-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "grok-3",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_xai_1",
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
            "id": "chatcmpl-xai-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "grok-3",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Denver"}'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-xai-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "grok-3",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    frames = tuple(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("xai/grok-3", {}, "grok-3"),
        ("grok-3", {"custom_llm_provider": "xai"}, "grok-3"),
    ],
)
def test_xai_completion_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", TEST_API_KEY)
    upstream = {
        **openai_chat_response(
            content="Grok reply",
            model=expected_wire_model,
            prompt_tokens=15,
            completion_tokens=7,
        ),
        "usage": {
            "prompt_tokens": 15,
            "completion_tokens": 7,
            "total_tokens": 22,
            "cost_in_usd_ticks": 500000,
        },
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(XAI_CHAT_URL).mock(return_value=httpx.Response(200, json=upstream))

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Hello Grok"}],
            max_tokens=128,
            temperature=0.4,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert response.choices[0].message.content == "Grok reply"
    assert response.usage.prompt_tokens == 15
    assert response.usage.completion_tokens == 7
    assert getattr(response.usage, "cost", None) == pytest.approx(500000 / 1e10)


def test_xai_tool_calls_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", TEST_API_KEY)
    tool_resp = openai_chat_response(
        content="",
        model="grok-3",
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_xai_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Miami"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(XAI_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_resp),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_xai_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model="xai/grok-3",
            messages=[{"role": "user", "content": "Weather in Miami?"}],
            tools=[WEATHER_TOOL],
            tool_choice="auto",
        )
        stream_chunks = list(
            litellm.completion(
                model="xai/grok-3",
                messages=[{"role": "user", "content": "Weather in Denver?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [WEATHER_TOOL]
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"city": "Miami"}

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Denver"}


@pytest.mark.asyncio
async def test_xai_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Hello", " Grok"), model="grok-3")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(XAI_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="xai/grok-3",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="xai/grok-3",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Hello Grok"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Hello Grok"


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
def test_xai_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("XAI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(XAI_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"xai {status_code}"}})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model="xai/grok-3",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
