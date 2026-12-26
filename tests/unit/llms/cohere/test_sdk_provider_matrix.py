from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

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
from tests._support.sdk_blackbox import disable_aiohttp_transport

COHERE_V2_CHAT_URL = "https://api.cohere.com/v2/chat"
COHERE_V1_CHAT_URL = "https://api.cohere.ai/v1/chat"
COHERE_V2_EMBED_URL = "https://api.cohere.ai/v2/embed"
COHERE_V2_RERANK_URL = "https://api.cohere.com/v2/rerank"
TEST_API_KEY = "test-cohere-key"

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


def _cohere_v2_chat_response(
    *,
    text: str = "Hello from Cohere v2",
    finish_reason: str = "COMPLETE",
    input_tokens: int = 11,
    output_tokens: int = 6,
    tool_calls: Sequence[Mapping[str, object]] | None = None,
    citations: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    message: dict[str, object] = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
    }
    if tool_calls is not None:
        message["tool_calls"] = list(tool_calls)
    if citations is not None:
        message["citations"] = list(citations)
    return {
        "id": "cohere-v2-resp-1",
        "finish_reason": finish_reason,
        "message": message,
        "usage": {
            "billed_units": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            "tokens": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    }


def _cohere_v2_sse_bytes(tokens: Sequence[str] = ("Hello", " Cohere")) -> bytes:
    events = (
        *(
            {
                "type": "content-delta",
                "index": 0,
                "delta": {"message": {"content": {"text": token}}},
            }
            for token in tokens
        ),
        {
            "event": "message-end",
            "data": {
                "delta": {
                    "finish_reason": "COMPLETE",
                    "usage": {"tokens": {"input_tokens": 9, "output_tokens": 4}},
                }
            },
        },
    )
    return "".join(f"{json.dumps(event)}\n" for event in events).encode("utf-8")


def _cohere_v2_tool_sse_bytes() -> bytes:
    events = (
        {
            "type": "tool-call-start",
            "index": 0,
            "delta": {
                "message": {
                    "tool_calls": {
                        "id": "call_cohere_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": '},
                    }
                }
            },
        },
        {
            "type": "tool-call-delta",
            "index": 0,
            "delta": {
                "message": {
                    "tool_calls": {
                        "function": {"arguments": '"Berlin"}'},
                    }
                }
            },
        },
        {"type": "tool-call-end", "index": 0},
        {
            "event": "message-end",
            "data": {
                "delta": {
                    "finish_reason": "TOOL_CALL",
                    "usage": {"tokens": {"input_tokens": 12, "output_tokens": 8}},
                }
            },
        },
    )
    return "".join(f"{json.dumps(event)}\n" for event in events).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("cohere/command-a-03-2025", {}, "command-a-03-2025"),
        ("cohere_chat/command-a-03-2025", {}, "command-a-03-2025"),
        ("command-a-03-2025", {"custom_llm_provider": "cohere"}, "command-a-03-2025"),
        ("command-a-03-2025", {"custom_llm_provider": "cohere_chat"}, "command-a-03-2025"),
    ],
)
def test_cohere_v2_chat_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(COHERE_V2_CHAT_URL).mock(
            return_value=httpx.Response(200, json=_cohere_v2_chat_response())
        )

        response = litellm.completion(
            model=model_arg,
            messages=[
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello"},
            ],
            max_tokens=150,
            temperature=0.4,
            top_p=0.85,
            stop=["STOP"],
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert request.headers["request-source"] == "unspecified:litellm"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["max_tokens"] == 150
    assert body["temperature"] == 0.4
    assert body["p"] == 0.85
    assert body["stop_sequences"] == ["STOP"]
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
    ]

    assert response.choices[0].message.content == "Hello from Cohere v2"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 11
    assert response.usage.completion_tokens == 6
    assert response.usage.total_tokens == 17


def test_cohere_v2_tool_calls_request_response_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    tool_response = _cohere_v2_chat_response(
        text="",
        finish_reason="TOOL_CALL",
        tool_calls=[
            {
                "id": "call_cohere_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "London"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(COHERE_V2_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_response),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_cohere_v2_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model="cohere_chat/command-a-03-2025",
            messages=[{"role": "user", "content": "Weather in London?"}],
            tools=[WEATHER_TOOL],
            tool_choice="required",
        )
        stream_chunks = list(
            litellm.completion(
                model="cohere_chat/command-a-03-2025",
                messages=[{"role": "user", "content": "Weather in Berlin?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [WEATHER_TOOL]
    assert body["tool_choice"] == "REQUIRED"

    assert response.choices[0].finish_reason == "tool_calls"
    tool_calls = response.choices[0].message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].id == "call_cohere_01"
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "London"}

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert built.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Berlin"}


@pytest.mark.asyncio
async def test_cohere_v2_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    sse_payload = _cohere_v2_sse_bytes(("Hello", " Cohere"))
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(COHERE_V2_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_payload),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_payload),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="cohere/command-a-03-2025",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="cohere_chat/command-a-03-2025",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Hello Cohere"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Hello Cohere"


def test_cohere_v1_chat_route_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    v1_json = {
        "response_id": "cohere-v1-1",
        "text": "Hello from Cohere v1",
        "finish_reason": "COMPLETE",
        "meta": {"billed_units": {"input_tokens": 7, "output_tokens": 5}},
    }
    v1_stream = (
        json.dumps({"event_type": "text-generation", "text": "Part 1 "})
        + "\n"
        + json.dumps({"event_type": "text-generation", "text": "Part 2"})
        + "\n"
        + json.dumps({"event_type": "stream-end", "is_finished": True, "finish_reason": "COMPLETE"})
        + "\n"
    ).encode("utf-8")
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(COHERE_V1_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=v1_json),
                httpx.Response(200, headers={"content-type": "application/stream+json"}, content=v1_stream),
            ]
        )

        response = litellm.completion(
            model="cohere_chat/v1/command-r-plus",
            messages=[
                {"role": "system", "content": "System preamble"},
                {"role": "user", "content": "First question"},
            ],
        )
        stream_chunks = list(
            litellm.completion(
                model="cohere_chat/v1/command-r-plus",
                messages=[{"role": "user", "content": "Stream v1"}],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["message"] == "First question"
    assert response.choices[0].message.content == "Hello from Cohere v1"
    assert response.usage.prompt_tokens == 7
    assert response.usage.completion_tokens == 5
    assert "".join(c.choices[0].delta.content or "" for c in stream_chunks) == "Part 1 Part 2"


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs"),
    [
        ("cohere/embed-english-v3.0", {}),
        ("embed-english-v3.0", {"custom_llm_provider": "cohere"}),
    ],
)
def test_cohere_embedding(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
) -> None:
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(COHERE_V2_EMBED_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "emb-1",
                    "embeddings": {"float": [[0.1, 0.2, 0.3]]},
                    "meta": {"billed_units": {"input_tokens": 4}},
                },
            )
        )

        response = litellm.embedding(
            model=model_arg,
            input=["hello world"],
            **extra_kwargs,
        )

    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "embed-english-v3.0"
    assert body["texts"] == ["hello world"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert response.usage.prompt_tokens == 4


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs"),
    [
        ("cohere/rerank-v3.5", {}),
        ("rerank-v3.5", {"custom_llm_provider": "cohere"}),
    ],
)
def test_cohere_rerank(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
) -> None:
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(COHERE_V2_RERANK_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "rerank-1",
                    "results": [
                        {"index": 1, "relevance_score": 0.95},
                        {"index": 0, "relevance_score": 0.2},
                    ],
                    "meta": {"billed_units": {"search_units": 1}},
                },
            )
        )

        response = litellm.rerank(
            model=model_arg,
            query="capital of France",
            documents=["Berlin is in Germany", "Paris is the capital of France"],
            top_n=2,
            **extra_kwargs,
        )

    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "rerank-v3.5"
    assert body["query"] == "capital of France"
    assert body["top_n"] == 2
    assert len(response.results) == 2
    assert response.results[0]["index"] == 1
    assert response.results[0]["relevance_score"] == 0.95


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
def test_cohere_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("COHERE_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(COHERE_V2_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"message": f"cohere {status_code}"})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model="cohere/command-a-03-2025",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
