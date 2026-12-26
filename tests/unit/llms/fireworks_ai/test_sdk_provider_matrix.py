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
    openai_embedding_response,
    openai_sse_bytes,
    openai_text_completion_response,
)

FIREWORKS_CHAT_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
FIREWORKS_COMPLETIONS_URL = "https://api.fireworks.ai/inference/v1/completions"
FIREWORKS_EMBED_URL = "https://api.fireworks.ai/inference/v1/embeddings"
FIREWORKS_RERANK_URL = "https://api.fireworks.ai/inference/v1/rerank"
TEST_API_KEY = "test-fireworks-key"
FIREWORKS_MODEL = "accounts/fireworks/models/llama-v3p3-70b-instruct"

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


def _fireworks_tool_sse_bytes() -> bytes:
    chunks = (
        {
            "id": "chatcmpl-fw-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": FIREWORKS_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_fw_1",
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
            "id": "chatcmpl-fw-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": FIREWORKS_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Portland"}'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-fw-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": FIREWORKS_MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    frames = tuple(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        (f"fireworks_ai/{FIREWORKS_MODEL}", {}, FIREWORKS_MODEL),
        (FIREWORKS_MODEL, {"custom_llm_provider": "fireworks_ai"}, FIREWORKS_MODEL),
    ],
)
def test_fireworks_ai_completion_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", TEST_API_KEY)
    upstream = {
        **openai_chat_response(
            content="Fireworks reply",
            model=expected_wire_model,
            prompt_tokens=16,
            completion_tokens=6,
        ),
        "perf_metrics": {"time_to_first_token": 0.05},
        "prompt_token_ids": [1, 2, 3],
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(FIREWORKS_CHAT_URL).mock(return_value=httpx.Response(200, json=upstream))

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Hello Fireworks"}],
            max_tokens=100,
            temperature=0.4,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert response.choices[0].message.content == "Fireworks reply"
    assert response.usage.prompt_tokens == 16
    assert response.usage.completion_tokens == 6
    assert response._hidden_params["fireworks_perf_metrics"] == {"time_to_first_token": 0.05}
    assert response._hidden_params["fireworks_prompt_token_ids"] == [1, 2, 3]


def test_fireworks_ai_tool_calls_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", TEST_API_KEY)
    tool_resp = openai_chat_response(
        content="",
        model=FIREWORKS_MODEL,
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_fw_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Phoenix"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(FIREWORKS_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_resp),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_fireworks_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model=f"fireworks_ai/{FIREWORKS_MODEL}",
            messages=[{"role": "user", "content": "Weather in Phoenix?"}],
            tools=[WEATHER_TOOL],
        )
        stream_chunks = list(
            litellm.completion(
                model=f"fireworks_ai/{FIREWORKS_MODEL}",
                messages=[{"role": "user", "content": "Weather in Portland?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [WEATHER_TOOL]
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"city": "Phoenix"}

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Portland"}


@pytest.mark.asyncio
async def test_fireworks_ai_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Hello", " Fireworks"), model=FIREWORKS_MODEL)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(FIREWORKS_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model=f"fireworks_ai/{FIREWORKS_MODEL}",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model=f"fireworks_ai/{FIREWORKS_MODEL}",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Hello Fireworks"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Hello Fireworks"


def test_fireworks_ai_text_completion_embedding_and_rerank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(FIREWORKS_COMPLETIONS_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_text_completion_response(text=" fireworks text", model=FIREWORKS_MODEL),
            )
        )
        mock_router.post(FIREWORKS_EMBED_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(
                    embedding=(0.7, 0.8),
                    model="nomic-ai/nomic-embed-text-v1.5",
                    prompt_tokens=4,
                ),
            )
        )
        mock_router.post(FIREWORKS_RERANK_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "fw-rerank-1",
                    "data": [{"index": 0, "relevance_score": 0.88}],
                    "usage": {"prompt_tokens": 5, "total_tokens": 5},
                },
            )
        )

        text_resp = litellm.text_completion(model=f"fireworks_ai/{FIREWORKS_MODEL}", prompt="Hello")
        emb_resp = litellm.embedding(
            model="fireworks_ai/nomic-ai/nomic-embed-text-v1.5",
            input=["hello"],
        )
        rerank_resp = litellm.rerank(
            model="fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b",
            query="rust",
            documents=["Rust systems language"],
            top_n=1,
        )

    assert text_resp.choices[0].text == " fireworks text"
    assert emb_resp.data[0]["embedding"] == [0.7, 0.8]
    assert rerank_resp.results[0]["index"] == 0
    assert rerank_resp.results[0]["relevance_score"] == 0.88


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
def test_fireworks_ai_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(FIREWORKS_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"fireworks {status_code}"}})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model=f"fireworks_ai/{FIREWORKS_MODEL}",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
