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

TOGETHER_CHAT_URL = "https://api.together.ai/v1/chat/completions"
TOGETHER_COMPLETIONS_URL = "https://api.together.ai/v1/completions"
TOGETHER_EMBED_URL = "https://api.together.ai/v1/embeddings"
TOGETHER_RERANK_URL = "https://api.together.ai/v1/rerank"
TEST_API_KEY = "test-together-key"
TOGETHER_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo"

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


def _together_tool_sse_bytes() -> bytes:
    chunks = (
        {
            "id": "chatcmpl-tog-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": TOGETHER_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_tog_1",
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
            "id": "chatcmpl-tog-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": TOGETHER_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Boston"}'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tog-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": TOGETHER_MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    frames = tuple(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        (f"together_ai/{TOGETHER_MODEL}", {}, TOGETHER_MODEL),
        (TOGETHER_MODEL, {"custom_llm_provider": "together_ai"}, TOGETHER_MODEL),
    ],
)
def test_together_ai_completion_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("TOGETHERAI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(TOGETHER_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="Together reply",
                    model=expected_wire_model,
                    prompt_tokens=13,
                    completion_tokens=5,
                ),
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Hello Together"}],
            max_tokens=100,
            temperature=0.3,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert response.choices[0].message.content == "Together reply"
    assert response.usage.prompt_tokens == 13
    assert response.usage.completion_tokens == 5


def test_together_ai_tool_calls_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOGETHERAI_API_KEY", TEST_API_KEY)
    tool_resp = openai_chat_response(
        content="",
        model=TOGETHER_MODEL,
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_tog_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Chicago"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(TOGETHER_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_resp),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_together_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model=f"together_ai/{TOGETHER_MODEL}",
            messages=[{"role": "user", "content": "Weather in Chicago?"}],
            tools=[WEATHER_TOOL],
            tool_choice="auto",
        )
        stream_chunks = list(
            litellm.completion(
                model=f"together_ai/{TOGETHER_MODEL}",
                messages=[{"role": "user", "content": "Weather in Boston?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [WEATHER_TOOL]
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"city": "Chicago"}

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Boston"}


@pytest.mark.asyncio
async def test_together_ai_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("TOGETHERAI_API_KEY", TEST_API_KEY)
    sse = openai_sse_bytes(tokens=("Hello", " Together"), model=TOGETHER_MODEL)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(TOGETHER_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model=f"together_ai/{TOGETHER_MODEL}",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model=f"together_ai/{TOGETHER_MODEL}",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Hello Together"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Hello Together"


def test_together_ai_text_completion_embedding_and_rerank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOGETHERAI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(TOGETHER_COMPLETIONS_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_text_completion_response(text=" completed", model=TOGETHER_MODEL),
            )
        )
        mock_router.post(TOGETHER_EMBED_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(
                    embedding=(0.4, 0.6),
                    model="togethercomputer/m2-bert-80M-8k-retrieval",
                    prompt_tokens=3,
                ),
            )
        )
        mock_router.post(TOGETHER_RERANK_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "tog-rerank-1",
                    "results": [{"index": 0, "relevance_score": 0.91}],
                    "usage": {"total_tokens": 10},
                },
            )
        )

        text_resp = litellm.text_completion(model=f"together_ai/{TOGETHER_MODEL}", prompt="Once upon")
        emb_resp = litellm.embedding(
            model="together_ai/togethercomputer/m2-bert-80M-8k-retrieval",
            input=["hello"],
        )
        rerank_resp = litellm.rerank(
            model="together_ai/Salesforce/Llama-Rank-V1",
            query="python",
            documents=["Python programming language"],
            top_n=1,
        )

    assert text_resp.choices[0].text == " completed"
    assert emb_resp.data[0]["embedding"] == [0.4, 0.6]
    assert rerank_resp.results[0]["index"] == 0
    assert rerank_resp.results[0]["relevance_score"] == 0.91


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
def test_together_ai_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("TOGETHERAI_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(TOGETHER_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"together {status_code}"}})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model=f"together_ai/{TOGETHER_MODEL}",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
