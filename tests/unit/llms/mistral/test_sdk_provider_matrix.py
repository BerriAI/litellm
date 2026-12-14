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
)

MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_EMBED_URL = "https://api.mistral.ai/v1/embeddings"
CODESTRAL_CHAT_URL = "https://codestral.mistral.ai/v1/chat/completions"
CODESTRAL_FIM_URL = "https://codestral.mistral.ai/v1/fim/completions"
TEST_MISTRAL_KEY = "test-mistral-key"
TEST_CODESTRAL_KEY = "test-codestral-key"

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


def _openai_tool_sse_bytes(model: str = "mistral-large-latest") -> bytes:
    chunks = (
        {
            "id": "chatcmpl-mistral-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "abc123456",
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
            "id": "chatcmpl-mistral-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"Lyon"}'}},
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-mistral-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("mistral/mistral-large-latest", {}, "mistral-large-latest"),
        ("mistral-large-latest", {"custom_llm_provider": "mistral"}, "mistral-large-latest"),
    ],
)
def test_mistral_chat_request_transform_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", TEST_MISTRAL_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(MISTRAL_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="Bonjour from Mistral",
                    model=expected_wire_model,
                    prompt_tokens=14,
                    completion_tokens=6,
                ),
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[
                {"role": "system", "content": "Reply in French."},
                {"role": "user", "content": "Hello"},
            ],
            max_tokens=100,
            temperature=0.5,
            seed=42,
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_MISTRAL_KEY}"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["max_tokens"] == 100
    assert body["temperature"] == 0.5
    assert body["random_seed"] == 42
    assert "seed" not in body

    assert response.choices[0].message.content == "Bonjour from Mistral"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 14
    assert response.usage.completion_tokens == 6


def test_mistral_tool_calls_id_normalization_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", TEST_MISTRAL_KEY)
    tool_resp = openai_chat_response(
        content="",
        model="mistral-large-latest",
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "abc123456",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Nice"}'},
            }
        ],
    )
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(MISTRAL_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=tool_resp),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_openai_tool_sse_bytes(),
                ),
            ]
        )

        response = litellm.completion(
            model="mistral/mistral-large-latest",
            messages=[
                {"role": "user", "content": "Weather in Nice?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_long_openai_id_0001",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Nice"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_long_openai_id_0001",
                    "name": "get_weather",
                    "content": "22C sunny",
                },
            ],
            tools=[WEATHER_TOOL],
            tool_choice="required",
        )
        stream_chunks = list(
            litellm.completion(
                model="mistral/mistral-large-latest",
                messages=[{"role": "user", "content": "Weather in Lyon?"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tool_choice"] == "any"
    assert body["messages"][1]["tool_calls"][0]["id"] == "call_long_openai_id_0001"
    assert body["messages"][2]["tool_call_id"] == "call_long_openai_id_0001"

    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"

    built = litellm.stream_chunk_builder(stream_chunks)
    assert built is not None
    assert built.choices[0].message.tool_calls is not None
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Lyon"}


@pytest.mark.asyncio
async def test_mistral_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("MISTRAL_API_KEY", TEST_MISTRAL_KEY)
    sse = openai_sse_bytes(tokens=("Salut", " Mistral"), model="mistral-large-latest")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(MISTRAL_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="mistral/mistral-large-latest",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="mistral/mistral-large-latest",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Salut Mistral"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Salut Mistral"


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs"),
    [
        ("mistral/mistral-embed", {}),
        ("mistral-embed", {"custom_llm_provider": "mistral"}),
    ],
)
def test_mistral_embedding(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", TEST_MISTRAL_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(MISTRAL_EMBED_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(embedding=(0.5, 0.25, 0.75), model="mistral-embed", prompt_tokens=5),
            )
        )

        response = litellm.embedding(model=model_arg, input=["embed me"], **extra_kwargs)

    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_MISTRAL_KEY}"
    assert response.data[0]["embedding"] == [0.5, 0.25, 0.75]
    assert response.usage.prompt_tokens == 5


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs"),
    [
        ("codestral/codestral-latest", {}),
        ("codestral-latest", {"custom_llm_provider": "codestral"}),
    ],
)
def test_codestral_chat_completion(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
) -> None:
    monkeypatch.setenv("CODESTRAL_API_KEY", TEST_CODESTRAL_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(CODESTRAL_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="def add(a, b): return a + b", model="codestral-latest"),
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Write add(a, b)"}],
            **extra_kwargs,
        )

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_CODESTRAL_KEY}"
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "codestral-latest"
    assert response.choices[0].message.content == "def add(a, b): return a + b"


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs"),
    [
        ("text-completion-codestral/codestral-latest", {}),
        ("codestral-latest", {"custom_llm_provider": "text-completion-codestral"}),
    ],
)
def test_text_completion_codestral_fim_via_completion_and_text_completion(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
) -> None:
    monkeypatch.setenv("CODESTRAL_API_KEY", TEST_CODESTRAL_KEY)
    fim_response = {
        "id": "fim-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "codestral-latest",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "    return a + b\n"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(CODESTRAL_FIM_URL).mock(return_value=httpx.Response(200, json=fim_response))

        chat_resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "def add(a, b):\n"}],
            suffix="print(add(1, 2))",
            max_tokens=32,
            **extra_kwargs,
        )
        text_resp = litellm.text_completion(
            model=model_arg,
            prompt="def add(a, b):\n",
            suffix="print(add(1, 2))",
            max_tokens=32,
            **extra_kwargs,
        )

    assert route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_CODESTRAL_KEY}"
    body_0 = json.loads(route.calls[0].request.content)
    assert body_0["model"] == "codestral-latest"
    assert body_0["suffix"] == "print(add(1, 2))"
    assert "def add(a, b):" in body_0["prompt"]
    assert chat_resp.choices[0].text == "    return a + b\n"
    assert text_resp.choices[0].text == "    return a + b\n"


@pytest.mark.asyncio
async def test_text_completion_codestral_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("CODESTRAL_API_KEY", TEST_CODESTRAL_KEY)
    sse = openai_sse_bytes(tokens=("return ", "a + b"), model="codestral-latest")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(CODESTRAL_FIM_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="text-completion-codestral/codestral-latest",
                messages=[{"role": "user", "content": "def add(a, b):\n"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="text-completion-codestral/codestral-latest",
            messages=[{"role": "user", "content": "def add(a, b):\n"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "return a + b"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "return a + b"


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
def test_mistral_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", TEST_MISTRAL_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(MISTRAL_CHAT_URL).mock(
            return_value=httpx.Response(status_code, json={"message": f"mistral {status_code}"})
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model="mistral/mistral-large-latest",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )
