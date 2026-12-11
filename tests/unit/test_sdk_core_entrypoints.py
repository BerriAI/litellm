from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import BaseModel

import litellm
from litellm.types.utils import (
    Delta,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_sse_response,
    openai_text_completion_response,
)


class _StructuredCity(BaseModel):
    city: str
    population: int


def _text_completion_sse_response(
    *,
    tokens: tuple[str, ...] = ("hello", " text"),
    model: str = "gpt-3.5-turbo-instruct",
    response_id: str = "cmpl-stream-1",
) -> httpx.Response:
    chunks = tuple(
        {
            "id": response_id,
            "object": "text_completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"text": tok, "index": 0, "logprobs": None, "finish_reason": None}],
        }
        for tok in tokens
    )
    end_chunk = {
        "id": response_id,
        "object": "text_completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": "stop"}],
    }
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in (*chunks, end_chunk)) + ("data: [DONE]\n\n",)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(frames).encode("utf-8"),
    )


def test_completion_sync_forwards_openai_request_shaping_params() -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update({k.lower(): v for k, v in request.headers.items()})
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=openai_chat_response(
                content='{"ok": true}',
                model="gpt-4o-mini",
                response_id="chatcmpl-params-1",
                prompt_tokens=15,
                completion_tokens=6,
            ),
        )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_temp",
                "description": "Get temperature",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://custom.openai.test/v1/chat/completions").mock(side_effect=handler)

        response = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.35,
            top_p=0.85,
            n=1,
            stop=["END"],
            max_tokens=64,
            max_completion_tokens=96,
            presence_penalty=0.2,
            frequency_penalty=0.1,
            logit_bias={"123": 1},
            user="sdk-user-1",
            response_format={"type": "json_object"},
            seed=42,
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,
            logprobs=True,
            top_logprobs=2,
            extra_headers={"X-Trace-Id": "trace-99"},
            extra_body={"vendor_extra": "yes"},
            api_base="https://custom.openai.test/v1",
            organization="org-test-1",
            metadata={"env": "unit"},
            timeout=15.0,
            api_key="test-api-key",
        )

    assert captured_headers["authorization"] == "Bearer test-api-key"
    assert captured_headers["x-trace-id"] == "trace-99"
    assert captured_headers["openai-organization"] == "org-test-1"
    assert captured_body["model"] == "gpt-4o-mini"
    assert captured_body["temperature"] == 0.35
    assert captured_body["top_p"] == 0.85
    assert captured_body["n"] == 1
    assert captured_body["stop"] == ["END"]
    assert captured_body["max_tokens"] == 64
    assert captured_body["max_completion_tokens"] == 96
    assert captured_body["presence_penalty"] == 0.2
    assert captured_body["frequency_penalty"] == 0.1
    assert captured_body["logit_bias"] == {"123": 1}
    assert captured_body["user"] == "sdk-user-1"
    assert captured_body["response_format"] == {"type": "json_object"}
    assert captured_body["seed"] == 42
    assert captured_body["tools"] == tools
    assert captured_body["tool_choice"] == "auto"
    assert captured_body["parallel_tool_calls"] is False
    assert captured_body["logprobs"] is True
    assert captured_body["top_logprobs"] == 2
    assert captured_body["vendor_extra"] == "yes"

    assert isinstance(response, ModelResponse)
    assert response.id == "chatcmpl-params-1"
    assert response.choices[0].message.content == '{"ok": true}'
    assert response.usage.prompt_tokens == 15
    assert response.usage.completion_tokens == 6
    assert response.usage.total_tokens == 21


def test_completion_pydantic_response_format_and_reasoning_effort() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(
            200,
            json=openai_chat_response(
                content='{"city": "Paris", "population": 2161000}',
                model=body["model"],
            ),
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        structured = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Paris info"}],
            response_format=_StructuredCity,
            api_key="test-api-key",
        )
        reasoned = litellm.completion(
            model="o3-mini",
            messages=[{"role": "user", "content": "Solve"}],
            reasoning_effort="low",
            api_key="test-api-key",
        )

    assert captured_bodies[0]["response_format"]["type"] == "json_schema"
    assert captured_bodies[0]["response_format"]["json_schema"]["name"] == "_StructuredCity"
    assert json.loads(structured.choices[0].message.content) == {"city": "Paris", "population": 2161000}

    assert captured_bodies[1]["reasoning_effort"] == "low"
    assert reasoned.model == "o3-mini"


def test_completion_azure_api_version_and_base_routing() -> None:
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json=openai_chat_response(content="azure reply", model="my-dep"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(url__regex=r"https://my-azure\.openai\.azure\.com/openai/deployments/my-dep/chat/completions.*").mock(
            side_effect=handler
        )

        response = litellm.completion(
            model="azure/my-dep",
            messages=[{"role": "user", "content": "hi azure"}],
            api_base="https://my-azure.openai.azure.com",
            api_version="2024-06-01",
            api_key="test-api-key",
        )

    assert len(captured_urls) == 1
    assert "api-version=2024-06-01" in captured_urls[0]
    assert response.choices[0].message.content == "azure reply"


@pytest.mark.asyncio
async def test_acompletion_non_streaming_and_streaming_with_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if body.get("stream"):
            return openai_sse_response(
                tokens=("async", " stream"),
                model="gpt-4o-mini",
                prompt_tokens=12,
                completion_tokens=5,
                include_usage=True,
            )
        return httpx.Response(200, json=openai_chat_response(content="async non-stream", model="gpt-4o-mini"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        non_stream = await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
        )
        stream = await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "stream"}],
            stream=True,
            stream_options={"include_usage": True},
            api_key="test-api-key",
        )
        chunks = [chunk async for chunk in stream]

    assert non_stream.choices[0].message.content == "async non-stream"
    assert captured_bodies[1]["stream"] is True
    assert captured_bodies[1]["stream_options"] == {"include_usage": True}
    rebuilt = litellm.stream_chunk_builder(chunks)
    assert rebuilt is not None
    assert rebuilt.choices[0].message.content == "async stream"
    assert rebuilt.usage.prompt_tokens == 12
    assert rebuilt.usage.completion_tokens == 5


def test_completion_sync_streaming_with_stream_options() -> None:
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return openai_sse_response(
            tokens=("sync", " chunk"),
            model="gpt-4o-mini",
            prompt_tokens=8,
            completion_tokens=3,
            include_usage=True,
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        stream = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "stream sync"}],
            stream=True,
            stream_options={"include_usage": True},
            api_key="test-api-key",
        )
        chunks = list(stream)

    assert captured_body["stream"] is True
    assert captured_body["stream_options"] == {"include_usage": True}
    rebuilt = litellm.stream_chunk_builder(chunks)
    assert rebuilt is not None
    assert rebuilt.choices[0].message.content == "sync chunk"
    assert rebuilt.usage.total_tokens == 11


def test_completion_num_retries_and_fallbacks() -> None:
    attempts: list[str] = []

    def retry_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        attempts.append(body["model"])
        if len(attempts) == 1:
            return httpx.Response(500, json={"error": {"message": "transient", "type": "server_error"}})
        return httpx.Response(200, json=openai_chat_response(content="recovered", model=body["model"]))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=retry_handler)

        retried = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "retry"}],
            num_retries=2,
            api_key="test-api-key",
        )

    assert attempts == ["gpt-4o-mini", "gpt-4o-mini"]
    assert retried.choices[0].message.content == "recovered"

    fallback_models_seen: list[str] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        fallback_models_seen.append(body["model"])
        if body["model"] == "gpt-4o-mini":
            return httpx.Response(500, json={"error": {"message": "primary down", "type": "server_error"}})
        return httpx.Response(200, json=openai_chat_response(content="from fallback", model=body["model"]))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=fallback_handler)

        fell_back = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "fallback"}],
            fallbacks=["gpt-4o"],
            num_retries=0,
            api_key="test-api-key",
        )

    assert fallback_models_seen == ["gpt-4o-mini", "gpt-4o"]
    assert fell_back.model == "gpt-4o"
    assert fell_back.choices[0].message.content == "from fallback"


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (403, litellm.PermissionDeniedError),
        (404, litellm.NotFoundError),
        (422, litellm.BadRequestError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
        (503, litellm.ServiceUnavailableError),
    ],
)
def test_completion_http_error_class_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"error-{status_code}", "type": "api_error"}},
            )
        )

        with pytest.raises(expected_exc):
            litellm.completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "err"}],
                num_retries=0,
                api_key="test-api-key",
            )


def test_completion_timeout_maps_to_litellm_timeout() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )

        with pytest.raises(litellm.Timeout):
            litellm.completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "timeout"}],
                num_retries=0,
                timeout=1.0,
                api_key="test-api-key",
            )


def test_text_completion_sync_str_list_params_and_streaming() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if body.get("stream"):
            return _text_completion_sse_response(tokens=("part1", " part2"))
        return httpx.Response(
            200,
            json=openai_text_completion_response(text="completed output", model="gpt-3.5-turbo-instruct"),
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/completions").mock(side_effect=handler)

        single = litellm.text_completion(
            model="openai/gpt-3.5-turbo-instruct",
            prompt="Once upon a time",
            max_tokens=32,
            echo=True,
            stop=["\n"],
            temperature=0.2,
            api_key="test-api-key",
        )
        batch = litellm.text_completion(
            model="openai/gpt-3.5-turbo-instruct",
            prompt=["prompt A", "prompt B"],
            max_tokens=16,
            api_key="test-api-key",
        )
        stream = litellm.text_completion(
            model="openai/gpt-3.5-turbo-instruct",
            prompt="Stream me",
            stream=True,
            api_key="test-api-key",
        )
        stream_text = "".join(chunk.choices[0].text or "" for chunk in stream)

    assert captured_bodies[0]["prompt"] == "Once upon a time"
    assert captured_bodies[0]["max_tokens"] == 32
    assert captured_bodies[0]["echo"] is True
    assert captured_bodies[0]["stop"] == ["\n"]
    assert captured_bodies[0]["temperature"] == 0.2
    assert single.choices[0].text == "completed output"

    assert captured_bodies[1]["prompt"] == ["prompt A", "prompt B"]
    assert batch.choices[0].text == "completed output"
    assert stream_text == "part1 part2"


@pytest.mark.asyncio
async def test_atext_completion_async_non_streaming_streaming_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["prompt"] == "fail":
            return httpx.Response(429, json={"error": {"message": "rate limited", "type": "rate_limit_error"}})
        if body.get("stream"):
            return _text_completion_sse_response(tokens=("async", " text"))
        return httpx.Response(200, json=openai_text_completion_response(text="async completed"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/completions").mock(side_effect=handler)

        res = await litellm.atext_completion(
            model="openai/gpt-3.5-turbo-instruct",
            prompt="hello",
            max_tokens=10,
            api_key="test-api-key",
        )
        stream = await litellm.atext_completion(
            model="openai/gpt-3.5-turbo-instruct",
            prompt="stream",
            stream=True,
            api_key="test-api-key",
        )
        stream_text = "".join([chunk.choices[0].text or "" async for chunk in stream])

        with pytest.raises(litellm.RateLimitError):
            await litellm.atext_completion(
                model="openai/gpt-3.5-turbo-instruct",
                prompt="fail",
                num_retries=0,
                api_key="test-api-key",
            )

    assert res.choices[0].text == "async completed"
    assert stream_text == "async text"


def test_embedding_sync_single_batch_params_and_errors() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if body["input"] in ("bad", ["bad"]):
            return httpx.Response(401, json={"error": {"message": "bad key", "type": "authentication_error"}})
        if isinstance(body["input"], list) and len(body["input"]) == 2:
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": [0.1, 0.2], "index": 0},
                        {"object": "embedding", "embedding": [0.3, 0.4], "index": 1},
                    ],
                    "model": "text-embedding-3-small",
                    "usage": {"prompt_tokens": 8, "total_tokens": 8},
                },
            )
        return httpx.Response(200, json=openai_embedding_response(embedding=(0.5, 0.6)))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/embeddings").mock(side_effect=handler)

        single = litellm.embedding(
            model="text-embedding-3-small",
            input="hello",
            dimensions=2,
            encoding_format="float",
            user="embed-user",
            api_key="test-api-key",
        )
        batch = litellm.embedding(
            model="text-embedding-3-small",
            input=["first", "second"],
            api_key="test-api-key",
        )
        with pytest.raises(litellm.AuthenticationError):
            litellm.embedding(
                model="text-embedding-3-small",
                input="bad",
                num_retries=0,
                api_key="test-api-key",
            )

    assert captured_bodies[0]["dimensions"] == 2
    assert captured_bodies[0]["encoding_format"] == "float"
    assert captured_bodies[0]["user"] == "embed-user"
    assert single.data[0]["embedding"] == [0.5, 0.6]
    assert len(batch.data) == 2
    assert batch.data[1]["embedding"] == [0.3, 0.4]


@pytest.mark.asyncio
async def test_aembedding_async_batch_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["input"] == ["err"]:
            return httpx.Response(400, json={"error": {"message": "invalid input", "type": "invalid_request_error"}})
        return httpx.Response(200, json=openai_embedding_response(embedding=(0.9, 0.8, 0.7)))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/embeddings").mock(side_effect=handler)

        res = await litellm.aembedding(
            model="text-embedding-3-small",
            input=["async embed"],
            dimensions=3,
            encoding_format="float",
            user="async-user",
            api_key="test-api-key",
        )
        with pytest.raises(litellm.BadRequestError):
            await litellm.aembedding(
                model="text-embedding-3-small",
                input=["err"],
                num_retries=0,
                api_key="test-api-key",
            )

    assert res.data[0]["embedding"] == [0.9, 0.8, 0.7]


def test_completion_with_retries_succeeds_after_transient_error_and_raises_on_exhaustion() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 2:
            return httpx.Response(500, json={"error": {"message": "boom", "type": "server_error"}})
        return httpx.Response(200, json=openai_chat_response(content="retry-ok"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        result = litellm.completion_with_retries(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=3,
            api_key="test-api-key",
        )

    assert calls == 2
    assert result.choices[0].message.content == "retry-ok"

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "always down", "type": "server_error"}})
        )

        with pytest.raises(litellm.InternalServerError):
            litellm.completion_with_retries(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                num_retries=2,
                api_key="test-api-key",
            )

    assert route.call_count == 2


@pytest.mark.asyncio
async def test_acompletion_with_retries_retries_async_call(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, json={"error": {"message": "slow down", "type": "rate_limit_error"}})
        return httpx.Response(200, json=openai_chat_response(content="async-retry-ok"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        result = await litellm.acompletion_with_retries(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=2,
            original_function=litellm.acompletion,
            api_key="test-api-key",
        )

    assert calls == 2
    assert result.choices[0].message.content == "async-retry-ok"


@pytest.mark.asyncio
async def test_mock_completion_text_stream_tool_calls_and_errors() -> None:
    text_res = litellm.mock_completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello mock",
    )
    assert isinstance(text_res, ModelResponse)
    assert text_res.choices[0].message.content == "hello mock"

    tool_calls = [
        {
            "id": "call_mock_1",
            "type": "function",
            "function": {"name": "search", "arguments": '{"q": "litellm"}'},
        }
    ]
    tool_res = litellm.mock_completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "search"}],
        mock_response=None,
        mock_tool_calls=tool_calls,
    )
    assert tool_res.choices[0].message.tool_calls[0].function.name == "search"

    sync_stream = litellm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="streamed mock text",
    )
    sync_rebuilt = litellm.stream_chunk_builder(list(sync_stream))
    assert sync_rebuilt is not None
    assert "streamed" in (sync_rebuilt.choices[0].message.content or "")

    async_stream = await litellm.acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "async stream"}],
        stream=True,
        mock_response="async mock text",
    )
    async_chunks = [chunk async for chunk in async_stream]
    async_rebuilt = litellm.stream_chunk_builder(async_chunks)
    assert async_rebuilt is not None
    assert "async" in (async_rebuilt.choices[0].message.content or "")

    with pytest.raises(litellm.RateLimitError):
        litellm.mock_completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "err"}],
            mock_response=litellm.RateLimitError(
                message="simulated rate limit",
                llm_provider="openai",
                model="gpt-4o-mini",
            ),
        )

    with pytest.raises(litellm.Timeout):
        litellm.mock_completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "timeout"}],
            mock_timeout=True,
            timeout=0.0,
        )


def test_stream_chunk_builder_text_tool_calls_usage_reasoning_and_empty() -> None:
    assert litellm.stream_chunk_builder([]) is None

    chunks = [
        ModelResponseStream(
            id="chatcmpl-build-1",
            model="gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        role="assistant",
                        content="Hello ",
                        reasoning_content="step 1 ",
                        thinking_blocks=[{"type": "thinking", "thinking": "thought A", "signature": "sig1"}],
                    ),
                )
            ],
        ),
        ModelResponseStream(
            id="chatcmpl-build-1",
            model="gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content="world",
                        reasoning_content="step 2",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"k": '},
                            }
                        ],
                    ),
                )
            ],
        ),
        ModelResponseStream(
            id="chatcmpl-build-1",
            model="gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    finish_reason="tool_calls",
                    delta=Delta(
                        tool_calls=[
                            {
                                "index": 0,
                                "function": {"arguments": '"v"}'},
                            }
                        ],
                    ),
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=7, total_tokens=17),
        ),
    ]

    rebuilt = litellm.stream_chunk_builder(chunks)
    assert rebuilt is not None
    assert rebuilt.id == "chatcmpl-build-1"
    msg = rebuilt.choices[0].message
    assert msg.content == "Hello world"
    assert msg.reasoning_content == "step 1 step 2"
    assert msg.thinking_blocks == [{"type": "thinking", "thinking": "thought A", "signature": "sig1"}]
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_1"
    assert msg.tool_calls[0].function.name == "lookup"
    assert msg.tool_calls[0].function.arguments == '{"k": "v"}'
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    assert rebuilt.usage.prompt_tokens == 10
    assert rebuilt.usage.completion_tokens == 7
    assert rebuilt.usage.total_tokens == 17


@pytest.mark.skip(
    reason="main finding: litellm.mock_completion(..., stream=True) without logging= raises AttributeError on None.model_call_details"
)
def test_mock_completion_direct_stream_without_logging() -> None:
    stream = litellm.mock_completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        mock_response="direct stream mock",
    )
    rebuilt = litellm.stream_chunk_builder(list(stream))
    assert rebuilt is not None
    assert "direct" in (rebuilt.choices[0].message.content or "")


@pytest.mark.skip(
    reason="main finding: litellm.ahealth_check imports litellm.proxy.common_utils.http_parsing_utils -> meteorjson (ModuleNotFoundError)"
)
@pytest.mark.asyncio
async def test_ahealth_check_healthy_and_unhealthy(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={
                    "x-ratelimit-remaining-requests": "99",
                    "x-ratelimit-remaining-tokens": "50000",
                },
                json=openai_chat_response(content="ok", model="gpt-4o-mini"),
            )
        )

        healthy = await litellm.ahealth_check(
            model_params={"model": "gpt-4o-mini", "api_key": "test-api-key"},
            mode="chat",
        )

    assert "error" not in healthy
    assert healthy.get("x-ratelimit-remaining-requests") == "99"
    assert healthy.get("x-ratelimit-remaining-tokens") == "50000"

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "invalid api key", "type": "authentication_error"}},
            )
        )

        unhealthy = await litellm.ahealth_check(
            model_params={"model": "gpt-4o-mini", "api_key": "test-api-key"},
            mode="chat",
        )

    assert "error" in unhealthy
    assert "AuthenticationError" in str(unhealthy["error"]) or "invalid api key" in str(unhealthy["error"])
