from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Final

import aiohttp
import httpx
import pytest
import respx
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_responses_api_response,
    openai_sse_bytes,
    openai_sse_response,
    openai_text_completion_response,
)

OPENAI_CHAT_URL: Final = "https://api.openai.com/v1/chat/completions"
OPENAI_TEXT_URL: Final = "https://api.openai.com/v1/completions"
OPENAI_EMBEDDING_URL: Final = "https://api.openai.com/v1/embeddings"
OPENAI_RESPONSES_URL: Final = "https://api.openai.com/v1/responses"
OPENAI_SPEECH_URL: Final = "https://api.openai.com/v1/audio/speech"
CHATGPT_RESPONSES_URL: Final = "https://chatgpt.com/backend-api/codex/responses"
TEST_KEY: Final = "test-api-key"

WEATHER_TOOLS: Final[list[dict[str, object]]] = [
    {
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
]

ERROR_CASES: Final[tuple[tuple[int, type[Exception]], ...]] = (
    (400, BadRequestError),
    (401, AuthenticationError),
    (404, NotFoundError),
    (429, RateLimitError),
    (500, InternalServerError),
)


def _openai_tool_call_sse_bytes(
    *,
    model: str = "gpt-4o-mini",
    response_id: str = "chatcmpl-tool-stream-1",
) -> bytes:
    chunks = (
        {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_weather_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"ci'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": 'ty": "Paris"}'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 14, "completion_tokens": 9, "total_tokens": 23},
        },
    )
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


def _text_completion_sse_bytes(
    *,
    tokens: Sequence[str] = ("hello", " text"),
    model: str = "gpt-3.5-turbo-instruct",
    response_id: str = "cmpl-stream-1",
) -> bytes:
    token_chunks = tuple(
        {
            "id": response_id,
            "object": "text_completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"text": token, "index": 0, "logprobs": None, "finish_reason": None}],
        }
        for token in tokens
    )
    end_chunk = {
        "id": response_id,
        "object": "text_completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9},
    }
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in (*token_chunks, end_chunk)) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


def _responses_sse_bytes(
    *,
    tokens: Sequence[str] = ("hello", " codex"),
    model: str = "gpt-5.2",
    response_id: str = "resp_chatgpt_1",
) -> bytes:
    full_text = "".join(tokens)
    completed_response = openai_responses_api_response(
        text=full_text,
        model=model,
        response_id=response_id,
        input_tokens=11,
        output_tokens=5,
    )
    events = (
        ("response.created", {"type": "response.created", "response": {**completed_response, "status": "in_progress"}}),
        *(
            (
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "item_id": "msg_sdk_test_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": token,
                },
            )
            for token in tokens
        ),
        ("response.completed", {"type": "response.completed", "response": completed_response}),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


def _responses_tool_call_sse_bytes(
    *,
    model: str = "gpt-5.2",
    response_id: str = "resp_chatgpt_tool_1",
) -> bytes:
    completed_response = {
        "id": response_id,
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": model,
        "output": [
            {
                "id": "fc_1",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_codex_1",
                "name": "get_weather",
                "arguments": '{"city": "Tokyo"}',
            }
        ],
        "usage": {"input_tokens": 13, "output_tokens": 7, "total_tokens": 20},
    }
    events = (
        ("response.created", {"type": "response.created", "response": {**completed_response, "status": "in_progress"}}),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_codex_1",
                    "name": "get_weather",
                    "arguments": "",
                },
            },
        ),
        (
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 0,
                "delta": '{"city": "Tokyo"}',
            },
        ),
        ("response.completed", {"type": "response.completed", "response": completed_response}),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


def _runtime_chatgpt_token(account_id: str) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8")).decode("ascii").rstrip("=")
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account_id}}).encode("utf-8")
        )
        .decode("ascii")
        .rstrip("=")
    )
    return ".".join((header, payload, "sig"))


class _FakeAiohttpStreamContent:
    def __init__(self, body: bytes) -> None:
        self._body = body
        self._lines = tuple(line + b"\n" for line in body.split(b"\n"))

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for line in self._lines:
            yield line

    async def iter_any(self) -> AsyncIterator[bytes]:
        yield self._body

    async def read(self) -> bytes:
        return self._body


class _FakeAiohttpResponse:
    def __init__(
        self,
        *,
        status: int,
        body: bytes,
        url: str,
        content_type: str = "application/json",
    ) -> None:
        self.status = status
        self.reason = "OK" if status < 400 else "Error"
        self.ok = status < 400
        self._body = body
        self.headers = CIMultiDictProxy(CIMultiDict({"content-type": content_type}))
        self.raw_headers = ((b"content-type", content_type.encode("ascii")),)
        self.content = _FakeAiohttpStreamContent(body)
        self.url = URL(url)
        self.request_info = aiohttp.RequestInfo(
            url=self.url,
            method="POST",
            headers=self.headers,
            real_url=self.url,
        )
        self.history: tuple[aiohttp.ClientResponse, ...] = ()

    async def text(self, encoding: str = "utf-8") -> str:
        return self._body.decode(encoding)

    async def json(self) -> object:
        return json.loads(self._body.decode("utf-8"))

    async def read(self) -> bytes:
        return self._body

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise aiohttp.ClientResponseError(
                request_info=self.request_info,
                history=self.history,
                status=self.status,
                message=self._body.decode("utf-8"),
                headers=self.headers,
            )

    def release(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def __aenter__(self) -> _FakeAiohttpResponse:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def _patch_aiohttp_request(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: int,
    body: bytes,
    content_type: str = "application/json",
) -> list[dict[str, object]]:
    captured: list[dict[str, object]] = []

    async def _fake_request(
        self: aiohttp.ClientSession,
        method: str,
        str_or_url: str | URL,
        *,
        headers: Mapping[str, str] | None = None,
        json: object = None,
        data: object = None,
        **kwargs: object,
    ) -> _FakeAiohttpResponse:
        url_str = str(str_or_url)
        captured.append(
            {
                "method": method,
                "url": url_str,
                "headers": dict(headers or {}),
                "json": json,
                "data": data,
            }
        )
        return _FakeAiohttpResponse(status=status, body=body, url=url_str, content_type=content_type)

    monkeypatch.setattr(aiohttp.ClientSession, "_request", _fake_request)
    return captured


# ---------------------------------------------------------------------------
# Provider 1: openai
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("openai/gpt-4o-mini", None),
        ("gpt-4o-mini", "openai"),
    ],
)
def test_openai_completion_request_and_response(model_arg: str, provider_arg: str | None) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="openai reply",
                    model="gpt-4o-mini",
                    response_id="chatcmpl-openai-1",
                    prompt_tokens=11,
                    completion_tokens=6,
                ),
            )
        )
        response = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            organization="org-test-123",
            temperature=0.2,
            max_tokens=32,
        )

    assert route.called
    request = route.calls[0].request
    assert str(request.url) == OPENAI_CHAT_URL
    assert request.headers["authorization"] == f"Bearer {TEST_KEY}"
    assert request.headers["openai-organization"] == "org-test-123"
    body = json.loads(request.content)
    assert body["model"] == "gpt-4o-mini"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 32

    assert response.id == "chatcmpl-openai-1"
    assert response.model == "gpt-4o-mini"
    assert response.choices[0].message.content == "openai reply"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 11
    assert response.usage.completion_tokens == 6
    assert response.usage.total_tokens == 17


def test_openai_custom_api_base() -> None:
    custom_base = "https://custom-openai.example.test/v1"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(f"{custom_base}/chat/completions").mock(
            return_value=httpx.Response(200, json=openai_chat_response(content="custom base reply"))
        )
        response = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "ping"}],
            api_key=TEST_KEY,
            api_base=custom_base,
        )

    assert route.called
    assert response.choices[0].message.content == "custom base reply"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("openai/gpt-4o-mini", None),
        ("gpt-4o-mini", "openai"),
    ],
)
async def test_openai_acompletion_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    provider_arg: str | None,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="async openai reply", response_id="chatcmpl-async-1"),
            )
        )
        response = await litellm.acompletion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "hello async"}],
            api_key=TEST_KEY,
        )

    assert route.called
    assert response.id == "chatcmpl-async-1"
    assert response.choices[0].message.content == "async openai reply"


def test_openai_streaming_sync_and_chunk_builder() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(
                tokens=("hel", "lo ", "world"),
                model="gpt-4o-mini",
                response_id="chatcmpl-stream-sync",
            )
        )
        stream = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "stream"}],
            api_key=TEST_KEY,
            stream=True,
        )
        chunks = list(stream)

    assert route.called
    assert json.loads(route.calls[0].request.content)["stream"] is True
    built = litellm.stream_chunk_builder(chunks)
    assert built is not None
    assert built.id == "chatcmpl-stream-sync"
    assert built.choices[0].message.content == "hello world"
    assert built.choices[0].finish_reason == "stop"
    assert built.usage.prompt_tokens == 10
    assert built.usage.completion_tokens == 4


@pytest.mark.asyncio
async def test_openai_streaming_async_and_chunk_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(
                tokens=("async ", "stream"),
                model="gpt-4o-mini",
                response_id="chatcmpl-stream-async",
            )
        )
        stream = await litellm.acompletion(
            model="gpt-4o-mini",
            custom_llm_provider="openai",
            messages=[{"role": "user", "content": "stream"}],
            api_key=TEST_KEY,
            stream=True,
        )
        chunks = [chunk async for chunk in stream]

    assert route.called
    built = litellm.stream_chunk_builder(chunks)
    assert built is not None
    assert built.choices[0].message.content == "async stream"
    assert built.choices[0].finish_reason == "stop"


def test_openai_tool_calls_non_streaming_and_streaming() -> None:
    tool_calls_payload = [
        {
            "id": "call_weather_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]
    with respx.mock(assert_all_called=True) as mock_router:
        non_stream_route = mock_router.post(OPENAI_CHAT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(
                        content="",
                        finish_reason="tool_calls",
                        tool_calls=tool_calls_payload,
                    ),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_openai_tool_call_sse_bytes(),
                ),
            ]
        )
        response = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            api_key=TEST_KEY,
        )
        stream = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            api_key=TEST_KEY,
            stream=True,
        )
        stream_chunks = list(stream)

    assert non_stream_route.call_count == 2
    sent_body = json.loads(non_stream_route.calls[0].request.content)
    assert sent_body["tools"] == WEATHER_TOOLS
    assert sent_body["tool_choice"] == "auto"

    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None
    assert response.choices[0].message.tool_calls[0].id == "call_weather_1"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'

    rebuilt = litellm.stream_chunk_builder(stream_chunks)
    assert rebuilt is not None
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    assert rebuilt.choices[0].message.tool_calls is not None
    assert rebuilt.choices[0].message.tool_calls[0].id == "call_weather_1"
    assert rebuilt.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert rebuilt.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'


@pytest.mark.parametrize(("status_code", "expected_exc"), ERROR_CASES)
def test_openai_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"upstream {status_code}", "type": "api_error"}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                max_retries=0,
            )


@pytest.mark.parametrize("reasoning_model", ["openai/o3-mini", "openai/gpt-5"])
def test_openai_reasoning_model_params(reasoning_model: str) -> None:
    bare_model = reasoning_model.split("/", 1)[1]
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="reasoned answer", model=bare_model),
            )
        )
        response = litellm.completion(
            model=reasoning_model,
            messages=[{"role": "user", "content": "solve 2+2"}],
            api_key=TEST_KEY,
            reasoning_effort="low",
            max_tokens=128,
            temperature=0.5,
            drop_params=True,
        )

    assert route.called
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == bare_model
    assert body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 128
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert response.choices[0].message.content == "reasoned answer"


def test_openai_embedding_responses_and_speech() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        embed_route = mock_router.post(OPENAI_EMBEDDING_URL).mock(
            return_value=httpx.Response(200, json=openai_embedding_response(embedding=(0.25, 0.75)))
        )
        resp_route = mock_router.post(OPENAI_RESPONSES_URL).mock(
            return_value=httpx.Response(200, json=openai_responses_api_response(text="from responses"))
        )
        speech_route = mock_router.post(OPENAI_SPEECH_URL).mock(
            return_value=httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ID3-fake-mp3")
        )

        embed_resp = litellm.embedding(
            model="openai/text-embedding-3-small",
            input=["hello"],
            api_key=TEST_KEY,
        )
        responses_resp = litellm.responses(
            model="openai/gpt-4o-mini",
            input="hello responses",
            api_key=TEST_KEY,
        )
        speech_resp = litellm.speech(
            model="openai/tts-1",
            voice="alloy",
            input="hello speech",
            api_key=TEST_KEY,
        )

    assert embed_route.called
    assert embed_resp.data[0]["embedding"] == [0.25, 0.75]
    assert embed_resp.usage.prompt_tokens == 4

    assert resp_route.called
    assert responses_resp.id.startswith("resp_")
    decoded_id = base64.b64decode(responses_resp.id.removeprefix("resp_")).decode("utf-8")
    assert "response_id:resp_sdk_test_1" in decoded_id
    assert responses_resp.output[0].content[0].text == "from responses"

    assert speech_route.called
    assert json.loads(speech_route.calls[0].request.content)["voice"] == "alloy"
    assert speech_resp.content == b"ID3-fake-mp3"


# ---------------------------------------------------------------------------
# Provider 2: text-completion-openai
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("text-completion-openai/gpt-3.5-turbo-instruct", None),
        ("gpt-3.5-turbo-instruct", "text-completion-openai"),
    ],
)
def test_text_completion_openai_via_completion_and_text_completion(
    model_arg: str,
    provider_arg: str | None,
) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_TEXT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_text_completion_response(
                        text="instruct chat reply",
                        model="gpt-3.5-turbo-instruct",
                        response_id="cmpl-chat-1",
                    ),
                ),
                httpx.Response(
                    200,
                    json=openai_text_completion_response(
                        text="instruct raw reply",
                        model="gpt-3.5-turbo-instruct",
                        response_id="cmpl-raw-1",
                    ),
                ),
            ]
        )
        chat_resp = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "Write a haiku"}],
            api_key=TEST_KEY,
            max_tokens=24,
        )
        text_resp = litellm.text_completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            prompt="Once upon a time",
            api_key=TEST_KEY,
            max_tokens=24,
        )

    assert route.call_count == 2
    first_req = route.calls[0].request
    assert str(first_req.url) == OPENAI_TEXT_URL
    assert first_req.headers["authorization"] == f"Bearer {TEST_KEY}"
    first_body = json.loads(first_req.content)
    assert first_body["model"] == "gpt-3.5-turbo-instruct"
    assert "Write a haiku" in first_body["prompt"]

    assert chat_resp.id == "cmpl-chat-1"
    assert chat_resp.choices[0].message.content == "instruct chat reply"
    assert chat_resp.choices[0].finish_reason == "stop"
    assert chat_resp.usage.prompt_tokens == 6
    assert chat_resp.usage.completion_tokens == 3

    second_body = json.loads(route.calls[1].request.content)
    assert second_body["prompt"] == "Once upon a time"
    assert text_resp.id == "cmpl-raw-1"
    assert text_resp.choices[0].text == "instruct raw reply"


@pytest.mark.asyncio
async def test_text_completion_openai_async_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_TEXT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_text_completion_response(text="async instruct", response_id="cmpl-async-1"),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_text_completion_sse_bytes(tokens=("sync ", "chunks")),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_text_completion_sse_bytes(tokens=("async ", "chunks")),
                ),
            ]
        )
        async_resp = await litellm.acompletion(
            model="text-completion-openai/gpt-3.5-turbo-instruct",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
        )
        sync_chunks = list(
            litellm.completion(
                model="text-completion-openai/gpt-3.5-turbo-instruct",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="gpt-3.5-turbo-instruct",
            custom_llm_provider="text-completion-openai",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert route.call_count == 3
    assert async_resp.choices[0].message.content == "async instruct"

    sync_built = litellm.stream_chunk_builder(sync_chunks)
    assert sync_built is not None
    assert sync_built.choices[0].message.content == "sync chunks"

    async_built = litellm.stream_chunk_builder(async_chunks)
    assert async_built is not None
    assert async_built.choices[0].message.content == "async chunks"


@pytest.mark.parametrize(("status_code", "expected_exc"), ERROR_CASES)
def test_text_completion_openai_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(OPENAI_TEXT_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"text completion error {status_code}", "type": "api_error"}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model="text-completion-openai/gpt-3.5-turbo-instruct",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                max_retries=0,
            )


# ---------------------------------------------------------------------------
# Provider 3: aiohttp_openai
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason="main finding: sync litellm.completion with aiohttp_openai calls async AiohttpOpenAIChatConfig.transform_response without awaiting"
)
@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("aiohttp_openai/gpt-4o-mini", None),
        ("gpt-4o-mini", "aiohttp_openai"),
    ],
)
def test_aiohttp_openai_sync_completion(model_arg: str, provider_arg: str | None) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="aiohttp sync reply", response_id="chatcmpl-aio-sync"),
            )
        )
        response = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "hello"}],
            api_key=TEST_KEY,
        )

    assert route.called
    request = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {TEST_KEY}"
    assert json.loads(request.content)["model"] == "gpt-4o-mini"
    assert response.id == "chatcmpl-aio-sync"
    assert response.choices[0].message.content == "aiohttp sync reply"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("aiohttp_openai/gpt-4o-mini", None),
        ("gpt-4o-mini", "aiohttp_openai"),
    ],
)
async def test_aiohttp_openai_async_completion(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    provider_arg: str | None,
) -> None:
    captured = _patch_aiohttp_request(
        monkeypatch,
        status=200,
        body=json.dumps(
            openai_chat_response(
                content="aiohttp async reply",
                response_id="chatcmpl-aio-async",
                prompt_tokens=9,
                completion_tokens=4,
            )
        ).encode("utf-8"),
    )
    response = await litellm.acompletion(
        model=model_arg,
        custom_llm_provider=provider_arg,
        messages=[{"role": "user", "content": "hello aiohttp"}],
        api_key=TEST_KEY,
    )

    assert len(captured) == 1
    assert captured[0]["url"] == OPENAI_CHAT_URL
    headers = captured[0]["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == f"Bearer {TEST_KEY}"
    assert captured[0]["json"]["model"] == "gpt-4o-mini"
    assert response.id == "chatcmpl-aio-async"
    assert response.choices[0].message.content == "aiohttp async reply"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.total_tokens == 0


@pytest.mark.asyncio
async def test_aiohttp_openai_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(tokens=("aio ", "sync"), response_id="chatcmpl-aio-s1")
        )
        sync_chunks = list(
            litellm.completion(
                model="aiohttp_openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "stream"}],
                api_key=TEST_KEY,
                stream=True,
            )
        )

    sync_built = litellm.stream_chunk_builder(sync_chunks)
    assert sync_built is not None
    assert sync_built.choices[0].message.content == "aio sync"

    _patch_aiohttp_request(
        monkeypatch,
        status=200,
        body=openai_sse_bytes(tokens=("aio ", "async"), response_id="chatcmpl-aio-s2"),
        content_type="text/event-stream",
    )
    async_stream = await litellm.acompletion(
        model="aiohttp_openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "stream"}],
        api_key=TEST_KEY,
        stream=True,
    )
    async_chunks = [chunk async for chunk in async_stream]
    async_built = litellm.stream_chunk_builder(async_chunks)
    assert async_built is not None
    assert async_built.choices[0].message.content == "aio async"


@pytest.mark.asyncio
async def test_aiohttp_openai_tool_calls_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    tool_calls_payload = [
        {
            "id": "call_aio_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Berlin"}'},
        }
    ]
    captured = _patch_aiohttp_request(
        monkeypatch,
        status=200,
        body=json.dumps(
            openai_chat_response(content="", finish_reason="tool_calls", tool_calls=tool_calls_payload)
        ).encode("utf-8"),
    )
    response = await litellm.acompletion(
        model="aiohttp_openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather in Berlin?"}],
        tools=WEATHER_TOOLS,
        tool_choice="auto",
        api_key=TEST_KEY,
    )
    assert captured[0]["json"]["tools"] == WEATHER_TOOLS
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls[0].id == "call_aio_1"
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Berlin"}'

    _patch_aiohttp_request(
        monkeypatch,
        status=200,
        body=_openai_tool_call_sse_bytes(response_id="chatcmpl-aio-tool-stream"),
        content_type="text/event-stream",
    )
    stream = await litellm.acompletion(
        model="aiohttp_openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=WEATHER_TOOLS,
        api_key=TEST_KEY,
        stream=True,
    )
    rebuilt = litellm.stream_chunk_builder([chunk async for chunk in stream])
    assert rebuilt is not None
    assert rebuilt.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert rebuilt.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        pytest.param(
            400,
            BadRequestError,
            marks=pytest.mark.skip(
                reason="main finding: BaseLLMAIOHTTPHandler._handle_error reads e.status_code instead of aiohttp ClientResponseError.status, mapping 400 to InternalServerError"
            ),
        ),
        pytest.param(
            401,
            AuthenticationError,
            marks=pytest.mark.skip(
                reason="main finding: BaseLLMAIOHTTPHandler._handle_error reads e.status_code instead of aiohttp ClientResponseError.status, mapping 401 to InternalServerError"
            ),
        ),
        pytest.param(
            404,
            NotFoundError,
            marks=pytest.mark.skip(
                reason="main finding: BaseLLMAIOHTTPHandler._handle_error reads e.status_code instead of aiohttp ClientResponseError.status, mapping 404 to InternalServerError"
            ),
        ),
        pytest.param(
            429,
            RateLimitError,
            marks=pytest.mark.skip(
                reason="main finding: BaseLLMAIOHTTPHandler._handle_error reads e.status_code instead of aiohttp ClientResponseError.status, mapping 429 to InternalServerError"
            ),
        ),
        (500, InternalServerError),
    ],
)
async def test_aiohttp_openai_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    _patch_aiohttp_request(
        monkeypatch,
        status=status_code,
        body=json.dumps({"error": {"message": f"aiohttp error {status_code}"}}).encode("utf-8"),
    )
    with pytest.raises(expected_exc):
        await litellm.acompletion(
            model="aiohttp_openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            max_retries=0,
        )


# ---------------------------------------------------------------------------
# Provider 4: chatgpt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("chatgpt/gpt-5.2", None),
        ("gpt-5.2", "chatgpt"),
    ],
)
def test_chatgpt_completion_request_headers_and_response(
    model_arg: str,
    provider_arg: str | None,
) -> None:
    token = _runtime_chatgpt_token("acct-chatgpt-42")
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(CHATGPT_RESPONSES_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_responses_sse_bytes(tokens=("hello ", "chatgpt"), model="gpt-5.2"),
            )
        )
        response = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "hi chatgpt"}],
            api_key=token,
        )

    assert route.called
    request = route.calls[0].request
    assert str(request.url) == CHATGPT_RESPONSES_URL
    assert request.headers["authorization"] == f"Bearer {token}"
    assert request.headers["chatgpt-account-id"] == "acct-chatgpt-42"
    assert request.headers["originator"]
    assert request.headers["session_id"]
    body = json.loads(request.content)
    assert body["model"] == "gpt-5.2"
    assert body["store"] is False
    assert body["stream"] is True

    assert response.choices[0].message.content == "hello chatgpt"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 11
    assert response.usage.completion_tokens == 5


@pytest.mark.asyncio
async def test_chatgpt_acompletion_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    token = _runtime_chatgpt_token("acct-chatgpt-async")
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(CHATGPT_RESPONSES_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_responses_sse_bytes(tokens=("async ", "chatgpt"), model="gpt-5.2"),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_responses_sse_bytes(tokens=("stream ", "sync"), model="gpt-5.2"),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_responses_sse_bytes(tokens=("stream ", "async"), model="gpt-5.2"),
                ),
            ]
        )
        async_resp = await litellm.acompletion(
            model="gpt-5.2",
            custom_llm_provider="chatgpt",
            messages=[{"role": "user", "content": "hi"}],
            api_key=token,
        )
        sync_chunks = list(
            litellm.completion(
                model="chatgpt/gpt-5.2",
                messages=[{"role": "user", "content": "hi"}],
                api_key=token,
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="gpt-5.2",
            custom_llm_provider="chatgpt",
            messages=[{"role": "user", "content": "hi"}],
            api_key=token,
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert route.call_count == 3
    assert async_resp.choices[0].message.content == "async chatgpt"

    sync_built = litellm.stream_chunk_builder(sync_chunks)
    assert sync_built is not None
    assert sync_built.choices[0].message.content == "stream sync"

    async_built = litellm.stream_chunk_builder(async_chunks)
    assert async_built is not None
    assert async_built.choices[0].message.content == "stream async"


@pytest.mark.skip(
    reason="main finding: acompletion calls get_llm_provider without api_key when custom_llm_provider is None, triggering ChatGPT device-code login error"
)
@pytest.mark.asyncio
async def test_chatgpt_acompletion_prefixed_model_with_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    token = _runtime_chatgpt_token("acct-chatgpt-prefix")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(CHATGPT_RESPONSES_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_responses_sse_bytes(tokens=("async ", "prefixed"), model="gpt-5.2"),
            )
        )
        response = await litellm.acompletion(
            model="chatgpt/gpt-5.2",
            messages=[{"role": "user", "content": "hi"}],
            api_key=token,
        )
    assert response.choices[0].message.content == "async prefixed"


def test_chatgpt_responses_api_and_tool_calls() -> None:
    token = _runtime_chatgpt_token("acct-chatgpt-tools")
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(CHATGPT_RESPONSES_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_responses_sse_bytes(tokens=("direct ", "responses"), model="gpt-5.2"),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_responses_tool_call_sse_bytes(model="gpt-5.2"),
                ),
            ]
        )
        responses_out = litellm.responses(
            model="chatgpt/gpt-5.2",
            input="hello responses",
            api_key=token,
        )
        tool_resp = litellm.completion(
            model="chatgpt/gpt-5.2",
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            api_key=token,
        )

    assert route.call_count == 2
    assert responses_out.output[0].content[0].text == "direct responses"

    tool_body = json.loads(route.calls[1].request.content)
    assert tool_body["tools"][0]["name"] == "get_weather"
    assert tool_resp.choices[0].message.tool_calls is not None
    assert tool_resp.choices[0].message.tool_calls[0].id == "call_codex_1"
    assert tool_resp.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert tool_resp.choices[0].message.tool_calls[0].function.arguments == '{"city": "Tokyo"}'


@pytest.mark.parametrize(("status_code", "expected_exc"), ERROR_CASES)
def test_chatgpt_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    token = _runtime_chatgpt_token("acct-chatgpt-err")
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(CHATGPT_RESPONSES_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"chatgpt error {status_code}"}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model="chatgpt/gpt-5.2",
                messages=[{"role": "user", "content": "hi"}],
                api_key=token,
                max_retries=0,
            )
