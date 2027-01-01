from __future__ import annotations

import base64
import io
import json
from collections.abc import Sequence
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    APIError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_responses_api_response,
    openai_sse_response,
    openai_text_completion_response,
)

AZURE_API_BASE: Final = "https://my-resource.openai.azure.com"
AZURE_API_VERSION: Final = "2024-06-01"
AZURE_DEPLOYMENT: Final = "my-gpt4o-deployment"
AZURE_TEXT_DEPLOYMENT: Final = "my-instruct-deployment"
AZURE_EMBED_DEPLOYMENT: Final = "my-embed-deployment"
AZURE_TTS_DEPLOYMENT: Final = "my-tts-deployment"
AZURE_CHAT_URL: Final = (
    f"{AZURE_API_BASE}/openai/deployments/{AZURE_DEPLOYMENT}/chat/completions?api-version={AZURE_API_VERSION}"
)
AZURE_TEXT_URL: Final = (
    f"{AZURE_API_BASE}/openai/deployments/{AZURE_TEXT_DEPLOYMENT}/completions?api-version={AZURE_API_VERSION}"
)
AZURE_EMBED_URL: Final = (
    f"{AZURE_API_BASE}/openai/deployments/{AZURE_EMBED_DEPLOYMENT}/embeddings?api-version={AZURE_API_VERSION}"
)
AZURE_TTS_URL: Final = (
    f"{AZURE_API_BASE}/openai/deployments/{AZURE_TTS_DEPLOYMENT}/audio/speech?api-version={AZURE_API_VERSION}"
)
AZURE_RESPONSES_URL: Final = f"{AZURE_API_BASE}/openai/v1/responses?api-version=preview"
AZURE_SPEECH_COG_BASE: Final = "https://eastus.api.cognitive.microsoft.com"
AZURE_SPEECH_TTS_URL: Final = "https://eastus.tts.speech.microsoft.com/cognitiveservices/v1"
AZURE_SPEECH_STT_URL: Final = (
    "https://eastus.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1"
    "?language=en-US&format=simple"
)
TEST_KEY: Final = "test-azure-key"
TEST_AD_TOKEN: Final = "test-azure-ad-token"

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
    (500, APIError),
)


def _azure_tool_call_sse_bytes(
    *,
    model: str = AZURE_DEPLOYMENT,
    response_id: str = "chatcmpl-azure-tool-stream-1",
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
                                "id": "call_az_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":'},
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
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "Seattle"}'}}]},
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
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        },
    )
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


def _text_completion_sse_bytes(
    *,
    tokens: Sequence[str] = ("azure ", "text"),
    model: str = AZURE_TEXT_DEPLOYMENT,
    response_id: str = "cmpl-az-stream-1",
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
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in (*token_chunks, end_chunk)) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


# ---------------------------------------------------------------------------
# Provider 5: azure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        (f"azure/{AZURE_DEPLOYMENT}", None),
        (AZURE_DEPLOYMENT, "azure"),
    ],
)
def test_azure_completion_request_and_response(model_arg: str, provider_arg: str | None) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="azure reply",
                    model=AZURE_DEPLOYMENT,
                    response_id="chatcmpl-azure-1",
                    prompt_tokens=13,
                    completion_tokens=7,
                ),
            )
        )
        response = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "hi azure"}],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
            temperature=0.3,
        )

    assert route.called
    request = route.calls[0].request
    assert str(request.url) == AZURE_CHAT_URL
    assert request.url.params["api-version"] == AZURE_API_VERSION
    assert request.headers["api-key"] == TEST_KEY
    body = json.loads(request.content)
    assert body["messages"] == [{"role": "user", "content": "hi azure"}]
    assert body["temperature"] == 0.3

    assert response.id == "chatcmpl-azure-1"
    assert response.choices[0].message.content == "azure reply"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 13
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 20


def test_azure_completion_ad_token_and_token_provider() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=openai_chat_response(content="ad token reply", model=AZURE_DEPLOYMENT)),
                httpx.Response(200, json=openai_chat_response(content="provider token reply", model=AZURE_DEPLOYMENT)),
            ]
        )
        resp_static = litellm.completion(
            model=f"azure/{AZURE_DEPLOYMENT}",
            messages=[{"role": "user", "content": "static token"}],
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
            azure_ad_token=TEST_AD_TOKEN,
        )
        resp_provider = litellm.completion(
            model=f"azure/{AZURE_DEPLOYMENT}",
            messages=[{"role": "user", "content": "provider token"}],
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
            azure_ad_token_provider=lambda: "dynamic-ad-token",
        )

    assert route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_AD_TOKEN}"
    assert "api-key" not in route.calls[0].request.headers
    assert route.calls[1].request.headers["authorization"] == " ".join(("Bearer", "dynamic-ad-token"))
    assert "api-key" not in route.calls[1].request.headers
    assert resp_static.choices[0].message.content == "ad token reply"
    assert resp_provider.choices[0].message.content == "provider token reply"


@pytest.mark.asyncio
async def test_azure_acompletion_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_CHAT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(
                        content="async azure reply",
                        model=AZURE_DEPLOYMENT,
                        response_id="chatcmpl-az-async",
                    ),
                ),
                openai_sse_response(
                    tokens=("azure ", "sync"),
                    model=AZURE_DEPLOYMENT,
                    response_id="chatcmpl-az-s1",
                ),
                openai_sse_response(
                    tokens=("azure ", "async"),
                    model=AZURE_DEPLOYMENT,
                    response_id="chatcmpl-az-s2",
                ),
            ]
        )
        async_resp = await litellm.acompletion(
            model=f"azure/{AZURE_DEPLOYMENT}",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )
        sync_chunks = list(
            litellm.completion(
                model=f"azure/{AZURE_DEPLOYMENT}",
                messages=[{"role": "user", "content": "stream"}],
                api_key=TEST_KEY,
                api_base=AZURE_API_BASE,
                api_version=AZURE_API_VERSION,
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model=AZURE_DEPLOYMENT,
            custom_llm_provider="azure",
            messages=[{"role": "user", "content": "stream"}],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert route.call_count == 3
    assert async_resp.id == "chatcmpl-az-async"
    assert async_resp.choices[0].message.content == "async azure reply"

    sync_built = litellm.stream_chunk_builder(sync_chunks)
    assert sync_built is not None
    assert sync_built.choices[0].message.content == "azure sync"

    async_built = litellm.stream_chunk_builder(async_chunks)
    assert async_built is not None
    assert async_built.choices[0].message.content == "azure async"


def test_azure_tool_calls_non_streaming_and_streaming() -> None:
    tool_calls_payload = [
        {
            "id": "call_az_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Seattle"}'},
        }
    ]
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_CHAT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(
                        content="",
                        model=AZURE_DEPLOYMENT,
                        finish_reason="tool_calls",
                        tool_calls=tool_calls_payload,
                    ),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_azure_tool_call_sse_bytes(),
                ),
            ]
        )
        response = litellm.completion(
            model=f"azure/{AZURE_DEPLOYMENT}",
            messages=[{"role": "user", "content": "Weather in Seattle?"}],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )
        stream_chunks = list(
            litellm.completion(
                model=f"azure/{AZURE_DEPLOYMENT}",
                messages=[{"role": "user", "content": "Weather in Seattle?"}],
                tools=WEATHER_TOOLS,
                tool_choice="auto",
                api_key=TEST_KEY,
                api_base=AZURE_API_BASE,
                api_version=AZURE_API_VERSION,
                stream=True,
            )
        )

    assert route.call_count == 2
    assert json.loads(route.calls[0].request.content)["tools"] == WEATHER_TOOLS
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls[0].id == "call_az_1"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Seattle"}'

    rebuilt = litellm.stream_chunk_builder(stream_chunks)
    assert rebuilt is not None
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    assert rebuilt.choices[0].message.tool_calls[0].id == "call_az_1"
    assert rebuilt.choices[0].message.tool_calls[0].function.arguments == '{"city": "Seattle"}'


@pytest.mark.parametrize(("status_code", "expected_exc"), ERROR_CASES)
def test_azure_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(AZURE_CHAT_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"azure error {status_code}", "code": str(status_code)}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model=f"azure/{AZURE_DEPLOYMENT}",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                api_base=AZURE_API_BASE,
                api_version=AZURE_API_VERSION,
                max_retries=0,
            )


def test_azure_embedding_responses_and_speech() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        embed_route = mock_router.post(AZURE_EMBED_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(embedding=(0.5, 0.25), model=AZURE_EMBED_DEPLOYMENT),
            )
        )
        resp_route = mock_router.post(AZURE_RESPONSES_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_responses_api_response(text="azure responses out", model=AZURE_DEPLOYMENT),
            )
        )
        tts_route = mock_router.post(AZURE_TTS_URL).mock(
            return_value=httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ID3-azure-tts")
        )

        embed_resp = litellm.embedding(
            model=f"azure/{AZURE_EMBED_DEPLOYMENT}",
            input=["hello azure"],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )
        responses_resp = litellm.responses(
            model=f"azure/{AZURE_DEPLOYMENT}",
            input="hello azure responses",
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )
        speech_resp = litellm.speech(
            model=f"azure/{AZURE_TTS_DEPLOYMENT}",
            voice="alloy",
            input="hello azure speech",
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )

    assert embed_route.called
    assert embed_resp.data[0]["embedding"] == [0.5, 0.25]

    assert resp_route.called
    decoded_id = base64.b64decode(responses_resp.id.removeprefix("resp_")).decode("utf-8")
    assert "response_id:resp_sdk_test_1" in decoded_id
    assert responses_resp.output[0].content[0].text == "azure responses out"

    assert tts_route.called
    assert speech_resp.content == b"ID3-azure-tts"


# ---------------------------------------------------------------------------
# Provider 6: azure_text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        (f"azure_text/{AZURE_TEXT_DEPLOYMENT}", None),
        (AZURE_TEXT_DEPLOYMENT, "azure_text"),
    ],
)
def test_azure_text_completion_and_text_completion(model_arg: str, provider_arg: str | None) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_TEXT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_text_completion_response(
                        text="azure text chat reply",
                        model=AZURE_TEXT_DEPLOYMENT,
                        response_id="cmpl-az-chat-1",
                    ),
                ),
                httpx.Response(
                    200,
                    json=openai_text_completion_response(
                        text="azure text raw reply",
                        model=AZURE_TEXT_DEPLOYMENT,
                        response_id="cmpl-az-raw-1",
                    ),
                ),
            ]
        )
        chat_resp = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "Complete this"}],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )
        text_resp = litellm.text_completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            prompt="Once upon a time",
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )

    assert route.call_count == 2
    first_req = route.calls[0].request
    assert str(first_req.url) == AZURE_TEXT_URL
    assert first_req.headers["api-key"] == TEST_KEY
    assert "Complete this" in json.loads(first_req.content)["prompt"]
    assert chat_resp.id == "cmpl-az-chat-1"
    assert chat_resp.choices[0].message.content == "azure text chat reply"
    assert chat_resp.usage.total_tokens == 9

    assert json.loads(route.calls[1].request.content)["prompt"] == "Once upon a time"
    assert text_resp.id == "cmpl-az-raw-1"
    assert text_resp.choices[0].text == "azure text raw reply"


@pytest.mark.asyncio
async def test_azure_text_async_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_TEXT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_text_completion_response(text="async azure text", model=AZURE_TEXT_DEPLOYMENT),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_text_completion_sse_bytes(tokens=("az ", "sync")),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_text_completion_sse_bytes(tokens=("az ", "async")),
                ),
            ]
        )
        async_resp = await litellm.acompletion(
            model=f"azure_text/{AZURE_TEXT_DEPLOYMENT}",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
        )
        sync_chunks = list(
            litellm.completion(
                model=f"azure_text/{AZURE_TEXT_DEPLOYMENT}",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                api_base=AZURE_API_BASE,
                api_version=AZURE_API_VERSION,
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model=AZURE_TEXT_DEPLOYMENT,
            custom_llm_provider="azure_text",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            api_base=AZURE_API_BASE,
            api_version=AZURE_API_VERSION,
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert route.call_count == 3
    assert async_resp.choices[0].message.content == "async azure text"

    sync_built = litellm.stream_chunk_builder(sync_chunks)
    assert sync_built is not None
    assert sync_built.choices[0].message.content == "az sync"

    async_built = litellm.stream_chunk_builder(async_chunks)
    assert async_built is not None
    assert async_built.choices[0].message.content == "az async"


@pytest.mark.parametrize(("status_code", "expected_exc"), ERROR_CASES)
def test_azure_text_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(AZURE_TEXT_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"azure_text error {status_code}"}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model=f"azure_text/{AZURE_TEXT_DEPLOYMENT}",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                api_base=AZURE_API_BASE,
                api_version=AZURE_API_VERSION,
                max_retries=0,
            )


# ---------------------------------------------------------------------------
# Provider 7: azure_speech (SDK routes via azure/speech/* and azure_speech/*)
# ---------------------------------------------------------------------------


def test_azure_speech_tts_via_azure_speech_model_prefix() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_SPEECH_TTS_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "audio/mpeg"},
                content=b"ID3-azure-speech-tts",
            )
        )
        response = litellm.speech(
            model="azure/speech/azure-tts",
            voice="en-US-AriaNeural",
            input="Hello Azure Speech",
            api_key=TEST_KEY,
            api_base=AZURE_SPEECH_COG_BASE,
        )

    assert route.called
    request = route.calls[0].request
    assert str(request.url) == AZURE_SPEECH_TTS_URL
    assert request.headers["ocp-apim-subscription-key"] == TEST_KEY
    assert request.headers["content-type"] == "application/ssml+xml"
    body_text = request.content.decode("utf-8")
    assert "en-US-AriaNeural" in body_text
    assert "Hello Azure Speech" in body_text
    assert response.content == b"ID3-azure-speech-tts"


@pytest.mark.asyncio
async def test_azure_speech_tts_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_SPEECH_TTS_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "audio/mpeg"},
                content=b"ID3-azure-speech-async",
            )
        )
        response = await litellm.aspeech(
            model="speech/azure-tts",
            custom_llm_provider="azure",
            voice="en-US-AriaNeural",
            input="Async Azure Speech",
            api_key=TEST_KEY,
            api_base=AZURE_SPEECH_COG_BASE,
        )

    assert route.called
    assert response.content == b"ID3-azure-speech-async"


def test_azure_speech_stt_transcription_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(AZURE_SPEECH_STT_URL).mock(
            return_value=httpx.Response(
                200,
                json={"RecognitionStatus": "Success", "DisplayText": "transcribed azure speech"},
            )
        )
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "sample.wav"
        response = litellm.transcription(
            model="azure/speech/azure-stt",
            file=audio_file,
            api_key=TEST_KEY,
            api_base=AZURE_SPEECH_COG_BASE,
        )

    assert route.called
    request = route.calls[0].request
    assert str(request.url) == AZURE_SPEECH_STT_URL
    assert request.headers["ocp-apim-subscription-key"] == TEST_KEY
    assert request.content == wav_bytes
    assert response.text == "transcribed azure speech"


@pytest.mark.parametrize("status_code", [400, 401, 404, 429, 500])
def test_azure_speech_tts_error_mapping(status_code: int) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(AZURE_SPEECH_TTS_URL).mock(
            return_value=httpx.Response(status_code, text=f"azure speech error {status_code}")
        )
        with pytest.raises(BaseLLMException) as exc_info:
            litellm.speech(
                model="azure/speech/azure-tts",
                voice="en-US-AriaNeural",
                input="Hello",
                api_key=TEST_KEY,
                api_base=AZURE_SPEECH_COG_BASE,
                max_retries=0,
            )
    assert exc_info.value.status_code == status_code


@pytest.mark.skip(
    reason="main finding: LlmProviders.AZURE_SPEECH ('azure_speech') is proxy pass-through only and has no SDK dispatch in litellm.speech or litellm.transcription"
)
@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        ("azure_speech/short-audio", None),
        ("short-audio", "azure_speech"),
    ],
)
def test_azure_speech_provider_prefix_sdk_route(model_arg: str, provider_arg: str | None) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(AZURE_SPEECH_TTS_URL).mock(
            return_value=httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ID3-audio")
        )
        response = litellm.speech(
            model=model_arg,
            custom_llm_provider=provider_arg,
            voice="en-US-AriaNeural",
            input="Hello",
            api_key=TEST_KEY,
            api_base=AZURE_SPEECH_COG_BASE,
        )
    assert response.content == b"ID3-audio"
