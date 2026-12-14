from __future__ import annotations

import base64
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    anthropic_sse_bytes,
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_responses_api_response,
    openai_sse_response,
)

FOUNDRY_BASE: Final = "https://my-foundry.services.ai.azure.com/models"
FOUNDRY_ROOT: Final = "https://my-foundry.services.ai.azure.com"
FOUNDRY_CHAT_URL: Final = f"{FOUNDRY_BASE}/chat/completions"
FOUNDRY_EMBED_URL: Final = f"{FOUNDRY_BASE}/embeddings"
FOUNDRY_ANTHROPIC_URL: Final = f"{FOUNDRY_ROOT}/anthropic/v1/messages"
FOUNDRY_RESPONSES_URL: Final = f"{FOUNDRY_ROOT}/openai/v1/responses"
FOUNDRY_MODEL: Final = "Llama-3.3-70B-Instruct"
FOUNDRY_CLAUDE_MODEL: Final = "claude-sonnet-4-5"
FOUNDRY_EMBED_MODEL: Final = "Cohere-embed-v3-english"
TEST_KEY: Final = "test-azure-ai-key"
TEST_AD_TOKEN: Final = "test-azure-ai-ad-token"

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


def _azure_ai_tool_call_sse_bytes(
    *,
    model: str = FOUNDRY_MODEL,
    response_id: str = "chatcmpl-azai-tool-stream-1",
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
                                "id": "call_azai_1",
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
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "London"}'}}]},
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
            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
        },
    )
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "provider_arg"),
    [
        (f"azure_ai/{FOUNDRY_MODEL}", None),
        (FOUNDRY_MODEL, "azure_ai"),
    ],
)
def test_azure_ai_completion_request_and_response(model_arg: str, provider_arg: str | None) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(FOUNDRY_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="azure ai reply",
                    model=FOUNDRY_MODEL,
                    response_id="chatcmpl-azai-1",
                    prompt_tokens=15,
                    completion_tokens=7,
                ),
            )
        )
        response = litellm.completion(
            model=model_arg,
            custom_llm_provider=provider_arg,
            messages=[{"role": "user", "content": "hi foundry"}],
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
            temperature=0.4,
        )

    assert route.called
    request = route.calls[0].request
    assert str(request.url) == FOUNDRY_CHAT_URL
    assert request.headers["api-key"] == TEST_KEY
    body = json.loads(request.content)
    assert body["model"] == FOUNDRY_MODEL
    assert body["messages"] == [{"role": "user", "content": "hi foundry"}]
    assert body["temperature"] == 0.4

    assert response.id == "chatcmpl-azai-1"
    assert response.choices[0].message.content == "azure ai reply"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 15
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 22


def test_azure_ai_api_version_and_ad_token() -> None:
    versioned_url = f"{FOUNDRY_CHAT_URL}?api-version=2024-05-01-preview"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(versioned_url).mock(
            side_effect=[
                httpx.Response(200, json=openai_chat_response(content="versioned key", model=FOUNDRY_MODEL)),
                httpx.Response(200, json=openai_chat_response(content="ad token", model=FOUNDRY_MODEL)),
            ]
        )
        resp_key = litellm.completion(
            model=f"azure_ai/{FOUNDRY_MODEL}",
            messages=[{"role": "user", "content": "one"}],
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
            api_version="2024-05-01-preview",
        )
        resp_ad = litellm.completion(
            model=f"azure_ai/{FOUNDRY_MODEL}",
            messages=[{"role": "user", "content": "two"}],
            api_base=FOUNDRY_BASE,
            api_version="2024-05-01-preview",
            azure_ad_token=TEST_AD_TOKEN,
        )

    assert route.call_count == 2
    assert route.calls[0].request.url.params["api-version"] == "2024-05-01-preview"
    assert route.calls[1].request.headers["authorization"] == f"Bearer {TEST_AD_TOKEN}"
    assert resp_key.choices[0].message.content == "versioned key"
    assert resp_ad.choices[0].message.content == "ad token"


@pytest.mark.asyncio
async def test_azure_ai_acompletion_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(FOUNDRY_CHAT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(
                        content="async foundry reply",
                        model=FOUNDRY_MODEL,
                        response_id="chatcmpl-azai-async",
                    ),
                ),
                openai_sse_response(
                    tokens=("foundry ", "sync"),
                    model=FOUNDRY_MODEL,
                    response_id="chatcmpl-azai-s1",
                ),
                openai_sse_response(
                    tokens=("foundry ", "async"),
                    model=FOUNDRY_MODEL,
                    response_id="chatcmpl-azai-s2",
                ),
            ]
        )
        async_resp = await litellm.acompletion(
            model=f"azure_ai/{FOUNDRY_MODEL}",
            messages=[{"role": "user", "content": "hi"}],
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
        )
        sync_chunks = list(
            litellm.completion(
                model=f"azure_ai/{FOUNDRY_MODEL}",
                messages=[{"role": "user", "content": "stream"}],
                api_key=TEST_KEY,
                api_base=FOUNDRY_BASE,
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model=FOUNDRY_MODEL,
            custom_llm_provider="azure_ai",
            messages=[{"role": "user", "content": "stream"}],
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert route.call_count == 3
    assert async_resp.id == "chatcmpl-azai-async"
    assert async_resp.choices[0].message.content == "async foundry reply"

    sync_built = litellm.stream_chunk_builder(sync_chunks)
    assert sync_built is not None
    assert sync_built.choices[0].message.content == "foundry sync"

    async_built = litellm.stream_chunk_builder(async_chunks)
    assert async_built is not None
    assert async_built.choices[0].message.content == "foundry async"


def test_azure_ai_tool_calls_non_streaming_and_streaming() -> None:
    tool_calls_payload = [
        {
            "id": "call_azai_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "London"}'},
        }
    ]
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(FOUNDRY_CHAT_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(
                        content="",
                        model=FOUNDRY_MODEL,
                        finish_reason="tool_calls",
                        tool_calls=tool_calls_payload,
                    ),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_azure_ai_tool_call_sse_bytes(),
                ),
            ]
        )
        response = litellm.completion(
            model=f"azure_ai/{FOUNDRY_MODEL}",
            messages=[{"role": "user", "content": "Weather in London?"}],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
        )
        stream_chunks = list(
            litellm.completion(
                model=f"azure_ai/{FOUNDRY_MODEL}",
                messages=[{"role": "user", "content": "Weather in London?"}],
                tools=WEATHER_TOOLS,
                tool_choice="auto",
                api_key=TEST_KEY,
                api_base=FOUNDRY_BASE,
                stream=True,
            )
        )

    assert route.call_count == 2
    assert json.loads(route.calls[0].request.content)["tools"] == WEATHER_TOOLS
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls[0].id == "call_azai_1"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "London"}'

    rebuilt = litellm.stream_chunk_builder(stream_chunks)
    assert rebuilt is not None
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    assert rebuilt.choices[0].message.tool_calls[0].id == "call_azai_1"
    assert rebuilt.choices[0].message.tool_calls[0].function.arguments == '{"city": "London"}'


@pytest.mark.parametrize(("status_code", "expected_exc"), ERROR_CASES)
def test_azure_ai_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(FOUNDRY_CHAT_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"azure_ai error {status_code}"}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model=f"azure_ai/{FOUNDRY_MODEL}",
                messages=[{"role": "user", "content": "hi"}],
                api_key=TEST_KEY,
                api_base=FOUNDRY_BASE,
                max_retries=0,
            )


@pytest.mark.asyncio
async def test_azure_ai_claude_route_completion_streaming_and_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(FOUNDRY_ANTHROPIC_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=anthropic_message_response(
                        text="claude on azure ai",
                        model=FOUNDRY_CLAUDE_MODEL,
                        message_id="msg_azai_1",
                    ),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=anthropic_sse_bytes(
                        tokens=("claude ", "stream"),
                        model=FOUNDRY_CLAUDE_MODEL,
                        message_id="msg_azai_stream_1",
                    ),
                ),
                httpx.Response(
                    200,
                    json=anthropic_message_response(
                        model=FOUNDRY_CLAUDE_MODEL,
                        message_id="msg_azai_tool_1",
                        stop_reason="tool_use",
                        content_blocks=[
                            {
                                "type": "tool_use",
                                "id": "toolu_azai_1",
                                "name": "get_weather",
                                "input": {"city": "Boston"},
                            }
                        ],
                    ),
                ),
            ]
        )
        resp = litellm.completion(
            model=f"azure_ai/{FOUNDRY_CLAUDE_MODEL}",
            messages=[{"role": "user", "content": "hi claude"}],
            api_key=TEST_KEY,
            api_base=FOUNDRY_ROOT,
        )
        async_stream = await litellm.acompletion(
            model=FOUNDRY_CLAUDE_MODEL,
            custom_llm_provider="azure_ai",
            messages=[{"role": "user", "content": "stream"}],
            api_key=TEST_KEY,
            api_base=FOUNDRY_ROOT,
            stream=True,
        )
        stream_chunks = [chunk async for chunk in async_stream]
        tool_resp = litellm.completion(
            model=f"azure_ai/{FOUNDRY_CLAUDE_MODEL}",
            messages=[{"role": "user", "content": "Weather in Boston?"}],
            tools=WEATHER_TOOLS,
            api_key=TEST_KEY,
            api_base=FOUNDRY_ROOT,
        )

    assert route.call_count == 3
    first_req = route.calls[0].request
    assert str(first_req.url) == FOUNDRY_ANTHROPIC_URL
    assert first_req.headers.get("api-key") == TEST_KEY or first_req.headers.get("x-api-key") == TEST_KEY
    assert "anthropic-version" in first_req.headers
    assert resp.id.startswith("chatcmpl-")
    assert resp.choices[0].message.content == "claude on azure ai"

    rebuilt = litellm.stream_chunk_builder(stream_chunks)
    assert rebuilt is not None
    assert rebuilt.choices[0].message.content == "claude stream"

    assert tool_resp.choices[0].finish_reason == "tool_calls"
    assert tool_resp.choices[0].message.tool_calls[0].id == "toolu_azai_1"
    assert tool_resp.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_resp.choices[0].message.tool_calls[0].function.arguments) == {"city": "Boston"}


@pytest.mark.asyncio
async def test_azure_ai_embedding_and_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock_router:
        embed_route = mock_router.post(FOUNDRY_EMBED_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_embedding_response(embedding=(0.1, 0.9), model=FOUNDRY_EMBED_MODEL),
                ),
                httpx.Response(
                    200,
                    json=openai_embedding_response(embedding=(0.2, 0.8), model=FOUNDRY_EMBED_MODEL),
                ),
            ]
        )
        resp_route = mock_router.post(FOUNDRY_RESPONSES_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_responses_api_response(text="foundry responses out", model="gpt-4o"),
            )
        )

        sync_embed = litellm.embedding(
            model=f"azure_ai/{FOUNDRY_EMBED_MODEL}",
            input=["hello"],
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
        )
        async_embed = await litellm.aembedding(
            model=FOUNDRY_EMBED_MODEL,
            custom_llm_provider="azure_ai",
            input=["hello async"],
            api_key=TEST_KEY,
            api_base=FOUNDRY_BASE,
        )
        responses_resp = litellm.responses(
            model="azure_ai/gpt-4o",
            input="hello foundry responses",
            api_key=TEST_KEY,
            api_base=FOUNDRY_ROOT,
        )

    assert embed_route.call_count == 2
    assert sync_embed.data[0]["embedding"] == [0.1, 0.9]
    assert async_embed.data[0]["embedding"] == [0.2, 0.8]

    assert resp_route.called
    decoded_id = base64.b64decode(responses_resp.id.removeprefix("resp_")).decode("utf-8")
    assert "response_id:resp_sdk_test_1" in decoded_id
    assert responses_resp.output[0].content[0].text == "foundry responses out"
