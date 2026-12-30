#!/usr/bin/env python3
"""
Test to verify the Google GenAI generate_content handler functionality
"""

import asyncio
import json
import time
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.google_genai import agenerate_content, agenerate_content_stream
from litellm.google_genai.adapters.handler import GenerateContentToCompletionHandler
from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter, GoogleGenAIStreamWrapper
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage


def test_stream_response_when_stream_requested_sync():
    """
    Test that when a stream response is returned and streaming was requested,
    the sync handler correctly transforms it to generate_content streaming format.
    """
    # Mock a stream response
    mock_stream = MagicMock()
    mock_stream.__iter__ = MagicMock(return_value=iter([]))

    # Mock the GoogleGenAIAdapter's translate_completion_output_params_streaming method
    with patch.object(
        GoogleGenAIAdapter,
        "translate_completion_output_params_streaming",
        return_value=mock_stream,
    ) as mock_translate:
        with patch("litellm.completion", return_value=mock_stream):
            # Call the handler with stream=True
            result = GenerateContentToCompletionHandler.generate_content_handler(
                model="gemini-pro",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                litellm_params={},  # Empty dict for params
                stream=True,
            )

            # Verify that translate_completion_output_params_streaming was called
            mock_translate.assert_called_once_with(mock_stream)
            # Verify the result is the transformed stream
            assert result == mock_stream


@pytest.mark.asyncio
async def test_bridged_stream_generate_content_returns_litellm_headers_without_provider_headers(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    from fastapi import FastAPI

    from litellm.proxy import proxy_server
    from litellm.proxy.google_endpoints.endpoints import router

    api_base: Final = "http://upstream.test/v1"
    deployment: Final = {"model": "openai/gpt-5.4-mini", "api_base": api_base, "api_key": "local"}
    llm_router: Final = litellm.Router(model_list=[{"model_name": "chat", "litellm_params": deployment}])
    monkeypatch.setattr(proxy_server, "llm_router", llm_router)
    app: Final = FastAPI()
    app.include_router(router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        with respx.mock() as upstream:
            upstream.post(f"{api_base}/chat/completions").respond(
                text=_CHAT_SSE_WITH_USAGE, headers={"content-type": "text/event-stream", "x-request-id": "upstream"}
            )
            response: Final = await client.post(
                "/v1beta/models/chat:streamGenerateContent?alt=sse",
                json={"contents": [{"role": "user", "parts": [{"text": "12 * 12"}]}]},
            )

    assert response.status_code == 200, response.text
    assert "144" in response.text and "STOP" in response.text
    assert response.headers["x-litellm-model-api-base"] == api_base
    assert "llm_provider-x-request-id" not in response.headers


@pytest.mark.asyncio
async def test_bridged_stream_generate_content_sends_no_cost_headers_before_the_stream_is_priced(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    from fastapi import FastAPI

    from litellm.proxy import proxy_server
    from litellm.proxy.google_endpoints.endpoints import router

    api_base: Final = "http://upstream.test/v1"
    deployment: Final = {"model": "openai/gpt-5.4-mini", "api_base": api_base, "api_key": "local"}
    llm_router: Final = litellm.Router(model_list=[{"model_name": "chat", "litellm_params": deployment}])
    monkeypatch.setattr(proxy_server, "llm_router", llm_router)
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": 0.001}})
    app: Final = FastAPI()
    app.include_router(router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        with respx.mock() as upstream:
            upstream.post(f"{api_base}/chat/completions").respond(
                text=_CHAT_SSE_WITH_USAGE, headers={"content-type": "text/event-stream"}
            )
            response: Final = await client.post(
                "/v1beta/models/chat:streamGenerateContent?alt=sse",
                json={"contents": [{"role": "user", "parts": [{"text": "12 * 12"}]}]},
            )

    assert response.status_code == 200, response.text
    assert "144" in response.text and "STOP" in response.text
    assert response.headers["x-litellm-model-api-base"] == api_base
    assert [key for key in response.headers if key.startswith("x-litellm-response-cost")] == []
    assert "x-litellm-callback-duration-ms" not in response.headers
    assert float(response.headers["x-litellm-key-spend"]) == 0.0



@pytest.mark.asyncio
async def test_bridged_sdk_stream_supports_async_generator_protocol(_httpx_transport: None):
    from collections.abc import AsyncGenerator

    api_base: Final = "http://upstream.test/v1"
    with respx.mock() as upstream:
        upstream.post(f"{api_base}/chat/completions").respond(
            text=_CHAT_SSE_WITH_USAGE, headers={"content-type": "text/event-stream"}
        )
        stream: Final = await agenerate_content_stream(
            model="openai/gpt-5.4-mini",
            api_base=api_base,
            api_key="local",
            contents=[{"role": "user", "parts": [{"text": "12 * 12"}]}],
        )
        assert isinstance(stream, AsyncGenerator)
        first: Final = await stream.asend(None)
        assert first.startswith(b"data: ")
        with pytest.raises(RuntimeError, match="caller stopped"):
            await stream.athrow(RuntimeError("caller stopped"))
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

def test_stream_transformation_error_sync():
    """
    Test that when a stream transformation fails, the sync handler raises a ValueError.
    """
    # Mock a stream response
    mock_stream = MagicMock()
    mock_stream.__iter__ = MagicMock(return_value=iter([]))

    # Mock the GoogleGenAIAdapter's translate_completion_output_params_streaming method to return None
    with patch.object(
        GoogleGenAIAdapter,
        "translate_completion_output_params_streaming",
        return_value=None,
    ):
        # Patch litellm.completion directly to prevent real API calls
        with patch("litellm.completion", return_value=mock_stream):
            # Call the handler with stream=True and expect a ValueError
            with pytest.raises(ValueError, match="Failed to transform streaming response"):
                GenerateContentToCompletionHandler.generate_content_handler(
                    model="gemini-pro",
                    contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                    litellm_params={},  # Empty dict for params
                    stream=True,
                )


@pytest.mark.asyncio
async def test_stream_transformation_error_async():
    """
    Test that when a stream transformation fails, the async handler raises a ValueError.
    """
    # Mock a stream response
    mock_stream = MagicMock()
    mock_stream.__aiter__ = AsyncMock(return_value=mock_stream)

    # Mock the GoogleGenAIAdapter's translate_completion_output_params_streaming method to return None
    with patch.object(
        GoogleGenAIAdapter,
        "translate_completion_output_params_streaming",
        return_value=None,
    ):
        # Mock litellm.acompletion at the module level where it's imported
        # We need to patch it in the handler module, not in litellm itself
        with patch("litellm.google_genai.adapters.handler.litellm") as mock_litellm:
            # Use AsyncMock for async function
            mock_litellm.acompletion = AsyncMock(return_value=mock_stream)
            # Call the handler with stream=True and expect a ValueError
            with pytest.raises(ValueError, match="Failed to transform streaming response"):
                await GenerateContentToCompletionHandler.async_generate_content_handler(
                    model="gemini-pro",
                    contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                    litellm_params={},  # Empty dict for params
                    stream=True,
                )


def test_citation_metadata_transformation():
    """
    Test that citationMetadata.citationSources is properly transformed to citationMetadata.citations
    to avoid Pydantic validation errors.
    """
    from unittest.mock import MagicMock

    import httpx

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig

    # Create a mock response with citationMetadata.citationSources (the problematic format)
    mock_response_data = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "This is a video analysis response with citation metadata."}],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
                "safetyRatings": [],
                "citationMetadata": {
                    "citationSources": [
                        {
                            "startIndex": 5848,
                            "endIndex": 5900,
                            "uri": "https://example.com/video-source",
                            "license": "MIT",
                            "title": "Video Analysis Source",
                            "publicationDate": "2024-01-15",
                        },
                        {
                            "startIndex": 6200,
                            "endIndex": 6250,
                            "uri": "https://another-source.com/reference",
                            "license": "CC-BY",
                            "title": "Another Reference",
                            "publicationDate": "2024-02-01",
                        },
                    ]
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 150,
            "candidatesTokenCount": 200,
            "totalTokenCount": 350,
        },
        "responseId": "test-response-123",
    }

    # Create mock httpx response
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.json.return_value = mock_response_data
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {}

    # Create logging object
    logging_obj = LiteLLMLoggingObj(
        model="gemini-2.5-flash",
        messages=[],
        stream=False,
        call_type="generate_content",
        start_time=1234567890,
        litellm_call_id="test-call-123",
        function_id="test-function-123",
    )

    # Create GoogleGenAI config
    config = GoogleGenAIConfig()

    # Test the transformation
    try:
        result = config.transform_generate_content_response(
            model="gemini-2.5-flash",
            raw_response=mock_httpx_response,
            logging_obj=logging_obj,
        )

        # Verify the transformation worked
        assert result is not None

        # Check that citationSources was transformed to citations
        if hasattr(result, "candidates") and result.candidates:
            candidate = result.candidates[0]
            if hasattr(candidate, "citationMetadata") and candidate.citationMetadata:
                # The citationMetadata should now have 'citations' instead of 'citationSources'
                citation_metadata = candidate.citationMetadata

                # Check that citations field exists
                assert hasattr(citation_metadata, "citations"), "citations field should exist after transformation"

                # Verify the citations data is preserved
                if hasattr(citation_metadata, "citations") and citation_metadata.citations:
                    assert len(citation_metadata.citations) == 2, "Should have 2 citations"
                    assert citation_metadata.citations[0]["uri"] == "https://example.com/video-source"
                    assert citation_metadata.citations[1]["uri"] == "https://another-source.com/reference"

        print("✅ Citation metadata transformation test passed!")

    except Exception as e:
        pytest.fail(f"Citation metadata transformation failed: {e}")


@pytest.mark.asyncio
async def test_generate_content_adapter_preserves_proxy_server_request():
    """
    Ensure GenerateContentToCompletionHandler forwards proxy_server_request
    to the downstream completion call so proxy spend logging captures the request body.
    """
    from litellm.types.router import GenericLiteLLMParams
    from litellm.types.utils import Choices, Message, ModelResponse

    handler = GenerateContentToCompletionHandler()

    dummy_proxy_request: dict[str, object] = {
        "url": "http://localhost:4000/v1beta/models/gemini-2.0-flash:generateContent",
        "method": "POST",
        "headers": {"content-type": "application/json"},
        "body": {"contents": [{"role": "user", "parts": [{"text": "Hello, world!"}]}]},
    }

    gemini_data: list[dict[str, object]] = [{"role": "user", "parts": [{"text": "Hello, world!"}]}]

    mock_response = ModelResponse(choices=[Choices(message=Message(content="Hi!", role="assistant"))])

    with patch(
        "litellm.google_genai.adapters.handler.litellm.acompletion",
        new_callable=AsyncMock,
    ) as mock_acompletion:
        mock_acompletion.return_value = mock_response

        await handler.async_generate_content_handler(
            model="gemini-2.0-flash",
            contents=gemini_data,
            litellm_params=GenericLiteLLMParams(),
            proxy_server_request=dummy_proxy_request,
            metadata={"source": "unit_test"},
        )

        assert mock_acompletion.called, "Inner acompletion was not called"
        called_kwargs = mock_acompletion.call_args.kwargs

        assert "proxy_server_request" in called_kwargs, "proxy_server_request was dropped from completion_kwargs"
        assert called_kwargs["proxy_server_request"] == dummy_proxy_request


_CHAT_SSE = (
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"144"},"finish_reason":null}]}\n\n'
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)
_CHAT_BODY: dict[str, object] = {
    "id": "c",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "144"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


_CHAT_SSE_WITH_USAGE = _CHAT_SSE.replace(
    "data: [DONE]",
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],'
    '"usage":{"prompt_tokens":340,"completion_tokens":1,"total_tokens":341}}\n\n'
    "data: [DONE]",
)

_ANTHROPIC_SSE: Final = "".join(
    f"event: {event}\ndata: {json.dumps(data)}\n\n"
    for event, data in (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 20, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "144"}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        ),
        ("message_stop", {"type": "message_stop"}),
    )
)


class _FailureCallTypes(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.call_types: list[str] = []

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.call_types.append(kwargs["call_type"])

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.call_types.append(kwargs["call_type"])


class _SuccessPayloads(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.model_groups: list[str | None] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.model_groups.append(kwargs["standard_logging_object"]["model_group"])


@pytest.fixture
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


async def _drain(stream: object) -> None:
    async for _ in stream:
        pass


@pytest.mark.asyncio
async def test_generate_content_adapter_keeps_provider_error_status(_httpx_transport: None):
    from litellm.types.router import GenericLiteLLMParams

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "max_tokens must be positive"}})
        )
        with pytest.raises(litellm.BadRequestError) as exc_info:
            await GenerateContentToCompletionHandler.async_generate_content_handler(
                model="hosted_vllm/grok",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                litellm_params=GenericLiteLLMParams(api_base="http://upstream.test/v1", api_key="k"),
                config={"maxOutputTokens": -5},
            )

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_generate_content_adapter_logs_router_model_group(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    from litellm.types.router import GenericLiteLLMParams

    success_payloads = _SuccessPayloads()
    monkeypatch.setattr(litellm, "callbacks", [success_payloads])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_CHAT_BODY)
        )
        await GenerateContentToCompletionHandler.async_generate_content_handler(
            model="hosted_vllm/grok",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_params=GenericLiteLLMParams(api_base="http://upstream.test/v1", api_key="k"),
            litellm_metadata={"model_group": "grok-group"},
        )
    await asyncio.sleep(0.5)

    assert "grok-group" in success_payloads.model_groups


@pytest.mark.parametrize(
    ("stream", "requested_stream_options", "expected_stream_options"),
    [
        (True, None, {"include_usage": True}),
        (True, {"include_usage": True}, {"include_usage": True}),
        (True, {"include_usage": False}, None),
        (False, None, None),
    ],
)
@pytest.mark.asyncio
async def test_generate_content_adapter_asks_openai_compatible_upstream_for_stream_usage(
    _httpx_transport: None,
    stream: bool,
    requested_stream_options: dict[str, bool] | None,
    expected_stream_options: dict[str, bool] | None,
):
    from litellm.types.router import GenericLiteLLMParams

    with respx.mock() as upstream:
        route = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=(
                httpx.Response(200, text=_CHAT_SSE, headers={"content-type": "text/event-stream"})
                if stream
                else httpx.Response(200, json=_CHAT_BODY)
            )
        )
        response = await GenerateContentToCompletionHandler.async_generate_content_handler(
            model="hosted_vllm/grok",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_params=GenericLiteLLMParams(api_base="http://upstream.test/v1", api_key="k"),
            stream=stream,
            **({} if requested_stream_options is None else {"stream_options": requested_stream_options}),
        )
        if stream:
            await _drain(response)

    assert json.loads(route.calls[0].request.content).get("stream_options") == expected_stream_options


@pytest.mark.parametrize(
    ("model", "api_base", "upstream_url", "upstream_sse", "prompt_tokens"),
    [
        (
            "hosted_vllm/grok",
            "http://upstream.test/v1",
            "http://upstream.test/v1/chat/completions",
            _CHAT_SSE_WITH_USAGE,
            340,
        ),
        ("anthropic/claude-haiku-4-5", "http://upstream.test", "http://upstream.test/v1/messages", _ANTHROPIC_SSE, 20),
    ],
    ids=["openai_compatible", "anthropic"],
)
@pytest.mark.asyncio
async def test_generate_content_adapter_stream_ends_with_upstream_usage(
    _httpx_transport: None, model: str, api_base: str, upstream_url: str, upstream_sse: str, prompt_tokens: int
):
    payloads: Final = await _adapter_stream_payloads(model, api_base, upstream_url, upstream_sse)

    assert payloads[-1]["candidates"][0]["finishReason"] == "STOP"
    assert payloads[-1]["usageMetadata"]["promptTokenCount"] == prompt_tokens


@pytest.mark.parametrize(
    ("model", "api_base", "upstream_url", "upstream_sse"),
    [
        ("hosted_vllm/grok", "http://upstream.test/v1", "http://upstream.test/v1/chat/completions", _CHAT_SSE),
        ("anthropic/claude-haiku-4-5", "http://upstream.test", "http://upstream.test/v1/messages", _ANTHROPIC_SSE),
    ],
    ids=["openai_compatible", "anthropic"],
)
@pytest.mark.asyncio
async def test_generate_content_adapter_stream_without_usage_still_ends_with_stop(
    _httpx_transport: None, model: str, api_base: str, upstream_url: str, upstream_sse: str
):
    payloads: Final = await _adapter_stream_payloads(
        model, api_base, upstream_url, upstream_sse, stream_options={"include_usage": False}
    )

    assert [payload["candidates"][0].get("finishReason") for payload in payloads][-1] == "STOP"


async def _adapter_stream_payloads(model: str, api_base: str, upstream_url: str, upstream_sse: str, **kwargs: object):
    from litellm.types.router import GenericLiteLLMParams

    with respx.mock() as upstream:
        upstream.post(upstream_url).mock(
            return_value=httpx.Response(200, text=upstream_sse, headers={"content-type": "text/event-stream"})
        )
        response = await GenerateContentToCompletionHandler.async_generate_content_handler(
            model=model,
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_params=GenericLiteLLMParams(api_base=api_base, api_key="k"),
            stream=True,
            **kwargs,
        )
        events: Final = [chunk async for chunk in response]

    return [
        json.loads(line.removeprefix("data: "))
        for line in b"".join(events).decode().splitlines()
        if line.startswith("data: {")
    ]


@pytest.mark.parametrize("entrypoint", ["agenerate_content", "agenerate_content_stream"])
@pytest.mark.asyncio
async def test_generate_content_adapter_failure_is_logged_once(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str
):
    failures = _FailureCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [failures])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "max_tokens must be positive"}})
        )
        with pytest.raises(litellm.BadRequestError):
            await getattr(litellm.google_genai, entrypoint)(
                model="hosted_vllm/grok",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                api_base="http://upstream.test/v1",
                api_key="k",
            )
    await asyncio.sleep(0.5)

    assert failures.call_types == ["acompletion"]


def test_sync_generate_content_adapter_failure_is_logged_once(_httpx_transport: None, monkeypatch: pytest.MonkeyPatch):
    failures = _FailureCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [failures])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "max_tokens must be positive"}})
        )
        with pytest.raises(litellm.BadRequestError):
            litellm.google_genai.generate_content(
                model="hosted_vllm/grok",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                api_base="http://upstream.test/v1",
                api_key="k",
            )
    time.sleep(0.5)

    assert failures.call_types == ["completion"]


def _stream_chunk(content: str | None, finish_reason: str | None, usage: Usage | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content=content), finish_reason=finish_reason)],
        **({} if usage is None else {"usage": usage}),
    )


_FINISH_WITHOUT_USAGE: Final = (_stream_chunk("144", None), _stream_chunk(None, "stop"))
_FINISH_WITH_USAGE: Final = (
    _stream_chunk("144", None),
    _stream_chunk(None, "stop", Usage(prompt_tokens=20, completion_tokens=1, total_tokens=21)),
)


@pytest.mark.parametrize(
    ("chunks", "prompt_tokens"), [(_FINISH_WITHOUT_USAGE, 0), (_FINISH_WITH_USAGE, 20)], ids=["no_usage", "usage"]
)
def test_stream_wrapper_iteration_ends_with_one_stop_event(chunks: tuple[ModelResponseStream, ...], prompt_tokens: int):
    events: Final = list(GoogleGenAIStreamWrapper(completion_stream=iter(chunks)))

    assert [event["candidates"][0].get("finishReason") for event in events] == [None, "STOP"]
    assert events[-1]["usageMetadata"]["promptTokenCount"] == prompt_tokens


@pytest.mark.parametrize(
    ("chunks", "prompt_tokens"), [(_FINISH_WITHOUT_USAGE, 0), (_FINISH_WITH_USAGE, 20)], ids=["no_usage", "usage"]
)
@pytest.mark.asyncio
async def test_stream_wrapper_async_iteration_ends_with_one_stop_event(
    chunks: tuple[ModelResponseStream, ...], prompt_tokens: int
):
    async def completion_stream():
        for chunk in chunks:
            yield chunk

    events: Final = [event async for event in GoogleGenAIStreamWrapper(completion_stream=completion_stream())]

    assert [event["candidates"][0].get("finishReason") for event in events] == [None, "STOP"]
    assert events[-1]["usageMetadata"]["promptTokenCount"] == prompt_tokens


class _ChatStreamWithProviderHeaders:
    def __init__(self, provider_headers: dict[str, object]) -> None:
        self._hidden_params = {"additional_headers": provider_headers, "model_id": "chat-deployment"}

    def __aiter__(self) -> "_ChatStreamWithProviderHeaders":
        return self

    async def __anext__(self) -> ModelResponseStream:
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_generate_content_bridged_to_chat_completions_carries_the_provider_headers_to_the_proxy():
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy.common_request_processing import _bridged_provider_headers
    from litellm.types.utils import Choices, Message, ModelResponse

    completion: Final = ModelResponse(
        id="chatcmpl-1",
        model="test-model",
        choices=[Choices(index=0, finish_reason="stop", message=Message(role="assistant", content="hi"))],
    )
    completion._hidden_params = {
        "additional_headers": {"llm_provider-x-firerouter-served-model": "served-model-1"},
        "model_id": "chat-deployment",
    }
    logging_obj: Final = LiteLLMLoggingObj(
        model="test-model",
        messages=[],
        stream=False,
        call_type="agenerate_content",
        start_time=1234567890,
        litellm_call_id="test-call-123",
        function_id="test-function-123",
    )

    with patch("litellm.acompletion", new=AsyncMock(return_value=completion)):
        result: Final = await GenerateContentToCompletionHandler.async_generate_content_handler(
            model="test-model",
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
            litellm_params=litellm.types.router.GenericLiteLLMParams(),
            litellm_logging_obj=logging_obj,
        )

    assert _bridged_provider_headers(result, logging_obj) == {
        "llm_provider-x-firerouter-served-model": "served-model-1"
    }
    assert "_hidden_params" not in result

    completion._hidden_params = {}
    with patch("litellm.acompletion", new=AsyncMock(return_value=completion)):
        fallback_result: Final = await GenerateContentToCompletionHandler.async_generate_content_handler(
            model="test-model",
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
            litellm_params=litellm.types.router.GenericLiteLLMParams(),
            litellm_logging_obj=logging_obj,
        )

    assert _bridged_provider_headers(fallback_result, logging_obj) == {}


@pytest.mark.asyncio
async def test_stream_generate_content_bridged_to_chat_completions_carries_the_provider_headers_to_the_proxy():
    from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict

    provider_headers: Final = {"llm_provider-x-firerouter-served-model": "served-model-1"}

    with patch("litellm.acompletion", new=AsyncMock(return_value=_ChatStreamWithProviderHeaders(provider_headers))):
        stream: Final = await GenerateContentToCompletionHandler.async_generate_content_handler(
            model="test-model",
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
            litellm_params=litellm.types.router.GenericLiteLLMParams(),
            stream=True,
        )

    assert get_hidden_params_dict(stream) == {"additional_headers": provider_headers}
    assert [frame async for frame in stream] == []


@pytest.mark.asyncio
async def test_stream_generate_content_bridged_to_another_provider_adds_no_provider_headers():
    from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict

    other_provider_stream: Final = _ChatStreamWithProviderHeaders({"llm_provider-x-request-id": "request-1"})

    with patch("litellm.acompletion", new=AsyncMock(return_value=other_provider_stream)):
        stream: Final = await GenerateContentToCompletionHandler.async_generate_content_handler(
            model="test-model",
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
            litellm_params=litellm.types.router.GenericLiteLLMParams(),
            stream=True,
        )

    assert get_hidden_params_dict(stream) == {}
    assert [frame async for frame in stream] == []


_GUARDRAIL_CONFIG: Final = {"guardrailIdentifier": "word-block", "guardrailVersion": "DRAFT", "trace": "disabled"}
_LLAMA_INVOKE_BODY: Final = {
    "generation": "blocked",
    "prompt_token_count": 3,
    "generation_token_count": 1,
    "stop_reason": "stop",
}
_CONVERSE_BODY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "blocked"}]}},
    "stopReason": "guardrail_intervened",
    "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
}


def _sent_guardrail(request: httpx.Request) -> object:
    if "/invoke" in request.url.path:
        return {
            "guardrailIdentifier": request.headers.get("X-Amzn-Bedrock-GuardrailIdentifier"),
            "guardrailVersion": request.headers.get("X-Amzn-Bedrock-GuardrailVersion"),
        }
    return json.loads(request.content).get("guardrailConfig")


@pytest.mark.parametrize(
    ("model", "upstream_path", "upstream_body"),
    [
        (
            "bedrock/invoke/us.meta.llama4-maverick-17b-instruct-v1:0",
            "/model/us.meta.llama4-maverick-17b-instruct-v1:0/invoke",
            _LLAMA_INVOKE_BODY,
        ),
        ("bedrock/us.anthropic.claude-haiku-5-5", "/model/us.anthropic.claude-haiku-5-5/converse", _CONVERSE_BODY),
    ],
    ids=["invoke", "converse"],
)
@pytest.mark.asyncio
async def test_generate_content_on_bedrock_sends_the_deployment_guardrail(
    _httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    upstream_path: str,
    upstream_body: dict[str, object],
):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "<AWS_ACCESS_KEY_ID>")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "<AWS_SECRET_ACCESS_KEY>")

    with respx.mock() as upstream:
        route: Final = upstream.post(f"https://bedrock-runtime.us-east-1.amazonaws.com{upstream_path}").mock(
            return_value=httpx.Response(200, json=upstream_body)
        )
        await agenerate_content(
            model=model,
            contents=[{"role": "user", "parts": [{"text": "Tell me about pineapple"}]}],
            aws_region_name="us-east-1",
            guardrailConfig=_GUARDRAIL_CONFIG,
        )

    sent: Final = _sent_guardrail(route.calls.last.request)
    assert isinstance(sent, dict)
    assert sent["guardrailIdentifier"] == "word-block"
    assert sent["guardrailVersion"] == "DRAFT"


_GEMINI_ONLY_REQUEST_FIELDS: Final = {
    "systemInstruction": {"parts": [{"text": "Be brief"}]},
    "system_instruction": {"parts": [{"text": "Be brief"}]},
    "generationConfig": {"temperature": 0.2},
    "generation_config": {"temperature": 0.2},
    "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
    "tool_config": {"functionCallingConfig": {"mode": "AUTO"}},
    "safetySettings": [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}],
    "safety_settings": [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}],
    "cachedContent": "cachedContents/abc",
    "cached_content": "cachedContents/abc",
    "labels": {"team": "search"},
    "continuationToken": "page-2",
    "continuation_token": "page-2",
    "cacheControl": {"ttl": "60s"},
    "cache_control": {"ttl": "60s"},
    "serviceTier": "flex",
    "service_tier": "flex",
    "store": True,
    "modelArmorConfig": {"promptTemplateName": "t"},
    "model_armor_config": {"promptTemplateName": "t"},
    "outputConfig": {"format": "text"},
    "output_config": {"format": "text"},
}


@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.asyncio
async def test_generate_content_adapter_sends_provider_params_but_not_gemini_request_fields(
    _httpx_transport: None, stream: bool
):
    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=(
                httpx.Response(200, text=_CHAT_SSE, headers={"content-type": "text/event-stream"})
                if stream
                else httpx.Response(200, json=_CHAT_BODY)
            )
        )
        entrypoint: Final = agenerate_content_stream if stream else agenerate_content
        response: Final = await entrypoint(
            model="hosted_vllm/grok",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            api_base="http://upstream.test/v1",
            api_key="k",
            top_k=40,
            messages=[{"role": "user", "content": "Not from contents"}],
            include_fallback_errors=True,
            **_GEMINI_ONLY_REQUEST_FIELDS,
        )
        if stream:
            await _drain(response)

    body: Final = json.loads(route.calls.last.request.content)
    assert body["top_k"] == 40
    assert body.keys().isdisjoint(_GEMINI_ONLY_REQUEST_FIELDS)
    assert body.keys().isdisjoint(
        {"agenerate_content", "agenerate_content_stream", "contents", "include_fallback_errors"}
    )
    assert body["messages"][-1] == {"role": "user", "content": "Hello"}
    assert "Not from contents" not in json.dumps(body)


_PROXY_CALLER_FIELDS: Final = {
    "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
    "messages": [{"role": "user", "content": "Not from contents"}],
    "system": "Not from systemInstruction",
    "unknown_field": "x",
    "top_k": 9,
}


@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_sends_deployment_params_but_no_caller_body_field(
    _httpx_transport: None, stream: bool
):
    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=(
                httpx.Response(200, text=_CHAT_SSE, headers={"content-type": "text/event-stream"})
                if stream
                else httpx.Response(200, json=_CHAT_BODY)
            )
        )
        entrypoint: Final = agenerate_content_stream if stream else agenerate_content
        response: Final = await entrypoint(
            model="hosted_vllm/grok",
            api_base="http://upstream.test/v1",
            api_key="k",
            repetition_penalty=1.1,
            proxy_server_request={"url": "http://proxy.test", "method": "POST", "body": _PROXY_CALLER_FIELDS},
            **_PROXY_CALLER_FIELDS,
        )
        if stream:
            await _drain(response)

    body: Final = json.loads(route.calls.last.request.content)
    assert body["repetition_penalty"] == 1.1
    assert body.keys().isdisjoint({"system", "unknown_field", "top_k"})
    assert body["messages"] == [{"role": "user", "content": "Hello"}]


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/qaprofile"


@pytest.mark.asyncio
async def test_generate_content_through_the_router_keeps_the_deployment_model_id_over_the_callers(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "<AWS_ACCESS_KEY_ID>")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "<AWS_SECRET_ACCESS_KEY>")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "profiled",
                "litellm_params": {
                    "model": "bedrock/converse/us.anthropic.claude-haiku-5-5",
                    "aws_region_name": "us-east-1",
                    "model_id": _PROFILE_ARN,
                },
            }
        ]
    )
    caller_body: Final = {
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "model_id": "us.anthropic.claude-haiku-5-5",
    }

    with respx.mock() as upstream:
        route: Final = upstream.post(
            url__regex=r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/.+/converse"
        ).mock(return_value=httpx.Response(200, json=_CONVERSE_BODY))
        await router.agenerate_content(
            model="profiled",
            proxy_server_request={"url": "http://proxy.test", "method": "POST", "body": caller_body},
            **caller_body,
        )

    assert "application-inference-profile" in route.calls.last.request.url.path


@pytest.mark.parametrize(
    "caller_guardrail",
    [None, "anything", _GUARDRAIL_CONFIG, {"guardrailIdentifier": "another-guardrail", "guardrailVersion": "1"}],
    ids=["null", "string", "same-as-deployment", "another-guardrail"],
)
@pytest.mark.parametrize(
    ("model", "upstream_path", "upstream_body"),
    [
        (
            "bedrock/invoke/us.meta.llama4-maverick-17b-instruct-v1:0",
            "/model/us.meta.llama4-maverick-17b-instruct-v1:0/invoke",
            _LLAMA_INVOKE_BODY,
        ),
        ("bedrock/converse/us.anthropic.claude-haiku-5-5", "/model/us.anthropic.claude-haiku-5-5/converse", _CONVERSE_BODY),
    ],
    ids=["invoke", "converse"],
)
@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_keeps_the_deployment_guardrail_whatever_the_caller_sends(
    _httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    upstream_path: str,
    upstream_body: dict[str, object],
    caller_guardrail: object,
):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "<AWS_ACCESS_KEY_ID>")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "<AWS_SECRET_ACCESS_KEY>")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "guarded",
                "litellm_params": {"model": model, "aws_region_name": "us-east-1", "guardrailConfig": _GUARDRAIL_CONFIG},
            }
        ]
    )
    caller_body: Final = {
        "contents": [{"role": "user", "parts": [{"text": "Tell me about pineapple"}]}],
        "guardrailConfig": caller_guardrail,
    }

    with respx.mock() as upstream:
        route: Final = upstream.post(f"https://bedrock-runtime.us-east-1.amazonaws.com{upstream_path}").mock(
            return_value=httpx.Response(200, json=upstream_body)
        )
        await router.agenerate_content(
            model="guarded",
            proxy_server_request={"url": "http://proxy.test", "method": "POST", "body": caller_body},
            **caller_body,
        )

    sent: Final = _sent_guardrail(route.calls.last.request)
    assert isinstance(sent, dict)
    assert sent["guardrailIdentifier"] == "word-block"
    assert sent["guardrailVersion"] == "DRAFT"


_GEMINI_NAMED_DEPLOYMENT_PARAMS: Final = {
    "labels": {"team": "search"},
    "cache_control": {"type": "ephemeral"},
    "output_config": {"effort": "low"},
}


@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.asyncio
async def test_generate_content_through_the_router_sends_deployment_params_named_like_gemini_fields(
    _httpx_transport: None, stream: bool
):
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "hosted_vllm/grok",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "k",
                    **_GEMINI_NAMED_DEPLOYMENT_PARAMS,
                },
            }
        ]
    )
    caller_body: Final = {
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "labels": {"team": "caller"},
        "cacheControl": {"ttl": "60s"},
    }

    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=(
                httpx.Response(200, text=_CHAT_SSE, headers={"content-type": "text/event-stream"})
                if stream
                else httpx.Response(200, json=_CHAT_BODY)
            )
        )
        entrypoint: Final = router.agenerate_content_stream if stream else router.agenerate_content
        response: Final = await entrypoint(
            model="chat",
            proxy_server_request={"url": "http://proxy.test", "method": "POST", "body": caller_body},
            **caller_body,
        )
        if stream:
            await _drain(response)

    body: Final = json.loads(route.calls.last.request.content)
    assert {key: body.get(key) for key in _GEMINI_NAMED_DEPLOYMENT_PARAMS} == _GEMINI_NAMED_DEPLOYMENT_PARAMS
    assert "cacheControl" not in body


def test_sync_generate_content_through_the_router_sends_deployment_params_named_like_gemini_fields(
    _httpx_transport: None,
):
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "hosted_vllm/grok",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "k",
                    **_GEMINI_NAMED_DEPLOYMENT_PARAMS,
                },
            }
        ]
    )
    caller_body: Final = {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}

    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_CHAT_BODY)
        )
        router.generate_content(
            model="chat",
            proxy_server_request={"url": "http://proxy.test", "method": "POST", "body": caller_body},
            **caller_body,
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert {key: body.get(key) for key in _GEMINI_NAMED_DEPLOYMENT_PARAMS} == _GEMINI_NAMED_DEPLOYMENT_PARAMS


def _routed_to_upstream(deployment_params: Mapping[str, object]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "hosted_vllm/grok",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "k",
                    **deployment_params,
                },
            }
        ]
    )


async def _upstream_body_after_hooks(
    router: litellm.Router, caller_params: Mapping[str, object], hook_params: Mapping[str, object]
) -> Mapping[str, object]:
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    caller_data: Final = {
        "model": "chat",
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        **caller_params,
        "proxy_server_request": {"url": "http://proxy.test", "method": "POST", "body": None},
    }
    refresh_proxy_server_request_body_snapshot(caller_data)
    hooked_data: Final = {**caller_data, **hook_params}
    refresh_proxy_server_request_body_snapshot(hooked_data, guardrails_applied=True)

    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_CHAT_BODY)
        )
        await router.agenerate_content(**hooked_data)
    return json.loads(route.calls.last.request.content)


@pytest.mark.parametrize(
    "deployment_params", [{"repetition_penalty": 1.1}, {}], ids=["deployment-sets-it", "deployment-leaves-it"]
)
@pytest.mark.parametrize(
    "caller_params",
    [{}, {"repetition_penalty": 1.0}, {"repetition_penalty": None}],
    ids=["caller-leaves-it", "caller-sends-another", "caller-sends-null"],
)
@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_sends_the_values_a_pre_call_hook_sets(
    _httpx_transport: None, deployment_params: Mapping[str, object], caller_params: Mapping[str, object]
):
    body: Final = await _upstream_body_after_hooks(
        _routed_to_upstream(deployment_params), caller_params, {"repetition_penalty": 1.5, "min_p": 0.2}
    )

    assert body["repetition_penalty"] == 1.5
    assert body["min_p"] == 0.2


@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_keeps_the_deployment_value_over_a_caller_value_no_hook_changed(
    _httpx_transport: None,
):
    body: Final = await _upstream_body_after_hooks(
        _routed_to_upstream({"chat_template_kwargs": {"enable_thinking": False}}),
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"min_p": 0.2},
    )

    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["min_p"] == 0.2


@pytest.mark.parametrize(
    "deployment_params",
    [{"chat_template_kwargs": {"enable_thinking": False}}, {}],
    ids=["deployment-sets-it", "deployment-leaves-it"],
)
@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_sends_a_setting_a_pre_call_hook_assigns_equal_to_the_callers(
    _httpx_transport: None, deployment_params: Mapping[str, object]
):
    body: Final = await _upstream_body_after_hooks(
        _routed_to_upstream(deployment_params),
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"chat_template_kwargs": {"enable_thinking": True}},
    )

    assert body["chat_template_kwargs"] == {"enable_thinking": True}


_HOOK_GEMINI_NAMED_PARAMS: Final = {"labels": {"team": "hook"}, "output_config": {"effort": "high"}}
_CALLER_GEMINI_NAMED_PARAMS: Final = {
    "labels": {"team": "caller"},
    "output_config": {"effort": "medium"},
    "cache_control": {"type": "ephemeral", "ttl": "5m"},
}


@pytest.mark.parametrize(
    "deployment_params", [_GEMINI_NAMED_DEPLOYMENT_PARAMS, {}], ids=["deployment-sets-them", "deployment-leaves-them"]
)
@pytest.mark.parametrize(
    "caller_params", [{}, _CALLER_GEMINI_NAMED_PARAMS], ids=["caller-leaves-them", "caller-sends-others"]
)
@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_sends_settings_named_like_gemini_fields_a_pre_call_hook_sets(
    _httpx_transport: None, deployment_params: Mapping[str, object], caller_params: Mapping[str, object]
):
    body: Final = await _upstream_body_after_hooks(
        _routed_to_upstream(deployment_params), caller_params, _HOOK_GEMINI_NAMED_PARAMS
    )

    assert {key: body.get(key) for key in _HOOK_GEMINI_NAMED_PARAMS} == _HOOK_GEMINI_NAMED_PARAMS


@pytest.mark.parametrize(
    "deployment_params", [_GEMINI_NAMED_DEPLOYMENT_PARAMS, {}], ids=["deployment-sets-them", "deployment-leaves-them"]
)
@pytest.mark.asyncio
async def test_generate_content_through_the_proxy_sends_only_the_deployment_settings_named_like_gemini_fields(
    _httpx_transport: None, deployment_params: Mapping[str, object]
):
    body: Final = await _upstream_body_after_hooks(
        _routed_to_upstream(deployment_params), _CALLER_GEMINI_NAMED_PARAMS, {"min_p": 0.2}
    )

    assert {key: body.get(key) for key in _GEMINI_NAMED_DEPLOYMENT_PARAMS} == {
        key: deployment_params.get(key) for key in _GEMINI_NAMED_DEPLOYMENT_PARAMS
    }
    assert body["min_p"] == 0.2
