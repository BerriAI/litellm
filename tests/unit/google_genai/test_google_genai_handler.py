#!/usr/bin/env python3
"""
Test to verify the Google GenAI generate_content handler functionality
"""

import asyncio
import datetime
import json
import logging
import threading
import time
from collections.abc import Iterator
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import REDACTED_BY_LITELLM
from litellm.google_genai.adapters.handler import GenerateContentToCompletionHandler
from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter, GoogleGenAIStreamWrapper
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, on
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.utils import Delta, ModelResponseStream, StandardLoggingPayload, StreamingChoices, Usage
from tests._wait_helpers import await_until, wait_until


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

    from litellm.google_genai import agenerate_content_stream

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


class _CallbackParams(TypedDict):
    litellm_session_id: ReadOnly[NotRequired[str | None]]


class _CallbackKwargs(TypedDict):
    call_type: ReadOnly[str]
    litellm_call_id: ReadOnly[str]
    litellm_params: ReadOnly[_CallbackParams]
    standard_logging_object: ReadOnly[StandardLoggingPayload]


class _LoggedEvents(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str, str, str | None]] = []
        self.response_costs: list[float] = []
        self.session_ids: list[str | None] = []
        self.messages: list[object] = []
        self.prices: list[tuple[object, object]] = []

    def _record(self, outcome: str, kwargs: _CallbackKwargs) -> None:
        payload: Final = kwargs["standard_logging_object"]
        self.events.append((outcome, kwargs["call_type"], kwargs["litellm_call_id"], payload["model_group"]))
        self.response_costs.append(payload["response_cost"])
        self.session_ids.append(kwargs["litellm_params"].get("litellm_session_id"))
        self.messages.append(payload["messages"])
        self.prices.append(
            (kwargs["litellm_params"].get("input_cost_per_token"), kwargs["litellm_params"].get("output_cost_per_token"))
        )

    def log_success_event(
        self, kwargs: _CallbackKwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self._record("success", kwargs)

    async def async_log_success_event(
        self, kwargs: _CallbackKwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self._record("success", kwargs)

    def log_failure_event(
        self, kwargs: _CallbackKwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self._record("failure", kwargs)

    async def async_log_failure_event(
        self, kwargs: _CallbackKwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self._record("failure", kwargs)


class _SyncSuccessEvents(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str]] = []

    def log_success_event(
        self, kwargs: _CallbackKwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self.events.append((kwargs["call_type"], kwargs["litellm_call_id"]))


class _CacheHitFlags(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.cache_hits: list[object] = []
        self.call_returned: Final = threading.Event()

    def logging_hook(self, kwargs: dict[str, object], result: object, call_type: str) -> tuple[dict[str, object], object]:
        self.call_returned.wait(timeout=1.0)
        return kwargs, result

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self.cache_hits.append(kwargs.get("cache_hit"))


class _AsyncCacheHitFlags(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.cache_hits: list[object] = []
        self.call_returned: Final = asyncio.Event()
        self.hooks_waiting = 0

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.hooks_waiting += 1
        await self.call_returned.wait()
        await await_until(
            lambda: self.hooks_waiting >= GLOBAL_LOGGING_WORKER.pending_count,
            message="every queued success log reached the logging hook",
        )
        self.hooks_waiting -= 1
        return kwargs, result

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        self.cache_hits.append(kwargs.get("cache_hit"))


class _SuccessPayloads(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.model_groups: list[str | None] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.model_groups.append(kwargs["standard_logging_object"]["model_group"])


class _SuccessRows(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[bool | None, str | None, str]] = []

    async def async_log_success_event(
        self, kwargs: _CallbackKwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        payload: Final = kwargs["standard_logging_object"]
        self.rows.append((payload["cache_hit"], payload["model_group"], payload["model"]))


@pytest.fixture
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


@pytest.fixture
def _litellm_errors(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    verbose_logger.addHandler(caplog.handler)
    yield caplog
    verbose_logger.removeHandler(caplog.handler)


_ADAPTER_CALL_ID: Final = "generate-content-call"
_SUCCESS_SSE: Final = _CHAT_SSE.replace(
    "data: [DONE]",
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],'
    '"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\n'
    "data: [DONE]",
)
_INPUT_COST_PER_TOKEN: Final = 0.001
_OUTPUT_COST_PER_TOKEN: Final = 0.002


def _grok_deployment() -> dict[str, object]:
    return {
        "model_name": "grok-group",
        "litellm_params": {
            "model": "hosted_vllm/grok",
            "api_base": "http://upstream.test/v1",
            "api_key": "k",
            "input_cost_per_token": _INPUT_COST_PER_TOKEN,
            "output_cost_per_token": _OUTPUT_COST_PER_TOKEN,
        },
    }


def _adapter_router() -> litellm.Router:
    return litellm.Router(model_list=[_grok_deployment()])


def _upstream_reply(stream: bool) -> httpx.Response:
    if stream:
        return httpx.Response(200, text=_SUCCESS_SSE, headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=_CHAT_BODY)


def _litellm_error_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]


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


@pytest.mark.parametrize(("entrypoint", "stream"), [("agenerate_content", False), ("agenerate_content_stream", True)])
@pytest.mark.asyncio
async def test_generate_content_adapter_success_is_logged_once_on_the_request(
    _httpx_transport: None,
    _litellm_errors: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    stream: bool,
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    per_request_calls: list[tuple[str, str]] = []

    async def per_request_callback(
        kwargs: _CallbackKwargs, completion_response: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        per_request_calls.append((kwargs["call_type"], kwargs["litellm_call_id"]))

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream))
        response: Final = await getattr(_adapter_router(), entrypoint)(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
            success_callback=[per_request_callback],
        )
        if stream:
            await _drain(response)
    await await_until(
        lambda: bool(logged.events) and bool(per_request_calls), message="the request's success callbacks ran"
    )

    assert logged.events == [("success", "acompletion", _ADAPTER_CALL_ID, "grok-group")]
    assert logged.response_costs == [pytest.approx(3 * _INPUT_COST_PER_TOKEN + 1 * _OUTPUT_COST_PER_TOKEN)]
    assert per_request_calls == [("acompletion", _ADAPTER_CALL_ID)]
    assert _litellm_error_messages(_litellm_errors) == []


class _V2CallTypes(CustomLoggerV2):
    def __init__(self) -> None:
        self.seen: list[tuple[str | None, object]] = []

    @on(Hook.attempt_ended, reads={Field.standard_logging_payload_ref}, awaited=True)
    async def attempt_ended(self, view: object, ctx: CallContext[object]) -> None:
        payload: Final = getattr(view, "standard_logging_payload_ref", None)
        self.seen.append(
            (
                None if ctx.call is None else ctx.call.kind.call_type,
                payload.get("call_type") if isinstance(payload, dict) else None,
            )
        )


@pytest.mark.parametrize(("entrypoint", "stream"), [("agenerate_content", False), ("agenerate_content_stream", True)])
@pytest.mark.asyncio
async def test_a_v2_logger_sees_the_adapter_call_under_the_call_type_the_standard_log_records(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str, stream: bool
):
    reader: Final = _V2CallTypes()
    for name in ("input_callback", "success_callback", "failure_callback", "_async_success_callback"):
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [reader])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream))
        response: Final = await getattr(_adapter_router(), entrypoint)(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
        )
        if stream:
            await _drain(response)
    await await_until(lambda: bool(reader.seen), message="the V2 logger's attempt_ended hook ran")

    assert reader.seen == [("acompletion", "acompletion")]


def test_sync_generate_content_adapter_success_is_logged_once_on_the_request(
    _httpx_transport: None, _litellm_errors: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    per_request_calls: list[tuple[str, str]] = []

    def per_request_callback(
        kwargs: _CallbackKwargs, completion_response: object, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        per_request_calls.append((kwargs["call_type"], kwargs["litellm_call_id"]))

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream=False))
        _adapter_router().generate_content(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
            success_callback=[per_request_callback],
        )
    wait_until(lambda: bool(logged.events) and bool(per_request_calls), message="the request's success callbacks ran")

    assert logged.events == [("success", "completion", _ADAPTER_CALL_ID, "grok-group")]
    assert logged.response_costs == [pytest.approx(3 * _INPUT_COST_PER_TOKEN + 1 * _OUTPUT_COST_PER_TOKEN)]
    assert per_request_calls == [("completion", _ADAPTER_CALL_ID)]
    assert _litellm_error_messages(_litellm_errors) == []


_RESPONSES_BODY: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "m",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "144", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
}


@pytest.mark.asyncio
async def test_generate_content_adapter_to_a_responses_api_model_is_logged_and_priced_once(
    _httpx_transport: None, _litellm_errors: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "responses-group",
                "litellm_params": {
                    "model": "openai/responses/m",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "k",
                    "input_cost_per_token": _INPUT_COST_PER_TOKEN,
                    "output_cost_per_token": _OUTPUT_COST_PER_TOKEN,
                },
            }
        ]
    )

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/responses").mock(return_value=httpx.Response(200, json=_RESPONSES_BODY))
        await router.agenerate_content(
            model="responses-group",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
        )
    await await_until(lambda: bool(logged.events), message="the adapter's success callback ran")

    assert logged.events == [("success", "acompletion", _ADAPTER_CALL_ID, "responses-group")]
    assert logged.response_costs == [pytest.approx(3 * _INPUT_COST_PER_TOKEN + 1 * _OUTPUT_COST_PER_TOKEN)]
    assert _litellm_error_messages(_litellm_errors) == []


class _StreamingDeploymentHookCallTypes(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.call_types: list[object] = []

    async def async_post_call_streaming_deployment_hook(
        self, request_data: dict[str, object], response_chunk: object, call_type: object
    ) -> object | None:
        self.call_types.append(call_type)
        return None


@pytest.mark.asyncio
async def test_generate_content_adapter_stream_tells_deployment_hooks_the_chat_call_type(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    from litellm.types.utils import CallTypes

    hook: Final = _StreamingDeploymentHookCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [hook])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream=True))
        await _drain(
            await _adapter_router().agenerate_content_stream(
                model="grok-group", contents=[{"role": "user", "parts": [{"text": "Hello"}]}]
            )
        )

    assert hook.call_types
    assert set(hook.call_types) == {CallTypes.acompletion}


@pytest.mark.asyncio
async def test_generate_content_adapter_runs_sync_callbacks_once_on_async_requests(
    _httpx_transport: None, _litellm_errors: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _SyncSuccessEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream=False))
        await _adapter_router().agenerate_content(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
        )
    await await_until(lambda: bool(logged.events), message="the sync success callback ran")

    assert logged.events == [("acompletion", _ADAPTER_CALL_ID)]
    assert _litellm_error_messages(_litellm_errors) == []


def test_sync_generate_content_adapter_cache_hit_reaches_callbacks_as_a_cache_hit(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _CacheHitFlags()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    router: Final = _adapter_router()
    prompts: Final = ("first", "second", "third")

    def call(prompt: str, logged_count: int) -> None:
        logged.call_returned.clear()
        router.generate_content(
            model="grok-group", contents=[{"role": "user", "parts": [{"text": prompt}]}], caching=True
        )
        logged.call_returned.set()
        wait_until(lambda: len(logged.cache_hits) == logged_count, message="the call's success callback ran")

    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=_upstream_reply(stream=False)
        )
        for index, prompt in enumerate(prompts):
            call(prompt, 2 * index + 1)
            call(prompt, 2 * index + 2)

    assert route.call_count == len(prompts)
    assert [hit is True for hit in logged.cache_hits] == [False, True] * len(prompts)


@pytest.mark.asyncio
async def test_async_generate_content_adapter_cache_hit_reaches_callbacks_as_a_cache_hit(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, _litellm_errors: pytest.LogCaptureFixture
):
    logged: Final = _AsyncCacheHitFlags()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    router: Final = _adapter_router()
    prompts: Final = ("first", "second", "third")

    async def call(prompt: str, logged_count: int) -> None:
        logged.call_returned.clear()
        await router.agenerate_content(
            model="grok-group", contents=[{"role": "user", "parts": [{"text": prompt}]}], caching=True
        )
        logged.call_returned.set()
        await await_until(lambda: len(logged.cache_hits) == logged_count, message="the call's success callback ran")

    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=_upstream_reply(stream=False)
        )
        for index, prompt in enumerate(prompts):
            await call(prompt, 2 * index + 1)
            await call(prompt, 2 * index + 2)

    assert route.call_count == len(prompts)
    assert [hit is True for hit in logged.cache_hits] == [False, True] * len(prompts)
    assert _litellm_error_messages(_litellm_errors) == []


@pytest.mark.asyncio
async def test_generate_content_adapter_cache_hit_on_a_proxy_logging_object_logs_the_routed_model(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    from litellm.litellm_core_utils.rules import Rules
    from litellm.utils import function_setup

    logged: Final = _SuccessRows()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    router: Final = _adapter_router()
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}]}]

    async def call(call_id: str, logged_count: int) -> None:
        logging_obj, _ = function_setup(
            "agenerate_content",
            Rules(),
            datetime.datetime.now(),
            model="grok-group",
            contents=contents,
            litellm_call_id=call_id,
        )
        await router.agenerate_content(
            model="grok-group",
            contents=contents,
            caching=True,
            litellm_call_id=call_id,
            litellm_logging_obj=logging_obj,
        )
        await await_until(lambda: len(logged.rows) == logged_count, message="the call's success callback ran")

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream=False))
        await call("miss", 1)
        await call("hit", 2)

    miss, hit = logged.rows
    assert (miss[0] is True, hit[0] is True) == (False, True)
    assert miss[1] == "grok-group"
    assert hit[1:] == miss[1:]


@pytest.mark.parametrize(("entrypoint", "stream"), [("agenerate_content", False), ("agenerate_content_stream", True)])
@pytest.mark.asyncio
async def test_generate_content_adapter_logs_the_whole_conversation(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str, stream: bool
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream))
        response: Final = await getattr(_adapter_router(), entrypoint)(
            model="grok-group",
            contents=[
                {"role": "user", "parts": [{"text": "Say hi."}]},
                {"role": "model", "parts": [{"text": "hi"}]},
                {"role": "user", "parts": [{"text": "Now say bye."}]},
            ],
            systemInstruction={"parts": [{"text": "Answer in three words."}]},
        )
        if stream:
            await _drain(response)
    await await_until(lambda: bool(logged.messages), message="the request's success callback ran")

    assert logged.messages == [
        [
            {"role": "system", "content": "Answer in three words."},
            {"role": "user", "content": "Say hi."},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "Now say bye."},
        ]
    ]


@pytest.mark.asyncio
async def test_generate_content_adapter_honors_the_message_redaction_header(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream=False))
        await _adapter_router().agenerate_content(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "My card is 4111-1111-1111-1111"}]}],
            metadata={"headers": {"x-litellm-enable-message-redaction": "true"}},
        )
    await await_until(lambda: bool(logged.messages), message="the request's success callback ran")

    assert logged.messages == [[{"role": "user", "content": REDACTED_BY_LITELLM}]]


@pytest.mark.asyncio
async def test_generate_content_adapter_keeps_the_request_no_log_and_session_id(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream=False))
        for call_id, request_settings in (
            ("unlogged-call", {"no-log": True}),
            (_ADAPTER_CALL_ID, {"litellm_session_id": "adapter-session"}),
        ):
            await litellm.agenerate_content(
                model="hosted_vllm/grok",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                api_base="http://upstream.test/v1",
                api_key="k",
                litellm_call_id=call_id,
                **request_settings,
            )
    await await_until(lambda: bool(logged.events), message="the logged request reached the callback")

    assert [call_id for _, _, call_id, _ in logged.events] == [_ADAPTER_CALL_ID]
    assert logged.session_ids == ["adapter-session"]


@pytest.mark.parametrize("entrypoint", ["agenerate_content", "agenerate_content_stream"])
@pytest.mark.asyncio
async def test_generate_content_adapter_pre_call_rules_reject_the_request_before_the_upstream_call(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "pre_call_rules", [lambda text: "forbidden" not in text])
    generate: Final = getattr(_adapter_router(), entrypoint)

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=_upstream_reply(stream=entrypoint == "agenerate_content_stream")
        )
        with pytest.raises(litellm.APIResponseValidationError):
            await generate(model="grok-group", contents=[{"role": "user", "parts": [{"text": "a forbidden question"}]}])
        allowed: Final = await generate(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
        )
        if entrypoint == "agenerate_content_stream":
            await _drain(allowed)
    await await_until(lambda: bool(logged.events), message="the allowed request was logged")

    assert route.call_count == 1
    assert [(outcome, call_id) for outcome, _, call_id, _ in logged.events] == [("success", _ADAPTER_CALL_ID)]


def test_sync_generate_content_adapter_pre_call_rule_rejection_logs_no_failure(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    monkeypatch.setattr(litellm, "pre_call_rules", [lambda text: "forbidden" not in text])
    router: Final = _adapter_router()

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=_upstream_reply(stream=False)
        )
        with pytest.raises(litellm.APIResponseValidationError):
            router.generate_content(
                model="grok-group", contents=[{"role": "user", "parts": [{"text": "a forbidden question"}]}]
            )
        router.generate_content(
            model="grok-group",
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            litellm_call_id=_ADAPTER_CALL_ID,
        )
    wait_until(lambda: bool(logged.events), message="the allowed request was logged")

    assert route.call_count == 1
    assert [(outcome, call_id) for outcome, _, call_id, _ in logged.events] == [("success", _ADAPTER_CALL_ID)]


@pytest.mark.asyncio
async def test_generate_content_adapter_pre_call_rules_skip_an_empty_conversation_like_chat(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "pre_call_rules", [lambda text: text != ""])

    with respx.mock() as upstream:
        route: Final = upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=_upstream_reply(stream=False)
        )
        await _adapter_router().agenerate_content(model="grok-group", contents=[])

    assert route.call_count == 1


@pytest.mark.parametrize("entrypoint", ["agenerate_content", "agenerate_content_stream"])
@pytest.mark.asyncio
async def test_generate_content_adapter_failure_is_logged_once(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str
):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "max_tokens must be positive"}})
        )
        with pytest.raises(litellm.BadRequestError):
            await getattr(_adapter_router(), entrypoint)(
                model="grok-group",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                litellm_call_id=_ADAPTER_CALL_ID,
            )
    await await_until(lambda: bool(logged.events), message="the request's failure was logged")

    assert logged.events == [("failure", "acompletion", _ADAPTER_CALL_ID, "grok-group")]


def test_sync_generate_content_adapter_failure_is_logged_once(_httpx_transport: None, monkeypatch: pytest.MonkeyPatch):
    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "max_tokens must be positive"}})
        )
        with pytest.raises(litellm.BadRequestError):
            _adapter_router().generate_content(
                model="grok-group",
                contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
                litellm_call_id=_ADAPTER_CALL_ID,
            )
    wait_until(lambda: bool(logged.events), message="the request's failure was logged")

    assert logged.events == [("failure", "completion", _ADAPTER_CALL_ID, "grok-group")]


@pytest.mark.parametrize(("entrypoint", "stream"), [("agenerate_content", False), ("agenerate_content_stream", True)])
@pytest.mark.asyncio
async def test_generate_content_adapter_leaves_post_call_guardrails_the_endpoint_call_type(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str, stream: bool
):
    from litellm.litellm_core_utils.rules import Rules
    from litellm.utils import function_setup

    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}]}]
    proxy_logging_obj, _ = function_setup(
        entrypoint,
        Rules(),
        datetime.datetime.now(),
        model="grok-group",
        contents=contents,
        litellm_call_id=_ADAPTER_CALL_ID,
    )

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(return_value=_upstream_reply(stream))
        response: Final = await getattr(_adapter_router(), entrypoint)(
            model="grok-group",
            contents=contents,
            litellm_call_id=_ADAPTER_CALL_ID,
            litellm_logging_obj=proxy_logging_obj,
        )
        if stream:
            await _drain(response)
    await await_until(lambda: bool(logged.events), message="the request's success was logged")

    assert proxy_logging_obj.call_type == entrypoint
    assert logged.events == [("success", "acompletion", _ADAPTER_CALL_ID, "grok-group")]


_GEMINI_INPUT_COST_PER_TOKEN: Final = 0.004
_GEMINI_OUTPUT_COST_PER_TOKEN: Final = 0.008


@pytest.mark.asyncio
async def test_generate_content_fallback_from_an_adapter_model_to_gemini_logs_the_gemini_call(
    _httpx_transport: None, _litellm_errors: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    from litellm.litellm_core_utils.rules import Rules
    from litellm.utils import function_setup

    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}]}]
    proxy_logging_obj, _ = function_setup(
        "agenerate_content",
        Rules(),
        datetime.datetime.now(),
        model="grok-group",
        contents=contents,
        litellm_call_id=_ADAPTER_CALL_ID,
    )
    router: Final = litellm.Router(
        model_list=[
            _grok_deployment(),
            {
                "model_name": "gemini-group",
                "litellm_params": {
                    "model": "gemini/gemini-2.0-flash",
                    "api_base": "http://gemini.test",
                    "api_key": "k",
                    "input_cost_per_token": _GEMINI_INPUT_COST_PER_TOKEN,
                    "output_cost_per_token": _GEMINI_OUTPUT_COST_PER_TOKEN,
                },
            },
        ],
        fallbacks=[{"grok-group": ["gemini-group"]}],
    )

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream overloaded"}})
        )
        upstream.route(host="gemini.test").mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
                },
            )
        )
        await router.agenerate_content(
            model="grok-group",
            contents=contents,
            litellm_call_id=_ADAPTER_CALL_ID,
            litellm_logging_obj=proxy_logging_obj,
        )
    await await_until(
        lambda: any(outcome == "success" for outcome, *_ in logged.events), message="the fallback's success was logged"
    )

    successes: Final = [
        (event, cost) for event, cost in zip(logged.events, logged.response_costs) if event[0] == "success"
    ]
    assert successes == [
        (
            ("success", "agenerate_content", _ADAPTER_CALL_ID, "gemini-group"),
            pytest.approx(3 * _GEMINI_INPUT_COST_PER_TOKEN + 1 * _GEMINI_OUTPUT_COST_PER_TOKEN),
        )
    ]
    assert _litellm_error_messages(_litellm_errors) == []


@pytest.mark.asyncio
async def test_generate_content_fallback_to_gemini_logs_the_messages_a_direct_gemini_call_logs(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
):
    from litellm.litellm_core_utils.rules import Rules
    from litellm.utils import function_setup

    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    contents: Final = [
        {"role": "user", "parts": [{"text": "My card is 4111-1111-1111-1111"}]},
        {"role": "model", "parts": [{"text": "Noted"}]},
        {"role": "user", "parts": [{"text": "Hello"}]},
    ]
    router: Final = litellm.Router(
        model_list=[
            _grok_deployment(),
            {
                "model_name": "gemini-group",
                "litellm_params": {"model": "gemini/gemini-2.0-flash", "api_base": "http://gemini.test", "api_key": "k"},
            },
        ],
        fallbacks=[{"grok-group": ["gemini-group"]}],
    )

    async def logged_messages(model: str, call_id: str) -> object:
        logging_obj, _ = function_setup(
            "agenerate_content", Rules(), datetime.datetime.now(), model=model, contents=contents, litellm_call_id=call_id
        )
        await router.agenerate_content(
            model=model, contents=contents, litellm_call_id=call_id, litellm_logging_obj=logging_obj
        )
        await await_until(
            lambda: any(event[0] == "success" and event[2] == call_id for event in logged.events),
            message=f"{call_id} success was logged",
        )
        return next(
            messages
            for event, messages in zip(logged.events, logged.messages)
            if event[0] == "success" and event[2] == call_id
        )

    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream overloaded"}})
        )
        upstream.route(host="gemini.test").mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
                },
            )
        )
        direct: Final = await logged_messages("gemini-group", "direct-gemini-call")
        fallback: Final = await logged_messages("grok-group", "fallback-gemini-call")

    assert fallback == direct


@pytest.mark.parametrize(("entrypoint", "stream"), [("agenerate_content", False), ("agenerate_content_stream", True)])
@pytest.mark.asyncio
async def test_generate_content_fallback_to_gemini_logs_the_pricing_a_direct_gemini_call_logs(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, entrypoint: str, stream: bool
):
    from litellm.litellm_core_utils.rules import Rules
    from litellm.utils import function_setup

    logged: Final = _LoggedEvents()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    contents: Final = [{"role": "user", "parts": [{"text": "Hello"}]}]
    router: Final = litellm.Router(
        model_list=[
            _grok_deployment(),
            {
                "model_name": "gemini-group",
                "litellm_params": {"model": "gemini/gemini-2.0-flash", "api_base": "http://gemini.test", "api_key": "k"},
            },
        ],
        fallbacks=[{"grok-group": ["gemini-group"]}],
    )

    async def logged_prices(model: str, call_id: str) -> tuple[object, object]:
        logging_obj, _ = function_setup(
            entrypoint, Rules(), datetime.datetime.now(), model=model, contents=contents, litellm_call_id=call_id
        )
        response: Final = await getattr(router, entrypoint)(
            model=model, contents=contents, litellm_call_id=call_id, litellm_logging_obj=logging_obj
        )
        if stream:
            await _drain(response)
        await await_until(
            lambda: any(event[0] == "success" and event[2] == call_id for event in logged.events),
            message=f"{call_id} success was logged",
        )
        return next(
            prices for event, prices in zip(logged.events, logged.prices) if event[0] == "success" and event[2] == call_id
        )

    gemini_reply: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
    }
    with respx.mock() as upstream:
        upstream.post("http://upstream.test/v1/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream overloaded"}})
        )
        upstream.route(host="gemini.test").mock(
            return_value=httpx.Response(
                200,
                content=f"data: {json.dumps(gemini_reply)}\n\n".encode() if stream else json.dumps(gemini_reply).encode(),
                headers={"content-type": "text/event-stream" if stream else "application/json"},
            )
        )
        direct: Final = await logged_prices("gemini-group", "direct-gemini-call")
        fallback: Final = await logged_prices("grok-group", "fallback-gemini-call")

    assert fallback == direct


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
