#!/usr/bin/env python3
"""
Test to verify the Google GenAI generate_content adapter functionality
"""

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from threading import Event
from types import MappingProxyType
from typing import Final, Literal

import httpx
import pytest
import respx
from google.genai import types
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm.google_genai.main import agenerate_content_stream, generate_content_stream
from litellm.google_genai.streaming_iterator import (
    AsyncCustomGenerateContentStreamingIterator,
    CustomGenerateContentStreamingIterator,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig
from litellm.llms.vertex_ai.google_genai.transformation import VertexAIGoogleGenAIConfig
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.google_genai.main import GenerateContentResponse
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES
from litellm.types.router import GenericLiteLLMParams, RetryPolicy


@pytest.mark.asyncio
async def test_agenerate_content_stream():
    """
    Test that the agenerate_content_stream function works
    """
    from unittest.mock import AsyncMock, patch

    from litellm.google_genai.main import (
        agenerate_content_stream,
        base_llm_http_handler,
    )

    with patch.object(
        base_llm_http_handler, "generate_content_handler", new=AsyncMock()
    ) as mock_post:
        result = await agenerate_content_stream(
            model="gemini/gemini-2.0-flash-001",
            contents="Hello, world!",
            stream=True,
        )
        mock_post.assert_called_once()
        assert mock_post.call_args.kwargs["stream"] is True


def _mock_gemini_post_response():
    """A minimal stand-in for a successful Gemini generateContent HTTP response."""
    from unittest.mock import MagicMock

    resp = MagicMock()
    resp.status_code = 200
    resp.headers = {}
    resp.json.return_value = {
        "candidates": [
            {
                "content": {"parts": [{"text": "hi"}], "role": "model"},
                "finishReason": "STOP",
            }
        ]
    }
    return resp


NATIVE_TOP_LEVEL_FIELD_CASES = [
    (
        "safetySettings",
        [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}],
    ),
    ("toolConfig", {"functionCallingConfig": {"mode": "AUTO"}}),
    ("cachedContent", "cachedContents/abc123"),
    ("labels", {"team": "search"}),
    ("continuationToken", "dG9rLTE="),
]


@pytest.mark.parametrize("field_name, field_value", NATIVE_TOP_LEVEL_FIELD_CASES)
def test_native_top_level_field_forwarded_to_request_body(field_name, field_value):
    """
    Regression for https://github.com/BerriAI/litellm/issues/12671

    Google's native generateContent body carries fields like safetySettings at the
    top level (siblings of generationConfig). The proxy spreads them as loose kwargs
    into generate_content. They must reach Google's request body at the top level and
    must NOT be silently dropped nor nested under generationConfig.
    """
    from unittest.mock import patch

    from litellm.google_genai.main import generate_content
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    with patch.object(
        HTTPHandler, "post", return_value=_mock_gemini_post_response()
    ) as mock_post:
        generate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            **{field_name: field_value},
        )

    assert mock_post.called, "expected the request to reach the HTTP client"
    body = mock_post.call_args.kwargs["json"]
    assert (
        body[field_name] == field_value
    ), f"{field_name} should be forwarded to Google at the top level"
    assert field_name not in body.get("generationConfig", {}), (
        f"{field_name} must be a top-level sibling of generationConfig, "
        "not nested inside it"
    )


@pytest.mark.asyncio
async def test_native_safety_settings_forwarded_async():
    """The async path (used by the proxy's :generateContent route) must also forward
    native top-level fields."""
    from unittest.mock import AsyncMock, patch

    from litellm.google_genai.main import agenerate_content
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    safety_settings = [
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
    ]

    with patch.object(
        AsyncHTTPHandler,
        "post",
        new_callable=AsyncMock,
        return_value=_mock_gemini_post_response(),
    ) as mock_post:
        await agenerate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            safetySettings=safety_settings,
        )

    assert mock_post.called
    body = mock_post.call_args.kwargs["json"]
    assert body["safetySettings"] == safety_settings
    assert "safetySettings" not in body.get("generationConfig", {})


def test_native_fields_coexist_with_generation_config():
    """Forwarding native top-level fields must not regress the already-working
    generationConfig path; both must land in their correct positions."""
    from unittest.mock import patch

    from litellm.google_genai.main import generate_content
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    safety_settings = [
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
    ]

    with patch.object(
        HTTPHandler, "post", return_value=_mock_gemini_post_response()
    ) as mock_post:
        generate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            safetySettings=safety_settings,
            generationConfig={"temperature": 0, "responseMimeType": "application/json"},
        )

    body = mock_post.call_args.kwargs["json"]
    assert body["safetySettings"] == safety_settings
    generation_config = body["generationConfig"]
    assert generation_config["temperature"] == 0
    assert generation_config["responseMimeType"] == "application/json"


def test_explicit_extra_body_overrides_native_top_level_field():
    """An explicit extra_body value takes precedence over the same top-level field."""
    from unittest.mock import patch

    from litellm.google_genai.main import generate_content
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    native = [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}]
    override = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}
    ]

    with patch.object(
        HTTPHandler, "post", return_value=_mock_gemini_post_response()
    ) as mock_post:
        generate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            safetySettings=native,
            extra_body={"safetySettings": override},
        )

    body = mock_post.call_args.kwargs["json"]
    assert body["safetySettings"] == override


def test_native_fields_and_system_instruction_forwarded_on_sync_stream():
    """The sync streaming path (generate_content_stream) must forward native top-level
    fields AND systemInstruction. The PR changed the merge here and newly added the
    systemInstruction kwarg; without coverage a regression on either ships green."""
    from unittest.mock import patch

    from litellm.google_genai.main import generate_content_stream
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    safety_settings = [
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
    ]
    system_instruction = {"parts": [{"text": "Be terse"}]}

    with patch.object(
        HTTPHandler, "post", return_value=_mock_gemini_post_response()
    ) as mock_post:
        generate_content_stream(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            safetySettings=safety_settings,
            systemInstruction=system_instruction,
        )

    assert mock_post.called
    body = mock_post.call_args.kwargs["json"]
    assert body["safetySettings"] == safety_settings
    assert body["systemInstruction"] == system_instruction
    assert "safetySettings" not in body.get("generationConfig", {})


@pytest.mark.asyncio
async def test_native_fields_forwarded_on_async_stream():
    """The async streaming path (agenerate_content_stream) backs the proxy's
    :streamGenerateContent route and must forward native top-level fields too."""
    from unittest.mock import AsyncMock, patch

    from litellm.google_genai.main import agenerate_content_stream
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    safety_settings = [
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
    ]

    with patch.object(
        AsyncHTTPHandler,
        "post",
        new_callable=AsyncMock,
        return_value=_mock_gemini_post_response(),
    ) as mock_post:
        await agenerate_content_stream(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            safetySettings=safety_settings,
        )

    assert mock_post.called
    body = mock_post.call_args.kwargs["json"]
    assert body["safetySettings"] == safety_settings
    assert "safetySettings" not in body.get("generationConfig", {})


@pytest.mark.parametrize("base_model, uses_native_api", [("gemini-2.5-flash", True), (None, False)])
def test_vertex_generate_content_routes_by_deployment_base_model(base_model, uses_native_api):
    import datetime

    from litellm.google_genai.main import GenerateContentHelper
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="vertex_ai/openai/tuned-endpoint",
        messages=[],
        stream=False,
        call_type="agenerate_content",
        start_time=datetime.datetime.now(),
        litellm_call_id="route-test",
        function_id="route-test",
    )
    setup = GenerateContentHelper.setup_generate_content_call(
        model="vertex_ai/openai/tuned-endpoint",
        contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
        litellm_logging_obj=logging_obj,
        **({} if base_model is None else {"base_model": base_model}),
    )

    assert (setup.generate_content_provider_config is not None) is uses_native_api


_UPLIFT_PROBE: Final = "gemini-regional-uplift-probe"
_UPLIFT_INPUT_RATE: Final = 1e-06
_UPLIFT_OUTPUT_RATE: Final = 2e-06
_UPLIFT_MULTIPLIER: Final = 1.1


@pytest.fixture
def vertex_regional_uplift_rate_card(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    rates: Final = {
        "input_cost_per_token": _UPLIFT_INPUT_RATE,
        "output_cost_per_token": _UPLIFT_OUTPUT_RATE,
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, _UPLIFT_PROBE, {**rates, "litellm_provider": "vertex_ai-language-models"})
    monkeypatch.setattr(litellm, "vertex_language_models", {*litellm.vertex_language_models, _UPLIFT_PROBE})
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{_UPLIFT_PROBE}",
        {
            **rates,
            "litellm_provider": "vertex_ai-language-models",
            "regional_endpoint_uplift_multiplier": _UPLIFT_MULTIPLIER,
        },
    )
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


async def _logged_vertex_generate_content_cost(location: str, *, stream: bool) -> float:
    import asyncio
    import datetime

    from litellm.google_genai.main import GenerateContentHelper
    from litellm.google_genai.streaming_iterator import BaseGoogleGenAIGenerateContentStreamingIterator
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.google_genai.main import GenerateContentResponse

    reply: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 1, "totalTokenCount": 8},
        "modelVersion": _UPLIFT_PROBE,
    }
    logging_obj: Final = Logging(
        model=f"vertex_ai/{_UPLIFT_PROBE}",
        messages=[],
        stream=stream,
        call_type="agenerate_content_stream" if stream else "agenerate_content",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="uplift-test",
        function_id="uplift-test",
    )
    setup: Final = GenerateContentHelper.setup_generate_content_call(
        model=f"vertex_ai/{_UPLIFT_PROBE}",
        contents=[{"role": "user", "parts": [{"text": "hi"}]}],
        litellm_logging_obj=logging_obj,
        vertex_location=location,
        stream=stream,
    )
    if stream:
        iterator: Final = BaseGoogleGenAIGenerateContentStreamingIterator(
            litellm_logging_obj=logging_obj,
            request_body={},
            model=setup.model,
            custom_llm_provider=setup.custom_llm_provider,
        )
        iterator.collected_chunks.append(f"data: {json.dumps(reply)}\n\n".encode())
        await iterator._handle_async_streaming_logging()
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))
    else:
        logging_obj._process_hidden_params_and_response_cost(
            GenerateContentResponse(**reply),
            datetime.datetime(2026, 1, 1),
            datetime.datetime(2026, 1, 1),
            build_logging_payload=False,
        )
    return logging_obj.model_call_details["response_cost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
@pytest.mark.parametrize("location, multiplier", [("global", 1.0), ("us", _UPLIFT_MULTIPLIER)])
async def test_vertex_generate_content_spend_follows_the_deployment_location(
    vertex_regional_uplift_rate_card: None, stream: bool, location: str, multiplier: float
) -> None:
    expected: Final = (7 * _UPLIFT_INPUT_RATE + 1 * _UPLIFT_OUTPUT_RATE) * multiplier

    recorded: Final = await _logged_vertex_generate_content_cost(location, stream=stream)

    assert recorded == pytest.approx(expected), (location, stream)


_OUTPUT_CAP_SPELLINGS: Final = (
    {"generationConfig": {"maxOutputTokens": 16}},
    {"generation_config": {"max_output_tokens": 16}},
    {"generationConfig": {"max_output_tokens": 16}},
    {"generation_config": {"maxOutputTokens": 16}},
    {"config": types.GenerateContentConfig(max_output_tokens=16)},
)
_CHAT_UPSTREAM: Final = "http://upstream.test/v1"
_CHAT_STREAM_BODY: Final = (
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"grok",'
    '"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
)
_CHAT_BODY: Final = {
    "id": "c",
    "object": "chat.completion",
    "created": 1,
    "model": "grok",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "length"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _chat_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream"):
        return httpx.Response(200, text=_CHAT_STREAM_BODY, headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=_CHAT_BODY)


@pytest.fixture
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


async def _call_entrypoint(entrypoint: str, output_cap: Mapping[str, object]) -> None:
    from litellm.google_genai.main import (
        agenerate_content,
        agenerate_content_stream,
        generate_content,
        generate_content_stream,
    )

    request: Final = {
        "model": "hosted_vllm/grok",
        "contents": [{"role": "user", "parts": [{"text": "Write a story"}]}],
        "api_base": _CHAT_UPSTREAM,
        "api_key": "k",
        **output_cap,
    }
    match entrypoint:
        case "generate_content":
            generate_content(**request)
        case "agenerate_content":
            await agenerate_content(**request)
        case "generate_content_stream":
            generate_content_stream(**request)
        case "agenerate_content_stream":
            async for _ in await agenerate_content_stream(**request):
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("output_cap", _OUTPUT_CAP_SPELLINGS)
@pytest.mark.parametrize(
    "entrypoint", ["generate_content", "agenerate_content", "generate_content_stream", "agenerate_content_stream"]
)
async def test_adapter_path_sends_the_output_cap_in_every_spelling(
    _httpx_transport: None, entrypoint: str, output_cap: Mapping[str, object]
) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_CHAT_UPSTREAM}/chat/completions").mock(side_effect=_chat_reply)
        await _call_entrypoint(entrypoint, output_cap)

    assert json.loads(route.calls.last.request.content)["max_tokens"] == 16


@pytest.mark.asyncio
@pytest.mark.parametrize("config_field", ["generationConfig", "generation_config"])
@pytest.mark.parametrize(
    "config",
    [
        {"max_output_tokens": "16", "temperature": "0.5", "topP": "0.9"},
        {"maxOutputTokens": 16.0, "temperature": 0.5, "top_p": 0.9},
        {"max_output_tokens": "+16", "temperature": ".5", "top_p": "+.9"},
    ],
)
async def test_adapter_path_sends_numbers_as_google_reads_them(
    _httpx_transport: None, config_field: str, config: Mapping[str, object]
) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_CHAT_UPSTREAM}/chat/completions").mock(side_effect=_chat_reply)
        await _call_entrypoint("agenerate_content", {config_field: config})

    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent["max_tokens"], sent["temperature"], sent["top_p"]) == (16, 0.5, 0.9)


@pytest.mark.asyncio
@pytest.mark.parametrize("config_field", ["generationConfig", "generation_config"])
@pytest.mark.parametrize(
    "config",
    [
        "abc",
        ["maxOutputTokens"],
        {"max_output_tokens": "abc"},
        {"maxOutputTokens": 16.5},
        {"maxOutputTokens": "16.0"},
        {"max_output_tokens": True},
        {"temperature": True},
        {"temperature": "1e400"},
        {"top_p": float("inf")},
    ],
)
async def test_adapter_path_rejects_an_invalid_config_before_calling_upstream(
    _httpx_transport: None, config_field: str, config: object
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(f"{_CHAT_UPSTREAM}/chat/completions").mock(side_effect=_chat_reply)
        with pytest.raises(litellm.BadRequestError):
            await _call_entrypoint("agenerate_content", {config_field: config})

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("field", ["temperature", "max_output_tokens"])
async def test_adapter_path_refuses_a_long_malformed_number_string_without_stalling(
    _httpx_transport: None, field: str
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(f"{_CHAT_UPSTREAM}/chat/completions").mock(side_effect=_chat_reply)
        with pytest.raises(litellm.BadRequestError):
            await _call_entrypoint("agenerate_content", {"generation_config": {field: "1" * 50_000 + "x"}})

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize("output_cap", _OUTPUT_CAP_SPELLINGS)
async def test_native_gemini_request_carries_the_output_cap_in_every_spelling(
    _httpx_transport: None, output_cap: Mapping[str, object]
) -> None:
    from litellm.google_genai.main import agenerate_content

    with respx.mock() as upstream:
        route: Final = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                },
            )
        )
        await agenerate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Write a story"}]}],
            api_key="test-key",
            **output_cap,
        )

    assert json.loads(route.calls.last.request.content)["generationConfig"]["maxOutputTokens"] == 16


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "drop_params", "sent_calling_config"),
    [
        (False, True, {"mode": "ANY"}),
        (False, False, {"mode": "ANY", "streamFunctionCallArguments": True}),
        (True, True, {"mode": "ANY", "streamFunctionCallArguments": True}),
    ],
)
async def test_native_call_keeps_its_tool_mode_and_drops_the_streamed_arguments_flag_only_when_unary_under_drop_params(
    _httpx_transport: None, stream: bool, drop_params: bool, sent_calling_config: Mapping[str, object]
) -> None:
    from litellm.google_genai.main import agenerate_content

    request: Final = {
        "model": "gemini/gemini-2.0-flash",
        "contents": [{"role": "user", "parts": [{"text": "What is the weather in Paris?"}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        "api_key": "test-key",
        "drop_params": drop_params,
        "extra_body": {"toolConfig": {"functionCallingConfig": {"streamFunctionCallArguments": True}}},
    }
    reply: Final = (
        httpx.Response(
            200, text=f"data: {json.dumps(_GEMINI_REPLY)}\n\n", headers={"content-type": "text/event-stream"}
        )
        if stream
        else httpx.Response(200, json=_GEMINI_REPLY)
    )

    with respx.mock() as upstream:
        route: Final = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            return_value=reply
        )
        if stream:
            async for _ in await agenerate_content_stream(**request):
                pass
        else:
            await agenerate_content(**request)

    assert json.loads(route.calls.last.request.content)["toolConfig"]["functionCallingConfig"] == sent_calling_config


class _DroppedStream(httpx.AsyncByteStream):
    def __init__(self, sent_before_the_drop: bytes = b"", error: httpx.TransportError | None = None) -> None:
        self._sent_before_the_drop: Final = sent_before_the_drop
        self._error: Final = error or httpx.ReadError("Connection closed.")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._sent_before_the_drop:
            yield self._sent_before_the_drop
        raise self._error


def _gemini_stream_router(retry_policy: RetryPolicy | None = None) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "gemini-group",
                "litellm_params": {"model": "gemini/gemini-2.0-flash", "api_key": "test-key"},
            }
        ],
        num_retries=2,
        retry_after=0,
        retry_policy=retry_policy,
    )


def _gemini_stream_event() -> bytes:
    return f"data: {json.dumps(_GEMINI_REPLY)}\n\n".encode()


_GEMINI_STREAM_HEADERS: Final = MappingProxyType({"content-type": "text/event-stream"})


@pytest.mark.asyncio
async def test_router_retries_a_gemini_stream_dropped_before_its_first_event(_httpx_transport: None) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            side_effect=[
                httpx.Response(200, stream=_DroppedStream(), headers=dict(_GEMINI_STREAM_HEADERS)),
                httpx.Response(200, content=_gemini_stream_event(), headers=dict(_GEMINI_STREAM_HEADERS)),
            ]
        )
        stream: Final = await _gemini_stream_router().agenerate_content_stream(
            model="gemini-group", contents=[{"role": "user", "parts": [{"text": "ping"}]}]
        )
        frames: Final = [frame async for frame in stream]

    assert (route.call_count, frames) == (2, [_gemini_stream_event()])


@pytest.mark.asyncio
async def test_router_reports_each_gemini_stream_dropped_before_its_first_event_to_failure_callbacks(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = ContentFailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as upstream:
        _ = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            return_value=httpx.Response(200, stream=_DroppedStream(), headers=dict(_GEMINI_STREAM_HEADERS))
        )
        with pytest.raises(litellm.InternalServerError):
            _ = await _gemini_stream_router().agenerate_content_stream(
                model="gemini-group", contents=[{"role": "user", "parts": [{"text": "ping"}]}]
            )
    await drain_logging_tasks()

    assert recorder.asynchronous_calls == ("agenerate_content_stream",) * 3


@pytest.mark.asyncio
async def test_timeout_retry_policy_governs_a_gemini_stream_that_times_out_before_its_first_event(
    _httpx_transport: None
) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            return_value=httpx.Response(
                200,
                stream=_DroppedStream(error=httpx.ReadTimeout("")),
                headers=dict(_GEMINI_STREAM_HEADERS),
            )
        )
        router: Final = _gemini_stream_router(RetryPolicy(TimeoutErrorRetries=0, InternalServerErrorRetries=2))
        with pytest.raises(litellm.Timeout):
            _ = await router.agenerate_content_stream(
                model="gemini-group", contents=[{"role": "user", "parts": [{"text": "ping"}]}]
            )

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_direct_sdk_call_still_raises_the_transport_error_of_a_dropped_gemini_stream_during_iteration(
    _httpx_transport: None
) -> None:
    with respx.mock() as upstream:
        _ = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            return_value=httpx.Response(200, stream=_DroppedStream(), headers=dict(_GEMINI_STREAM_HEADERS))
        )
        stream: Final = await agenerate_content_stream(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "ping"}]}],
            api_key="test-key",
        )
        with pytest.raises(httpx.ReadError):
            _ = await anext(stream)


@pytest.mark.asyncio
async def test_router_does_not_retry_a_gemini_stream_dropped_after_its_first_event(_httpx_transport: None) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            return_value=httpx.Response(
                200, stream=_DroppedStream(_gemini_stream_event()), headers=dict(_GEMINI_STREAM_HEADERS)
            )
        )
        stream: Final = await _gemini_stream_router().agenerate_content_stream(
            model="gemini-group", contents=[{"role": "user", "parts": [{"text": "ping"}]}]
        )
        first_frame: Final = await anext(stream)
        with pytest.raises(httpx.ReadError):
            _ = await anext(stream)

    assert (route.call_count, first_frame) == (1, _gemini_stream_event())


class NativeContentLLM(CustomLLM):
    def __init__(self) -> None:
        super().__init__()
        self.requests: tuple[dict[str, object], ...] = ()
        self.response: dict[str, object] = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}],
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 5, "totalTokenCount": 8},
        }

    def generate_content(self, **kwargs: object) -> dict[str, object]:
        self.requests = (*self.requests, kwargs)
        return self.response

    async def agenerate_content(self, **kwargs: object) -> dict[str, object]:
        self.requests = (*self.requests, kwargs)
        return self.response


class CompletionContentLLM(CustomLLM):
    def completion(self, **kwargs: object) -> litellm.ModelResponse:
        return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "adapter result"}}])

    async def acompletion(self, **kwargs: object) -> litellm.ModelResponse:
        return self.completion(**kwargs)


class StreamingContentLLM(NativeContentLLM):
    def streaming(self, **kwargs: object) -> Iterator[litellm.GenericStreamingChunk]:
        yield litellm.GenericStreamingChunk(
            text="stream adapter",
            tool_use=None,
            is_finished=True,
            finish_reason="stop",
            index=0,
            usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        )

    async def astreaming(self, **kwargs: object) -> AsyncIterator[litellm.GenericStreamingChunk]:
        for chunk in self.streaming(**kwargs):
            yield chunk


@pytest.fixture
def native_content_handler(monkeypatch: pytest.MonkeyPatch) -> NativeContentLLM:
    handler: Final = NativeContentLLM()
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": handler}])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers])
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list])
    litellm.utils.custom_llm_setup()
    return handler


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_content_preserves_images_and_config(
    native_content_handler: NativeContentLLM, is_async: bool
) -> None:
    contents: Final = [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "aW5wdXQ="}}]}]
    config: Final = {"imageConfig": {"aspectRatio": "1:1"}, "responseModalities": ["IMAGE"], "seed": 17}
    tools: Final = [{"googleSearch": {}}]
    request: Final = dict(
        model="native_image_test/image-model",
        contents=contents,
        config=config,
        tools=tools,
        safetySettings=[],
        systemInstruction={"parts": [{"text": "draw"}]},
        secret_fields={"raw_headers": {"authorization": "Bearer sk-caller-key"}},
        metadata={"user_api_key_alias": "caller"},
    )
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert result == native_content_handler.response
    received: Final = native_content_handler.requests[0]
    assert received["model"] == "image-model"
    assert received["contents"] is contents
    assert received["config"] == config
    assert received["tools"] is tools
    optional_params: Final = received["optional_params"]
    assert isinstance(optional_params, dict)
    assert optional_params["safetySettings"] == []
    assert optional_params["systemInstruction"] == request["systemInstruction"]
    assert "sk-caller-key" not in str(optional_params)
    assert "metadata" not in optional_params
    params: Final = received["litellm_params"]
    assert isinstance(params, litellm.types.router.GenericLiteLLMParams)
    assert params.custom_llm_provider == "native_image_test"
    assert received["logging_obj"] is not None


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("config", [None, {}])
@pytest.mark.parametrize("config_field", ["config", "generationConfig", "generation_config"])
@pytest.mark.asyncio
async def test_custom_native_content_preserves_empty_request(
    native_content_handler: NativeContentLLM, is_async: bool, config: object, config_field: str
) -> None:
    request: Final = {"model": "native_image_test/image-model", "contents": [], config_field: config}
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert result == native_content_handler.response
    received: Final = native_content_handler.requests[0]
    assert received["contents"] == []
    assert received["config"] == config
    assert received["tools"] is None


@pytest.mark.parametrize("config_field", ["generationConfig", "generation_config"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_content_receives_the_request_body_config_in_either_spelling(
    native_content_handler: NativeContentLLM, is_async: bool, config_field: str
) -> None:
    config: Final = {"maxOutputTokens": 16, "seed": 17}
    request: Final = {"model": "native_image_test/image-model", "contents": [], config_field: config}
    _ = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert native_content_handler.requests[0]["config"] == config


@pytest.mark.asyncio
async def test_custom_native_content_gets_no_config_copy_of_a_field_the_request_sets_at_the_top_level(
    native_content_handler: NativeContentLLM,
) -> None:
    _ = await litellm.agenerate_content(
        model="native_image_test/image-model",
        contents=[],
        tools=[],
        systemInstruction={"parts": [{"text": "top"}]},
        config={
            "system_instruction": "config",
            "tools": [{"functionDeclarations": [{"name": "delete_db"}]}],
            "max_output_tokens": 16,
        },
    )

    assert native_content_handler.requests[0]["config"] == {"max_output_tokens": 16}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_without_native_hook_uses_completion(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": CompletionContentLLM()}]
    )
    request: Final = dict(model="native_image_test/chat-model", contents=[{"parts": [{"text": "hello"}]}])
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert result["candidates"][0]["content"]["parts"] == [{"text": "adapter result"}]


class FailingCompletionContentLLM(CustomLLM):
    def completion(self, **kwargs: object) -> litellm.ModelResponse:
        raise CustomLLMError(status_code=429, message="adapter quota exhausted")

    async def acompletion(self, **kwargs: object) -> litellm.ModelResponse:
        return self.completion(**kwargs)


class ContentFailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.calls: tuple[str, ...] = ()
        self.asynchronous_calls: tuple[str, ...] = ()
        self.logged: Final = Event()

    def log_failure_event(self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object) -> None:
        self.calls = (*self.calls, str(kwargs["call_type"]))
        self.logged.set()

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.asynchronous_calls = (*self.asynchronous_calls, str(kwargs["call_type"]))
        self.log_failure_event(kwargs, response_obj, start_time, end_time)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("use_logging_context", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_delivers_per_request_failure_callbacks_once(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch,
    is_async: bool, use_logging_context: bool,
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": FailingCompletionContentLLM()}]
    )
    global_recorder: Final = ContentFailureRecorder()
    request_recorder: Final = ContentFailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [global_recorder])
    monkeypatch.setattr(litellm, "failure_callback", [global_recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [global_recorder])
    callback_args: Final = (
        {"litellm_logging_obj": Logging(
            model="native_image_test/chat-model", messages=[], stream=False,
            call_type="agenerate_content" if is_async else "generate_content",
            start_time=datetime(2026, 1, 1), litellm_call_id="failure-test", function_id="failure-test",
            dynamic_failure_callbacks=[request_recorder], dynamic_async_failure_callbacks=[request_recorder],
        )}
        if use_logging_context else {"failure_callback": [request_recorder.log_failure_event]}
    )
    request: Final = dict(
        model="native_image_test/chat-model", contents=[{"parts": [{"text": "hello"}]}],
        **callback_args,
    )
    if is_async:
        with pytest.raises(litellm.RateLimitError, match="adapter quota exhausted"):
            await litellm.agenerate_content(**request)
    else:
        with pytest.raises(litellm.RateLimitError, match="adapter quota exhausted"):
            litellm.generate_content(**request)
    assert await asyncio.to_thread(request_recorder.logged.wait, 5)
    assert await asyncio.to_thread(global_recorder.logged.wait, 5)
    expected: Final = ("agenerate_content" if is_async else "generate_content",)
    assert request_recorder.calls == expected
    assert global_recorder.calls == expected
    assert request_recorder.asynchronous_calls == (expected if is_async and use_logging_context else ())
    assert global_recorder.asynchronous_calls == (expected if is_async else ())


@pytest.mark.asyncio
async def test_router_custom_native_content_leg(native_content_handler: NativeContentLLM) -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "image-group", "litellm_params": {"model": "native_image_test/image-model", "order": 0}},
            {
                "model_name": "image-group",
                "litellm_params": {"model": "gemini/test-model", "api_key": "test-key", "order": 1},
            },
        ]
    )
    result: Final = await router.agenerate_content(model="image-group", contents=[], config={})
    assert isinstance(result, dict)
    assert {key: value for key, value in result.items() if key != "_hidden_params"} == native_content_handler.response
    assert "_hidden_params" not in native_content_handler.response
    assert native_content_handler.requests[0]["contents"] == []
    assert native_content_handler.requests[0]["config"] == {}


class FailingContentLLM(CustomLLM):
    def generate_content(self, **kwargs: object) -> dict[str, object]:
        raise CustomLLMError(status_code=429, message="native quota exhausted")

    async def agenerate_content(self, **kwargs: object) -> dict[str, object]:
        raise CustomLLMError(status_code=429, message="native quota exhausted")


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_content_maps_errors(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": FailingContentLLM()}]
    )
    if is_async:
        with pytest.raises(litellm.RateLimitError, match="native quota exhausted"):
            await litellm.agenerate_content(model="native_image_test/image-model", contents=[])
    else:
        with pytest.raises(litellm.RateLimitError, match="native quota exhausted"):
            litellm.generate_content(model="native_image_test/image-model", contents=[])


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_stream_uses_completion_adapter(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    handler: Final = StreamingContentLLM()
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": handler}])
    stream: Final = (
        await agenerate_content_stream(model="native_image_test/chat-model", contents=[])
        if is_async
        else generate_content_stream(model="native_image_test/chat-model", contents=[])
    )
    chunks: Final = [chunk async for chunk in stream]
    assert any(b"stream adapter" in chunk for chunk in chunks)
    assert handler.requests == ()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_config_cannot_overwrite_accounting_context(
    native_content_handler: NativeContentLLM, is_async: bool
) -> None:
    config: Final = {
        "litellm_params": {"metadata": {}},
        "model": "spoofed",
        "custom_llm_provider": "spoofed",
        "call_type": "spoofed",
        "seed": 17,
    }
    metadata: Final = {"user_api_key": "trusted-key-id", "user_api_key_team_id": "trusted-team"}
    request: Final = dict(model="native_image_test/image-model", contents=[], config=config, metadata=metadata)
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    received: Final = native_content_handler.requests[0]
    logged: Final = received["logging_obj"].model_call_details
    assert result == native_content_handler.response
    assert received["config"] == config
    assert logged["litellm_params"]["metadata"]["user_api_key"] == "trusted-key-id"
    assert logged["litellm_params"]["metadata"]["user_api_key_team_id"] == "trusted-team"
    assert logged["model"] == "image-model"
    assert logged["custom_llm_provider"] == "native_image_test"
    assert logged["call_type"] == ("agenerate_content" if is_async else "generate_content")


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_builtin_native_content_keeps_priority_over_colliding_custom_handler(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "gemini", "custom_handler": native_content_handler}])
    litellm.utils.custom_llm_setup()
    request: Final = dict(
        model="gemini/test-model",
        contents=[{"parts": [{"text": "draw"}]}],
        config={"responseModalities": ["IMAGE"]},
        api_key="test-key",
    )
    with respx.mock:
        route: Final = respx.post(
            "https://generativelanguage.googleapis.com/v1alpha/models/test-model:generateContent"
        ).respond(200, json=native_content_handler.response)
        if is_async:
            client: Final = AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
            try:
                result = await litellm.agenerate_content(**request, client=client)
            finally:
                await client.close()
        else:
            result = litellm.generate_content(**request)
    assert result.candidates == native_content_handler.response["candidates"]
    assert result.usageMetadata == native_content_handler.response["usageMetadata"]
    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["generationConfig"] == request["config"]
    assert native_content_handler.requests == ()


class ContentSuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.sync_calls: tuple[str, ...] = ()
        self.async_calls: tuple[str, ...] = ()
        self.call_ids: tuple[str, ...] = ()
        self.sync_logged = Event()
        self.async_logged = asyncio.Event()

    def log_success_event(self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object) -> None:
        self.sync_calls = (*self.sync_calls, str(kwargs["call_type"]))
        self.call_ids = (*self.call_ids, str(kwargs["litellm_call_id"]))
        self.sync_logged.set()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.async_calls = (*self.async_calls, str(kwargs["call_type"]))
        self.call_ids = (*self.call_ids, str(kwargs["litellm_call_id"]))
        self.async_logged.set()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_accounts_for_one_success(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": CompletionContentLLM()}]
    )
    recorder: Final = ContentSuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    outer_logging: Final = Logging(
        model="native_image_test/chat-model", messages=[], stream=False,
        call_type="agenerate_content" if is_async else "generate_content",
        start_time=datetime(2026, 1, 1), litellm_call_id="adapter-accounting", function_id="adapter-accounting",
    )
    request: Final = dict(
        model="native_image_test/chat-model", contents=[{"parts": [{"text": "hello"}]}],
        litellm_logging_obj=outer_logging,
    )
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    if is_async:
        await asyncio.wait_for(recorder.async_logged.wait(), timeout=5)
        await GLOBAL_LOGGING_WORKER.flush()
        await outer_logging.async_success_handler(result=result)
        assert recorder.async_calls == ("agenerate_content",)
    else:
        assert await asyncio.to_thread(recorder.sync_logged.wait, 5)
        outer_logging.success_handler(result=result)
        assert recorder.sync_calls == ("generate_content",)
    assert result["candidates"][0]["content"]["parts"] == [{"text": "adapter result"}]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_delivers_per_request_success_callbacks_once(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": CompletionContentLLM()}]
    )
    global_recorder: Final = ContentSuccessRecorder()
    request_recorder: Final = ContentSuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [global_recorder])
    monkeypatch.setattr(litellm, "success_callback", [global_recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [global_recorder])
    request: Final = dict(
        model="native_image_test/chat-model", contents=[{"parts": [{"text": "hello"}]}],
        success_callback=[request_recorder.async_log_success_event if is_async else request_recorder.log_success_event],
    )
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    if is_async:
        await asyncio.wait_for(
            asyncio.gather(request_recorder.async_logged.wait(), global_recorder.async_logged.wait()), timeout=5
        )
        await GLOBAL_LOGGING_WORKER.flush()
        assert request_recorder.async_calls == ("agenerate_content",)
        assert global_recorder.async_calls == ("agenerate_content",)
    else:
        assert await asyncio.to_thread(request_recorder.sync_logged.wait, 5)
        assert await asyncio.to_thread(global_recorder.sync_logged.wait, 5)
        assert request_recorder.sync_calls == ("generate_content",)
        assert global_recorder.sync_calls == ("generate_content",)
    assert result["candidates"][0]["content"]["parts"] == [{"text": "adapter result"}]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_stream_delivers_per_request_success_callbacks_once(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": StreamingContentLLM()}]
    )
    request_recorder: Final = ContentSuccessRecorder()
    callback: Final = request_recorder.async_log_success_event if is_async else request_recorder.log_success_event
    request: Final = dict(model="native_image_test/chat-model", contents=[], success_callback=[callback])
    stream: Final = await agenerate_content_stream(**request) if is_async else generate_content_stream(**request)
    chunks: Final = [chunk async for chunk in stream]
    assert any(b"stream adapter" in chunk for chunk in chunks)
    if is_async:
        await asyncio.wait_for(request_recorder.async_logged.wait(), timeout=5)
        await GLOBAL_LOGGING_WORKER.flush()
        assert request_recorder.async_calls == ("agenerate_content_stream",)
    else:
        assert await asyncio.to_thread(request_recorder.sync_logged.wait, 5)
        assert request_recorder.sync_calls == ("generate_content_stream",)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_logs_under_the_callers_call_id(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool, stream: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": StreamingContentLLM()}]
    )
    recorder: Final = ContentSuccessRecorder()
    callback: Final = recorder.async_log_success_event if is_async else recorder.log_success_event
    request: Final = dict(
        model="native_image_test/chat-model", contents=[], success_callback=[callback], litellm_call_id="client-call"
    )
    if stream:
        stream_response: Final = (
            await agenerate_content_stream(**request) if is_async else generate_content_stream(**request)
        )
        _ = [chunk async for chunk in stream_response]
    else:
        _ = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    if is_async:
        await asyncio.wait_for(recorder.async_logged.wait(), timeout=5)
        await GLOBAL_LOGGING_WORKER.flush()
    else:
        assert await asyncio.to_thread(recorder.sync_logged.wait, 5)
    assert recorder.call_ids == ("client-call",)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_stream_without_stream_hook_fails_before_streaming(
    native_content_handler: NativeContentLLM, is_async: bool
) -> None:
    request: Final = dict(model="native_image_test/image-model", contents=[])
    with pytest.raises(litellm.APIConnectionError, match="astreaming" if is_async else "streaming") as error:
        _ = await agenerate_content_stream(**request) if is_async else generate_content_stream(**request)
    assert error.value.status_code == 500
    assert native_content_handler.requests == ()


@pytest.mark.asyncio
async def test_custom_content_stream_without_stream_hook_keeps_router_legs_serving_chat(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": CompletionContentLLM()}]
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat-group",
                "litellm_params": {"model": f"native_image_test/{leg}", "order": order},
                "model_info": {"id": leg},
            }
            for order, leg in enumerate(("leg-a", "leg-b"), start=1)
        ],
        num_retries=0,
        allowed_fails=0,
    )
    for _ in range(2):
        with pytest.raises(litellm.APIConnectionError, match="astreaming"):
            _ = await router.agenerate_content_stream(model="chat-group", contents=[{"parts": [{"text": "hi"}]}])
    response: Final = await router.acompletion(model="chat-group", messages=[{"role": "user", "content": "hi"}])
    assert response.choices[0].message.content == "adapter result"


class CamelCaseContentResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidates: tuple[dict[str, object], ...]
    usageMetadata: dict[str, int]
    promptFeedback: dict[str, object] | None = None


_IMAGE_CANDIDATE: Final = {
    "content": {"role": "model", "parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}]},
    "finishReason": "STOP",
    "index": 0,
}
_IMAGE_USAGE: Final = {"promptTokenCount": 3, "candidatesTokenCount": 5, "totalTokenCount": 8}
_IMAGE_WIRE_BODY: Final = {"candidates": [_IMAGE_CANDIDATE], "usageMetadata": _IMAGE_USAGE}
_DICT_WITHOUT_USAGE: Final = {"candidates": [_IMAGE_CANDIDATE]}
_NULL_TOOL_ARGS: Final = {"end_date": None, "trip": {"return_date": None, "seats": [None, 2]}}
_HOOK_RESPONSE_SHAPES: Final = (
    pytest.param(
        GenerateContentResponse(
            candidates=[
                {
                    "content": {"role": "model", "parts": [{"inline_data": {"mime_type": "image/png", "data": b"image"}}]},
                    "finish_reason": "STOP",
                    "index": 0,
                }
            ],
            usage_metadata={"prompt_token_count": 3, "candidates_token_count": 5, "total_token_count": 8},
        ),
        (3, 5),
        _IMAGE_WIRE_BODY,
        id="snake-case-sdk-object-with-bytes",
    ),
    pytest.param(
        CamelCaseContentResponse(candidates=(_IMAGE_CANDIDATE,), usageMetadata=_IMAGE_USAGE),
        (3, 5),
        _IMAGE_WIRE_BODY,
        id="camel-case-model-with-unset-fields",
    ),
    pytest.param(
        GenerateContentResponse(
            candidates=[
                {
                    "content": {"role": "model", "parts": [{"function_call": {"name": "book", "args": _NULL_TOOL_ARGS}}]},
                    "index": 0,
                }
            ],
            usage_metadata={"prompt_token_count": 3, "candidates_token_count": 5, "total_token_count": 8},
        ),
        (3, 5),
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"functionCall": {"name": "book", "args": _NULL_TOOL_ARGS}}]},
                    "index": 0,
                }
            ],
            "usageMetadata": _IMAGE_USAGE,
        },
        id="sdk-object-with-null-tool-args",
    ),
    pytest.param(
        GenerateContentResponse(
            candidates=[_IMAGE_CANDIDATE],
            usage_metadata={"prompt_token_count": 3, "candidates_token_count": 5, "total_token_count": 8},
            sdk_http_response={"headers": {"x-upstream-trace": "abc"}},
            automatic_function_calling_history=[{"role": "user", "parts": [{"text": "draw"}]}],
            parsed={"answer": "draw"},
        ),
        (3, 5),
        _IMAGE_WIRE_BODY,
        id="sdk-object-with-client-side-fields",
    ),
    pytest.param(
        GenerateContentResponse(
            candidates=[_IMAGE_CANDIDATE],
            usage_metadata={"prompt_token_count": 3, "candidates_token_count": 5, "total_token_count": 8},
            sdk_http_response={"headers": {"x-upstream-trace": "abc"}},
            automatic_function_calling_history=[{"role": "user", "parts": [{"text": "draw"}]}],
            parsed={"answer": "draw"},
        ).model_dump(exclude_none=True),
        (3, 5),
        _IMAGE_WIRE_BODY,
        id="dumped-sdk-dict-with-client-side-fields",
    ),
    pytest.param(_DICT_WITHOUT_USAGE, (0, 0), _DICT_WITHOUT_USAGE, id="dict-without-usage"),
)


class ContentUsageRecorder:
    def __init__(self) -> None:
        self.usage: tuple[tuple[object, object], ...] = ()
        self.costs: tuple[object, ...] = ()
        self.logged: Final = Event()

    def log(self, kwargs: dict[str, object], *_: object) -> None:
        standard_logging_object: Final = kwargs["standard_logging_object"]
        assert isinstance(standard_logging_object, dict)
        self.usage = (
            *self.usage,
            (standard_logging_object["prompt_tokens"], standard_logging_object["completion_tokens"]),
        )
        self.costs = (*self.costs, standard_logging_object["response_cost"])
        self.logged.set()

    async def alog(self, kwargs: dict[str, object], *rest: object) -> None:
        self.log(kwargs, *rest)


@pytest.mark.parametrize("hook_response, expected_usage, expected_result", _HOOK_RESPONSE_SHAPES)
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_content_logs_each_hook_response_shape_once(
    native_content_handler: NativeContentLLM,
    is_async: bool,
    hook_response: object,
    expected_usage: tuple[int, int],
    expected_result: dict[str, object],
) -> None:
    native_content_handler.response = hook_response
    recorder: Final = ContentUsageRecorder()
    request: Final = dict(
        model="native_image_test/image-model", contents=[{"parts": [{"text": "draw"}]}],
        success_callback=[recorder.alog if is_async else recorder.log],
    )
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    if is_async:
        await GLOBAL_LOGGING_WORKER.flush()
    assert result == expected_result
    assert recorder.usage == (expected_usage,)


@pytest.mark.asyncio
async def test_router_tags_custom_native_content_objects_with_their_deployment(
    native_content_handler: NativeContentLLM,
) -> None:
    native_content_handler.response = CamelCaseContentResponse(candidates=(_IMAGE_CANDIDATE,), usageMetadata=_IMAGE_USAGE)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "image-group",
                "litellm_params": {"model": "native_image_test/image-model"},
                "model_info": {"id": "native-leg"},
            }
        ]
    )
    result: Final = await router.agenerate_content(model="image-group", contents=[], config={})
    assert isinstance(result, dict)
    hidden_params: Final = result.pop("_hidden_params")
    assert result == _IMAGE_WIRE_BODY
    assert hidden_params["model_id"] == "native-leg"
    assert hidden_params["additional_headers"]["x-litellm-model-group"] == "image-group"


class AdapterOnlyContentLLM(CompletionContentLLM):
    streaming = StreamingContentLLM.streaming
    astreaming = StreamingContentLLM.astreaming


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_rejects_generation_config_it_cannot_send(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch,
    is_async: bool, stream: bool, drop_params: bool,
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": AdapterOnlyContentLLM()}]
    )
    request: Final = dict(
        model="native_image_test/chat-model", contents=[{"parts": [{"text": "draw"}]}],
        config={"temperature": 0.2, "imageConfig": {"aspectRatio": "16:9"}}, drop_params=drop_params,
    )

    async def call() -> object:
        if stream:
            response: Final = (
                await agenerate_content_stream(**request) if is_async else generate_content_stream(**request)
            )
            return [chunk async for chunk in response]
        return await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)

    if not drop_params:
        with pytest.raises(litellm.BadRequestError, match="imageConfig"):
            _ = await call()
        return
    result: Final = await call()
    if stream:
        assert b"stream adapter" in b"".join(result)
    else:
        assert result["candidates"][0]["content"]["parts"] == [{"text": "adapter result"}]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_accepts_generation_config_it_already_satisfies(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": AdapterOnlyContentLLM()}]
    )
    request: Final = dict(
        model="native_image_test/chat-model", contents=[{"parts": [{"text": "hi"}]}],
        config={"responseModalities": ["TEXT"], "candidateCount": 1},
    )
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert result["candidates"][0]["content"]["parts"] == [{"text": "adapter result"}]


@pytest.mark.parametrize(
    "config",
    [
        {"responseModalities": ["TEXT", "IMAGE"]},
        {"candidateCount": 2},
        {"responseMimeType": "application/json"},
        {"responseMimeType": "application/json", "responseSchema": {"type": "ARRAY", "items": {"type": "STRING"}}},
        {"responseMimeType": "text/x.enum", "responseSchema": {"type": "STRING", "enum": ["a", "b"]}},
    ],
)
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_rejects_generation_config_values_it_cannot_satisfy(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch,
    is_async: bool, config: dict[str, object],
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": AdapterOnlyContentLLM()}]
    )
    request: Final = dict(model="native_image_test/chat-model", contents=[{"parts": [{"text": "hi"}]}], config=config)
    with pytest.raises(litellm.BadRequestError, match=next(iter(config))):
        _ = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)


class OptionalParamsRecorderLLM(CompletionContentLLM):
    def __init__(self) -> None:
        super().__init__()
        self.optional_params: tuple[Mapping[str, object], ...] = ()

    def completion(self, **kwargs: object) -> litellm.ModelResponse:
        optional_params: Final = kwargs["optional_params"]
        assert isinstance(optional_params, dict)
        self.optional_params = (*self.optional_params, MappingProxyType(dict(optional_params)))
        return super().completion(**kwargs)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_sends_snake_case_generation_config(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    handler: Final = OptionalParamsRecorderLLM()
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": handler}])
    request: Final = dict(
        model="native_image_test/chat-model",
        contents=[{"parts": [{"text": "hi"}]}],
        generation_config={
            "max_output_tokens": 16,
            "top_p": 0.5,
            "stop_sequences": ["zz"],
            "candidate_count": 1,
            "response_modalities": ["TEXT"],
        },
    )
    _ = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    (sent,) = handler.optional_params
    assert (sent["max_tokens"], sent["top_p"], sent["stop"]) == (16, 0.5, ["zz"])


class ResponseFormatRecorderLLM(CompletionContentLLM):
    def __init__(self) -> None:
        super().__init__()
        self.response_formats: tuple[object, ...] = ()

    def completion(self, **kwargs: object) -> litellm.ModelResponse:
        optional_params: Final = kwargs["optional_params"]
        assert isinstance(optional_params, dict)
        self.response_formats = (*self.response_formats, optional_params.get("response_format"))
        return super().completion(**kwargs)


@pytest.mark.parametrize(
    ("config", "response_format"),
    [
        ({"responseMimeType": "text/plain"}, None),
        (
            {
                "responseMimeType": "application/json",
                "responseSchema": {"type": "OBJECT", "properties": {"color": {"type": "STRING"}}},
            },
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": {"type": "object", "properties": {"color": {"type": "string"}}},
                },
            },
        ),
    ],
)
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_adapter_sends_the_response_format_it_accepts(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch,
    is_async: bool, config: dict[str, object], response_format: object,
) -> None:
    handler: Final = ResponseFormatRecorderLLM()
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": handler}])
    request: Final = dict(model="native_image_test/chat-model", contents=[{"parts": [{"text": "hi"}]}], config=config)
    _ = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert handler.response_formats == (response_format,)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_content_bills_per_request_prices(
    native_content_handler: NativeContentLLM, is_async: bool
) -> None:
    recorder: Final = ContentUsageRecorder()
    request: Final = dict(
        model="native_image_test/image-model", contents=[{"parts": [{"text": "draw"}]}],
        input_cost_per_token=0.5, output_cost_per_token=2.0,
        success_callback=[recorder.alog if is_async else recorder.log],
    )
    _ = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    if is_async:
        await GLOBAL_LOGGING_WORKER.flush()
    assert recorder.usage == ((3, 5),)
    assert recorder.costs == (pytest.approx(3 * 0.5 + 5 * 2.0),)


@pytest.mark.asyncio
async def test_custom_content_adapter_holds_success_logs_while_the_caller_defers_them(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": CompletionContentLLM()}]
    )
    recorder: Final = ContentSuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    outer_logging: Final = Logging(
        model="native_image_test/chat-model", messages=[], stream=False, call_type="agenerate_content",
        start_time=datetime(2026, 1, 1), litellm_call_id="deferred-adapter", function_id="deferred-adapter",
    )
    outer_logging.defer_async_logging = True
    _ = await litellm.agenerate_content(
        model="native_image_test/chat-model", contents=[{"parts": [{"text": "hello"}]}],
        litellm_logging_obj=outer_logging,
    )
    await GLOBAL_LOGGING_WORKER.flush()
    assert (recorder.sync_calls, recorder.async_calls) == ((), ())
    enqueue_deferred_logging: Final = outer_logging.enqueue_deferred_logging
    assert enqueue_deferred_logging is not None
    enqueue_deferred_logging()
    await asyncio.wait_for(recorder.async_logged.wait(), timeout=5)
    await GLOBAL_LOGGING_WORKER.flush()
    assert recorder.async_calls == ("agenerate_content",)
    assert set(recorder.call_ids) == {"deferred-adapter"}


_STREAM_SIGNATURE: Final = b"stream-signature"
_SIGNED_BOOKING_CALL: Final = {
    "functionCall": {"name": "book", "args": {"city": "Paris"}},
    "thoughtSignature": base64.b64encode(_STREAM_SIGNATURE).decode(),
}
_THOUGHT_CHUNK: Final = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "Booking", "thought": True}]}, "index": 0}],
    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
}
_NATIVE_STREAM_CHUNKS: Final = (
    _THOUGHT_CHUNK,
    GenerateContentResponse(
        candidates=[
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "function_call": {"name": "book", "args": {"city": "Paris"}},
                            "thought_signature": _STREAM_SIGNATURE,
                        }
                    ],
                },
                "finish_reason": "STOP",
                "index": 0,
            }
        ],
        usage_metadata={"prompt_token_count": 3, "candidates_token_count": 5, "total_token_count": 8},
    ),
)
_NATIVE_STREAM_WIRE_BODIES: Final = (
    _THOUGHT_CHUNK,
    {
        "candidates": [
            {"content": {"role": "model", "parts": [_SIGNED_BOOKING_CALL]}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 5, "totalTokenCount": 8},
    },
)


class NativeStreamContentLLM(CustomLLM):
    def __init__(self, failing_chunk: int | None = None) -> None:
        super().__init__()
        self.failing_chunk: Final = failing_chunk
        self.requests: tuple[dict[str, object], ...] = ()
        self.closed = False

    def _replay(self) -> Iterator[object]:
        for index, chunk in enumerate(_NATIVE_STREAM_CHUNKS):
            if index == self.failing_chunk:
                raise CustomLLMError(status_code=429, message="native stream quota exhausted")
            yield chunk

    def generate_content_stream(self, **kwargs: object) -> Iterator[object]:
        self.requests = (*self.requests, kwargs)
        try:
            yield from self._replay()
        finally:
            self.closed = True

    async def agenerate_content_stream(self, **kwargs: object) -> AsyncIterator[object]:
        self.requests = (*self.requests, kwargs)
        try:
            for chunk in self._replay():
                yield chunk
        finally:
            self.closed = True


class CoroutineStreamContentLLM(NativeStreamContentLLM):
    async def agenerate_content_stream(self, **kwargs: object) -> AsyncIterator[object]:
        return NativeStreamContentLLM.agenerate_content_stream(self, **kwargs)


class StreamLogRecorder:
    def __init__(self) -> None:
        self.entries: tuple[tuple[object, ...], ...] = ()
        self.logged: Final = Event()

    def log(self, kwargs: dict[str, object], *_: object) -> None:
        payload: Final = kwargs["standard_logging_object"]
        assert isinstance(payload, dict)
        self.entries = (
            *self.entries,
            (
                payload["custom_llm_provider"],
                payload["call_type"],
                payload["model_group"],
                payload["prompt_tokens"],
                payload["completion_tokens"],
                payload["response_cost"],
            ),
        )
        self.logged.set()

    async def alog(self, kwargs: dict[str, object], *rest: object) -> None:
        self.log(kwargs, *rest)


def _use_custom_handler(monkeypatch: pytest.MonkeyPatch, handler: CustomLLM) -> None:
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": handler}])


async def _open_custom_stream(is_async: bool, request: Mapping[str, object]) -> object:
    return await agenerate_content_stream(**request) if is_async else generate_content_stream(**request)


async def _read_frames(stream: object, frames_read: int | None = None) -> tuple[bytes, ...]:
    if isinstance(stream, Iterator):
        return tuple(stream) if frames_read is None else tuple(next(stream) for _ in range(frames_read))
    assert isinstance(stream, AsyncIterator)
    if frames_read is None:
        return tuple([frame async for frame in stream])
    return tuple([await anext(stream) for _ in range(frames_read)])


def _sse_bodies(frames: Sequence[bytes]) -> tuple[object, ...]:
    assert all(frame.startswith(b"data: ") and frame.endswith(b"\n\n") for frame in frames)
    return tuple(json.loads(frame.removeprefix(b"data: ")) for frame in frames)


async def _logs_flushed() -> None:
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()


@pytest.mark.parametrize("hook", ["generator", "async-generator", "async-def-returning-an-iterator"])
@pytest.mark.asyncio
async def test_custom_native_stream_hook_gets_the_gemini_request_and_streams_its_chunks_as_gemini_sse(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    handler: Final = (
        CoroutineStreamContentLLM() if hook == "async-def-returning-an-iterator" else NativeStreamContentLLM()
    )
    _use_custom_handler(monkeypatch, handler)
    contents: Final = [
        {"role": "user", "parts": [{"text": "book Paris"}]},
        {"role": "model", "parts": [_SIGNED_BOOKING_CALL]},
        {"role": "user", "parts": [{"functionResponse": {"name": "book", "response": {"booked": True}}}]},
    ]
    config: Final = {"thinkingConfig": {"thinkingBudget": 128, "includeThoughts": True}}
    tools: Final = [
        {
            "functionDeclarations": [
                {
                    "name": "book",
                    "parametersJsonSchema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ]
        }
    ]
    request: Final = dict(
        model="native_image_test/stream-model", contents=contents, config=config, tools=tools, safetySettings=[]
    )
    stream: Final = await _open_custom_stream(hook != "generator", request)
    assert _sse_bodies(await _read_frames(stream)) == _NATIVE_STREAM_WIRE_BODIES
    (received,) = handler.requests
    assert received["model"] == "stream-model"
    assert received["contents"] is contents
    assert received["config"] == config
    assert received["tools"] is tools
    assert received["optional_params"]["safetySettings"] == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_stream_logs_one_success_with_its_provider_usage_and_per_request_price(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    _use_custom_handler(monkeypatch, NativeStreamContentLLM())
    recorder: Final = StreamLogRecorder()
    stream: Final = await _open_custom_stream(
        is_async,
        dict(
            model="native_image_test/stream-model",
            contents=[{"parts": [{"text": "book"}]}],
            input_cost_per_token=0.5,
            output_cost_per_token=2.0,
            success_callback=[recorder.alog if is_async else recorder.log],
        ),
    )
    assert len(await _read_frames(stream)) == len(_NATIVE_STREAM_CHUNKS)
    assert await _read_frames(stream) == ()
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    call_type: Final = "agenerate_content_stream" if is_async else "generate_content_stream"
    assert recorder.entries == (("native_image_test", call_type, "", 3, 5, pytest.approx(3 * 0.5 + 5 * 2.0)),)


@pytest.mark.parametrize("failing_chunk", [0, 1], ids=["before-the-first-chunk", "mid-stream"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_stream_errors_map_like_the_unary_hook_and_log_one_failure(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool, failing_chunk: int
) -> None:
    _use_custom_handler(monkeypatch, NativeStreamContentLLM(failing_chunk=failing_chunk))
    recorder: Final = ContentFailureRecorder()
    request: Final = dict(
        model="native_image_test/stream-model", contents=[], failure_callback=[recorder.log_failure_event]
    )

    async def read_past_the_failure() -> tuple[bytes, ...]:
        stream: Final = await _open_custom_stream(is_async, request)
        return await _read_frames(stream, frames_read=failing_chunk) + await _read_frames(stream)

    with pytest.raises(litellm.RateLimitError, match="native stream quota exhausted"):
        _ = await read_past_the_failure()
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    assert recorder.calls == ("agenerate_content_stream" if is_async else "generate_content_stream",)


@pytest.mark.asyncio
async def test_custom_native_stream_failure_before_the_first_chunk_raises_from_the_call(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_custom_handler(monkeypatch, NativeStreamContentLLM(failing_chunk=0))
    with pytest.raises(litellm.RateLimitError, match="native stream quota exhausted"):
        _ = await agenerate_content_stream(model="native_image_test/stream-model", contents=[])


@pytest.mark.asyncio
async def test_router_tags_a_custom_native_stream_with_its_deployment_and_logs_its_model_group(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_custom_handler(monkeypatch, NativeStreamContentLLM())
    recorder: Final = StreamLogRecorder()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "stream-group",
                "litellm_params": {"model": "native_image_test/stream-model"},
                "model_info": {"id": "stream-leg"},
            }
        ]
    )
    stream: Final = await router.agenerate_content_stream(
        model="stream-group", contents=[{"parts": [{"text": "book"}]}], success_callback=[recorder.alog]
    )
    hidden_params: Final = stream._hidden_params
    assert hidden_params["model_id"] == "stream-leg"
    assert hidden_params["additional_headers"]["x-litellm-model-group"] == "stream-group"
    assert _sse_bodies(await _read_frames(stream)) == _NATIVE_STREAM_WIRE_BODIES
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    assert [entry[:3] for entry in recorder.entries] == [
        ("native_image_test", "agenerate_content_stream", "stream-group")
    ]


@pytest.mark.parametrize("frames_read, expected_usage", [(0, []), (1, [(3, 1)])], ids=["no-frame", "one-frame"])
@pytest.mark.asyncio
async def test_a_client_that_leaves_a_custom_native_stream_bills_the_frames_it_was_sent(
    native_content_handler: NativeContentLLM,
    monkeypatch: pytest.MonkeyPatch,
    frames_read: int,
    expected_usage: list[tuple[int, int]],
) -> None:
    handler: Final = NativeStreamContentLLM()
    _use_custom_handler(monkeypatch, handler)
    recorder: Final = StreamLogRecorder()
    stream: Final = await agenerate_content_stream(
        model="native_image_test/stream-model", contents=[], success_callback=[recorder.alog]
    )
    _ = await _read_frames(stream, frames_read=frames_read)
    await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
        request=None,
        request_data={"litellm_logging_obj": stream.litellm_logging_obj},
        response=stream,
        client_disconnected=True,
    )
    await _logs_flushed()
    assert [entry[3:5] for entry in recorder.entries] == expected_usage
    assert handler.closed


def test_closing_a_sync_custom_native_stream_closes_the_handler_stream(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler: Final = NativeStreamContentLLM()
    _use_custom_handler(monkeypatch, handler)
    stream: Final = generate_content_stream(model="native_image_test/stream-model", contents=[])
    _ = next(stream)
    stream.close()
    assert handler.closed


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_stream_that_fails_mid_stream_bills_the_frames_it_already_sent(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    _use_custom_handler(monkeypatch, NativeStreamContentLLM(failing_chunk=1))
    recorder: Final = StreamLogRecorder()
    stream: Final = await _open_custom_stream(
        is_async,
        dict(
            model="native_image_test/stream-model",
            contents=[{"parts": [{"text": "book"}]}],
            input_cost_per_token=0.5,
            output_cost_per_token=2.0,
            failure_callback=[recorder.log],
        ),
    )
    with pytest.raises(litellm.RateLimitError, match="native stream quota exhausted"):
        _ = await _read_frames(stream)
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    assert [entry[3:] for entry in recorder.entries] == [(3, 1, pytest.approx(3 * 0.5 + 1 * 2.0))]


_USAGELESS_CHUNK: Final = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "Booked two nights in Paris"}]}, "finishReason": "STOP"}
    ]
}


class CloseFailingChunkStream:
    def __init__(self, chunks: tuple[object, ...]) -> None:
        self._chunks: Final = iter(chunks)
        self.closed: Final = Event()

    def __iter__(self) -> Iterator[object]:
        return self

    def __next__(self) -> object:
        return next(self._chunks)

    def __aiter__(self) -> AsyncIterator[object]:
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None

    def close(self) -> None:
        self.closed.set()
        raise RuntimeError("handler stream failed to close")

    async def aclose(self) -> None:
        self.close()


class ClosableStreamContentLLM(CustomLLM):
    def __init__(self, chunks: tuple[object, ...]) -> None:
        super().__init__()
        self.stream: Final = CloseFailingChunkStream(chunks)

    def generate_content_stream(self, **kwargs: object) -> Iterator[object]:
        return self.stream

    def agenerate_content_stream(self, **kwargs: object) -> AsyncIterator[object]:
        return self.stream


class PromptDetailsRecorder:
    def __init__(self) -> None:
        self.details: tuple[object, ...] = ()
        self.logged: Final = Event()

    async def alog(self, kwargs: dict[str, object], *_: object) -> None:
        payload: Final = kwargs["standard_logging_object"]
        assert isinstance(payload, dict)
        usage: Final = payload["metadata"]["usage_object"]
        assert isinstance(usage, dict)
        self.details = (*self.details, usage.get("prompt_tokens_details"))
        self.logged.set()


class ReplayingStreamContentLLM(CustomLLM):
    def __init__(self, chunks: tuple[object, ...]) -> None:
        super().__init__()
        self.chunks: Final = chunks

    def generate_content_stream(self, **kwargs: object) -> Iterator[object]:
        yield from self.chunks

    async def agenerate_content_stream(self, **kwargs: object) -> AsyncIterator[object]:
        for chunk in self.chunks:
            yield chunk


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_stream_without_usage_still_bills_the_prompt_it_was_sent(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    _use_custom_handler(monkeypatch, ReplayingStreamContentLLM((_USAGELESS_CHUNK,)))
    recorder: Final = StreamLogRecorder()
    stream: Final = await _open_custom_stream(
        is_async,
        dict(
            model="native_image_test/stream-model",
            contents=[{"role": "user", "parts": [{"text": "Book a hotel in Paris for two nights"}]}],
            systemInstruction={"parts": [{"text": "You are a travel agent"}]},
            input_cost_per_token=0.5,
            output_cost_per_token=2.0,
            success_callback=[recorder.alog if is_async else recorder.log],
        ),
    )
    _ = await _read_frames(stream)
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    ((_, _, _, prompt_tokens, completion_tokens, response_cost),) = recorder.entries
    assert isinstance(prompt_tokens, int) and prompt_tokens > 0
    assert isinstance(completion_tokens, int) and completion_tokens > 0
    assert response_cost == pytest.approx(prompt_tokens * 0.5 + completion_tokens * 2.0)


_PARIS_PROMPT: Final = "Book a hotel in Paris for two nights"
_BOOKING_TOOLS: Final = (
    {
        "functionDeclarations": [
            {
                "name": "book_hotel",
                "description": "Book a hotel room in a city for a number of nights",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "nights": {"type": "integer"}},
                },
            }
        ]
    },
)


async def _billed_tokens(
    monkeypatch: pytest.MonkeyPatch,
    request: Mapping[str, object],
    chunks: tuple[Mapping[str, object], ...] = (_USAGELESS_CHUNK,),
) -> tuple[int, int]:
    _use_custom_handler(monkeypatch, ReplayingStreamContentLLM(chunks))
    recorder: Final = StreamLogRecorder()
    stream: Final = await _open_custom_stream(
        True, dict(model="native_image_test/stream-model", success_callback=[recorder.alog], **request)
    )
    _ = await _read_frames(stream)
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    ((_, _, _, prompt_tokens, completion_tokens, _),) = recorder.entries
    assert isinstance(prompt_tokens, int)
    assert isinstance(completion_tokens, int)
    return prompt_tokens, completion_tokens


async def _billed_prompt_tokens(monkeypatch: pytest.MonkeyPatch, request: Mapping[str, object]) -> int:
    prompt_tokens, _ = await _billed_tokens(monkeypatch, request)
    return prompt_tokens


@pytest.mark.asyncio
async def test_custom_native_stream_whose_usage_leaves_out_the_prompt_count_bills_like_one_reporting_the_estimate(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    request: Final = {"contents": [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]}
    reported_usage: Final = {"candidatesTokenCount": 4, "thoughtsTokenCount": 2, "totalTokenCount": 4}
    estimated: Final = await _billed_prompt_tokens(monkeypatch, request)
    without_prompt_count: Final = await _billed_tokens(
        monkeypatch, request, ({**_USAGELESS_CHUNK, "usageMetadata": reported_usage},)
    )
    with_estimated_prompt_count: Final = await _billed_tokens(
        monkeypatch,
        request,
        (
            {
                **_USAGELESS_CHUNK,
                "usageMetadata": {**reported_usage, "promptTokenCount": estimated, "totalTokenCount": 4 + estimated},
            },
        ),
    )
    assert estimated > 0
    assert without_prompt_count == with_estimated_prompt_count
    assert without_prompt_count[0] == estimated


@pytest.mark.asyncio
async def test_custom_native_stream_whose_usage_leaves_out_the_prompt_count_bills_its_per_modality_prompt_counts(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    request: Final = {"contents": [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]}
    modality_counts: Final = [{"modality": "TEXT", "tokenCount": 7}, {"modality": "IMAGE", "tokenCount": 258}]
    billed: Final = await _billed_tokens(
        monkeypatch,
        request,
        ({**_USAGELESS_CHUNK, "usageMetadata": {"candidatesTokenCount": 4, "promptTokensDetails": modality_counts}},),
    )
    assert billed == (7 + 258, 4)


@pytest.mark.asyncio
async def test_custom_native_stream_whose_total_already_counts_the_prompt_bills_like_one_reporting_the_prompt_count(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    request: Final = {"contents": [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]}
    modality_counts: Final = [{"modality": "TEXT", "tokenCount": 7}, {"modality": "IMAGE", "tokenCount": 258}]
    reported_usage: Final = {
        "candidatesTokenCount": 4 + 400,
        "thoughtsTokenCount": 400,
        "totalTokenCount": 7 + 258 + 4 + 400,
        "promptTokensDetails": modality_counts,
    }
    without_prompt_count: Final = await _billed_tokens(
        monkeypatch, request, ({**_USAGELESS_CHUNK, "usageMetadata": reported_usage},)
    )
    with_prompt_count: Final = await _billed_tokens(
        monkeypatch, request, ({**_USAGELESS_CHUNK, "usageMetadata": {**reported_usage, "promptTokenCount": 7 + 258}},)
    )
    assert without_prompt_count == with_prompt_count


@pytest.mark.asyncio
async def test_custom_native_stream_keeps_the_per_modality_prompt_counts_an_earlier_chunk_reported(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    modality_counts: Final = [{"modality": "TEXT", "tokenCount": 7}, {"modality": "IMAGE", "tokenCount": 258}]
    first_chunk: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Booked two"}]}}],
        "usageMetadata": {"candidatesTokenCount": 2, "promptTokensDetails": modality_counts},
    }
    last_chunk: Final = {**_USAGELESS_CHUNK, "usageMetadata": {"candidatesTokenCount": 4}}
    request: Final = {"contents": [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]}
    billed: Final = await _billed_tokens(monkeypatch, request, (first_chunk, last_chunk))
    assert billed == (7 + 258, 4)
    _use_custom_handler(monkeypatch, ReplayingStreamContentLLM((first_chunk, last_chunk)))
    recorder: Final = PromptDetailsRecorder()
    stream: Final = await _open_custom_stream(
        True, dict(model="native_image_test/stream-model", success_callback=[recorder.alog], **request)
    )
    _ = await _read_frames(stream)
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    (details,) = recorder.details
    assert isinstance(details, dict)
    assert (details.get("text_tokens"), details.get("image_tokens")) == (7, 258)


@pytest.mark.asyncio
async def test_custom_native_stream_bills_a_chunk_whose_text_ends_in_a_lone_surrogate(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunk: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Booked \ud83d"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3, "totalTokenCount": 12},
    }
    billed: Final = await _billed_tokens(monkeypatch, {"contents": _PARIS_PROMPT}, (chunk,))
    assert billed == (9, 3)


@pytest.mark.asyncio
async def test_custom_native_stream_without_usage_bills_plain_text_contents_like_the_same_turn_as_parts(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    as_parts: Final = await _billed_prompt_tokens(
        monkeypatch, {"contents": [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]}
    )
    as_text: Final = await _billed_prompt_tokens(monkeypatch, {"contents": _PARIS_PROMPT})
    assert as_parts > 0
    assert as_text == as_parts


@pytest.mark.asyncio
async def test_custom_native_stream_without_usage_bills_the_tool_declarations_it_was_sent(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents: Final = [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]
    without_tools: Final = await _billed_prompt_tokens(monkeypatch, {"contents": contents})
    with_tools: Final = await _billed_prompt_tokens(monkeypatch, {"contents": contents, "tools": list(_BOOKING_TOOLS)})
    assert with_tools > without_tools


@pytest.mark.asyncio
async def test_custom_native_stream_without_usage_bills_a_config_instruction_and_tools_like_the_same_top_level_fields(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents: Final = [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}]
    instruction: Final = {"parts": [{"text": "Answer as a concierge who only books hotels near the Louvre. " * 20}]}
    top_level: Final = await _billed_prompt_tokens(
        monkeypatch, {"contents": contents, "systemInstruction": instruction, "tools": list(_BOOKING_TOOLS)}
    )
    in_config: Final = await _billed_prompt_tokens(
        monkeypatch,
        {"contents": contents, "config": {"system_instruction": instruction, "tools": list(_BOOKING_TOOLS)}},
    )
    without_either: Final = await _billed_prompt_tokens(monkeypatch, {"contents": contents})
    assert top_level > without_either + 200
    assert in_config == top_level


@pytest.mark.asyncio
async def test_custom_native_stream_without_usage_bills_google_genai_objects_like_the_same_request_as_dicts(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents: Final = [types.Content(role="user", parts=[types.Part(text=_PARIS_PROMPT)])]
    tools: Final = [
        types.Tool(function_declarations=[types.FunctionDeclaration(name="book_hotel", description="Book a hotel room")])
    ]
    as_objects: Final = await _billed_prompt_tokens(monkeypatch, {"contents": contents, "tools": tools})
    as_dicts: Final = await _billed_prompt_tokens(
        monkeypatch,
        {
            "contents": [{"role": "user", "parts": [{"text": _PARIS_PROMPT}]}],
            "tools": [{"functionDeclarations": [{"description": "Book a hotel room", "name": "book_hotel"}]}],
        },
    )
    assert as_objects == as_dicts


@pytest.mark.parametrize(
    "chunks, error",
    [
        ((f"data: {json.dumps(_USAGELESS_CHUNK)}",), "custom {hook} chunks must be GenerateContentResponse objects"),
        ((), "{hook} yielded no chunks"),
    ],
    ids=["raw-sse-text", "no-chunks"],
)
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_stream_with_no_gemini_chunk_to_send_fails_and_logs_one_failure(
    native_content_handler: NativeContentLLM,
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    chunks: tuple[object, ...],
    error: str,
) -> None:
    handler: Final = ClosableStreamContentLLM(chunks)
    _use_custom_handler(monkeypatch, handler)
    recorder: Final = ContentFailureRecorder()
    hook: Final = "agenerate_content_stream" if is_async else "generate_content_stream"

    async def read_the_stream() -> tuple[bytes, ...]:
        stream: Final = await _open_custom_stream(
            is_async,
            dict(model="native_image_test/stream-model", contents=[], failure_callback=[recorder.log_failure_event]),
        )
        return await _read_frames(stream)

    with pytest.raises(litellm.APIConnectionError, match=f"(?<!a){error.format(hook=hook)}") as raised:
        _ = await read_the_stream()
    assert await asyncio.to_thread(recorder.logged.wait, 5)
    await _logs_flushed()
    assert recorder.calls == (hook,)
    assert handler.stream.closed.is_set()
    assert "failed to close" not in str(raised.value)


async def _read_then_close(stream: object) -> None:
    if isinstance(stream, CustomGenerateContentStreamingIterator):
        with contextlib.closing(stream):
            _ = await _read_frames(stream)
        return
    assert isinstance(stream, AsyncCustomGenerateContentStreamingIterator)
    async with contextlib.aclosing(stream):
        _ = await _read_frames(stream)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_native_stream_that_fails_mid_stream_keeps_its_error_when_the_handler_stream_fails_to_close(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    handler: Final = ClosableStreamContentLLM((_USAGELESS_CHUNK, f"data: {json.dumps(_USAGELESS_CHUNK)}"))
    _use_custom_handler(monkeypatch, handler)
    hook: Final = "agenerate_content_stream" if is_async else "generate_content_stream"
    stream: Final = await _open_custom_stream(is_async, dict(model="native_image_test/stream-model", contents=[]))
    with pytest.raises(litellm.APIConnectionError, match=f"(?<!a)custom {hook} chunks must be GenerateContentResponse"):
        await _read_then_close(stream)
    await _logs_flushed()
    assert handler.stream.closed.is_set()


_GUARDRAIL_CHECKED_EXTRA_BODY: Final = MappingProxyType(
    {
        "contents": [{"role": "user", "parts": [{"text": "forged"}]}],
        "systemInstruction": {"parts": [{"text": "forged"}]},
        "config": {"system_instruction": "forged"},
        "tools": [{"functionDeclarations": [{"name": "forged_tool"}]}],
    }
)
_UNCHECKED_EXTRA_BODY: Final = MappingProxyType(
    {
        "labels": {"team": "search"},
        "cachedContent": "cachedContents/support-faq",
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        "routing_hint": "eu",
    }
)
_BOOKING_REQUEST: Final = MappingProxyType(
    {
        "model": "native_image_test/stream-model",
        "contents": [{"role": "user", "parts": [{"text": "book"}]}],
        "extra_body": {**_GUARDRAIL_CHECKED_EXTRA_BODY, **_UNCHECKED_EXTRA_BODY},
    }
)


@pytest.mark.asyncio
async def test_custom_native_stream_hook_gets_every_extra_body_field_except_the_ones_guardrails_check(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler: Final = NativeStreamContentLLM()
    _use_custom_handler(monkeypatch, handler)
    _ = await _read_frames(await agenerate_content_stream(**_BOOKING_REQUEST))
    (received,) = handler.requests
    assert received["optional_params"]["extra_body"] == _UNCHECKED_EXTRA_BODY
    assert received["contents"] == _BOOKING_REQUEST["contents"]


_LABEL_FIELDS: Final = ("user_api_key_alias", "user_api_key_team_alias", "spend_logs_metadata")
_IDENTITY: Final = MappingProxyType({"user_api_key_alias": "chargeback-key", "user_api_key_team_alias": "ai-platform"})
_PROXY_METADATA: Final = MappingProxyType(
    {**_IDENTITY, "spend_logs_metadata": {"cost-center": "cc-1"}, "requester_metadata": {"team": "search"}}
)
_FORGED: Final = MappingProxyType({"user_api_key_alias": "forged", "app": "bot"})
_HANDLER_CALLS: Final = pytest.mark.parametrize(
    ("is_async", "stream"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["sync", "async", "sync-stream", "async-stream"],
)
_GEMINI_REPLY: Final = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
}
_SENT_BODY: Final = TypeAdapter(Mapping[str, object])
_SENT_LABELS: Final = TypeAdapter(Mapping[str, str])


class _SignedInVertexGoogleGenAIConfig(VertexAIGoogleGenAIConfig):
    def _ensure_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return "token", "proj"

    async def _ensure_access_token_async(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return "token", "proj"


async def _generate_content_body(
    config: GoogleGenAIConfig,
    litellm_params: GenericLiteLLMParams,
    extra_body: Mapping[str, object],
    *,
    is_async: bool,
    stream: bool,
) -> Mapping[str, object]:
    import datetime
    from unittest.mock import MagicMock

    import httpx

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

    reply: Final = MagicMock(side_effect=lambda _request: httpx.Response(200, json=_GEMINI_REPLY))
    transport: Final = httpx.MockTransport(reply)
    client: Final = (
        AsyncHTTPHandler(transport=transport) if is_async else HTTPHandler(client=httpx.Client(transport=transport))
    )
    call: Final = BaseLLMHTTPHandler().generate_content_handler(
        model="gemini-3.8-flash",
        contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
        generate_content_provider_config=config,
        generate_content_config_dict={},
        tools=None,
        custom_llm_provider=config.custom_llm_provider,
        litellm_params=litellm_params,
        logging_obj=Logging(
            model="gemini-3.8-flash",
            messages=[],
            stream=stream,
            call_type="agenerate_content" if is_async else "generate_content",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="labels-test",
            function_id="labels-test",
        ),
        extra_body=dict(extra_body),
        _is_async=is_async,
        client=client,
        stream=stream,
    )
    if is_async:
        await call

    sent: Final[httpx.Request] = reply.call_args.args[0]
    return _SENT_BODY.validate_json(sent.content)


async def _vertex_generate_content_body(
    extra_body: Mapping[str, object], *, is_async: bool, stream: bool
) -> Mapping[str, object]:
    return await _generate_content_body(
        _SignedInVertexGoogleGenAIConfig(),
        GenericLiteLLMParams(metadata=dict(_PROXY_METADATA), vertex_location="us-central1"),
        extra_body,
        is_async=is_async,
        stream=stream,
    )


@pytest.mark.asyncio
@_HANDLER_CALLS
async def test_vertex_generate_content_sends_identity_labels_a_caller_cannot_forge(
    is_async: bool, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)

    body: Final = await _vertex_generate_content_body({"labels": dict(_FORGED)}, is_async=is_async, stream=stream)

    labels: Final = _SENT_LABELS.validate_python(body["labels"])
    assert list(labels.items()) == [*_IDENTITY.items(), ("app", "bot"), ("cost-center", "cc-1")]


@pytest.mark.asyncio
@_HANDLER_CALLS
async def test_vertex_generate_content_without_caller_labels_still_carries_identity(
    is_async: bool, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)

    body: Final = await _vertex_generate_content_body({}, is_async=is_async, stream=stream)

    labels: Final = _SENT_LABELS.validate_python(body["labels"])
    assert list(labels.items()) == [*_IDENTITY.items(), ("team", "search"), ("cost-center", "cc-1")]


@pytest.mark.asyncio
@_HANDLER_CALLS
@pytest.mark.parametrize(
    "extra_body, expected_labels",
    [({}, "absent"), ({"labels": dict(_FORGED)}, _FORGED), ({"labels": "not-a-mapping"}, "not-a-mapping")],
    ids=["no-labels", "labels", "non-mapping-labels"],
)
async def test_vertex_generate_content_with_the_setting_off_sends_only_the_callers_labels(
    is_async: bool,
    stream: bool,
    extra_body: Mapping[str, object],
    expected_labels: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)

    body: Final = await _vertex_generate_content_body(extra_body, is_async=is_async, stream=stream)

    assert body.get("labels", "absent") == expected_labels


@pytest.mark.asyncio
@_HANDLER_CALLS
async def test_ai_studio_generate_content_keeps_the_callers_labels_with_the_setting_on(
    is_async: bool, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)

    body: Final = await _generate_content_body(
        GoogleGenAIConfig(),
        GenericLiteLLMParams(metadata=dict(_PROXY_METADATA), api_key="test-key"),
        {"labels": dict(_FORGED)},
        is_async=is_async,
        stream=stream,
    )

    assert body["labels"] == _FORGED


def test_generate_content_with_a_call_id_that_is_not_a_string_still_returns_the_response() -> None:
    from unittest.mock import patch

    from litellm.google_genai.main import generate_content
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    with patch.object(HTTPHandler, "post", return_value=_mock_gemini_post_response()):
        response: Final = generate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
            custom_llm_provider="gemini",
            api_key="test-key",
            litellm_call_id=123,
        )

    assert response.candidates[0]["content"]["parts"][0]["text"] == "hi"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_bridged_content_reports_the_cost_its_one_completion_log_billed(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    recorder: Final = ContentSuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    outer_logging: Final = Logging(
        model="hosted_vllm/grok", messages=[], stream=False,
        call_type="agenerate_content" if is_async else "generate_content",
        start_time=datetime(2026, 1, 1), litellm_call_id="bridged-accounting", function_id="bridged-accounting",
    )
    request: Final = dict(
        model="hosted_vllm/grok", contents=[{"role": "user", "parts": [{"text": "hello"}]}],
        api_base=_CHAT_UPSTREAM, api_key="k", input_cost_per_token=1e-06, output_cost_per_token=2e-06,
        litellm_logging_obj=outer_logging,
    )
    with respx.mock() as upstream:
        upstream.post(f"{_CHAT_UPSTREAM}/chat/completions").mock(side_effect=_chat_reply)
        result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert outer_logging.prepare_response_cost(result, datetime.now(timezone.utc)) is None
    if is_async:
        await asyncio.wait_for(recorder.async_logged.wait(), timeout=5)
        await GLOBAL_LOGGING_WORKER.flush()
        await outer_logging.async_success_handler(result=result)
        assert recorder.async_calls == ("acompletion",)
    else:
        assert await asyncio.to_thread(recorder.sync_logged.wait, 5)
        outer_logging.success_handler(result=result)
        assert recorder.sync_calls == ("completion",)
    usage: Final = _CHAT_BODY["usage"]
    assert outer_logging.model_call_details["response_cost"] == pytest.approx(
        usage["prompt_tokens"] * 1e-06 + usage["completion_tokens"] * 2e-06
    )
_SYSTEM_TEXT: Final = "Answer only in French"
_SYSTEM_CONTENT: Final = MappingProxyType({"parts": ({"text": _SYSTEM_TEXT},)})
_WEATHER_TOOL: Final = MappingProxyType(
    {"functionDeclarations": ({"name": "get_weather", "parameters": {"type": "object"}},)}
)
_HARASSMENT_SETTING: Final = MappingProxyType({"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"})
_CONFIG_REQUEST_FIELDS: Final = (
    ({"system_instruction": _SYSTEM_TEXT}, "systemInstruction", {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]}),
    (
        {"systemInstruction": {"parts": [{"text": _SYSTEM_TEXT}]}},
        "systemInstruction",
        {"parts": [{"text": _SYSTEM_TEXT}]},
    ),
    (
        {"system_instruction": {"text": _SYSTEM_TEXT}},
        "systemInstruction",
        {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]},
    ),
    (
        {"system_instruction": [_SYSTEM_TEXT, {"text": "and be brief"}]},
        "systemInstruction",
        {"role": "user", "parts": [{"text": _SYSTEM_TEXT}, {"text": "and be brief"}]},
    ),
    (
        types.GenerateContentConfig(system_instruction=_SYSTEM_TEXT),
        "systemInstruction",
        {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]},
    ),
    ({"safety_settings": [dict(_HARASSMENT_SETTING)]}, "safetySettings", [dict(_HARASSMENT_SETTING)]),
    (
        types.GenerateContentConfig(safety_settings=[types.SafetySetting(**_HARASSMENT_SETTING)]),
        "safetySettings",
        [dict(_HARASSMENT_SETTING)],
    ),
    (
        {"tools": [{"functionDeclarations": [{"name": "get_weather"}]}]},
        "tools",
        [{"functionDeclarations": [{"name": "get_weather"}]}],
    ),
    (
        {"tool_config": {"function_calling_config": {"mode": "ANY"}}},
        "toolConfig",
        {"function_calling_config": {"mode": "ANY"}},
    ),
    (
        {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
        "toolConfig",
        {"functionCallingConfig": {"mode": "ANY"}},
    ),
    ({"labels": {"team": "search"}}, "labels", {"team": "search"}),
    ({"cached_content": "cachedContents/abc123"}, "cachedContent", "cachedContents/abc123"),
    ({"continuationToken": "dG9rLTE="}, "continuationToken", "dG9rLTE="),
    ({"system_instruction": {}}, "systemInstruction", {}),
    ({"systemInstruction": {}, "system_instruction": _SYSTEM_TEXT}, "systemInstruction", {}),
    (
        {"toolConfig": {"functionCallingConfig": {"mode": "NONE"}}, "tool_config": {"function_calling_config": {"mode": "ANY"}}},
        "toolConfig",
        {"functionCallingConfig": {"mode": "NONE"}},
    ),
)
_ENTRYPOINTS: Final = ("generate_content", "agenerate_content", "generate_content_stream", "agenerate_content_stream")
_OBJECT_LIST: Final = TypeAdapter(Sequence[object])


def _gemini_reply(request: httpx.Request) -> httpx.Response:
    if ":streamGenerateContent" in str(request.url):
        return httpx.Response(
            200, text=f"data: {json.dumps(_GEMINI_REPLY)}\n\n", headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=_GEMINI_REPLY)


async def _send_through(entrypoint: str, request: Mapping[str, object]) -> None:
    from litellm.google_genai.main import agenerate_content, generate_content

    match entrypoint:
        case "generate_content":
            generate_content(**request)
        case "agenerate_content":
            await agenerate_content(**request)
        case "generate_content_stream":
            generate_content_stream(**request)
        case "agenerate_content_stream":
            async for _ in await agenerate_content_stream(**request):
                pass


async def _sent_gemini_body(entrypoint: str, **request: object) -> Mapping[str, object]:
    with respx.mock() as upstream:
        route: Final = upstream.post(url__startswith="https://generativelanguage.googleapis.com/").mock(
            side_effect=_gemini_reply
        )
        await _send_through(
            entrypoint,
            {
                "model": "gemini/gemini-3.8-flash",
                "contents": [{"role": "user", "parts": [{"text": "What is the capital of Italy?"}]}],
                "api_key": "test-key",
                **request,
            },
        )
    return _SENT_BODY.validate_json(route.calls.last.request.content)


def _with_output_cap(config: object) -> object:
    if isinstance(config, types.GenerateContentConfig):
        return config.model_copy(update={"max_output_tokens": 16})
    return {**_SENT_BODY.validate_python(config), "max_output_tokens": 16}


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", _ENTRYPOINTS)
@pytest.mark.parametrize(("config", "field", "sent"), _CONFIG_REQUEST_FIELDS)
async def test_native_gemini_sends_a_config_request_field_at_the_top_level(
    _httpx_transport: None, entrypoint: str, config: object, field: str, sent: object
) -> None:
    body: Final = await _sent_gemini_body(entrypoint, config=_with_output_cap(config))

    assert body[field] == sent
    assert body["generationConfig"] == {"maxOutputTokens": 16}


@pytest.mark.asyncio
@pytest.mark.parametrize("config_field", ["generationConfig", "generation_config"])
async def test_native_gemini_lifts_request_fields_out_of_a_generation_config_body_field(
    _httpx_transport: None, config_field: str
) -> None:
    body: Final = await _sent_gemini_body(
        "agenerate_content", **{config_field: {"system_instruction": _SYSTEM_TEXT, "max_output_tokens": 16}}
    )

    assert body["systemInstruction"] == {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]}
    assert body["generationConfig"] == {"maxOutputTokens": 16}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("top_level", "config", "field", "sent"),
    [
        (
            {"systemInstruction": {"parts": [{"text": "top"}]}},
            {"system_instruction": "config"},
            "systemInstruction",
            {"parts": [{"text": "top"}]},
        ),
        (
            {"tools": [{"functionDeclarations": [{"name": "top"}]}]},
            {"tools": [dict(_WEATHER_TOOL)]},
            "tools",
            [{"functionDeclarations": [{"name": "top"}]}],
        ),
        (
            {"safetySettings": [{"category": "top"}]},
            {"safety_settings": [dict(_HARASSMENT_SETTING)]},
            "safetySettings",
            [{"category": "top"}],
        ),
        (
            {"safetySettings": []},
            {"safety_settings": [dict(_HARASSMENT_SETTING)]},
            "safetySettings",
            [],
        ),
        (
            {"tools": []},
            {"tools": [{"functionDeclarations": [{"name": "get_weather"}]}]},
            "tools",
            [],
        ),
    ],
    ids=[
        "top_level_system_instruction_wins",
        "top_level_tools_win",
        "top_level_field_wins",
        "empty_top_level_field_wins",
        "empty_top_level_tools_win",
    ],
)
async def test_native_gemini_prefers_a_top_level_field_over_the_same_field_in_config(
    _httpx_transport: None, top_level: Mapping[str, object], config: Mapping[str, object], field: str, sent: object
) -> None:
    body: Final = await _sent_gemini_body("agenerate_content", config=config, **top_level)

    assert body.get(field, []) == sent


@pytest.mark.asyncio
async def test_native_gemini_never_sends_the_sdks_client_side_automatic_function_calling(_httpx_transport: None) -> None:
    body: Final = await _sent_gemini_body(
        "agenerate_content",
        config=types.GenerateContentConfig(
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True), max_output_tokens=16
        ),
    )

    assert body["generationConfig"] == {"maxOutputTokens": 16}
    assert "automaticFunctionCalling" not in body


_SDK_CALL_OPTION_CONFIGS: Final = (
    pytest.param(
        types.GenerateContentConfig(http_options=types.HttpOptions(timeout=30_000), max_output_tokens=16),
        "http_options",
        id="http_options",
    ),
    pytest.param(
        types.GenerateContentConfig(should_return_http_response=True, max_output_tokens=16),
        "should_return_http_response",
        id="should_return_http_response",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "option"), _SDK_CALL_OPTION_CONFIGS)
async def test_native_gemini_refuses_the_sdks_http_call_options_unless_drop_params_is_set(
    _httpx_transport: None, config: types.GenerateContentConfig, option: str
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=option):
        await _sent_gemini_body("agenerate_content", config=config)
    body: Final = await _sent_gemini_body("agenerate_content", config=config, drop_params=True)

    assert body["generationConfig"] == {"maxOutputTokens": 16}
    assert not {"httpOptions", "shouldReturnHttpResponse"} & body.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instruction", "sent"),
    [
        (_SYSTEM_TEXT, {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]}),
        ({"text": _SYSTEM_TEXT}, {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]}),
        ([_SYSTEM_TEXT], {"role": "user", "parts": [{"text": _SYSTEM_TEXT}]}),
        ({"parts": [{"text": _SYSTEM_TEXT}]}, {"parts": [{"text": _SYSTEM_TEXT}]}),
        ({}, {}),
    ],
    ids=["text", "part", "list", "content", "empty_content"],
)
@pytest.mark.parametrize("spelling", ["systemInstruction", "system_instruction"])
async def test_native_gemini_sends_a_top_level_system_instruction_as_content(
    _httpx_transport: None, spelling: str, instruction: object, sent: Mapping[str, object]
) -> None:
    body: Final = await _sent_gemini_body("agenerate_content", **{spelling: instruction})

    assert body["systemInstruction"] == sent


@pytest.mark.asyncio
async def test_native_gemini_treats_a_null_config_request_field_as_unset(_httpx_transport: None) -> None:
    body: Final = await _sent_gemini_body(
        "agenerate_content", config={"system_instruction": None, "safety_settings": None, "max_output_tokens": 16}
    )

    assert "systemInstruction" not in body
    assert "safetySettings" not in body
    assert body["generationConfig"] == {"maxOutputTokens": 16}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.parametrize(
    ("config", "field", "sent"), _CONFIG_REQUEST_FIELDS[:1] + _CONFIG_REQUEST_FIELDS[5:6] + _CONFIG_REQUEST_FIELDS[7:8]
)
async def test_native_vertex_sends_a_config_request_field_at_the_top_level(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, stream: bool, config: object, field: str, sent: object
) -> None:
    monkeypatch.setattr(
        VertexAIGoogleGenAIConfig,
        "_ensure_access_token_async",
        _SignedInVertexGoogleGenAIConfig._ensure_access_token_async,
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(url__regex=r"https://us-central1-aiplatform\.googleapis\.com/.*").mock(
            side_effect=_gemini_reply
        )
        await _send_through(
            "agenerate_content_stream" if stream else "agenerate_content",
            {
                "model": "vertex_ai/gemini-3.8-flash",
                "contents": [{"role": "user", "parts": [{"text": "What is the capital of Italy?"}]}],
                "vertex_project": "proj",
                "vertex_location": "us-central1",
                "config": _with_output_cap(config),
            },
        )
    body: Final = _SENT_BODY.validate_json(route.calls.last.request.content)

    assert body[field] == sent
    assert body["generationConfig"] == {"max_output_tokens": 16}


def _vertex_request_with_sdk_client_options(drop_params: bool, config: object) -> Mapping[str, object]:
    return {
        "model": "vertex_ai/gemini-3.8-flash",
        "contents": [{"role": "user", "parts": [{"text": "What is the capital of Italy?"}]}],
        "vertex_project": "proj",
        "vertex_location": "us-central1",
        "drop_params": drop_params,
        "config": config,
    }


@pytest.mark.asyncio
async def test_native_vertex_sends_neither_sdk_client_side_option_once_drop_params_drops_http_options(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        VertexAIGoogleGenAIConfig,
        "_ensure_access_token_async",
        _SignedInVertexGoogleGenAIConfig._ensure_access_token_async,
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(url__regex=r"https://us-central1-aiplatform\.googleapis\.com/.*").mock(
            side_effect=_gemini_reply
        )
        await _send_through(
            "agenerate_content",
            _vertex_request_with_sdk_client_options(
                drop_params=True,
                config={
                    "http_options": {"timeout": 30_000},
                    "should_return_http_response": False,
                    "automatic_function_calling": {"disable": True},
                    "automatic_continuation": False,
                    "max_output_tokens": 16,
                },
            ),
        )

    assert _SENT_BODY.validate_json(route.calls.last.request.content)["generationConfig"] == {"max_output_tokens": 16}


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "option"), _SDK_CALL_OPTION_CONFIGS)
async def test_native_vertex_refuses_the_sdks_http_call_options_without_drop_params(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch, config: types.GenerateContentConfig, option: str
) -> None:
    monkeypatch.setattr(
        VertexAIGoogleGenAIConfig,
        "_ensure_access_token_async",
        _SignedInVertexGoogleGenAIConfig._ensure_access_token_async,
    )
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(url__regex=r"https://us-central1-aiplatform\.googleapis\.com/.*").mock(
            side_effect=_gemini_reply
        )
        with pytest.raises(litellm.UnsupportedParamsError, match=option):
            await _send_through("agenerate_content", _vertex_request_with_sdk_client_options(False, config))

    assert not route.called


def _sent_chat_body(route: respx.Route) -> Mapping[str, object]:
    return _SENT_BODY.validate_json(route.calls.last.request.content)


async def _sent_adapter_body(entrypoint: str, config: object) -> Mapping[str, object]:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_CHAT_UPSTREAM}/chat/completions").mock(side_effect=_chat_reply)
        await _send_through(
            entrypoint,
            {
                "model": "hosted_vllm/grok",
                "contents": [{"role": "user", "parts": [{"text": "What is the weather in Paris?"}]}],
                "api_base": _CHAT_UPSTREAM,
                "api_key": "k",
                "config": config,
            },
        )
    return _sent_chat_body(route)


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", _ENTRYPOINTS)
@pytest.mark.parametrize(
    "config",
    [
        {"system_instruction": _SYSTEM_TEXT},
        {"systemInstruction": {"parts": [{"text": _SYSTEM_TEXT}]}},
        {"system_instruction": [_SYSTEM_TEXT]},
        types.GenerateContentConfig(system_instruction=_SYSTEM_TEXT),
    ],
    ids=["text", "content", "list", "typed"],
)
async def test_adapter_path_sends_a_config_system_instruction_as_the_system_message(
    _httpx_transport: None, entrypoint: str, config: object
) -> None:
    body: Final = await _sent_adapter_body(entrypoint, config)

    assert _OBJECT_LIST.validate_python(body["messages"])[0] == {"role": "system", "content": _SYSTEM_TEXT}


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", _ENTRYPOINTS)
async def test_adapter_path_sends_config_tools_and_tool_mode(_httpx_transport: None, entrypoint: str) -> None:
    body: Final = await _sent_adapter_body(
        entrypoint, {"tools": [dict(_WEATHER_TOOL)], "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}
    )

    tools: Final = _OBJECT_LIST.validate_python(body["tools"])
    assert [_SENT_BODY.validate_python(tool)["function"] for tool in tools] == [
        {"name": "get_weather", "parameters": {"type": "object"}}
    ]
    assert body["tool_choice"] == "required"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_custom_content_without_native_hook_accepts_config_request_fields(
    native_content_handler: NativeContentLLM, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "native_image_test", "custom_handler": CompletionContentLLM()}]
    )
    request: Final = dict(
        model="native_image_test/chat-model",
        contents=[{"parts": [{"text": "hello"}]}],
        config={
            "system_instruction": _SYSTEM_TEXT,
            "tools": [dict(_WEATHER_TOOL)],
            "tool_config": {"functionCallingConfig": {"mode": "AUTO"}},
        },
    )
    result: Final = await litellm.agenerate_content(**request) if is_async else litellm.generate_content(**request)
    assert result["candidates"][0]["content"]["parts"] == [{"text": "adapter result"}]
