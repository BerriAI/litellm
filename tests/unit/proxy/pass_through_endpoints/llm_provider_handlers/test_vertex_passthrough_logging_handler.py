import asyncio
import base64
import io
import json
import wave
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.interactions.background_cost_polling import PollSchedule
from litellm.litellm_core_utils.litellm_logging import Logging, resolve_vertex_location_for_cost
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict, SpendLogsPayload
from litellm.proxy.pass_through_endpoints.background_response_creator import PrismaBackgroundResponseCreatorStore
from litellm.proxy.pass_through_endpoints.background_response_polling import (
    BackgroundResponsePoller,
    BackgroundResponsePollRequest,
    Fetched,
    FetchOutcome,
)
from litellm.proxy.pass_through_endpoints.background_response_settlement import (
    PrismaBackgroundResponseSettlementStore,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
from litellm.proxy.pass_through_endpoints.streaming_handler import PassThroughStreamingHandler
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType, PassthroughStandardLoggingPayload
from litellm.types.utils import EmbeddingResponse, ModelResponse

_PREDICT_ROUTE = "/v1/projects/p/locations/us-central1/publishers/google/models/text-embedding-004:predict"
_INTERACTIONS_ROUTE = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/interactions"


def _handle(url_route: str, payload: object) -> PassThroughEndpointLoggingTypedDict:
    logging_obj = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.optional_params = {}
    response = httpx.Response(200, json=payload)
    return VertexPassthroughLoggingHandler.vertex_passthrough_handler(
        httpx_response=response,
        logging_obj=logging_obj,
        url_route=url_route,
        result=response.text,
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        cache_hit=False,
        request_body={"model": "gemini-omni-flash-preview"},
    )


def test_predict_response_with_text_embeddings_is_logged_as_an_embedding_response():
    result = _handle(
        _PREDICT_ROUTE,
        {
            "predictions": [
                {"embeddings": {"values": [0.1, 0.2], "statistics": {"token_count": 3}}},
                {"embeddings": {"values": [0.3, 0.4], "statistics": {"token_count": 4}}},
            ],
            "metadata": {"billableCharacterCount": 9},
        },
    )

    response = result["result"]
    assert isinstance(response, EmbeddingResponse)
    assert response.data == [
        {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
        {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
    ]
    assert response.usage.prompt_tokens == 7
    assert result["kwargs"]["model"] == "text-embedding-004"
    assert result["kwargs"]["custom_llm_provider"] == "vertex_ai"


@pytest.mark.parametrize("payload", [["not", "an", "object"], "text", 7, 1.5, True])
def test_predict_response_that_is_not_a_json_object_is_rejected_without_echoing_it(payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _handle(_PREDICT_ROUTE, payload)

    assert "input_value" not in str(exc_info.value)


def test_interactions_usage_object_is_read_into_prompt_and_completion_tokens():
    result = _handle(
        _INTERACTIONS_ROUTE,
        {
            "id": "interactions/abc",
            "model": "gemini-omni-flash-preview",
            "usage": {
                "total_tokens": 41,
                "total_input_tokens": 12,
                "input_tokens_by_modality": [{"modality": "text", "tokens": 12}],
                "total_output_tokens": 9,
                "output_tokens_by_modality": [{"modality": "text", "tokens": 9}],
                "total_thought_tokens": 20,
            },
        },
    )

    response = result["result"]
    assert isinstance(response, ModelResponse)
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 29
    assert response.usage.completion_tokens_details.text_tokens == 9
    assert result["kwargs"]["custom_llm_provider"] == "vertex_ai"


_UPLIFT_MODEL: Final = "gemini-regional-uplift-probe"
_UPLIFT_INPUT_RATE: Final = 1e-06
_UPLIFT_OUTPUT_RATE: Final = 4e-06
_UPLIFT_MULTIPLIER: Final = 1.1


@pytest.fixture
def regional_uplift_rate_card(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    rates: Final = {
        "input_cost_per_token": _UPLIFT_INPUT_RATE,
        "output_cost_per_token": _UPLIFT_OUTPUT_RATE,
        "litellm_provider": "vertex_ai-language-models",
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, _UPLIFT_MODEL, rates)
    monkeypatch.setattr(litellm, "vertex_language_models", {*litellm.vertex_language_models, _UPLIFT_MODEL})
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{_UPLIFT_MODEL}",
        {**rates, "regional_endpoint_uplift_multiplier": _UPLIFT_MULTIPLIER},
    )
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def _generate_content_payload() -> dict[str, object]:
    return {
        "candidates": [{"content": {"parts": [{"text": "pong"}], "role": "model"}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 1, "totalTokenCount": 8},
        "modelVersion": _UPLIFT_MODEL,
    }


def _cost_the_logger_records_for(
    url_route: str,
    *,
    stream: bool,
    reply: dict[str, object],
    stream_events: list[dict[str, object]],
    model_info: dict[str, object] | None = None,
    route_provider: str | None = None,
    base_model: object = None,
    raw_stream: list[bytes] | None = None,
) -> float:
    logging_obj: Final = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "ping"}],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.update_environment_variables(
        litellm_params={"metadata": {"model_info": model_info}} if model_info is not None else {}, optional_params={}
    )
    if route_provider is not None:
        logging_obj.model_call_details["custom_llm_provider"] = route_provider
    if base_model is not None:
        logging_obj.model_call_details["litellm_params"] = {"base_model": base_model}
    if stream:
        asyncio.run(
            PassThroughStreamingHandler.route_streaming_logging_to_handler(
                litellm_logging_obj=logging_obj,
                passthrough_success_handler_obj=PassThroughEndpointLogging(),
                url_route=url_route,
                request_body={},
                endpoint_type=EndpointType.VERTEX_AI,
                start_time=datetime(2026, 1, 1),
                raw_bytes=(
                    raw_stream
                    if raw_stream is not None
                    else [f"data: {json.dumps(event)}\n\n".encode() for event in stream_events]
                ),
                end_time=datetime(2026, 1, 1),
            )
        )
        return logging_obj.model_call_details["response_cost"]
    response: Final = httpx.Response(200, json=reply)
    result: Final = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
        httpx_response=response,
        logging_obj=logging_obj,
        url_route=url_route,
        result=response.text,
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        cache_hit=False,
        request_body={},
    )
    logging_obj._process_hidden_params_and_response_cost(
        result["result"], datetime(2026, 1, 1), datetime(2026, 1, 1), build_logging_payload=False
    )
    return logging_obj.model_call_details["response_cost"]


def _cost_the_logger_records(location: str, *, stream: bool, model_info: dict[str, object] | None = None) -> float:
    method: Final = "streamGenerateContent" if stream else "generateContent"
    url_route: Final = (
        f"https://aiplatform.googleapis.com/v1/projects/p/locations/{location}"
        f"/publishers/google/models/{_UPLIFT_MODEL}:{method}"
    )
    return _cost_the_logger_records_for(
        url_route,
        stream=stream,
        reply=_generate_content_payload(),
        stream_events=[_generate_content_payload()],
        model_info=model_info,
    )


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
@pytest.mark.parametrize("location, multiplier", [("global", 1.0), ("us", _UPLIFT_MULTIPLIER)])
def test_generate_content_spend_follows_the_vertex_location(
    regional_uplift_rate_card: None, stream: bool, location: str, multiplier: float
) -> None:
    expected: Final = (7 * _UPLIFT_INPUT_RATE + 1 * _UPLIFT_OUTPUT_RATE) * multiplier

    assert _cost_the_logger_records(location, stream=stream) == pytest.approx(expected), (location, stream)


@pytest.mark.parametrize(
    "gemini_api_base", ["https://generativelanguage.googleapis.com", "https://llm-egress.internal.example/google"]
)
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_gemini_route_spend_has_no_vertex_uplift_whatever_host_serves_it(
    regional_uplift_rate_card: None, monkeypatch: pytest.MonkeyPatch, gemini_api_base: str, stream: bool
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"gemini/{_UPLIFT_MODEL}",
        {
            "input_cost_per_token": _UPLIFT_INPUT_RATE,
            "output_cost_per_token": _UPLIFT_OUTPUT_RATE,
            "litellm_provider": "gemini",
            "mode": "chat",
        },
    )
    method: Final = "streamGenerateContent?alt=sse" if stream else "generateContent"

    recorded: Final = _cost_the_logger_records_for(
        f"{gemini_api_base}/v1beta/models/{_UPLIFT_MODEL}:{method}",
        stream=stream,
        reply=_generate_content_payload(),
        stream_events=[_generate_content_payload()],
        route_provider="gemini",
    )

    assert recorded == pytest.approx(7 * _UPLIFT_INPUT_RATE + 1 * _UPLIFT_OUTPUT_RATE), (gemini_api_base, stream)


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_a_vertex_host_that_only_ends_with_the_gemini_host_name_keeps_the_vertex_uplift(
    regional_uplift_rate_card: None, stream: bool
) -> None:
    method: Final = "streamGenerateContent" if stream else "generateContent"

    recorded: Final = _cost_the_logger_records_for(
        "https://vertex-generativelanguage.googleapis.com/v1/projects/p/locations/us/publishers/google/models/"
        f"{_UPLIFT_MODEL}:{method}",
        stream=stream,
        reply=_generate_content_payload(),
        stream_events=[_generate_content_payload()],
    )

    assert recorded == pytest.approx((7 * _UPLIFT_INPUT_RATE + 1 * _UPLIFT_OUTPUT_RATE) * _UPLIFT_MULTIPLIER), stream


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_a_subdomain_of_the_gemini_host_bills_the_gemini_price(
    regional_uplift_rate_card: None, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"gemini/{_UPLIFT_MODEL}",
        {
            "input_cost_per_token": _UPLIFT_INPUT_RATE,
            "output_cost_per_token": _UPLIFT_OUTPUT_RATE,
            "litellm_provider": "gemini",
            "mode": "chat",
        },
    )
    method: Final = "streamGenerateContent?alt=sse" if stream else "generateContent"

    recorded: Final = _cost_the_logger_records_for(
        f"https://eu.generativelanguage.googleapis.com/v1beta/models/{_UPLIFT_MODEL}:{method}",
        stream=stream,
        reply=_generate_content_payload(),
        stream_events=[_generate_content_payload()],
    )

    assert recorded == pytest.approx(7 * _UPLIFT_INPUT_RATE + 1 * _UPLIFT_OUTPUT_RATE), stream


@pytest.mark.parametrize("value", [123, ["gemini-2.5-flash-lite"], {"model": "gemini-2.5-flash-lite"}])
@pytest.mark.parametrize("carrier", ["root", "model_info"])
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_a_non_string_base_model_bills_the_list_price(
    regional_uplift_rate_card: None, stream: bool, carrier: str, value: object
) -> None:
    method: Final = "streamGenerateContent" if stream else "generateContent"

    recorded: Final = _cost_the_logger_records_for(
        f"https://aiplatform.googleapis.com/v1/projects/p/locations/us/publishers/google/models/{_UPLIFT_MODEL}:{method}",
        stream=stream,
        reply=_generate_content_payload(),
        stream_events=[_generate_content_payload()],
        model_info={"base_model": value} if carrier == "model_info" else None,
        base_model=value if carrier == "root" else None,
    )

    assert recorded == pytest.approx((7 * _UPLIFT_INPUT_RATE + 1 * _UPLIFT_OUTPUT_RATE) * _UPLIFT_MULTIPLIER), stream


_CUSTOM_PRICED_DEPLOYMENT: Final = "vertex-custom-priced-deployment"
_CUSTOM_INPUT_RATE: Final = 2e-09
_CUSTOM_OUTPUT_RATE: Final = 3e-09


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
@pytest.mark.parametrize("location", ["global", "us"])
def test_generate_content_spend_uses_the_deployment_custom_price(
    regional_uplift_rate_card: None, monkeypatch: pytest.MonkeyPatch, stream: bool, location: str
) -> None:
    custom_rates: Final = {"input_cost_per_token": _CUSTOM_INPUT_RATE, "output_cost_per_token": _CUSTOM_OUTPUT_RATE}
    monkeypatch.setitem(
        litellm.model_cost, _CUSTOM_PRICED_DEPLOYMENT, {**custom_rates, "litellm_provider": "vertex_ai", "mode": "chat"}
    )
    expected: Final = 7 * _CUSTOM_INPUT_RATE + 1 * _CUSTOM_OUTPUT_RATE

    recorded: Final = _cost_the_logger_records(
        location, stream=stream, model_info={"id": _CUSTOM_PRICED_DEPLOYMENT, **custom_rates}
    )

    assert recorded == pytest.approx(expected), (location, stream)


_CLAUDE_UPLIFT_MODEL: Final = "claude-regional-uplift-probe"
_CLAUDE_INPUT_RATE: Final = 3e-06
_CLAUDE_OUTPUT_RATE: Final = 1.5e-05


@pytest.fixture
def claude_regional_uplift_rate_card(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    rates: Final = {
        "input_cost_per_token": _CLAUDE_INPUT_RATE,
        "output_cost_per_token": _CLAUDE_OUTPUT_RATE,
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, _CLAUDE_UPLIFT_MODEL, {**rates, "litellm_provider": "anthropic"})
    monkeypatch.setattr(litellm, "anthropic_models", {*litellm.anthropic_models, _CLAUDE_UPLIFT_MODEL})
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{_CLAUDE_UPLIFT_MODEL}",
        {
            **rates,
            "litellm_provider": "vertex_ai-anthropic_models",
            "regional_endpoint_uplift_multiplier": _UPLIFT_MULTIPLIER,
        },
    )
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def _claude_message() -> dict[str, object]:
    return {
        "id": "msg_probe",
        "type": "message",
        "role": "assistant",
        "model": _CLAUDE_UPLIFT_MODEL,
        "content": [{"type": "text", "text": "pong"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 7, "output_tokens": 1},
    }


def _claude_stream_events() -> list[dict[str, object]]:
    message_start: Final = {**_claude_message(), "content": [], "usage": {"input_tokens": 7, "output_tokens": 0}}
    return [
        {"type": "message_start", "message": message_start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "pong"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
@pytest.mark.parametrize("location, multiplier", [("global", 1.0), ("us-east5", _UPLIFT_MULTIPLIER)])
def test_claude_raw_predict_spend_follows_the_vertex_location(
    claude_regional_uplift_rate_card: None, stream: bool, location: str, multiplier: float
) -> None:
    method: Final = "streamRawPredict" if stream else "rawPredict"
    url_route: Final = (
        f"https://aiplatform.googleapis.com/v1/projects/p/locations/{location}"
        f"/publishers/anthropic/models/{_CLAUDE_UPLIFT_MODEL}:{method}"
    )
    expected: Final = (7 * _CLAUDE_INPUT_RATE + 1 * _CLAUDE_OUTPUT_RATE) * multiplier

    recorded: Final = _cost_the_logger_records_for(
        url_route, stream=stream, reply=_claude_message(), stream_events=_claude_stream_events()
    )

    assert recorded == pytest.approx(expected), (location, stream)


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_claude_raw_predict_spend_uses_the_deployment_custom_price(
    claude_regional_uplift_rate_card: None, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    custom_rates: Final = {"input_cost_per_token": _CUSTOM_INPUT_RATE, "output_cost_per_token": _CUSTOM_OUTPUT_RATE}
    monkeypatch.setitem(
        litellm.model_cost, _CUSTOM_PRICED_DEPLOYMENT, {**custom_rates, "litellm_provider": "vertex_ai", "mode": "chat"}
    )
    method: Final = "streamRawPredict" if stream else "rawPredict"
    url_route: Final = (
        "https://aiplatform.googleapis.com/v1/projects/p/locations/us-east5"
        f"/publishers/anthropic/models/{_CLAUDE_UPLIFT_MODEL}:{method}"
    )

    recorded: Final = _cost_the_logger_records_for(
        url_route,
        stream=stream,
        reply=_claude_message(),
        stream_events=_claude_stream_events(),
        model_info={"id": _CUSTOM_PRICED_DEPLOYMENT, **custom_rates},
    )

    assert recorded == pytest.approx(7 * _CUSTOM_INPUT_RATE + 1 * _CUSTOM_OUTPUT_RATE), stream


def test_a_claude_stream_through_a_configured_vertex_gateway_with_a_short_path_bills_the_vertex_price(
    claude_regional_uplift_rate_card: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{_CLAUDE_UPLIFT_MODEL}",
        {
            "input_cost_per_token": _CLAUDE_INPUT_RATE,
            "output_cost_per_token": _CLAUDE_OUTPUT_RATE,
            "litellm_provider": "vertex_ai-anthropic_models",
            "mode": "chat",
        },
    )
    litellm.get_model_info.cache_clear()

    recorded: Final = _cost_the_logger_records_for(
        f"https://vertex-gateway.internal.example/vxc/models/{_CLAUDE_UPLIFT_MODEL}:streamRawPredict",
        stream=True,
        reply=_claude_message(),
        stream_events=_claude_stream_events(),
    )

    assert recorded == pytest.approx(7 * _CLAUDE_INPUT_RATE + 1 * _CLAUDE_OUTPUT_RATE)


@pytest.mark.parametrize(
    "undecodable_line",
    [b"data: 5\n\n", b"data: " + b'{"a": ' * 100_000 + b"1" + b"}" * 100_000 + b"\n\n"],
    ids=["number", "deep-object"],
)
def test_claude_stream_spend_is_recorded_when_a_data_line_is_not_an_object(
    claude_regional_uplift_rate_card: None, undecodable_line: bytes
) -> None:
    first_event, *other_events = (f"data: {json.dumps(event)}\n\n".encode() for event in _claude_stream_events())

    recorded: Final = _cost_the_logger_records_for(
        "https://aiplatform.googleapis.com/v1/projects/p/locations/global"
        f"/publishers/anthropic/models/{_CLAUDE_UPLIFT_MODEL}:streamRawPredict",
        stream=True,
        reply=_claude_message(),
        stream_events=_claude_stream_events(),
        raw_stream=[first_event, undecodable_line, *other_events],
    )

    assert recorded == pytest.approx(7 * _CLAUDE_INPUT_RATE + 1 * _CLAUDE_OUTPUT_RATE)


def test_build_complete_streaming_response_assembles_stream_generate_content_sse_chunks():
    logging_obj: Final = Logging(
        model="gemini-2.5-flash",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, model="gemini-2.5-flash")
    first_chunk: Final = {"candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}, "index": 0}]}
    last_chunk: Final = {
        "candidates": [
            {"content": {"parts": [{"text": " there!"}], "role": "model"}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18},
    }

    response: Final = VertexPassthroughLoggingHandler._build_complete_streaming_response(
        all_chunks=[f"data: {json.dumps(first_chunk)}", f"data: {json.dumps(last_chunk)}"],
        litellm_logging_obj=logging_obj,
        model="gemini-2.5-flash",
        url_route="/v1/projects/p/locations/us-central1/publishers/google/models/gemini-2.5-flash:streamGenerateContent",
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "Hello there!"
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (10, 8, 18)


def _gemini_tts_wav_base64() -> str:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(bytes(range(256)) * 8)
    return base64.b64encode(buffer.getvalue()).decode()


def _gemini_tts_reply(wav_base64: str) -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": wav_base64}}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 40, "totalTokenCount": 47},
        "modelVersion": "gemini-3.8-flash-tts",
    }


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_vertex_passthrough_logs_the_tts_audio_the_caller_received(stream: bool) -> None:
    wav_base64: Final = _gemini_tts_wav_base64()
    reply: Final = _gemini_tts_reply(wav_base64)
    method: Final = "streamGenerateContent?alt=sse" if stream else "generateContent"
    url_route: Final = f"/v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash-tts:{method}"
    logging_obj: Final = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "Say hello"}],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, model="gemini-3.8-flash-tts")

    logged: Final = (
        VertexPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=[f"data: {json.dumps(reply)}"],
            litellm_logging_obj=logging_obj,
            model="gemini-3.8-flash-tts",
            url_route=url_route,
        )
        if stream
        else VertexPassthroughLoggingHandler.vertex_passthrough_handler(
            httpx_response=httpx.Response(200, json=reply),
            logging_obj=logging_obj,
            url_route=url_route,
            result=json.dumps(reply),
            start_time=datetime(2026, 1, 1),
            end_time=datetime(2026, 1, 1),
            cache_hit=False,
            request_body={},
        )["result"]
    )

    assert isinstance(logged, ModelResponse)
    assert logged.choices[0].message.audio.data == wav_base64


def test_gemini_batch_embed_contents_passthrough_bills_image_tokens_from_usage_metadata():
    logging_obj: Final = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.optional_params = {}
    response: Final = httpx.Response(
        200,
        json={
            "embeddings": [{"values": [0.1, 0.2]}],
            "usageMetadata": {
                "promptTokenCount": 258,
                "promptTokenDetails": [{"modality": "IMAGE", "tokenCount": 258}],
            },
        },
    )

    result: Final = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
        httpx_response=response,
        logging_obj=logging_obj,
        url_route="https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents",
        result=response.text,
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        cache_hit=False,
        request_body={
            "requests": [
                {
                    "model": "models/gemini-embedding-2",
                    "content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]},
                }
            ]
        },
    )

    assert result["result"].usage.prompt_tokens == 258
    assert result["result"].usage.prompt_tokens_details.image_tokens == 258
    assert result["kwargs"]["response_cost"] == pytest.approx(
        258 * litellm.model_cost["gemini/gemini-embedding-2"]["input_cost_per_image_token"]
    )


def _interactions_sse(event_type: str, data: dict[str, object]) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps({**data, 'event_type': event_type})}\n\n".encode()


@pytest.mark.parametrize(
    ("url_route", "provider"),
    [
        (_INTERACTIONS_ROUTE, "vertex_ai"),
        ("https://generativelanguage.googleapis.com/v1beta/interactions", "gemini"),
    ],
)
def test_streamed_interaction_is_billed_from_the_usage_on_its_completed_event(url_route: str, provider: str):
    model: Final = "gemini-omni-flash-preview"
    logging_obj: Final = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.optional_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = provider
    usage: Final = {
        "total_tokens": 41,
        "total_input_tokens": 12,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 12}],
        "total_output_tokens": 9,
        "output_tokens_by_modality": [{"modality": "text", "tokens": 9}],
        "total_thought_tokens": 20,
    }

    response, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=url_route,
        request_body={"model": model, "input": "hi", "stream": True},
        endpoint_type=HttpPassThroughEndpointHelpers.get_endpoint_type(url_route, provider),
        start_time=datetime(2026, 1, 1),
        raw_bytes=[
            _interactions_sse("interaction.created", {"interaction": {"id": "abc", "status": "in_progress"}}),
            _interactions_sse("step.delta", {"index": 0, "delta": {"type": "text", "text": "hello"}}),
            _interactions_sse(
                "interaction.completed",
                {"interaction": {"id": "abc", "status": "completed", "model": model, "usage": usage}},
            ),
            b"event: done\ndata: [DONE]\n\n",
        ],
        end_time=datetime(2026, 1, 1),
        model=model,
    )

    rates: Final = litellm.get_model_info(model=model, custom_llm_provider=provider)
    assert isinstance(response, ModelResponse), response
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (12, 29, 41)
    assert kwargs["custom_llm_provider"] == provider
    assert kwargs["response_cost"] == pytest.approx(
        12 * rates["input_cost_per_token"] + 29 * rates["output_cost_per_token"]
    )
    assert kwargs["response_cost"] > 0
    if provider == "vertex_ai":
        assert resolve_vertex_location_for_cost(provider, {}, logging_obj.optional_params, model) == "global"


_BACKGROUND_MODEL: Final = "gemini-omni-1.2-flash"
_CREATOR_COLLECTION: Final = (
    "https://aiplatform.googleapis.com/v1beta1/projects/proj-creator/locations/global/interactions"
)
_INTERACTION_ID: Final = "v1_ChdpbnRlcmFjdGlvbi1iYWNrZ3JvdW5k"
_INTERACTION_URL: Final = f"{_CREATOR_COLLECTION}/{_INTERACTION_ID}"
_CREATE_CALL_ID: Final = "0d4b7e19-6a2c-4f83-9e51-2c8a7f3b6d40"
_READ_CALL_ID: Final = "c71e5a93-2f0d-4b68-a4c9-8e3d1b7f2a05"
_UPSTREAM_AUTHORIZATION: Final = "Bearer ya29.creator-token"
_DISPATCH_TIME: Final = datetime(2026, 12, 2, 17, 52, 47, tzinfo=timezone.utc)
_FAST_POLLS: Final = PollSchedule(initial_interval_seconds=0.001, max_interval_seconds=0.001, timeout_seconds=5.0)
_CREATOR_METADATA: Final = {
    "user_api_key": "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b",
    "user_api_key_team_id": "team-creator",
    "user_api_key_user_id": "user-creator",
}
_READER_METADATA: Final = {
    "user_api_key": "4a5ec0ad6c1e9b3fd0a8b2c7e91f3d6a5b4c2e1f0a9b8c7d6e5f4a3b2c1d0e9f",
    "user_api_key_team_id": "team-reader",
    "user_api_key_user_id": "user-reader",
}
_BACKGROUND_USAGE: Final = {
    "total_input_tokens": 8,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 8}],
    "total_output_tokens": 32,
    "output_tokens_by_modality": [{"modality": "text", "tokens": 32}],
    "total_thought_tokens": 986,
    "total_tokens": 1026,
}
_BACKGROUND_REQUEST: Final = {"model": _BACKGROUND_MODEL, "input": "Write a haiku", "background": True, "store": True}


def _interaction(status: str, usage: Mapping[str, object] | None = None) -> dict[str, object]:
    body: Final = {"id": _INTERACTION_ID, "model": _BACKGROUND_MODEL, "object": "interaction", "status": status}
    return body if usage is None else {**body, "service_tier": "standard", "steps": [], "usage": dict(usage)}


class _SettlementTable:
    def __init__(self) -> None:
        self.claimed: Final[set[str]] = set()

    async def create_many(self, data: Sequence[Mapping[str, str]], *, skip_duplicates: bool) -> int:
        new_ids: Final = {row["response_id"] for row in data} - self.claimed
        self.claimed.update(new_ids)
        return len(new_ids)

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        released: Final = where["response_id"] in self.claimed
        self.claimed.discard(where["response_id"])
        return int(released)


@dataclass(frozen=True, slots=True)
class _CreatorRow:
    response_id: str
    upstream_url: str
    create_context: object


class _CreatorTable:
    def __init__(self) -> None:
        self.rows: Final[dict[str, _CreatorRow]] = {}
        self.forgotten: Final = asyncio.Event()

    async def create(self, *, data: Mapping[str, object]) -> _CreatorRow:
        stored_context: Final = data["create_context"]
        row: Final = _CreatorRow(
            response_id=str(data["response_id"]),
            upstream_url=str(data["upstream_url"]),
            create_context=json.loads(json.dumps(getattr(stored_context, "data", stored_context))),
        )
        self.rows[row.response_id] = row
        return row

    async def find_unique(self, *, where: Mapping[str, str]) -> _CreatorRow | None:
        return self.rows.get(where["response_id"])

    async def update_many(self, *, data: Mapping[str, object], where: Mapping[str, object]) -> int:
        return int(str(where["response_id"]) in self.rows)

    async def delete_many(self, *, where: Mapping[str, object]) -> int:
        removed: Final = self.rows.pop(str(where["response_id"]), None)
        self.forgotten.set()
        return int(removed is not None)


class _ScriptedFetch:
    def __init__(self, outcomes: Sequence[FetchOutcome]) -> None:
        self.outcomes: Final[asyncio.Queue[FetchOutcome]] = asyncio.Queue()
        for outcome in outcomes:
            self.outcomes.put_nowait(outcome)
        self.requests: Final[list[BackgroundResponsePollRequest]] = []

    async def __call__(self, request: BackgroundResponsePollRequest) -> FetchOutcome:
        self.requests.append(request)
        return await self.outcomes.get()


class _SpendRows:
    def __init__(self) -> None:
        self.rows: Final[list[SpendLogsPayload]] = []

    async def __call__(
        self,
        *,
        logging_obj: Logging,
        standard_logging_response_object: object,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        **kwargs: object,
    ) -> None:
        await PassThroughEndpointLogging().handle_logging(
            logging_obj=logging_obj,
            standard_logging_response_object=standard_logging_response_object,
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            **kwargs,
        )
        await GLOBAL_LOGGING_WORKER.flush()
        self.rows.append(
            get_logging_payload(
                kwargs=logging_obj.model_call_details,
                response_obj=standard_logging_response_object,
                start_time=start_time,
                end_time=end_time,
            )
        )

    def billed(self) -> tuple[SpendLogsPayload, ...]:
        return tuple(row for row in self.rows if row["spend"])

    def logged_for(self, team_id: str) -> tuple[SpendLogsPayload, ...]:
        return tuple(row for row in self.rows if row["team_id"] == team_id)


@dataclass(frozen=True, slots=True)
class _BackgroundInteractions:
    rows: _SpendRows
    settlements: _SettlementTable
    creators: _CreatorTable
    fetch: _ScriptedFetch
    logging: PassThroughEndpointLogging


def _background_interactions(polls: bool, fetched: Sequence[FetchOutcome] = ()) -> _BackgroundInteractions:
    rows: Final = _SpendRows()
    settlements: Final = _SettlementTable()
    creators: Final = _CreatorTable()
    fetch: Final = _ScriptedFetch(fetched)
    return _BackgroundInteractions(
        rows=rows,
        settlements=settlements,
        creators=creators,
        fetch=fetch,
        logging=PassThroughEndpointLogging(
            log_dispatch=rows,
            background_response_settlement=PrismaBackgroundResponseSettlementStore(
                table=lambda: settlements, timeout_seconds=5
            ),
            background_response_creators=PrismaBackgroundResponseCreatorStore(
                table=lambda: creators, timeout_seconds=5
            ),
            background_response_poller=BackgroundResponsePoller(
                fetch=fetch, schedule=_FAST_POLLS, database_configured=lambda: polls, now=lambda: _DISPATCH_TIME
            ),
        ),
    )


def _keyed_logging_obj(litellm_call_id: str, metadata: Mapping[str, object]) -> Logging:
    logging_obj: Final = Logging(
        model="unknown",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=_DISPATCH_TIME,
        litellm_call_id=litellm_call_id,
        function_id="vertex-interactions",
    )
    logging_obj.update_environment_variables(
        model="unknown",
        user="unknown",
        optional_params={},
        litellm_params={"metadata": dict(metadata)},
        call_type="pass_through_endpoint",
    )
    return logging_obj


async def _passed_through(
    interactions: _BackgroundInteractions,
    request: httpx.Request,
    request_body: dict[str, object],
    response_body: dict[str, object],
    litellm_call_id: str,
    metadata: Mapping[str, object],
) -> None:
    url_route: Final = str(request.url)
    await interactions.logging.pass_through_async_success_handler(
        httpx_response=httpx.Response(200, json=response_body, request=request),
        response_body=response_body,
        logging_obj=_keyed_logging_obj(litellm_call_id, metadata),
        url_route=url_route,
        result="",
        start_time=_DISPATCH_TIME,
        end_time=_DISPATCH_TIME,
        cache_hit=False,
        request_body=request_body,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url=url_route, request_body=request_body, request_method=request.method
        ),
        custom_llm_provider=None,
        finalize_before_dispatch=True,
    )


async def _created(
    interactions: _BackgroundInteractions, request_body: Mapping[str, object] = _BACKGROUND_REQUEST
) -> None:
    created_body: Final = (
        _interaction("in_progress")
        if request_body.get("background") is True
        else _interaction("completed", _BACKGROUND_USAGE)
    )
    await _passed_through(
        interactions,
        httpx.Request(
            "POST", _CREATOR_COLLECTION, headers={"authorization": _UPSTREAM_AUTHORIZATION}, json=dict(request_body)
        ),
        dict(request_body),
        created_body,
        _CREATE_CALL_ID,
        _CREATOR_METADATA,
    )


async def _read(
    interactions: _BackgroundInteractions, response_body: dict[str, object], url: str = _INTERACTION_URL
) -> None:
    await _passed_through(
        interactions,
        httpx.Request("GET", url, headers={"authorization": "Bearer ya29.reader-token"}),
        {},
        response_body,
        _READ_CALL_ID,
        _READER_METADATA,
    )


async def _foreground_spend() -> float:
    foreground: Final = _background_interactions(polls=False)
    await _created(foreground, {**_BACKGROUND_REQUEST, "background": False})
    (row,) = foreground.rows.rows
    return row["spend"]


def _assert_billed_to_the_creator(interactions: _BackgroundInteractions, foreground_spend: float) -> None:
    (billed,) = interactions.rows.billed()
    create_row: Final = interactions.rows.rows[0]
    assert billed["team_id"] == _CREATOR_METADATA["user_api_key_team_id"]
    assert billed["user"] == _CREATOR_METADATA["user_api_key_user_id"]
    assert billed["api_key"] == create_row["api_key"]
    assert billed["request_id"] == f"{create_row['request_id']}_background_cost"
    assert (billed["prompt_tokens"], billed["completion_tokens"], billed["total_tokens"]) == (8, 1018, 1026)
    assert billed["spend"] == pytest.approx(foreground_spend)
    assert foreground_spend > 0


@pytest.mark.asyncio
async def test_a_finished_background_interaction_read_by_another_key_bills_its_creator_once(local_model_cost_map):
    interactions: Final = _background_interactions(polls=False)

    await _created(interactions)
    await _read(interactions, _interaction("in_progress"))
    await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))
    await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

    _assert_billed_to_the_creator(interactions, await _foreground_spend())
    reader_rows: Final = interactions.rows.logged_for(_READER_METADATA["user_api_key_team_id"])
    assert len(reader_rows) == 3
    assert not any(row["spend"] for row in reader_rows)
    assert interactions.creators.rows == {}


@pytest.mark.asyncio
async def test_concurrent_finished_reads_bill_the_creator_once(local_model_cost_map):
    interactions: Final = _background_interactions(polls=False)
    await _created(interactions)

    await asyncio.gather(*(_read(interactions, _interaction("completed", _BACKGROUND_USAGE)) for _ in range(3)))

    _assert_billed_to_the_creator(interactions, await _foreground_spend())


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, None], ids=["foreground_create", "created_elsewhere"])
async def test_a_finished_read_of_an_interaction_with_no_recorded_background_create_bills_nobody(
    local_model_cost_map, background: bool | None
):
    interactions: Final = _background_interactions(polls=False)
    if background is False:
        await _created(interactions, {**_BACKGROUND_REQUEST, "background": False})

    await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

    reader_rows: Final = interactions.rows.logged_for(_READER_METADATA["user_api_key_team_id"])
    assert len(reader_rows) == 1
    assert not reader_rows[0]["spend"]
    assert len(interactions.rows.billed()) == (1 if background is False else 0)
    assert interactions.settlements.claimed == set()


@pytest.mark.asyncio
async def test_a_finished_read_through_another_host_does_not_bill_the_creator(local_model_cost_map):
    interactions: Final = _background_interactions(polls=False)
    await _created(interactions)

    await _read(
        interactions,
        _interaction("completed", _BACKGROUND_USAGE),
        url=_INTERACTION_URL.replace("aiplatform.googleapis.com", "us-central1-aiplatform.googleapis.com"),
    )

    assert interactions.rows.billed() == ()
    assert interactions.settlements.claimed == set()
    assert set(interactions.creators.rows) == {_INTERACTION_ID}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "usage", "bills"),
    [
        ("cancelled", _BACKGROUND_USAGE, True),
        ("incomplete", _BACKGROUND_USAGE, True),
        ("failed", _BACKGROUND_USAGE, True),
        ("cancelled", None, False),
        ("failed", None, False),
        ("queued", None, False),
    ],
)
async def test_a_read_bills_the_creator_only_when_the_interaction_finished_with_usage(
    local_model_cost_map, status: str, usage: Mapping[str, object] | None, bills: bool
):
    interactions: Final = _background_interactions(polls=False)
    await _created(interactions)

    await _read(interactions, _interaction(status, usage))

    if bills:
        _assert_billed_to_the_creator(interactions, await _foreground_spend())
        return
    assert interactions.rows.billed() == ()
    assert interactions.settlements.claimed == set()
    assert set(interactions.creators.rows) == {_INTERACTION_ID}


@pytest.mark.asyncio
async def test_a_background_interaction_nobody_reads_is_billed_once_by_its_poll(local_model_cost_map):
    interactions: Final = _background_interactions(
        polls=True,
        fetched=(
            Fetched(body=_interaction("in_progress")),
            Fetched(body=_interaction("completed", _BACKGROUND_USAGE)),
        ),
    )

    await _created(interactions)
    await asyncio.wait_for(interactions.logging.background_response_poller.active[_INTERACTION_ID], timeout=5)

    _assert_billed_to_the_creator(interactions, await _foreground_spend())
    assert [request.url for request in interactions.fetch.requests] == [httpx.URL(_INTERACTION_URL)] * 2
    assert ("authorization", _UPSTREAM_AUTHORIZATION) in interactions.fetch.requests[0].headers
    assert interactions.creators.rows == {}


@pytest.mark.asyncio
async def test_a_read_racing_the_poll_still_bills_the_creator_once(local_model_cost_map):
    interactions: Final = _background_interactions(
        polls=True, fetched=(Fetched(body=_interaction("completed", _BACKGROUND_USAGE)),)
    )
    await _created(interactions)
    poll: Final = interactions.logging.background_response_poller.active[_INTERACTION_ID]

    await asyncio.gather(_read(interactions, _interaction("completed", _BACKGROUND_USAGE)), poll)

    _assert_billed_to_the_creator(interactions, await _foreground_spend())
    assert interactions.creators.rows == {}


@pytest.mark.asyncio
async def test_a_poll_that_finds_the_interaction_ended_without_usage_forgets_it_unbilled(local_model_cost_map):
    interactions: Final = _background_interactions(polls=True, fetched=(Fetched(body=_interaction("cancelled")),))

    await _created(interactions)
    await asyncio.wait_for(interactions.logging.background_response_poller.active[_INTERACTION_ID], timeout=5)

    assert interactions.rows.billed() == ()
    assert interactions.settlements.claimed == set()
    assert interactions.creators.rows == {}


@pytest.mark.asyncio
async def test_a_finished_interaction_deleted_through_the_proxy_bills_its_creator_first(local_model_cost_map):
    interactions: Final = _background_interactions(
        polls=False, fetched=(Fetched(body=_interaction("completed", _BACKGROUND_USAGE)),)
    )
    await _created(interactions)

    await interactions.logging.settle_background_response_before_delete(
        "DELETE", _INTERACTION_URL, {"authorization": "Bearer ya29.reader-token"}
    )

    _assert_billed_to_the_creator(interactions, await _foreground_spend())
    assert [request.url for request in interactions.fetch.requests] == [httpx.URL(_INTERACTION_URL)]
