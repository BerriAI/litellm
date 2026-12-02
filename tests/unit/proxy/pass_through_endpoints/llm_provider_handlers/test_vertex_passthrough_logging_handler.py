import asyncio
import base64
import io
import json
import wave
from collections.abc import Iterator, Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging, resolve_vertex_location_for_cost
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
    creates_pollable_vertex_interaction,
    is_settled_vertex_interaction,
    vertex_interaction_id,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
from litellm.proxy.pass_through_endpoints.streaming_handler import PassThroughStreamingHandler
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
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


_INTERACTION_ID: Final = "v1_abc"
_BACKGROUND_USAGE: Final = {
    "total_input_tokens": 8,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 8}],
    "total_output_tokens": 32,
    "output_tokens_by_modality": [{"modality": "text", "tokens": 32}],
    "total_thought_tokens": 986,
    "total_tokens": 1026,
}


@pytest.mark.parametrize(
    "url",
    [
        f"https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/interactions/{_INTERACTION_ID}",
        f"https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/interactions/"
        f"{_INTERACTION_ID}/",
        f"https://aiplatform.eu.rep.googleapis.com/v1beta1/projects/p/locations/eu/interactions/"
        f"{_INTERACTION_ID}?alt=sse",
    ],
    ids=["global", "regional", "multi_region"],
)
def test_a_read_of_one_interaction_on_a_vertex_host_names_that_interaction(url: str):
    assert vertex_interaction_id(url) == _INTERACTION_ID


@pytest.mark.parametrize(
    "url",
    [
        f"https://vertex-gateway.example.com/v1beta1/projects/p/locations/global/interactions/{_INTERACTION_ID}",
        f"https://aiplatform.googleapis.com.example.com/v1beta1/projects/p/locations/global/interactions/"
        f"{_INTERACTION_ID}",
        f"https://generativelanguage.googleapis.com/v1beta/interactions/{_INTERACTION_ID}",
        _INTERACTIONS_ROUTE,
        f"{_INTERACTIONS_ROUTE}/{_INTERACTION_ID}:cancel",
        f"{_INTERACTIONS_ROUTE}/{_INTERACTION_ID}/steps",
    ],
    ids=["foreign_host", "lookalike_host", "gemini_api", "collection", "custom_method", "sub_resource"],
)
def test_anything_but_a_vertex_interaction_read_names_no_interaction(url: str):
    assert vertex_interaction_id(url) is None


@pytest.mark.parametrize(
    ("url", "request_body", "response_body", "pollable"),
    [
        (_INTERACTIONS_ROUTE, {"background": True}, {"id": "abc", "status": "in_progress"}, True),
        (_INTERACTIONS_ROUTE, {"background": True}, {"id": "abc", "status": "queued"}, True),
        (_INTERACTIONS_ROUTE, {"background": True}, {"id": "abc", "status": "completed"}, False),
        (_INTERACTIONS_ROUTE, {"background": False}, {"id": "abc", "status": "in_progress"}, False),
        (_INTERACTIONS_ROUTE, {}, {"id": "abc", "status": "in_progress"}, False),
        (
            "https://vertex-gateway.example.com/v1beta1/projects/p/locations/global/interactions",
            {"background": True},
            {"id": "abc", "status": "in_progress"},
            False,
        ),
    ],
)
def test_only_a_background_create_on_a_vertex_host_left_running_is_pollable(
    url: str, request_body: Mapping[str, object], response_body: Mapping[str, object], pollable: bool
):
    assert creates_pollable_vertex_interaction("POST", url, request_body, response_body) is pollable
    assert creates_pollable_vertex_interaction("GET", url, request_body, response_body) is False


@pytest.mark.parametrize(
    ("response_body", "settled"),
    [
        ({"status": "completed", "usage": _BACKGROUND_USAGE}, True),
        ({"status": "cancelled", "usage": _BACKGROUND_USAGE}, True),
        ({"status": "incomplete", "usage": _BACKGROUND_USAGE}, True),
        ({"status": "requires_action", "usage": _BACKGROUND_USAGE}, True),
        ({"status": "completed"}, False),
        ({"status": "cancelled", "usage": None}, False),
        ({"status": "in_progress", "usage": _BACKGROUND_USAGE}, False),
        ({"status": "queued"}, False),
        ({"status": "completed", "usage": {"prompt_tokens": 8, "completion_tokens": 1}}, False),
    ],
)
def test_an_interaction_is_settled_once_it_stops_running_with_interactions_usage(
    response_body: Mapping[str, object], settled: bool
):
    assert is_settled_vertex_interaction(response_body) is settled


def test_the_creator_bill_of_a_background_interaction_prices_it_like_the_same_foreground_create(local_model_cost_map):
    completed: Final = {
        "id": _INTERACTION_ID,
        "model": "gemini-omni-1.2-flash",
        "status": "completed",
        "usage": _BACKGROUND_USAGE,
    }
    logging_obj: Final = Logging(
        model="gemini-omni-1.2-flash",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-creator",
        function_id="fn-1",
    )
    logging_obj.optional_params = {}
    read_url: Final = f"{_INTERACTIONS_ROUTE}/{_INTERACTION_ID}"

    billed: Final = VertexPassthroughLoggingHandler.background_interaction_creator_bill_handler(
        httpx_response=httpx.Response(200, json=completed, request=httpx.Request("GET", read_url)),
        request_body={"model": "gemini-omni-1.2-flash"},
        logging_obj=logging_obj,
        url_route=read_url,
        kwargs={},
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
    )
    foreground: Final = _handle(_INTERACTIONS_ROUTE, completed)

    response: Final = billed["result"]
    assert isinstance(response, ModelResponse)
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (
        8,
        1018,
        1026,
    )
    assert response.usage.completion_tokens_details.reasoning_tokens == 986
    assert billed["kwargs"]["custom_llm_provider"] == "vertex_ai"
    assert billed["kwargs"]["response_cost"] == pytest.approx(foreground["kwargs"]["response_cost"])
    assert billed["kwargs"]["response_cost"] > 0
