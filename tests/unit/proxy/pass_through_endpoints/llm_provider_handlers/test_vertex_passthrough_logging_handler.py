import base64
import io
import json
import wave
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Final

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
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


@pytest.mark.parametrize(
    "undecodable_line",
    ["data: 5", "data: " + '{"a": ' * 100_000 + "1" + "}" * 100_000],
    ids=["number", "deep-object"],
)
def test_build_complete_streaming_response_skips_a_claude_data_line_that_is_not_an_object(undecodable_line: str):
    logging_obj: Final = Logging(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, model="claude-sonnet-5-5")
    events: Final = (
        {
            "type": "message_start",
            "message": {"id": "msg_1", "model": "claude-sonnet-5-5", "usage": {"input_tokens": 5}},
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Paris"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
    first_line, *other_lines = (f"data: {json.dumps(event)}" for event in events)

    response: Final = VertexPassthroughLoggingHandler._build_complete_streaming_response(
        all_chunks=[first_line, undecodable_line, *other_lines],
        litellm_logging_obj=logging_obj,
        model="claude-sonnet-5-5",
        url_route="/v1/projects/p/locations/global/publishers/anthropic/models/claude-sonnet-5-5:streamRawPredict",
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "Paris"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (5, 1)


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


def test_vertex_passthrough_logs_the_tts_audio_the_caller_received() -> None:
    wav_base64: Final = _gemini_tts_wav_base64()
    reply: Final = _gemini_tts_reply(wav_base64)
    url_route: Final = "/v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash-tts:generateContent"
    logging_obj: Final = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "Say hello"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, model="gemini-3.8-flash-tts")

    logged: Final = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
        httpx_response=httpx.Response(200, json=reply),
        logging_obj=logging_obj,
        url_route=url_route,
        result=json.dumps(reply),
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        cache_hit=False,
        request_body={},
    )["result"]

    assert isinstance(logged, ModelResponse)
    assert logged.choices[0].message.audio.data == wav_base64


_LYRIA_MODEL: Final = "lyria-clip-probe"
_LYRIA_CLIP_PRICE: Final = 0.25
_LYRIA_TOKEN_RATE: Final = 1e-06
_LYRIA_CLIP: Final = base64.b64encode(b"ID3 scripted mp3 frames").decode()


@pytest.fixture
def lyria_rate_card(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    rates: Final = {
        "input_cost_per_token": _LYRIA_TOKEN_RATE,
        "output_cost_per_token": _LYRIA_TOKEN_RATE,
        "mode": "audio_speech",
        "output_cost_per_image": _LYRIA_CLIP_PRICE,
        "supported_audio_formats": ["mp3"],
    }
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{_LYRIA_MODEL}",
        {**rates, "litellm_provider": "vertex_ai", "vertex_ai_audio_api": "lyria_interactions"},
    )
    monkeypatch.setitem(litellm.model_cost, f"gemini/{_LYRIA_MODEL}", {**rates, "litellm_provider": "gemini"})
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def _lyria_generate_content_reply(clips: int) -> dict[str, object]:
    audio: Final = [{"inlineData": {"mimeType": "audio/mpeg", "data": _LYRIA_CLIP}}] * clips
    cover: Final = {"inlineData": {"mimeType": "image/png", "data": _LYRIA_CLIP}}
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "<instrumental>"}, cover, *audio]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"candidatesTokenCount": 533, "totalTokenCount": 533},
        "modelVersion": _LYRIA_MODEL,
    }


def _lyria_interaction_reply(clips: int) -> dict[str, object]:
    audio: Final = [{"data": _LYRIA_CLIP, "mime_type": "audio/mpeg", "type": "audio"}] * clips
    return {
        "status": "completed",
        "outputs": [{"text": "[0.0:] lyrics", "type": "text"}, *audio],
        "role": "model",
        "object": "interaction",
        "model": _LYRIA_MODEL,
    }


def _lyria_logging_obj(stream: bool) -> Logging:
    logging_obj: Final = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "a short guitar piece"}],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    return logging_obj


def _lyria_logged(url_route: str, reply: dict[str, object]) -> tuple[float, PassThroughEndpointLoggingTypedDict, str]:
    logging_obj: Final = _lyria_logging_obj(stream=False)
    response: Final = httpx.Response(200, json=reply)
    result: Final = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
        httpx_response=response,
        logging_obj=logging_obj,
        url_route=url_route,
        result=response.text,
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        cache_hit=False,
        request_body={"model": _LYRIA_MODEL, "input": "a short guitar piece"},
    )
    logging_obj._process_hidden_params_and_response_cost(
        result["result"], datetime(2026, 1, 1), datetime(2026, 1, 1), build_logging_payload=False
    )
    return logging_obj.model_call_details["response_cost"], result, logging_obj.model


_LYRIA_GENERATE_CONTENT_ROUTE: Final = (
    f"https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/{_LYRIA_MODEL}"
    ":generateContent"
)


@pytest.mark.parametrize("clips", [0, 1, 2])
@pytest.mark.parametrize(
    "url_route, reply_for",
    [
        (_LYRIA_GENERATE_CONTENT_ROUTE, _lyria_generate_content_reply),
        (_INTERACTIONS_ROUTE, _lyria_interaction_reply),
    ],
    ids=["generateContent", "interactions"],
)
def test_vertex_lyria_passthrough_bills_the_clip_price_for_each_audio_clip_returned(
    lyria_rate_card: None, url_route: str, reply_for: Callable[[int], dict[str, object]], clips: int
) -> None:
    reply: Final = reply_for(clips)

    cost, result, logged_model = _lyria_logged(url_route, reply)

    assert cost == pytest.approx(clips * _LYRIA_CLIP_PRICE)
    assert (result["kwargs"]["response_cost"], result["kwargs"]["model"], logged_model) == (
        pytest.approx(clips * _LYRIA_CLIP_PRICE),
        _LYRIA_MODEL,
        _LYRIA_MODEL,
    )
    assert result["kwargs"]["custom_llm_provider"] == "vertex_ai"


def test_lyria_generate_content_on_the_gemini_api_host_keeps_token_pricing(lyria_rate_card: None) -> None:
    cost, _, _ = _lyria_logged(
        f"https://generativelanguage.googleapis.com/v1beta/models/{_LYRIA_MODEL}:generateContent",
        _lyria_generate_content_reply(1),
    )

    assert cost == pytest.approx(533 * _LYRIA_TOKEN_RATE)


_LYRIA_USAGE: Final = {
    "total_tokens": 542,
    "total_input_tokens": 9,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 9}],
    "total_output_tokens": 533,
    "output_tokens_by_modality": [{"modality": "audio", "tokens": 533}],
}


def test_vertex_lyria_interaction_with_usage_keeps_the_usage_and_bills_per_clip(lyria_rate_card: None) -> None:
    cost, result, _ = _lyria_logged(_INTERACTIONS_ROUTE, {**_lyria_interaction_reply(2), "usage": _LYRIA_USAGE})

    response: Final = result["result"]
    assert isinstance(response, ModelResponse), response
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (9, 533)
    assert cost == pytest.approx(2 * _LYRIA_CLIP_PRICE)
    assert result["kwargs"]["custom_llm_provider"] == "vertex_ai"


@pytest.mark.parametrize("use_steps", [False, True], ids=["outputs", "steps"])
def test_vertex_lyria_bills_only_model_audio_with_a_payload(lyria_rate_card: None, use_steps: bool) -> None:
    audio: Final = {"type": "audio", "data": _LYRIA_CLIP}
    other_audio: Final = {"type": "audio", "uri": "gs://test-bucket/music.mp3"}
    empty: Final = {"type": "audio"}
    response_content: Final = (
        {
            "steps": [
                {"type": "user_input", "content": [audio]},
                {"type": "model_output", "content": [empty, audio]},
                {"type": "model_output", "content": [other_audio]},
            ]
        }
        if use_steps
        else {"outputs": [empty, audio, other_audio]}
    )
    cost, _, _ = _lyria_logged(_INTERACTIONS_ROUTE, {"model": _LYRIA_MODEL, "status": "completed", **response_content})

    assert cost == pytest.approx(2 * _LYRIA_CLIP_PRICE)


def test_lyria_interaction_on_the_gemini_api_keeps_token_pricing(lyria_rate_card: None) -> None:
    result: Final = VertexPassthroughLoggingHandler.interactions_passthrough_handler(
        httpx_response=httpx.Response(200, json={**_lyria_interaction_reply(1), "usage": _LYRIA_USAGE}),
        request_body={"model": _LYRIA_MODEL, "input": "a short guitar piece"},
        logging_obj=_lyria_logging_obj(stream=False),
        kwargs={},
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        custom_llm_provider="gemini",
        vertex_location=None,
    )

    assert result["kwargs"]["response_cost"] == pytest.approx((9 + 533) * _LYRIA_TOKEN_RATE)
    assert result["kwargs"]["custom_llm_provider"] == "gemini"


@pytest.mark.asyncio
@pytest.mark.parametrize("clips", [0, 2])
async def test_vertex_lyria_stream_generate_content_bills_audio_parts_across_events(
    lyria_rate_card: None, clips: int
) -> None:
    logging_obj: Final = _lyria_logging_obj(stream=True)
    stream_events: Final = [_lyria_generate_content_reply(0), *[_lyria_generate_content_reply(1)] * clips]

    await PassThroughStreamingHandler.route_streaming_logging_to_handler(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=_LYRIA_GENERATE_CONTENT_ROUTE.replace(":generateContent", ":streamGenerateContent"),
        request_body={},
        endpoint_type=EndpointType.VERTEX_AI,
        start_time=datetime(2026, 1, 1),
        raw_bytes=[f"data: {json.dumps(event)}\n\n".encode() for event in stream_events],
        end_time=datetime(2026, 1, 1),
    )

    assert logging_obj.model_call_details["response_cost"] == pytest.approx(clips * _LYRIA_CLIP_PRICE)
