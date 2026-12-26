import json
import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy.pass_through_endpoints.streaming_handler import PassThroughStreamingHandler
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.utils import CallTypes, ModelResponse, StandardPassThroughResponseObject

COHERE_EMBED_V2_TEXT_BODY: Final[Mapping[str, object]] = {
    "id": "da6e531f-83f4-4bcb-8e9a-f1a2c6e7a1b3",
    "embeddings": {"float": [[0.1, 0.2], [0.3, 0.4]]},
    "texts": ["hello world", "second text"],
    "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": 9}},
    "response_type": "embeddings_by_type",
}
COHERE_EMBED_V2_IMAGE_BODY: Final[Mapping[str, object]] = {
    "id": "5807ee2e-0cda-445a-9ec8-864c60a06606",
    "embeddings": {"float": [[0.125, -0.375]]},
    "texts": [],
    "images": [{"width": 64, "height": 64, "format": "image/png", "bit_depth": 8}],
    "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": 0, "image_tokens": 6}},
    "response_type": "embeddings_by_type",
}
COHERE_EMBED_V1_FLOATS_BODY: Final[Mapping[str, object]] = {
    "id": "5d4e1f3a-7c1b-4f3e-9a3e-1b2c3d4e5f60",
    "embeddings": [[0.1, 0.2], [0.3, 0.4]],
    "texts": ["hello world", "second text"],
    "meta": {"api_version": {"version": "1"}, "billed_units": {"input_tokens": 3}},
    "response_type": "embeddings_floats",
}


_CALL_START: Final = datetime(2026, 10, 1, 12, 0, 0)
_CALL_END: Final = datetime(2026, 10, 1, 12, 0, 1)


def _passthrough_logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "no-message-pass-through-endpoint"}],
        stream=False,
        call_type=CallTypes.pass_through.value,
        start_time=_CALL_START,
        litellm_call_id="cohere-embed-passthrough-call",
        function_id="cohere-embed-passthrough-function",
    )


@pytest.mark.parametrize(
    ("url_route", "body", "input_tokens", "image_tokens"),
    [
        ("https://api.cohere.com/v2/embed", COHERE_EMBED_V2_TEXT_BODY, 9, 0),
        ("https://api.cohere.com/v2/embed", COHERE_EMBED_V2_IMAGE_BODY, 0, 6),
        ("https://api.cohere.com/v1/embed", COHERE_EMBED_V1_FLOATS_BODY, 3, 0),
    ],
    ids=["v2_text", "v2_image", "v1_floats"],
)
def test_cohere_embed_passthrough_is_costed_from_billed_units(
    url_route: str, body: Mapping[str, object], input_tokens: int, image_tokens: int
) -> None:
    request_body: Final = {
        "model": "embed-v4.0",
        "texts": ["hello world", "second text"],
        "input_type": "search_document",
    }
    model_info: Final = litellm.get_model_info("cohere/embed-v4.0")
    expected_cost: Final = (
        input_tokens * model_info["input_cost_per_token"] + image_tokens * model_info["input_cost_per_image_token"]
    )

    logged: Final = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(200, json=body, request=httpx.Request("POST", url_route)),
        response_body=dict(body),
        request_body=request_body,
        logging_obj=_passthrough_logging_obj(),
        url_route=url_route,
        result="",
        start_time=_CALL_START,
        end_time=_CALL_END,
        cache_hit=False,
    )

    assert expected_cost > 0
    assert logged["kwargs"]["custom_llm_provider"] == "cohere"
    assert logged["kwargs"]["response_cost"] == pytest.approx(expected_cost)


def _normalize_cohere_embed(url_route: str, body: Mapping[str, object], model: str) -> Mapping[str, object]:
    return PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(200, json=body, request=httpx.Request("POST", url_route)),
        response_body=dict(body),
        request_body={"model": model, "texts": ["hello world"], "input_type": "search_document"},
        logging_obj=_passthrough_logging_obj(),
        url_route=url_route,
        result="",
        start_time=_CALL_START,
        end_time=_CALL_END,
        cache_hit=False,
    )


def test_cohere_v3_image_embed_passthrough_is_costed_per_billed_image() -> None:
    body: Final = {
        "id": "8a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
        "embeddings": {"float": [[0.125, -0.375]]},
        "texts": [],
        "images": [{"width": 64, "height": 64, "format": "image/png", "bit_depth": 8}],
        "meta": {"api_version": {"version": "2"}, "billed_units": {"images": 1}},
        "response_type": "embeddings_by_type",
    }
    per_image: Final = litellm.get_model_info("embed-english-v3.0", custom_llm_provider="cohere")[
        "input_cost_per_image"
    ]

    logged: Final = _normalize_cohere_embed("https://api.cohere.com/v2/embed", body, "embed-english-v3.0")

    assert per_image is not None and per_image > 0
    assert logged["kwargs"]["response_cost"] == pytest.approx(per_image)


def test_cohere_embed_passthrough_rows_keep_their_embedding_type() -> None:
    body: Final = {
        **COHERE_EMBED_V2_TEXT_BODY,
        "embeddings": {"float": [[0.1, 0.2], [0.3, 0.4]], "int8": [[1, 2], [3, 4]]},
    }

    logged: Final = _normalize_cohere_embed("https://api.cohere.com/v2/embed", body, "embed-v4.0")

    assert [
        (row["type"], row["index"], row["embedding"]) for row in logged["standard_logging_response_object"].data
    ] == [
        ("float", 0, [0.1, 0.2]),
        ("float", 1, [0.3, 0.4]),
        ("int8", 0, [1, 2]),
        ("int8", 1, [3, 4]),
    ]


def test_unpriceable_cohere_embed_passthrough_falls_back_to_the_plain_passthrough_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        logged: Final = _normalize_cohere_embed(
            "https://api.cohere.com/v2/embed", COHERE_EMBED_V2_TEXT_BODY, "embed-model-missing-from-the-cost-map"
        )

    assert logged["standard_logging_response_object"] is None
    assert "response_cost" not in logged["kwargs"]
    assert any(
        "Could not price the cohere pass-through reply" in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    ("url_route", "body"),
    [
        ("https://api.cohere.com/v2/rerank", {"results": [], "meta": {"billed_units": {"search_units": 1}}}),
        ("https://api.cohere.com/v1/embed-jobs", {"job_id": "job-1", "meta": {"api_version": {"version": "1"}}}),
        (
            "https://api.cohere.com/v1/embed-jobs/job-1",
            {"job_id": "job-1", "status": "processing", "model": "embed-english-v3.0"},
        ),
    ],
)
def test_cohere_embed_job_passthrough_logs_the_plain_passthrough_row(
    url_route: str, body: Mapping[str, object]
) -> None:
    logged: Final = _normalize_cohere_embed(url_route, body, "embed-english-v3.0")

    assert logged["standard_logging_response_object"] is None
    assert "response_cost" not in logged["kwargs"]


COHERE_CHAT_URL: Final = "https://api.cohere.com/v2/chat"
COHERE_CHAT_MODEL: Final = "command-r7b-12-2024"
COHERE_CHAT_REQUEST: Final[Mapping[str, object]] = {
    "model": COHERE_CHAT_MODEL,
    "messages": [{"role": "user", "content": "What is the weather in Paris and in Rome?"}],
}


def _log_chat(body: object, model: str, custom_llm_provider: str | None) -> Mapping[str, object]:
    return PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(200, json=body, request=httpx.Request("POST", COHERE_CHAT_URL)),
        response_body=body,
        request_body={"model": model, "messages": [{"role": "user", "content": "hi"}]},
        logging_obj=_passthrough_logging_obj(),
        url_route=COHERE_CHAT_URL,
        result="",
        start_time=_CALL_START,
        end_time=_CALL_END,
        cache_hit=False,
        custom_llm_provider=custom_llm_provider,
    )


def _chat_body(**usage: object) -> dict[str, object]:
    return {
        "id": "39bb34e6-fe11-483b-ab76-95311ab1bd12",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "Sunny."}]},
        "finish_reason": "COMPLETE",
        "usage": {"billed_units": {"input_tokens": 8, "output_tokens": 24}, **usage},
    }


@pytest.mark.parametrize("custom_llm_provider", ["cohere", None], ids=["cohere-route", "configured-endpoint"])
def test_cohere_chat_is_priced_from_its_tokens(custom_llm_provider: str | None) -> None:
    price: Final = litellm.get_model_info(COHERE_CHAT_MODEL)
    expected: Final = 503 * price["input_cost_per_token"] + 27 * price["output_cost_per_token"]
    body: Final = _chat_body(tokens={"input_tokens": 503, "output_tokens": 27})

    logged: Final = _log_chat(body, COHERE_CHAT_MODEL, custom_llm_provider)

    assert expected > 0
    assert logged["kwargs"]["response_cost"] == pytest.approx(expected)
    assert logged["kwargs"]["standard_logging_object"]["total_tokens"] == 530


def test_cohere_chat_without_a_price_still_logs_its_tokens() -> None:
    body: Final = _chat_body(tokens={"input_tokens": 503, "output_tokens": 27})

    logged: Final = _log_chat(body, "model-missing-from-the-cost-map", "cohere")

    assert logged["standard_logging_response_object"].usage.total_tokens == 530
    assert logged["kwargs"]["response_cost"] is None


@pytest.mark.parametrize("body", [{"message": "not a chat reply"}, [1, 2]], ids=["other-shape", "not-an-object"])
def test_a_cohere_chat_reply_it_cannot_read_is_logged_without_a_cost(body: object) -> None:
    logged: Final = _log_chat(body, COHERE_CHAT_MODEL, "cohere")

    assert logged["standard_logging_response_object"] is None
    assert "response_cost" not in logged["kwargs"]


def _tool_call(name: str, city: str) -> Mapping[str, object]:
    return {
        "id": f"{name}_{city}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"city": city})},
    }


def _tool_call_events(index: int, call: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    arguments: Final = call["function"]["arguments"]
    opening: Final = {**call, "function": {**call["function"], "arguments": ""}}
    return (
        {"type": "tool-call-start", "index": index, "delta": {"message": {"tool_calls": opening}}},
        *(
            {
                "type": "tool-call-delta",
                "index": index,
                "delta": {"message": {"tool_calls": {"function": {"arguments": part}}}},
            }
            for part in (arguments[:5], arguments[5:])
        ),
        {"type": "tool-call-end", "index": index},
    )


def _content_events(index: int, kind: str, parts: tuple[str, ...]) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "content-start", "index": index, "delta": {"message": {"content": {"type": kind, kind: ""}}}},
        *({"type": "content-delta", "index": index, "delta": {"message": {"content": {kind: part}}}} for part in parts),
        {"type": "content-end", "index": index},
    )


def _message_end(finish_reason: str, usage: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "message-end", "delta": {"finish_reason": finish_reason, "usage": usage}}


COHERE_MESSAGE_START: Final[Mapping[str, object]] = {
    "id": "39bb34e6-fe11-483b-ab76-95311ab1bd12",
    "type": "message-start",
    "delta": {"message": {"role": "assistant", "content": [], "tool_plan": "", "tool_calls": [], "citations": []}},
}
COHERE_TEXT_USAGE: Final = {
    "billed_units": {"input_tokens": 8, "output_tokens": 24},
    "tokens": {"input_tokens": 503, "output_tokens": 27},
    "cached_tokens": 480,
}
COHERE_TOOL_USAGE: Final = {
    "billed_units": {"input_tokens": 30, "output_tokens": 17},
    "tokens": {"input_tokens": 1431, "output_tokens": 47},
    "cached_tokens": 1024,
}
COHERE_CITATION: Final[Mapping[str, object]] = {
    "start": 0,
    "end": 4,
    "text": "It\u2019s",
    "sources": [{"type": "document", "id": "doc:0", "document": {"id": "doc:0", "title": "Forecast"}}],
}
PARIS_CALL: Final = _tool_call("get_weather", "Paris")
ROME_CALL: Final = _tool_call("get_weather", "Rome")


def _sse(events: tuple[Mapping[str, object], ...]) -> bytes:
    frames: Final = tuple(
        f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events
    )
    return "".join((*frames, "data: [DONE]\n\n")).encode()


def _log_streamed_chat(
    raw_stream: bytes, custom_llm_provider: str | None = "cohere"
) -> tuple[object, Mapping[str, object]]:
    logging_obj: Final = _passthrough_logging_obj()
    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    return PassThroughStreamingHandler._build_passthrough_logging_result(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=COHERE_CHAT_URL,
        request_body=dict(COHERE_CHAT_REQUEST),
        endpoint_type=EndpointType.GENERIC,
        start_time=_CALL_START,
        raw_bytes=tuple(raw_stream[at : at + 50] for at in range(0, len(raw_stream), 50)),
        end_time=_CALL_END,
        model=None,
    )


def _log_plain_chat(message: Mapping[str, object], finish_reason: str, usage: Mapping[str, object]):
    body: Final = {
        "id": COHERE_MESSAGE_START["id"],
        "message": {"role": "assistant", **message},
        "finish_reason": finish_reason,
        "usage": usage,
    }
    return PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(200, json=body, request=httpx.Request("POST", COHERE_CHAT_URL)),
        response_body=body,
        request_body=dict(COHERE_CHAT_REQUEST),
        logging_obj=_passthrough_logging_obj(),
        url_route=COHERE_CHAT_URL,
        result="",
        start_time=_CALL_START,
        end_time=_CALL_END,
        cache_hit=False,
    )


@pytest.mark.parametrize(
    ("events", "message", "finish_reason", "usage"),
    [
        pytest.param(
            (
                *_content_events(0, "text", ("It\u2019s", " sunny.")),
                {"type": "citation-start", "index": 0, "delta": {"message": {"citations": COHERE_CITATION}}},
                {"type": "citation-end", "index": 0},
            ),
            {"content": [{"type": "text", "text": "It\u2019s sunny."}], "citations": [COHERE_CITATION]},
            "COMPLETE",
            COHERE_TEXT_USAGE,
            id="text_with_citation",
        ),
        pytest.param(
            (
                *_content_events(0, "thinking", ("The user", " asks.")),
                *_content_events(1, "text", ("Sunny.",)),
            ),
            {"content": [{"type": "thinking", "thinking": "The user asks."}, {"type": "text", "text": "Sunny."}]},
            "MAX_TOKENS",
            COHERE_TEXT_USAGE,
            id="thinking_then_text",
        ),
        pytest.param(
            (
                {"type": "tool-plan-delta", "delta": {"message": {"tool_plan": "I will look it up."}}},
                *_tool_call_events(0, PARIS_CALL),
                *_tool_call_events(1, ROME_CALL),
            ),
            {"tool_plan": "I will look it up.", "tool_calls": [PARIS_CALL, ROME_CALL]},
            "TOOL_CALL",
            COHERE_TOOL_USAGE,
            id="parallel_tool_calls",
        ),
    ],
)
@pytest.mark.parametrize("custom_llm_provider", ["cohere", None], ids=["cohere-route", "configured-endpoint"])
def test_streamed_cohere_chat_is_logged_like_the_same_reply_without_streaming(
    custom_llm_provider: str | None,
    events: tuple[Mapping[str, object], ...],
    message: Mapping[str, object],
    finish_reason: str,
    usage: Mapping[str, object],
) -> None:
    streamed, streamed_kwargs = _log_streamed_chat(
        _sse((COHERE_MESSAGE_START, *events, _message_end(finish_reason, usage))), custom_llm_provider
    )
    plain: Final = _log_plain_chat(message, finish_reason, usage)
    plain_response: Final = plain["standard_logging_response_object"]

    assert isinstance(streamed, ModelResponse)
    assert (streamed.usage.prompt_tokens, streamed.usage.completion_tokens) == (
        usage["tokens"]["input_tokens"],
        usage["tokens"]["output_tokens"],
    )
    assert streamed.usage == plain_response.usage
    assert streamed.choices == plain_response.choices
    assert streamed_kwargs["response_cost"] > 0
    assert streamed_kwargs["response_cost"] == plain["kwargs"]["response_cost"]
    assert streamed_kwargs["model"] == COHERE_CHAT_MODEL


@pytest.mark.parametrize("bytes_cut", [1, 60])
def test_cohere_chat_stream_cut_before_its_usage_keeps_the_plain_passthrough_row(bytes_cut: int) -> None:
    unfinished: Final = b"".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n".encode()
        for event in (
            COHERE_MESSAGE_START,
            *_content_events(0, "text", ("Sunny.",)),
            _message_end("COMPLETE", COHERE_TEXT_USAGE),
        )
    ).rstrip()[:-bytes_cut]

    logged, kwargs = _log_streamed_chat(unfinished)

    assert "Sunny." in StandardPassThroughResponseObject(**logged)["response"]
    assert "response_cost" not in kwargs


if __name__ == "__main__":
    pytest.main([__file__])
