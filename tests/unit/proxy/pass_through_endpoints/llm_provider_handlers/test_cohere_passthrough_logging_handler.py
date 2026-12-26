import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.types.utils import CallTypes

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


if __name__ == "__main__":
    pytest.main([__file__])
