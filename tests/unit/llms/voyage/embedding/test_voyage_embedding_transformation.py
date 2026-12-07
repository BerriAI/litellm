import datetime
import json
from typing import Final

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.voyage.embedding.transformation import VoyageEmbeddingConfig
from litellm.types.utils import EmbeddingResponse

EMBEDDING_ROW = {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}


def _transform(payload: object) -> EmbeddingResponse:
    logging_obj = Logging(
        model="voyage/voyage-3",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )
    return VoyageEmbeddingConfig().transform_embedding_response(
        model="voyage-3",
        raw_response=httpx.Response(200, json=payload),
        model_response=EmbeddingResponse(),
        logging_obj=logging_obj,
        api_key="sk-test",
        request_data={},
        optional_params={},
        litellm_params={},
    )


def _token_counts(response: EmbeddingResponse) -> tuple[int, int, int]:
    assert response.usage is not None
    return (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens)


def test_voyage_embedding_response_carries_provider_fields_and_usage():
    response = _transform(
        {
            "object": "list",
            "model": "voyage-3",
            "data": [EMBEDDING_ROW],
            "usage": {"prompt_tokens": 8, "total_tokens": 9},
        }
    )

    assert response.model == "voyage-3"
    assert response.object == "list"
    assert response.data == [EMBEDDING_ROW]
    assert _token_counts(response) == (9, 0, 9)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"data": [EMBEDDING_ROW]}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": 4}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": 6}}, (6, 0, 6)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": None}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": ""}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": []}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": "12"}}, (12, 0, 12)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": 12.0}}, (12, 0, 12)),
        (
            {"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": 3, "total_tokens": 5, "completion_tokens": 2}},
            (5, 0, 5),
        ),
    ],
)
def test_voyage_embedding_usage_tolerates_missing_null_and_loosely_typed_counts(payload, expected):
    response = _transform(payload)

    assert response.data == [EMBEDDING_ROW]
    assert _token_counts(response) == expected


@pytest.mark.parametrize("usage", [None, [], "tokens", 3])
def test_voyage_embedding_usage_that_is_not_an_object_is_rejected(usage):
    with pytest.raises(ValidationError):
        _transform({"data": [EMBEDDING_ROW], "usage": usage})


@pytest.mark.parametrize("usage", [{"total_tokens": "many"}, {"total_tokens": 1.5}, {"total_tokens": [1]}])
def test_voyage_embedding_token_count_that_is_not_an_integer_is_rejected(usage):
    with pytest.raises(ValidationError):
        _transform({"data": [EMBEDDING_ROW], "usage": usage})


@pytest.mark.parametrize(
    "api_base",
    [
        "https://gateway.example.com/voyage/v1",
        "https://gateway.example.com/voyage/v1/",
        "https://gateway.example.com/voyage/v1/embeddings/",
    ],
)
def test_get_complete_url_ignores_a_trailing_slash_on_api_base(api_base: str):
    assert (
        VoyageEmbeddingConfig().get_complete_url(
            api_base=api_base, api_key=None, model="voyage-3.5", optional_params={}, litellm_params={}
        )
        == "https://gateway.example.com/voyage/v1/embeddings"
    )


_VOYAGE_ROUTES: Final = (
    ("voyage/voyage-3", "https://api.voyageai.com/v1/embeddings"),
    ("voyage/voyage-context-3", "https://api.voyageai.com/v1/contextualizedembeddings"),
)


def _sent_body(respx_mock: respx.MockRouter, model: str, url: str, encoding_format: str) -> dict[str, object]:
    route: Final = respx_mock.post(url).respond(
        json={"object": "list", "data": [EMBEDDING_ROW], "model": "voyage-3", "usage": {"total_tokens": 1}}
    )
    litellm.embedding(model=model, input=["hi"], api_key="test-key", encoding_format=encoding_format)
    return json.loads(route.calls.last.request.content)


@pytest.mark.parametrize(("model", "url"), _VOYAGE_ROUTES)
def test_openai_float_encoding_format_is_not_sent_to_voyage(respx_mock: respx.MockRouter, model: str, url: str) -> None:
    # Voyage accepts only "base64" or an unset encoding_format, which returns floats
    # (docs.voyageai.com/reference/embeddings-api, 2026-12-07)
    assert "encoding_format" not in _sent_body(respx_mock, model, url, "float")


@pytest.mark.parametrize(("model", "url"), _VOYAGE_ROUTES)
def test_base64_encoding_format_is_sent_to_voyage(respx_mock: respx.MockRouter, model: str, url: str) -> None:
    assert _sent_body(respx_mock, model, url, "base64")["encoding_format"] == "base64"
