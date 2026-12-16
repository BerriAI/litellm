import datetime
import traceback
from typing import Final

import httpx
import pytest
from pydantic import ValidationError

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.voyage.embedding.transformation import VoyageEmbeddingConfig, VoyageError
from litellm.types.utils import EmbeddingResponse
from litellm.utils import get_optional_params_embeddings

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


@pytest.mark.parametrize("model", ["voyage-3.5", "voyage-context-3"])
@pytest.mark.parametrize(
    ("openai_params", "expected"),
    [
        ({"encoding_format": "float"}, {}),
        ({"encoding_format": "float", "dimensions": 512}, {"output_dimension": 512}),
        ({"encoding_format": "base64"}, {"encoding_format": "base64"}),
        ({}, {}),
    ],
)
def test_voyage_embedding_request_only_carries_encoding_formats_voyage_accepts(
    model: str, openai_params: dict[str, object], expected: dict[str, object]
):
    """
    Voyage rejects OpenAI's "float" and returns floats when encoding_format is left out.
    https://docs.voyageai.com/reference/embeddings-api (read 2026-12-07)
    """
    optional_params: Final = get_optional_params_embeddings(model=model, custom_llm_provider="voyage", **openai_params)

    assert optional_params == expected


_CANARY: Final = "CANARY-REPLY-TEXT"


def test_transform_embedding_response_keeps_an_unparseable_reply_out_of_the_error() -> None:
    truncated: Final = httpx.Response(
        200,
        content=f'{{"object": "list", "data": [{{"object": "embedding", "embedding": "{_CANARY}'.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="voyage/voyage-3.5",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )

    with pytest.raises(VoyageError) as exc_info:
        VoyageEmbeddingConfig().transform_embedding_response(
            model="voyage-3.5",
            raw_response=truncated,
            model_response=EmbeddingResponse(),
            logging_obj=logging_obj,
            api_key="<API_KEY>",
            request_data={},
            optional_params={},
            litellm_params={},
        )

    assert exc_info.value.status_code == 200
    assert "200 response could not be parsed" in str(exc_info.value)
    assert _CANARY not in str(exc_info.value)
    assert _CANARY not in "".join(traceback.format_exception(exc_info.value))
