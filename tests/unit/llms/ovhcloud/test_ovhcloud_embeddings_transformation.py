import datetime
from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.ovhcloud.embedding.transformation import OVHCloudEmbeddingConfig
from litellm.types.utils import EmbeddingResponse

model = "ovhcloud/BGE-M3"


EMBEDDING_ROW = {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}


def _transform(payload: object) -> EmbeddingResponse:
    logging_obj = Logging(
        model="ovhcloud/BGE-M3",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )
    return OVHCloudEmbeddingConfig().transform_embedding_response(
        model="BGE-M3",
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


def test_ovhcloud_embedding_response_carries_provider_fields_and_usage():
    response = _transform(
        {
            "object": "list",
            "model": "BGE-M3",
            "data": [EMBEDDING_ROW],
            "usage": {"prompt_tokens": 8, "total_tokens": 9},
        }
    )

    assert response.model == "BGE-M3"
    assert response.object == "list"
    assert response.data == [EMBEDDING_ROW]
    assert _token_counts(response) == (8, 0, 9)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"data": [EMBEDDING_ROW]}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": 4}}, (4, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": 6}}, (0, 0, 6)),
        ({"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": None, "total_tokens": None}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": "", "total_tokens": []}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": "12", "total_tokens": 12.0}}, (12, 0, 12)),
        (
            {"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": 3, "total_tokens": 5, "completion_tokens": 2}},
            (3, 0, 5),
        ),
    ],
)
def test_ovhcloud_embedding_usage_tolerates_missing_null_and_loosely_typed_counts(payload, expected):
    response = _transform(payload)

    assert response.data == [EMBEDDING_ROW]
    assert _token_counts(response) == expected


@pytest.mark.parametrize("usage", [None, [], "tokens", 3])
def test_ovhcloud_embedding_usage_that_is_not_an_object_is_rejected(usage):
    with pytest.raises(ValidationError):
        _transform({"data": [EMBEDDING_ROW], "usage": usage})


@pytest.mark.parametrize("usage", [{"prompt_tokens": "many"}, {"total_tokens": 1.5}, {"prompt_tokens": [1]}])
def test_ovhcloud_embedding_token_count_that_is_not_an_integer_is_rejected(usage):
    with pytest.raises(ValidationError):
        _transform({"data": [EMBEDDING_ROW], "usage": usage})


def _mock_embeddings_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "ovhcloud-embedding",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )
    )


def _sent_body(route: respx.Route) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_json(route.calls.last.request.content)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("dimensions", [256, 0])
def test_ovhcloud_embedding_sends_dimensions_unchanged_to_a_model_that_supports_them(
    respx_mock: respx.MockRouter, dimensions: int
) -> None:
    route: Final = _mock_embeddings_route(respx_mock)

    response: Final = litellm.embedding(
        model="ovhcloud/Qwen3-Embedding-8B", input=["hi"], api_key="test-key", dimensions=dimensions
    )

    assert _sent_body(route) == {"model": "Qwen3-Embedding-8B", "input": ["hi"], "dimensions": dimensions}
    assert isinstance(response, EmbeddingResponse)


@pytest.mark.usefixtures("local_model_cost_map")
def test_ovhcloud_embedding_rejects_or_drops_dimensions_for_a_fixed_size_model(respx_mock: respx.MockRouter) -> None:
    route: Final = _mock_embeddings_route(respx_mock)

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.embedding(model="ovhcloud/bge-m3", input=["hi"], api_key="test-key", dimensions=256)
    assert not route.called

    litellm.embedding(model="ovhcloud/bge-m3", input=["hi"], api_key="test-key", dimensions=256, drop_params=True)

    assert _sent_body(route) == {"model": "bge-m3", "input": ["hi"]}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ["Qwen3-Embedding-8B", "bge-m3"])
def test_ovhcloud_embedding_omits_dimensions_of_none(respx_mock: respx.MockRouter, model: str) -> None:
    route: Final = _mock_embeddings_route(respx_mock)

    litellm.embedding(model=f"ovhcloud/{model}", input=["hi"], api_key="test-key", dimensions=None)

    assert _sent_body(route) == {"model": model, "input": ["hi"]}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(("flag", "expected"), [(True, ["dimensions"]), (False, [])], ids=["flag-set", "flag-unset"])
def test_ovhcloud_embedding_reads_dimensions_support_from_the_cost_map(
    monkeypatch: pytest.MonkeyPatch, flag: bool, expected: list[str]
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "ovhcloud/embedding-not-in-cost-map",
        {"litellm_provider": "ovhcloud", "mode": "embedding", "supports_embedding_dimensions": flag},
    )

    assert OVHCloudEmbeddingConfig().get_supported_openai_params("embedding-not-in-cost-map") == expected
