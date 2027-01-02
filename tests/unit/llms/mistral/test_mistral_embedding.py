import json
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm


def test_mistral_embedding_uses_mistral_embeddings_endpoint(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.mistral.ai/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "embd-migration",
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "mistral-embed",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
    )

    response: Final = litellm.embedding(
        model="mistral/mistral-embed",
        input=["hello"],
        api_key="test-mistral-key",
    )

    assert str(route.calls.last.request.url) == "https://api.mistral.ai/v1/embeddings"
    assert route.calls.last.request.headers["Authorization"] == "Bearer test-mistral-key"
    assert json.loads(route.calls.last.request.read()) == {"model": "mistral-embed", "input": ["hello"]}
    assert response.data[0]["embedding"] == [0.1, 0.2]
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (2, 2)


@pytest.mark.parametrize(
    ("extra_args", "expected_extra_fields"),
    [
        ({}, {"output_dimension": 256}),
        ({"encoding_format": "float"}, {"output_dimension": 256, "encoding_format": "float"}),
        (
            {"encoding_format": "float", "extra_body": {"output_dtype": "int8"}},
            {"output_dimension": 256, "encoding_format": "float", "output_dtype": "int8"},
        ),
        ({"extra_body": {"output_dimension": 512}}, {"output_dimension": 512}),
    ],
    ids=["dimensions-only", "with-encoding-format", "with-caller-extra-body", "caller-output-dimension-wins"],
)
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_mistral_embedding_sends_dimensions_as_output_dimension(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    extra_args: dict[str, object],
    expected_extra_fields: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.mistral.ai/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "embd-dimensions",
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "codestral-embed",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
    )
    request: Final = {
        "model": "mistral/codestral-embed",
        "input": ["hello"],
        "api_key": "test-mistral-key",
        "dimensions": 256,
        **extra_args,
    }

    if sync_mode:
        litellm.embedding(**request)
    else:
        await litellm.aembedding(**request)

    assert json.loads(route.calls.last.request.read()) == {
        "model": "codestral-embed",
        "input": ["hello"],
        **expected_extra_fields,
    }


@pytest.mark.parametrize("encoding_format", [{}, {"encoding_format": "float"}], ids=["raw-http", "openai-sdk"])
def test_mistral_embedding_keeps_dimensions_unsupported_for_models_without_output_dimension(
    respx_mock: respx.MockRouter, encoding_format: dict[str, object]
) -> None:
    route: Final = respx_mock.post("https://api.mistral.ai/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "embd-no-dimensions",
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "mistral-embed",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
    )
    request: Final = {
        "model": "mistral/mistral-embed",
        "input": ["hello"],
        "api_key": "test-mistral-key",
        "dimensions": 256,
        **encoding_format,
    }

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.embedding(**request)
    assert not route.called

    litellm.embedding(**request, drop_params=True)

    assert json.loads(route.calls.last.request.read()) == {
        "model": "mistral-embed",
        "input": ["hello"],
        **encoding_format,
    }


@pytest.mark.parametrize(
    ("supports_embedding_dimensions", "expected_params"),
    [(True, ["encoding_format", "dimensions"]), (False, ["encoding_format"])],
    ids=["flag-set", "flag-unset"],
)
def test_mistral_embedding_reads_dimensions_support_from_the_cost_map(
    monkeypatch: pytest.MonkeyPatch, supports_embedding_dimensions: bool, expected_params: list[str]
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "mistral/codestral-embed-not-in-cost-map",
        {
            "litellm_provider": "mistral",
            "mode": "embedding",
            "supports_embedding_dimensions": supports_embedding_dimensions,
        },
    )

    assert (
        litellm.get_supported_openai_params(
            model="codestral-embed-not-in-cost-map", custom_llm_provider="mistral", request_type="embeddings"
        )
        == expected_params
    )
