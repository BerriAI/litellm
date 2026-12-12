import json
from typing import Final

import httpx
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
    ("extra_args", "extra_body_fields"),
    [
        ({}, {}),
        # encoding_format sends the request through the OpenAI SDK, which rejects unknown keyword arguments.
        ({"encoding_format": "float"}, {"encoding_format": "float"}),
        (
            {"encoding_format": "float", "extra_body": {"metadata": {"team": "search"}}},
            {"encoding_format": "float", "metadata": {"team": "search"}},
        ),
    ],
    ids=["no-encoding-format", "encoding-format", "encoding-format-and-extra-body"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_mistral_embedding_sends_dimensions_as_output_dimension(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    extra_args: dict[str, object],
    extra_body_fields: dict[str, object],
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
        "output_dimension": 256,
        **extra_body_fields,
    }
