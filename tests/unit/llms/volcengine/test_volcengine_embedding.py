"""Tests for Volcengine embedding."""

import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.volcengine.embedding.transformation import VolcEngineEmbeddingConfig


@respx.mock
def test_volcengine_embedding_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("https://ark.cn-beijing.volces.com/api/v3/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "model": "doubao-embedding-text-240715",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                    {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
        )
    )

    response: Final = litellm.embedding(
        model="volcengine/doubao-embedding-text-240715",
        input=["first", "second"],
        api_key="test-key",
        encoding_format="float",
        user="user-1",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "doubao-embedding-text-240715",
        "input": ["first", "second"],
        "encoding_format": "float",
        "user": "user-1",
    }
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]
    assert response.usage.prompt_tokens == 7


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize(
    "api_base",
    [
        "https://gateway.example.com/ark",
        "https://gateway.example.com/ark/",
        "https://gateway.example.com/ark/api/v3",
        "https://gateway.example.com/ark/api/v3/",
    ],
)
def test_get_complete_url_ignores_a_trailing_slash_on_api_base(api_base: str) -> None:
    assert (
        VolcEngineEmbeddingConfig().get_complete_url(
            api_base=api_base, api_key=None, model="doubao-embedding", optional_params={}, litellm_params={}
        )
        == "https://gateway.example.com/ark/api/v3/embeddings"
    )
