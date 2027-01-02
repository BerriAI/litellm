import json
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm


@respx.mock
def test_nebius_embedding_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("https://api.tokenfactory.nebius.com/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "model": "BAAI/bge-en-icl",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                    {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
        )
    )

    response: Final = litellm.embedding(
        model="nebius/BAAI/bge-en-icl", input=["first", "second"], api_key="test-key"
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "BAAI/bge-en-icl",
        "input": ["first", "second"],
    }
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]
    assert response.usage.prompt_tokens == 7
