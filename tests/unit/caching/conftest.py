from typing import Final

import httpx
import pytest
import respx

import litellm
from tests.unit.caching.openai_embedding_double import FAKE_OPENAI_BASE_URL, EmbeddingCallMetadata


@pytest.fixture
def openai_embedding_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, fake_provider_credentials: None
) -> EmbeddingCallMetadata:
    monkeypatch.setenv("OPENAI_BASE_URL", FAKE_OPENAI_BASE_URL)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    capture: Final = EmbeddingCallMetadata()
    monkeypatch.setattr(litellm, "input_callback", [capture])
    respx_mock.post(f"{FAKE_OPENAI_BASE_URL}/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 8, "total_tokens": 8},
            },
        )
    )
    return capture
