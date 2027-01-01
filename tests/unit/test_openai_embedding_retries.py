from typing import Final

import httpx
import pytest
import respx

import litellm


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_openai_embedding_does_not_retry_with_explicit_zero(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "DEFAULT_MAX_RETRIES", 1)
    api_base: Final = "https://openai-embedding-retry.example/v1"
    route: Final = respx_mock.post(f"{api_base}/embeddings").mock(
        return_value=httpx.Response(
            429,
            headers={"retry-after-ms": "1"},
            json={"error": {"message": "rate limited", "type": "rate_limit_error"}},
        )
    )

    if asynchronous:
        with pytest.raises(litellm.RateLimitError):
            await litellm.aembedding(
                model="openai/text-embedding-3-small",
                input=["hello"],
                api_key="sk-test",
                api_base=api_base,
                max_retries=0,
            )
    else:
        with pytest.raises(litellm.RateLimitError):
            litellm.embedding(
                model="openai/text-embedding-3-small",
                input=["hello"],
                api_key="sk-test",
                api_base=api_base,
                max_retries=0,
            )

    assert route.call_count == 1
