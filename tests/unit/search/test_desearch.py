import json
from collections.abc import Iterator
from typing import Final

import pytest
import respx

import litellm

_SEARCH_URL: Final = "https://api.desearch.ai/search"


@pytest.fixture
def httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


# Desearch's count contract (2026-12-03): https://www.desearch.ai/docs/api-reference/post-search
@pytest.mark.parametrize(("limit", "count"), [(None, 10), (1, 10), (10, 10), (11, 15), (15, 15), (16, 20), (20, 20)])
def test_search_fetches_the_smallest_batch_and_preserves_rank(
    respx_mock: respx.MockRouter, limit: int | None, count: int
) -> None:
    route: Final = respx_mock.post(_SEARCH_URL).respond(
        json={
            "cost_usd": 0.005,
            "results": [{"title": f"Page {index}", "url": f"https://example.com/{index}"} for index in range(count)],
        },
    )
    response: Final = litellm.search(
        query="example pages", search_provider="desearch", api_key="example-test-key", max_results=limit
    )

    assert json.loads(route.calls.last.request.content) == {"query": "example pages", "count": count}
    assert response.object == "search"
    assert [result.title for result in response.results] == [f"Page {index}" for index in range(limit or 10)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_async_search_normalizes_results_and_uses_reported_cost(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DESEARCH_API_KEY", "example-test-key")
    cost: Final = 0.013
    route: Final = respx_mock.post(_SEARCH_URL).respond(
        json={
            "cost_usd": cost,
            "results": [
                {
                    "title": "Example",
                    "url": "https://example.com/source",
                    "published_date": "2026-06-01",
                    "highlights": ["First passage.", "Second passage."],
                },
                {"title": "Other", "url": "https://example.com/other", "highlights": None},
            ],
        }
    )

    response: Final = await litellm.asearch(
        query=["example", "web search"],
        search_provider="desearch",
        search_domain_filter=["example.com", "-shop.example.com"],
    )

    request: Final = route.calls.last.request
    assert request.headers["Authorization"] == "example-test-key"
    assert json.loads(request.content) == {
        "query": "example web search",
        "count": 10,
        "include_domains": ["example.com"],
        "exclude_domains": ["shop.example.com"],
    }
    assert [result.model_dump() for result in response.results] == [
        {
            "title": "Example",
            "url": "https://example.com/source",
            "snippet": "First passage. Second passage.",
            "date": "2026-06-01",
            "last_updated": None,
        },
        {
            "title": "Other",
            "url": "https://example.com/other",
            "snippet": "",
            "date": None,
            "last_updated": None,
        },
    ]
    assert response.hidden_params["response_cost"] == pytest.approx(cost)


def test_search_upstream_auth_error_omits_credentials_even_if_echoed(respx_mock: respx.MockRouter) -> None:
    canary: Final = "example-invalid-key"
    respx_mock.post(_SEARCH_URL).respond(401, json={"detail": f"Rejected {canary}"})

    with pytest.raises(litellm.AuthenticationError) as exc:
        litellm.search(query="example", search_provider="desearch", api_key=canary)

    assert exc.value.status_code == 401
    assert canary not in str(exc.value)
    assert canary not in exc.value.response.text
