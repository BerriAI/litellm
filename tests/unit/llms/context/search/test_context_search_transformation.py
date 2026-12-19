import json
from collections.abc import Iterator
from typing import Final

import pytest
import respx

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.context.search.transformation import ContextSearchConfig

CONTEXT_SEARCH_URL: Final = "https://api.context.dev/v1/search"


@pytest.fixture(autouse=True)
def context_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    monkeypatch.delenv("CONTEXT_API_KEY", raising=False)
    monkeypatch.delenv("CONTEXT_API_BASE", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_unified_params_and_normalizes_response(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(CONTEXT_SEARCH_URL).respond(
        json={
            "results": [
                {
                    "url": "https://docs.context.dev/search/web",
                    "title": "Search the web - Context.dev",
                    "description": "Find web pages and narrow them by domain, language, or date.",
                    "published_at": "2026-12-15T00:00:00Z",
                },
                {
                    "url": "https://stripe.com/docs/webhooks",
                    "title": "Webhooks",
                    "description": "Fallback description",
                    "highlights": ["Verify webhook signatures", "Retry failed deliveries"],
                },
            ],
            "next_cursor": None,
        }
    )

    response: Final = litellm.search(
        query=["webhook", "verification"],
        search_provider="context",
        api_key="ctxt-caller-key",
        max_results=5,
        search_domain_filter=["stripe.com"],
    )

    assert isinstance(response, SearchResponse)
    assert route.calls.last.request.headers["authorization"] == "Bearer ctxt-caller-key"
    assert json.loads(route.calls.last.request.content) == {
        "query": "webhook verification",
        "index": {"id": "web", "includeDomains": ["stripe.com"]},
        "limit": 5,
    }
    assert len(response.results) == 2
    assert response.results[0].title == "Search the web - Context.dev"
    assert response.results[0].url == "https://docs.context.dev/search/web"
    assert response.results[0].snippet == "Find web pages and narrow them by domain, language, or date."
    assert response.results[0].date == "2026-12-15T00:00:00Z"
    assert response.results[1].snippet == "Verify webhook signatures\nRetry failed deliveries"


def test_missing_api_key_raises_value_error() -> None:
    config = ContextSearchConfig()
    with pytest.raises(ValueError, match="CONTEXT_DEV_API_KEY"):
        config.validate_environment(headers={})


def test_country_rejected_unless_drop_params() -> None:
    config = ContextSearchConfig()
    with pytest.raises(BaseLLMException, match="country"):
        config.transform_search_request("test", {"country": "US"})

    body = config.transform_search_request("test", {"country": "US", "drop_params": True})
    assert "country" not in body
    assert body["query"] == "test"
