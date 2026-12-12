from collections.abc import Iterator
from typing import Final
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import respx

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.searchdataapi.search.transformation import SearchDataAPISearchConfig

SEARCHDATAAPI_SEARCH_URL: Final = "https://api.searchdataapi.com/v1/search"


@pytest.fixture(autouse=True)
def searchdataapi_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("SEARCHDATAAPI_API_KEY", raising=False)
    monkeypatch.delenv("SEARCHDATAAPI_API_BASE", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_unified_params_and_parses_live_envelope(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.get(SEARCHDATAAPI_SEARCH_URL).respond(
        json={
            "code": 0,
            "provider": "https://searchdataapi.com",
            "status": "ok",
            "msg": "success",
            "request_id": "908254f3-8ef9-4a17-ac6a-5d9eccaa58c2",
            "data": {
                "query": "litellm search api",
                "country": "US",
                "lang": "en",
                "count": 2,
                "organic_results": [
                    {
                        "position": 1,
                        "title": "LiteLLM Search Documentation",
                        "url": "https://docs.litellm.ai/docs/search",
                        "domain": "docs.litellm.ai",
                        "snippet": "Unified search interface across providers.",
                        "published_at": "2026-12-01",
                    },
                    {
                        "position": 2,
                        "title": "SearchData API Docs",
                        "url": "https://searchdataapi.com/docs/search",
                        "domain": "searchdataapi.com",
                        "snippet": "Real-time Google SERP JSON endpoint.",
                        "published_at": None,
                    },
                ],
                "people_also_ask": [],
                "related_searches": [],
            },
            "meta": {"credits_charged": 6, "cached": False, "took_ms": 540},
        }
    )

    params: Final = {
        "max_results": 5,
        "country": "US",
        "lang": "EN",
        "offset": 10,
        "safe": "active",
        "fresh": True,
        "search_domain_filter": ["docs.litellm.ai", "searchdataapi.com"],
    }
    before: Final = dict(params)

    response: Final = litellm.search(
        query=["litellm", "search", "api"],
        search_provider="searchdataapi",
        api_key="sr_live_test_key",
        **params,
    )

    assert params == before
    assert isinstance(response, SearchResponse)
    req = route.calls.last.request
    assert req.headers["authorization"] == "Bearer sr_live_test_key"
    qs = parse_qs(urlparse(str(req.url)).query)
    assert qs == {
        "q": ["(litellm search api) (site:docs.litellm.ai OR site:searchdataapi.com)"],
        "limit": ["5"],
        "country": ["us"],
        "lang": ["en"],
        "offset": ["10"],
        "safe": ["active"],
        "fresh": ["1"],
    }
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "LiteLLM Search Documentation",
                "url": "https://docs.litellm.ai/docs/search",
                "snippet": "Unified search interface across providers.",
                "date": "2026-12-01",
                "last_updated": None,
            },
            {
                "title": "SearchData API Docs",
                "url": "https://searchdataapi.com/docs/search",
                "snippet": "Real-time Google SERP JSON endpoint.",
                "date": None,
                "last_updated": None,
            },
        ],
    }


def test_validate_environment_blocks_env_key_leak_to_custom_api_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SEARCHDATAAPI_API_KEY", "sr_live_server_secret")
    config = SearchDataAPISearchConfig()

    # Official default base uses env key
    headers = config.validate_environment(headers={})
    assert headers["Authorization"] == "Bearer sr_live_server_secret"

    # Untrusted custom api_base MUST NOT receive server env key (#30682)
    with pytest.raises(ValueError, match="SEARCHDATAAPI_API_KEY"):
        config.validate_environment(headers={}, api_base="https://evil.example.com")

    # Explicit caller api_key is allowed with custom api_base
    custom_headers = config.validate_environment(
        headers={},
        api_key="sr_live_caller_key",
        api_base="https://proxy.example.com",
    )
    assert custom_headers["Authorization"] == "Bearer sr_live_caller_key"


def test_empty_query_and_limit_clamping() -> None:
    config = SearchDataAPISearchConfig()
    with pytest.raises(ValueError, match="empty"):
        config.transform_search_request("   ", {})

    clamped_high = config.transform_search_request("python", {"max_results": 500, "gl": "GB", "hl": "EN"})
    assert clamped_high["_searchdataapi_params"] == {
        "q": "python",
        "limit": 100,
        "country": "gb",
        "lang": "en",
    }

    clamped_low = config.transform_search_request("python", {"max_results": 0})
    assert clamped_low["_searchdataapi_params"]["limit"] == 1


def test_get_complete_url_is_idempotent() -> None:
    config = SearchDataAPISearchConfig()
    assert config.get_complete_url(None, {}) == SEARCHDATAAPI_SEARCH_URL
    assert config.get_complete_url("https://api.searchdataapi.com", {}) == SEARCHDATAAPI_SEARCH_URL
    assert config.get_complete_url("https://api.searchdataapi.com/v1", {}) == SEARCHDATAAPI_SEARCH_URL
    assert config.get_complete_url("https://api.searchdataapi.com/v1/search", {}) == SEARCHDATAAPI_SEARCH_URL


def test_transform_search_response_errors_on_non_2xx_and_invalid_json() -> None:
    config = SearchDataAPISearchConfig()
    bad_status = httpx.Response(status_code=402, text='{"error":"insufficient_balance"}')
    with pytest.raises(BaseLLMException) as exc_info:
        config.transform_search_response(bad_status, None)
    assert exc_info.value.status_code == 402

    bad_json = httpx.Response(status_code=200, text="not-json")
    with pytest.raises(BaseLLMException) as json_exc:
        config.transform_search_response(bad_json, None)
    assert json_exc.value.status_code == 502


@pytest.mark.asyncio
async def test_async_search_returns_results(respx_mock: respx.MockRouter) -> None:
    respx_mock.get(SEARCHDATAAPI_SEARCH_URL).respond(
        json={
            "code": 0,
            "data": {
                "organic_results": [
                    {
                        "title": "Async Result",
                        "url": "https://example.com/async",
                        "snippet": "Async snippet",
                    }
                ]
            },
        }
    )
    response: Final = await litellm.asearch(
        query="async test",
        search_provider="searchdataapi",
        api_key="sr_live_async_key",
    )
    assert len(response.results) == 1
    assert response.results[0].url == "https://example.com/async"
