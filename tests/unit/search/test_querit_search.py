import json
from collections.abc import Iterator
from typing import Final

import openai
import pytest
import respx

import litellm

_ENDPOINT: Final = "https://api.querit.ai/v1/search"


@pytest.fixture(autouse=True)
def httpx_search_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_country_and_domains_and_keeps_querit_metadata(respx_mock: respx.MockRouter) -> None:
    search_id: Final = 2**53 + 1
    published: Final = "2026-01-02T00:00:00Z"
    url: Final = "https://example.org/source"
    route: Final = respx_mock.post(_ENDPOINT).respond(
        json={
            "error_code": 200,
            "search_id": search_id,
            "cost": {"currency": "USD", "total": 0},
            "results": {
                "result": [
                    {"url": url, "page_age": published, "sentence": ["Body text"], "highlights": ["A highlight"]},
                    {"title": "Record without a URL"},
                ]
            },
        }
    )

    response: Final = litellm.search(
        query="orchard records",
        search_provider="querit",
        api_key="test credential",
        max_results=2,
        country="gb",
        search_domain_filter=["example.org", "-excluded.example"],
        max_tokens_per_page=120,
        needContent=True,
        contentMaxChars=None,
        highlights={"query": "orchards"},
        filters={"timeRange": {"date": "d7"}},
    )

    assert json.loads(route.calls.last.request.content) == {
        "query": "orchard records",
        "count": 2,
        "filters": {
            "sites": {"include": ["example.org"], "exclude": ["excluded.example"]},
            "geo": {"countries": {"include": ["united kingdom"]}},
            "timeRange": {"date": "d7"},
        },
        "needContent": True,
        "contentMaxChars": None,
        "highlights": {"query": "orchards"},
    }
    assert route.calls.last.request.headers["authorization"] == "Bearer test credential"
    assert response.model_dump() == {
        "object": "search",
        "search_id": str(search_id),
        "cost": {"currency": "USD", "total": 0.0},
        "results": [
            {
                "title": url,
                "url": url,
                "snippet": "",
                "date": published,
                "last_updated": published,
                "page_age": published,
                "sentence": ["Body text"],
                "highlights": ["A highlight"],
            }
        ],
    }


async def test_asearch_passes_only_the_query_when_defaults_are_unset(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUERIT_API_KEY", "configured credential")
    route: Final = respx_mock.post(_ENDPOINT).respond(json={"error_code": 200, "results": {"result": []}})

    response: Final = await litellm.asearch(query="orchards", search_provider="querit")

    assert route.calls.last.request.headers["authorization"] == "Bearer configured credential"
    assert json.loads(route.calls.last.request.content) == {"query": "orchards"}
    assert response.model_dump() == {"object": "search", "results": []}


def test_search_accepts_an_empty_querit_results_object(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_ENDPOINT).respond(
        json={"error_code": 200, "results": {}, "took": "25ms", "cost": {"currency": "USD", "total": 0}}
    )

    response: Final = litellm.search(query="orchards", search_provider="querit", api_key="test credential")

    assert response.model_dump() == {
        "object": "search",
        "results": [],
        "took": "25ms",
        "cost": {"currency": "USD", "total": 0.0},
    }


@pytest.mark.parametrize(("http_status", "error_code"), [(200, 403), (503, 429)])
def test_search_uses_querit_application_error_code(
    respx_mock: respx.MockRouter, http_status: int, error_code: int
) -> None:
    search_id: Final = 2**53 + 3
    respx_mock.post(_ENDPOINT).respond(
        status_code=http_status,
        json={"error_code": error_code, "search_id": search_id, "error_msg": "Provider error"},
        headers={"Retry-After": "2"},
    )

    with pytest.raises(openai.APIError, match=f"search_id: {search_id}") as error:
        litellm.search(query="orchards", search_provider="querit", api_key="test credential")
    assert error.value.status_code == error_code


def test_environment_key_is_limited_to_the_provider_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUERIT_API_KEY", "configured credential")

    with pytest.raises(openai.APIError, match="Refusing to send QUERIT_API_KEY"):
        litellm.search(query="orchards", search_provider="querit", api_base="https://proxy.example")
