import json
from collections.abc import Iterator
from typing import Final

import openai
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.llms.gainflow.search.transformation import GainflowSearchConfig

GAINFLOW_SEARCH_URL: Final = "https://api.gainflow.ai/v1/search"


@pytest.fixture(autouse=True)
def gainflow_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("GAINFLOW_API_KEY", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_unified_params_and_keeps_gainflow_fields(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(GAINFLOW_SEARCH_URL).respond(
        json={
            "data": {
                "query": "gainflow pricing",
                "results": [
                    {
                        "position": 1,
                        "title": "Pricing",
                        "url": "https://gainflow.ai/pricing",
                        "snippet": "Search costs 2 credits.",
                        "published_at": "2026-12-01",
                        "domain": "gainflow.ai",
                        "scrape": {"markdown": "# Pricing"},
                    },
                    {"position": 2, "title": "Docs", "url": "https://docs.gainflow.ai", "snippet": "Docs"},
                ],
            },
            "meta": {"request_id": "req-1", "credits_used": 2, "cached": False},
        }
    )
    params: Final = {
        "max_results": 3,
        "search_domain_filter": ["gainflow.ai"],
        "country": "de",
        "max_tokens_per_page": 512,
        "freshness": "month",
        "category": "news",
        "exclude_domains": ["spam.test"],
    }
    before: Final = params.copy()

    response: Final = litellm.search(
        query=["gainflow", "pricing"],
        search_provider="gainflow",
        api_key="caller-key",
        **params,
    )

    assert params == before
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-key"
    assert route.calls.last.request.headers["content-type"] == "application/json"
    assert json.loads(route.calls.last.request.content) == {
        "query": "gainflow pricing",
        "limit": 3,
        "include_domains": ["gainflow.ai"],
        "country": "DE",
        "max_snippet_chars": 2048,
        "freshness": "month",
        "category": "news",
        "exclude_domains": ["spam.test"],
    }
    assert response.model_dump() == {
        "object": "search",
        "request_id": "req-1",
        "results": [
            {
                "title": "Pricing",
                "url": "https://gainflow.ai/pricing",
                "snippet": "Search costs 2 credits.",
                "date": "2026-12-01",
                "last_updated": None,
                "position": 1,
                "domain": "gainflow.ai",
                "scrape": {"markdown": "# Pricing"},
            },
            {
                "title": "Docs",
                "url": "https://docs.gainflow.ai",
                "snippet": "Docs",
                "date": None,
                "last_updated": None,
                "position": 2,
            },
        ],
    }


def test_litellm_only_params_are_not_sent_and_a_native_param_overrides_a_mapped_one() -> None:
    params: Final = {
        "max_results": 5,
        "limit": 9,
        "api_key": "must-not-be-in-the-body",
        "drop_params": True,
    }
    before: Final = params.copy()

    assert GainflowSearchConfig().transform_search_request("how much is the fish", params) == {
        "query": "how much is the fish",
        "limit": 9,
    }
    assert params == before


@pytest.mark.parametrize(
    ("max_tokens_per_page", "max_snippet_chars"),
    [(10, 100), (512, 2048), ("512", 2048), (100_000, 4000)],
)
def test_max_tokens_per_page_becomes_a_snippet_ceiling_within_gainflows_range(
    max_tokens_per_page: object, max_snippet_chars: int
) -> None:
    assert GainflowSearchConfig().transform_search_request("q", {"max_tokens_per_page": max_tokens_per_page}) == {
        "query": "q",
        "max_snippet_chars": max_snippet_chars,
    }


def test_max_tokens_per_page_that_is_not_a_number_is_rejected(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(GAINFLOW_SEARCH_URL)
    with pytest.raises(openai.BadRequestError, match="max_tokens_per_page must be an integer"):
        litellm.search(query="q", search_provider="gainflow", api_key="key", max_tokens_per_page="many")
    assert not route.called


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, GAINFLOW_SEARCH_URL),
        ("https://api.gainflow.ai/", GAINFLOW_SEARCH_URL),
        ("https://api.gainflow.ai/v1", GAINFLOW_SEARCH_URL),
        ("https://api.gainflow.ai/v1/search", GAINFLOW_SEARCH_URL),
        ("https://gateway.test/gainflow/", "https://gateway.test/gainflow/v1/search"),
    ],
)
def test_search_url_is_appended_once(api_base: str | None, expected: str) -> None:
    assert GainflowSearchConfig().get_complete_url(api_base, {}) == expected


def test_environment_key_is_used_when_the_caller_omits_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GAINFLOW_API_KEY", "environment-key")
    route: Final = respx_mock.post(GAINFLOW_SEARCH_URL).respond(json={"data": {"results": []}})

    response: Final = litellm.search(query="no matches", search_provider="gainflow")

    assert response.model_dump() == {"object": "search", "results": []}
    assert route.calls.last.request.headers["authorization"] == "Bearer environment-key"
    assert json.loads(route.calls.last.request.content) == {"query": "no matches"}


async def test_asearch_uses_an_explicit_key_at_a_custom_base(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://gateway.test/gainflow/v1/search").respond(
        json={"data": {"results": []}, "meta": {"request_id": "req-2"}}
    )

    response: Final = await litellm.asearch(
        query="no matches",
        search_provider="gainflow",
        api_key="custom-key",
        api_base="https://gateway.test/gainflow/",
    )

    assert response.model_dump() == {"object": "search", "results": [], "request_id": "req-2"}
    assert route.calls.last.request.headers["authorization"] == "Bearer custom-key"


def test_environment_key_cannot_be_sent_to_a_caller_selected_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAINFLOW_API_KEY", "server-key")
    with pytest.raises(ValueError, match="Refusing to send"):
        GainflowSearchConfig().validate_environment({}, api_base="https://untrusted.test")


def test_explicit_key_wins_and_headers_are_not_mutated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAINFLOW_API_KEY", "server-key")
    original: Final = {"X-Request-ID": "request-1"}

    result: Final = GainflowSearchConfig().validate_environment(
        original, api_key="caller-key", api_base="https://custom.test"
    )

    assert result == {
        "X-Request-ID": "request-1",
        "Authorization": "Bearer caller-key",
        "Content-Type": "application/json",
    }
    assert original == {"X-Request-ID": "request-1"}


def test_missing_key_fails_before_network(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(GAINFLOW_SEARCH_URL)
    with pytest.raises(litellm.APIConnectionError, match="GAINFLOW_API_KEY"):
        litellm.search(query="query", search_provider="gainflow")
    assert not route.called


@pytest.mark.parametrize("body", ["not json", '{"data": null}', '{"data": {"results": ["nope"]}}', "{}"])
def test_malformed_response_is_not_reported_as_empty_success(respx_mock: respx.MockRouter, body: str) -> None:
    respx_mock.post(GAINFLOW_SEARCH_URL).respond(text=body)
    with pytest.raises(openai.APIError, match="invalid search response") as error:
        litellm.search(query="query", search_provider="gainflow", api_key="key")
    assert error.value.status_code == 502


def test_result_without_optional_fields_is_kept(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(GAINFLOW_SEARCH_URL).respond(
        json={"data": {"results": [{"title": "T", "url": "https://gainflow.ai", "snippet": "S"}]}}
    )
    response: Final = litellm.search(query="query", search_provider="gainflow", api_key="key")
    assert response.model_dump() == {
        "object": "search",
        "results": [{"title": "T", "url": "https://gainflow.ai", "snippet": "S", "date": None, "last_updated": None}],
    }


@pytest.mark.parametrize("status", [401, 402, 429, 502])
def test_upstream_http_errors_keep_status(respx_mock: respx.MockRouter, status: int) -> None:
    respx_mock.post(GAINFLOW_SEARCH_URL).respond(
        status_code=status,
        json={"title": "Upstream", "status": status, "detail": "upstream failure", "code": "UPSTREAM"},
    )
    with pytest.raises(openai.APIError, match="upstream failure") as error:
        litellm.search(query="query", search_provider="gainflow", api_key="key")
    assert error.value.status_code == status


def test_result_fields_from_gainflow_cannot_replace_standard_result_fields(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(GAINFLOW_SEARCH_URL).respond(
        json={
            "data": {
                "results": [
                    {
                        "title": "Title",
                        "url": "https://gainflow.ai",
                        "snippet": "Snippet",
                        "published_at": "2026-12-01",
                        "date": "upstream",
                        "last_updated": "upstream",
                    }
                ]
            }
        }
    )
    result: Final = litellm.search(query="query", search_provider="gainflow", api_key="key").results[0]
    assert (result.snippet, result.date, result.last_updated) == ("Snippet", "2026-12-01", None)


def test_search_reports_the_catalog_query_cost(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", GetModelCostMap.load_local_model_cost_map())
    respx_mock.post(GAINFLOW_SEARCH_URL).respond(json={"data": {"results": []}})

    response: Final = litellm.search(query="query", search_provider="gainflow", api_key="key")

    assert response.hidden_params["response_cost"] == pytest.approx(
        litellm.model_cost["gainflow/search"]["input_cost_per_query"]
    )
    assert response.hidden_params["response_cost"] > 0
