import json
from collections.abc import Iterator
from typing import Final

import openai
import pytest
import respx

import litellm
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.epochal.search.transformation import EpochalSearchConfig

SEARCH_URL: Final = f"{EpochalSearchConfig.DEFAULT_API_BASE}/v1/search"


@pytest.fixture(autouse=True)
def epochal_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("EPOCHAL_API_KEY", raising=False)
    monkeypatch.delenv("EPOCHAL_API_BASE", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_request_and_preserves_sources(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(SEARCH_URL).respond(
        json={
            "request_id": "request-1",
            "results": [
                {
                    "title": "A source",
                    "url": "https://example.com/article",
                    "snippet": "Relevant passage",
                    "text": "Full page text",
                    "published_at": "2026-01-02T00:00:00Z",
                    "domain": "example.com",
                    "language": "en",
                }
            ],
        }
    )

    response: Final = litellm.search(
        query="RAG research",
        search_provider="epochal",
        api_key="test-key",
        max_results=3,
        country="gb",
        search_domain_filter=["example.com", "example.org", "-excluded.example"],
        max_tokens_per_page=512,
        languages=["en"],
        include_text=True,
    )

    assert json.loads(route.calls.last.request.content) == {
        "query": "RAG research",
        "num_results": 3,
        "location": "GB",
        "domains": ["example.com", "example.org"],
        "exclude_domains": ["excluded.example"],
        "languages": ["en"],
        "include_text": True,
    }
    assert route.calls.last.request.headers["x-api-key"] == "test-key"
    assert "authorization" not in route.calls.last.request.headers
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "A source",
                "url": "https://example.com/article",
                "snippet": "Relevant passage",
                "date": "2026-01-02T00:00:00Z",
                "last_updated": None,
                "text": "Full page text",
                "domain": "example.com",
                "language": "en",
            }
        ],
        "request_id": "request-1",
    }


@pytest.mark.parametrize("api_base", [None, "https://api.epochal.com", "https://api.epochal.com/v1/search"])
async def test_asearch_uses_environment_credentials_at_default_endpoint(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, api_base: str | None
) -> None:
    monkeypatch.setenv("EPOCHAL_API_KEY", "environment-key")
    route: Final = respx_mock.post(SEARCH_URL).respond(json={"request_id": "request-1", "results": []})

    response: Final = await litellm.asearch(query="no matches", search_provider="epochal", api_base=api_base)

    assert response.model_dump() == {"object": "search", "results": [], "request_id": "request-1"}
    assert route.calls.last.request.headers["x-api-key"] == "environment-key"
    assert json.loads(route.calls.last.request.content) == {"query": "no matches"}


async def test_asearch_uses_explicit_credentials_at_custom_endpoint(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://epochal.example/v1/search").respond(json={"results": []})

    response: Final = await litellm.asearch(
        query="no matches", search_provider="epochal", api_key="custom-key", api_base="https://epochal.example/"
    )

    assert response.model_dump() == {"object": "search", "results": []}
    assert route.calls.last.request.headers["x-api-key"] == "custom-key"
    assert json.loads(route.calls.last.request.content) == {"query": "no matches"}


@pytest.mark.parametrize("use_async", [False, True])
async def test_environment_base_url_receives_the_environment_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    monkeypatch.setenv("EPOCHAL_API_KEY", "environment-key")
    monkeypatch.setenv("EPOCHAL_API_BASE", "https://epochal.internal.example")
    route: Final = respx_mock.post("https://epochal.internal.example/v1/search").respond(json={"results": []})

    response: Final = (
        await litellm.asearch(query="query", search_provider="epochal")
        if use_async
        else litellm.search(query="query", search_provider="epochal")
    )

    assert response.model_dump() == {"object": "search", "results": []}
    assert route.calls.last.request.headers["x-api-key"] == "environment-key"


@pytest.mark.parametrize("published", [None, "", "2026-02-01T00:00:00Z"])
def test_optional_published_date_is_the_only_date_reported(respx_mock: respx.MockRouter, published: str | None) -> None:
    respx_mock.post(SEARCH_URL).respond(
        json={
            "results": [
                {"title": "Title", "url": "https://example.com", "snippet": "Passage", "published_at": published}
            ]
        }
    )
    response: Final = litellm.search(query="query", search_provider="epochal", api_key="key")
    assert (response.results[0].date, response.results[0].last_updated) == (published or None, None)


def test_missing_optional_dates_and_result_order(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(SEARCH_URL).respond(
        json={
            "results": [
                {"title": title, "url": f"https://example.com/{title}", "snippet": title}
                for title in ("first", "second")
            ]
        }
    )
    response: Final = litellm.search(query="query", search_provider="epochal", api_key="key")
    assert [(r.title, r.url, r.snippet, r.date, r.last_updated) for r in response.results] == [
        ("first", "https://example.com/first", "first", None, None),
        ("second", "https://example.com/second", "second", None, None),
    ]


@pytest.mark.parametrize("body", ["not json", "{}", '{"results": null}', '{"results": [{}]}'])
def test_malformed_response_is_not_reported_as_empty_success(respx_mock: respx.MockRouter, body: str) -> None:
    respx_mock.post(SEARCH_URL).respond(text=body)
    with pytest.raises(openai.APIError, match="invalid search response") as error:
        litellm.search(query="query", search_provider="epochal", api_key="key")
    assert error.value.status_code == 502


@pytest.mark.parametrize("status", [400, 401, 429, 503])
def test_upstream_http_errors_keep_status(respx_mock: respx.MockRouter, status: int) -> None:
    respx_mock.post(SEARCH_URL).respond(
        status_code=status,
        json={"error": {"type": "upstream_error", "message": "upstream failure"}},
        headers={"Retry-After": "2"},
    )
    with pytest.raises(openai.APIError, match="upstream failure") as error:
        litellm.search(query="query", search_provider="epochal", api_key="key")
    assert error.value.status_code == status


def test_native_options_override_mapped_defaults_without_mutating_input() -> None:
    params: Final = {
        "max_results": 3,
        "num_results": 7,
        "country": "us",
        "location": {"latitude": 35.68, "longitude": 139.69, "country": "JP"},
        "search_domain_filter": ["mapped.example", "-mapped-out.example"],
        "domains": ["native.example"],
        "max_tokens_per_page": 100,
        "published_after": "2026-01-01T00:00:00Z",
        "published_before": "2026-02-01T00:00:00Z",
        "categories": ["news"],
    }
    before: Final = params.copy()
    assert EpochalSearchConfig().transform_search_request(["first", "second"], params) == {
        "query": "first second",
        "num_results": 7,
        "location": {"latitude": 35.68, "longitude": 139.69, "country": "JP"},
        "domains": ["native.example"],
        "exclude_domains": ["mapped-out.example"],
        "published_after": "2026-01-01T00:00:00Z",
        "published_before": "2026-02-01T00:00:00Z",
        "categories": ["news"],
    }
    assert params == before


@pytest.mark.parametrize(
    "domains, expected",
    [
        ([], {}),
        ([""], {}),
        (["-"], {}),
        (["-example.com"], {"exclude_domains": ["example.com"]}),
        (["example.com"], {"domains": ["example.com"]}),
    ],
)
def test_domain_filter_splits_included_and_excluded_domains(domains: list[str], expected: dict[str, list[str]]) -> None:
    assert EpochalSearchConfig().transform_search_request("query", {"search_domain_filter": domains}) == {
        "query": "query",
        **expected,
    }


@pytest.mark.parametrize("suffix", ["", "/", "/v1/search", "/v1/search/"])
def test_endpoint_is_appended_once(suffix: str) -> None:
    assert EpochalSearchConfig().get_complete_url(f"https://epochal.example{suffix}", {}) == (
        "https://epochal.example/v1/search"
    )


def test_environment_key_cannot_be_sent_to_caller_selected_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPOCHAL_API_KEY", "server-key")
    with pytest.raises(ValueError, match="Refusing to send"):
        EpochalSearchConfig().validate_environment({}, api_base="https://untrusted.example")


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("api_key", [None, "caller-key"])
async def test_http_endpoint_rejected_before_sending_credentials(
    monkeypatch: pytest.MonkeyPatch, use_async: bool, api_key: str | None
) -> None:
    monkeypatch.setenv("EPOCHAL_API_KEY", "server-key")
    with respx.mock(assert_all_called=False) as transport:
        transport.post("http://api.epochal.com/v1/search").respond(json={"results": []})
        if use_async:
            with pytest.raises(openai.APIError, match="HTTPS"):
                await litellm.asearch(
                    query="query", search_provider="epochal", api_base="http://api.epochal.com", api_key=api_key
                )
        else:
            with pytest.raises(openai.APIError, match="HTTPS"):
                litellm.search(
                    query="query", search_provider="epochal", api_base="http://api.epochal.com", api_key=api_key
                )
        assert len(transport.calls) == 0


def test_http_environment_base_url_rejected_before_sending_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPOCHAL_API_KEY", "server-key")
    monkeypatch.setenv("EPOCHAL_API_BASE", "http://epochal.internal.example")
    with respx.mock(assert_all_called=False) as transport:
        transport.post("http://epochal.internal.example/v1/search").respond(json={"results": []})
        with pytest.raises(openai.APIError, match="HTTPS"):
            litellm.search(query="query", search_provider="epochal")
        assert len(transport.calls) == 0
    with pytest.raises(ValueError, match="HTTPS"):
        EpochalSearchConfig().validate_environment({})


def test_explicit_key_wins_and_headers_are_not_mutated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPOCHAL_API_KEY", "server-key")
    config: Final = EpochalSearchConfig()
    original: Final = {"X-Request-ID": "request-1"}
    result: Final = config.validate_environment(original, api_key="caller-key", api_base="https://custom.example")
    assert result == {"X-Request-ID": "request-1", "x-api-key": "caller-key", "Content-Type": "application/json"}
    assert original == {"X-Request-ID": "request-1"}
    assert config.validate_environment(result, api_key="caller-key") == result


def test_missing_key_fails_before_network() -> None:
    with pytest.raises(ValueError, match="EPOCHAL_API_KEY"):
        EpochalSearchConfig().validate_environment({})


@pytest.mark.parametrize(
    "result_metadata, response_metadata",
    [
        ({"date": "upstream", "last_updated": "upstream"}, {}),
        ({}, {"object": "upstream"}),
    ],
)
def test_metadata_cannot_replace_standard_search_fields(
    respx_mock: respx.MockRouter, result_metadata: dict[str, str], response_metadata: dict[str, str]
) -> None:
    respx_mock.post(SEARCH_URL).respond(
        json={
            "results": [
                {
                    "title": "Title",
                    "url": "https://example.com",
                    "snippet": "Passage",
                    "published_at": "2026-01-02T00:00:00Z",
                    "language": "en",
                    **result_metadata,
                }
            ],
            "request_id": "request-1",
            **response_metadata,
        }
    )

    response: Final = litellm.search(query="query", search_provider="epochal", api_key="key")

    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "Title",
                "url": "https://example.com",
                "snippet": "Passage",
                "date": "2026-01-02T00:00:00Z",
                "last_updated": None,
                "language": "en",
            }
        ],
        "request_id": "request-1",
    }


@pytest.mark.parametrize("tool_parameter", ["model", "search_tool_name"])
async def test_router_resolves_named_epochal_tool_and_forwards_its_configuration(
    respx_mock: respx.MockRouter, tool_parameter: str
) -> None:
    route: Final = respx_mock.post("https://epochal.example/v1/search").respond(
        json={"results": [{"title": "Source", "url": "https://example.com", "snippet": "Grounding"}]}
    )
    router: Final = litellm.Router(
        model_list=[],
        search_tools=[
            {
                "search_tool_name": "epochal-search",
                "litellm_params": {
                    "search_provider": "epochal",
                    "api_key": "tool-key",
                    "api_base": "https://epochal.example",
                    "include_text": True,
                },
            }
        ],
        num_retries=0,
    )

    response: Final = await router.asearch(**{tool_parameter: "epochal-search"}, query="ground this", max_results=2)

    assert isinstance(response, SearchResponse)
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "Source",
                "url": "https://example.com",
                "snippet": "Grounding",
                "date": None,
                "last_updated": None,
            }
        ],
    }
    assert route.calls.last.request.headers["x-api-key"] == "tool-key"
    assert json.loads(route.calls.last.request.content) == {
        "query": "ground this",
        "include_text": True,
        "num_results": 2,
    }
