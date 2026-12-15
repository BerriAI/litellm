import json
import traceback
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.webiq.search.transformation import WebIQSearchConfig


@pytest.fixture(autouse=True)
def webiq_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("WEBIQ_API_KEY", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_request_and_preserves_sources(respx_mock: respx.MockRouter) -> None:
    endpoint: Final = f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web"
    route: Final = respx_mock.post(endpoint).respond(
        json={
            "webResults": [
                {
                    "title": "A source",
                    "url": "https://example.com/article",
                    "content": "Relevant passage",
                    "lastUpdatedAt": "2026-01-02T00:00:00Z",
                    "crawledAt": "2026-01-03T00:00:00Z",
                    "language": "en",
                    "contentTier": "standard",
                    "instrumentationSuffix": "source-1",
                }
            ],
            "traceId": "trace-1",
            "querySignals": {"freshness": True},
        }
    )

    response: Final = litellm.search(
        query="RAG research",
        search_provider="webiq",
        api_key="test-key",
        max_results=3,
        country="gb",
        search_domain_filter=["example.com", "example.org", "-excluded.example"],
        language="en",
    )

    assert json.loads(route.calls.last.request.content) == {
        "query": "(RAG research) (site:example.com OR site:example.org) -site:excluded.example",
        "maxResults": 3,
        "region": "GB",
        "contentFormat": "passage",
        "maxLength": 5000,
        "language": "en",
    }
    assert route.calls.last.request.headers["x-apikey"] == "test-key"
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "A source",
                "url": "https://example.com/article",
                "snippet": "Relevant passage",
                "date": "2026-01-02T00:00:00Z",
                "last_updated": "2026-01-02T00:00:00Z",
                "crawledAt": "2026-01-03T00:00:00Z",
                "language": "en",
                "contentTier": "standard",
                "instrumentationSuffix": "source-1",
            }
        ],
        "traceId": "trace-1",
        "querySignals": {"freshness": True},
    }


@pytest.mark.parametrize("api_base", [None, "https://api.microsoft.ai/v3", "https://api.microsoft.ai/v3/search/web"])
async def test_asearch_uses_environment_credentials_at_default_endpoint(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, api_base: str | None
) -> None:
    monkeypatch.setenv("WEBIQ_API_KEY", "environment-key")
    route: Final = respx_mock.post(f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web").respond(json={"webResults": []})

    response: Final = await litellm.asearch(query="no matches", search_provider="webiq", api_base=api_base)

    assert response.model_dump() == {"object": "search", "results": []}
    assert route.calls.last.request.headers["x-apikey"] == "environment-key"
    assert json.loads(route.calls.last.request.content) == {
        "query": "no matches",
        "contentFormat": "passage",
        "maxLength": 5000,
    }


async def test_asearch_uses_explicit_credentials_at_custom_endpoint(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://webiq.example/v3/search/web").respond(json={"webResults": []})

    response: Final = await litellm.asearch(
        query="no matches", search_provider="webiq", api_key="custom-key", api_base="https://webiq.example/v3/"
    )

    assert response.model_dump() == {"object": "search", "results": []}
    assert route.calls.last.request.headers["x-apikey"] == "custom-key"
    assert json.loads(route.calls.last.request.content) == {
        "query": "no matches",
        "contentFormat": "passage",
        "maxLength": 5000,
    }


@pytest.mark.parametrize("updated", [None, "", "2026-02-01T00:00:00Z"])
def test_optional_updated_date_never_uses_crawl_time(respx_mock: respx.MockRouter, updated: str | None) -> None:
    respx_mock.post(f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web").respond(
        json={
            "webResults": [
                {
                    "title": "Title",
                    "url": "https://example.com",
                    "content": "Passage",
                    "lastUpdatedAt": updated,
                    "crawledAt": "2026-03-01T00:00:00Z",
                }
            ]
        }
    )
    response: Final = litellm.search(query="query", search_provider="webiq", api_key="key")
    assert (response.results[0].date, response.results[0].last_updated) == (updated or None, updated or None)


def test_missing_optional_dates_and_result_order(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web").respond(
        json={
            "webResults": [
                {"title": title, "url": f"https://example.com/{title}", "content": title}
                for title in ("first", "second")
            ]
        }
    )
    response: Final = litellm.search(query="query", search_provider="webiq", api_key="key")
    assert [(r.title, r.snippet, r.date, r.last_updated) for r in response.results] == [
        ("first", "first", None, None),
        ("second", "second", None, None),
    ]


@pytest.mark.parametrize("body", ["not json", "{}", '{"webResults": null}', '{"webResults": [{}]}'])
def test_malformed_response_is_not_reported_as_empty_success(respx_mock: respx.MockRouter, body: str) -> None:
    respx_mock.post(f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web").respond(text=body)
    with pytest.raises(openai.APIError, match="invalid search response") as error:
        litellm.search(query="query", search_provider="webiq", api_key="key")
    assert error.value.status_code == 502


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_upstream_http_errors_keep_status(respx_mock: respx.MockRouter, status: int) -> None:
    respx_mock.post(f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web").respond(
        status_code=status, json={"error": {"message": "upstream failure"}}, headers={"Retry-After": "2"}
    )
    with pytest.raises(openai.APIError, match="upstream failure") as error:
        litellm.search(query="query", search_provider="webiq", api_key="key")
    assert error.value.status_code == status


def test_native_options_override_mapped_defaults_without_mutating_input() -> None:
    params: Final = {
        "max_results": 3,
        "maxResults": 7,
        "country": "us",
        "region": "JP",
        "maxLength": 2000,
        "max_tokens_per_page": 100,
        "contentFormat": "markdown",
        "safeSearch": "strict",
    }
    before: Final = params.copy()
    assert WebIQSearchConfig().transform_search_request(["first", "second"], params) == {
        "query": "first second",
        "maxResults": 7,
        "region": "JP",
        "maxLength": 2000,
        "contentFormat": "markdown",
        "safeSearch": "strict",
    }
    assert params == before


@pytest.mark.parametrize(
    "domains, expected",
    [
        ([], "query"),
        ([""], "query"),
        (["-"], "query"),
        (["-example.com"], "(query) -site:example.com"),
        (["example.com"], "(query) (site:example.com)"),
    ],
)
def test_domain_filter_queries(domains: list[str], expected: str) -> None:
    assert WebIQSearchConfig().transform_search_request("query", {"search_domain_filter": domains}) == {
        "query": expected,
        "contentFormat": "passage",
        "maxLength": 5000,
    }


@pytest.mark.parametrize("suffix", ["", "/", "/search/web", "/search/web/"])
def test_endpoint_is_appended_once(suffix: str) -> None:
    assert WebIQSearchConfig().get_complete_url(f"https://webiq.example/v3{suffix}", {}) == (
        "https://webiq.example/v3/search/web"
    )


def test_environment_key_cannot_be_sent_to_caller_selected_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEBIQ_API_KEY", "server-key")
    with pytest.raises(ValueError, match="Refusing to send"):
        WebIQSearchConfig().validate_environment({}, api_base="https://untrusted.example/v3")


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("api_key", [None, "caller-key"])
async def test_http_endpoint_rejected_before_sending_credentials(
    monkeypatch: pytest.MonkeyPatch, use_async: bool, api_key: str | None
) -> None:
    monkeypatch.setenv("WEBIQ_API_KEY", "server-key")
    with respx.mock(assert_all_called=False) as transport:
        transport.post("http://api.microsoft.ai/v3/search/web").respond(json={"webResults": []})
        if use_async:
            with pytest.raises(openai.APIError, match="HTTPS"):
                await litellm.asearch(
                    query="query", search_provider="webiq", api_base="http://api.microsoft.ai/v3", api_key=api_key
                )
        else:
            with pytest.raises(openai.APIError, match="HTTPS"):
                litellm.search(
                    query="query", search_provider="webiq", api_base="http://api.microsoft.ai/v3", api_key=api_key
                )
        assert len(transport.calls) == 0


def test_explicit_key_wins_and_headers_are_not_mutated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEBIQ_API_KEY", "server-key")
    config: Final = WebIQSearchConfig()
    original: Final = {"X-Request-ID": "request-1"}
    result: Final = config.validate_environment(original, api_key="caller-key", api_base="https://custom.example/v3")
    assert result == {"X-Request-ID": "request-1", "x-apikey": "caller-key", "Content-Type": "application/json"}
    assert original == {"X-Request-ID": "request-1"}
    assert config.validate_environment(result, api_key="caller-key") == result


def test_missing_key_fails_before_network() -> None:
    with pytest.raises(ValueError, match="WEBIQ_API_KEY"):
        WebIQSearchConfig().validate_environment({})


@pytest.mark.parametrize(
    "result_metadata, response_metadata",
    [
        ({"snippet": "upstream", "date": "upstream", "last_updated": "upstream"}, {}),
        ({}, {"results": "upstream", "object": "upstream"}),
    ],
)
def test_metadata_cannot_replace_standard_search_fields(
    respx_mock: respx.MockRouter, result_metadata: dict[str, str], response_metadata: dict[str, str]
) -> None:
    respx_mock.post(f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web").respond(
        json={
            "webResults": [
                {
                    "title": "Title",
                    "url": "https://example.com",
                    "content": "Passage",
                    "lastUpdatedAt": "2026-01-02T00:00:00Z",
                    "language": "en",
                    **result_metadata,
                }
            ],
            "traceId": "trace-1",
            **response_metadata,
        }
    )

    response: Final = litellm.search(query="query", search_provider="webiq", api_key="key")

    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "Title",
                "url": "https://example.com",
                "snippet": "Passage",
                "date": "2026-01-02T00:00:00Z",
                "last_updated": "2026-01-02T00:00:00Z",
                "language": "en",
            }
        ],
        "traceId": "trace-1",
    }


@pytest.mark.parametrize("tool_parameter", ["model", "search_tool_name"])
async def test_router_resolves_named_webiq_tool_and_forwards_its_configuration(
    respx_mock: respx.MockRouter, tool_parameter: str
) -> None:
    route: Final = respx_mock.post("https://webiq.example/v3/search/web").respond(
        json={"webResults": [{"title": "Source", "url": "https://example.com", "content": "Grounding"}]}
    )
    router: Final = litellm.Router(
        model_list=[],
        search_tools=[
            {
                "search_tool_name": "webiq-search",
                "litellm_params": {
                    "search_provider": "webiq",
                    "api_key": "tool-key",
                    "api_base": "https://webiq.example/v3",
                    "maxLength": 1500,
                },
            }
        ],
        num_retries=0,
    )

    response: Final = await router.asearch(**{tool_parameter: "webiq-search"}, query="ground this", max_results=2)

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
    assert route.calls.last.request.headers["x-apikey"] == "tool-key"
    assert json.loads(route.calls.last.request.content) == {
        "query": "ground this",
        "contentFormat": "passage",
        "maxLength": 1500,
        "maxResults": 2,
    }


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"


@pytest.mark.parametrize(
    "body",
    [
        f'{{"webResults": [{{"title": "{_REPLY_TEXT}',
        json.dumps({"webResults": [{"title": "first", "url": "https://example.com", "content": [_REPLY_TEXT]}]}),
    ],
    ids=["truncated-json", "fails-validation"],
)
def test_invalid_search_reply_stays_out_of_the_error(body: str) -> None:
    raw_response: Final = httpx.Response(
        200,
        content=body.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", f"{WebIQSearchConfig.DEFAULT_API_BASE}/search/web"),
    )
    logging_obj: Final = Logging(
        model="webiq",
        messages=[],
        stream=False,
        call_type="search",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="webiq-search-transform",
        function_id="webiq-search-transform",
    )

    with pytest.raises(BaseLLMException, match="invalid search response: ValidationError") as raised:
        WebIQSearchConfig().transform_search_response(raw_response, logging_obj)

    assert raised.value.status_code == 502
    assert _REPLY_TEXT not in str(raised.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))
