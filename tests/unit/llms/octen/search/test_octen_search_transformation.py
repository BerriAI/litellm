import copy
import json
import re
from collections.abc import Iterator, Mapping
from typing import Final

import openai
import pytest
import respx

import litellm
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.octen.search.transformation import OctenSearchConfig

OCTEN_SEARCH_URL: Final = "https://api.octen.ai/search"
OCTEN_PREMIER_URL: Final = "https://api.octen.ai/search-premier"


@pytest.fixture(autouse=True)
def octen_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("OCTEN_API_KEY", raising=False)
    monkeypatch.delenv("OCTEN_API_BASE", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def _octen_body(*results: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "code": 0,
        "msg": "success",
        "request_id": "req-1",
        "data": {"query": "q", "results": list(results)},
        "meta": {"usage": {"num_search_queries": 1, "full_content_extra_count": 0}, "result_type": "standard"},
    }


def test_search_maps_unified_params_and_keeps_octen_fields(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OCTEN_SEARCH_URL).respond(
        json=_octen_body(
            {
                "title": "Release notes",
                "url": "https://example.com/notes",
                "highlight": "Version 2 adds search.",
                "full_content": "",
                "authors": "Example",
                "time_published": "2026-12-01T00:00:00Z",
                "time_last_crawled": "2026-12-07T15:14:19Z",
                "favicon": "https://example.com/favicon.ico",
            },
            {
                "title": "Changelog",
                "url": "https://example.com/changelog",
                "highlight": "",
                "full_content": "Full page text.",
                "authors": "",
                "time_published": "",
                "time_last_crawled": "",
                "favicon": "",
            },
        )
    )
    params: Final = {
        "max_results": 3,
        "search_domain_filter": ["example.com"],
        "max_tokens_per_page": 300,
        "exclude_domains": ["spam.example"],
        "time_range": "week",
        "language": ["en"],
        "full_content": {"enable": True, "max_tokens": 1000},
    }
    response: Final = litellm.search(
        query=["octen", "release notes"],
        search_provider="octen",
        api_key="caller-key",
        **params,
    )

    assert route.calls.last.request.headers["x-api-key"] == "caller-key"
    assert route.calls.last.request.headers["content-type"] == "application/json"
    assert json.loads(route.calls.last.request.content) == {
        "query": "octen release notes",
        "count": 3,
        "include_domains": ["example.com"],
        "highlight": {"enable": True, "max_tokens": 300},
        "exclude_domains": ["spam.example"],
        "time_range": "week",
        "language": ["en"],
        "full_content": {"enable": True, "max_tokens": 1000},
    }
    assert response.model_dump() == {
        "object": "search",
        "request_id": "req-1",
        "meta": {"usage": {"num_search_queries": 1, "full_content_extra_count": 0}, "result_type": "standard"},
        "results": [
            {
                "title": "Release notes",
                "url": "https://example.com/notes",
                "snippet": "Version 2 adds search.",
                "date": "2026-12-01T00:00:00Z",
                "last_updated": "2026-12-07T15:14:19Z",
                "authors": "Example",
                "favicon": "https://example.com/favicon.ico",
            },
            {
                "title": "Changelog",
                "url": "https://example.com/changelog",
                "snippet": "Full page text.",
                "date": None,
                "last_updated": None,
                "full_content": "Full page text.",
                "authors": "",
                "favicon": "",
            },
        ],
    }


def test_native_params_override_mapped_ones_and_the_api_key_stays_out_of_the_body() -> None:
    params: Final = {
        "max_results": 3,
        "count": 7,
        "search_domain_filter": ["unified.example"],
        "include_domains": ["native.example"],
        "api_key": "must-not-be-in-the-body",
        "drop_params": True,
    }
    before: Final = copy.deepcopy(params)

    assert OctenSearchConfig().transform_search_request("how much is the fish", params) == {
        "query": "how much is the fish",
        "count": 7,
        "include_domains": ["native.example"],
    }
    assert params == before


@pytest.mark.parametrize(
    ("highlight", "sent_highlight"),
    [
        ({"enable": True}, {"enable": True, "max_tokens": 300}),
        ({"max_tokens": 800}, {"enable": True, "max_tokens": 800}),
        ({"enable": False}, {"enable": False, "max_tokens": 300}),
        (True, True),
    ],
)
def test_native_highlight_keeps_the_page_ceiling_unless_it_sets_its_own(
    highlight: object, sent_highlight: object
) -> None:
    assert OctenSearchConfig().transform_search_request("q", {"max_tokens_per_page": 300, "highlight": highlight}) == {
        "query": "q",
        "highlight": sent_highlight,
    }


def test_a_bare_query_sends_only_the_query() -> None:
    assert OctenSearchConfig().transform_search_request("q", {}) == {"query": "q"}


def test_country_is_rejected_unless_drop_params_drops_it(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OCTEN_SEARCH_URL).respond(json=_octen_body())
    with pytest.raises(openai.BadRequestError, match="country"):
        litellm.search(query="q", search_provider="octen", api_key="key", country="DE")
    assert not route.called

    litellm.search(query="q", search_provider="octen", api_key="key", country="DE", drop_params=True)

    assert json.loads(route.calls.last.request.content) == {"query": "q"}


def test_premier_tier_posts_to_search_premier_without_the_tier(respx_mock: respx.MockRouter) -> None:
    # https://docs.octen.ai/api-reference/search-premier read 2026-12-09: same body and response as /search.
    search_route: Final = respx_mock.post(OCTEN_SEARCH_URL).respond(json=_octen_body())
    premier_route: Final = respx_mock.post(OCTEN_PREMIER_URL).respond(
        json=_octen_body({"title": "Artemis III", "url": "https://www.nasa.gov/a3", "highlight": "Crew named."})
    )

    response: Final = litellm.search(
        query="Artemis III crew", search_provider="octen", api_key="key", tier="premier", max_results=2
    )

    assert not search_route.called
    assert json.loads(premier_route.calls.last.request.content) == {"count": 2, "query": "Artemis III crew"}
    assert [(result.title, result.url, result.snippet) for result in response.results] == [
        ("Artemis III", "https://www.nasa.gov/a3", "Crew named.")
    ]


@pytest.mark.parametrize("tier", ["Premier", "fast", "", 1])
def test_unknown_tier_is_rejected_before_network(respx_mock: respx.MockRouter, tier: object) -> None:
    search_route: Final = respx_mock.post(OCTEN_SEARCH_URL).respond(json=_octen_body())
    premier_route: Final = respx_mock.post(OCTEN_PREMIER_URL).respond(json=_octen_body())

    with pytest.raises(openai.BadRequestError, match="tier"):
        litellm.search(query="q", search_provider="octen", api_key="key", tier=tier)

    assert not search_route.called
    assert not premier_route.called


@pytest.mark.parametrize(
    ("api_base", "tier", "expected"),
    [
        (None, "premier", OCTEN_PREMIER_URL),
        ("https://api.octen.ai/", "premier", OCTEN_PREMIER_URL),
        ("https://api.octen.ai/search", "premier", OCTEN_PREMIER_URL),
        ("https://api.octen.ai/search-premier/", "premier", OCTEN_PREMIER_URL),
        ("https://api.octen.ai/search-premier", None, OCTEN_SEARCH_URL),
        ("https://gateway.example/octen", "premier", "https://gateway.example/octen/search-premier"),
        ("http://search", "premier", "http://search/search-premier"),
        ("http://search", None, "http://search/search"),
        ("https://gateway.example/search?tenant=demo", "premier", "https://gateway.example/search-premier?tenant=demo"),
        ("https://gateway.example/search-premier?tenant=demo", None, "https://gateway.example/search?tenant=demo"),
        ("http://[::1]:8080/octen/", None, "http://[::1]:8080/octen/search"),
    ],
)
def test_tier_selects_the_route_on_any_base(api_base: str | None, tier: str | None, expected: str) -> None:
    assert OctenSearchConfig().get_complete_url(api_base, {"tier": tier}) == expected


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, OCTEN_SEARCH_URL),
        ("https://api.octen.ai", OCTEN_SEARCH_URL),
        ("https://api.octen.ai/", OCTEN_SEARCH_URL),
        ("https://api.octen.ai/search", OCTEN_SEARCH_URL),
        ("https://api.octen.ai/search/", OCTEN_SEARCH_URL),
        ("https://gateway.example/octen", "https://gateway.example/octen/search"),
    ],
)
def test_search_url_is_appended_once(api_base: str | None, expected: str) -> None:
    assert OctenSearchConfig().get_complete_url(api_base, {}) == expected


def test_environment_base_and_key_are_used_when_the_caller_omits_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OCTEN_API_KEY", "environment-key")
    monkeypatch.setenv("OCTEN_API_BASE", "https://octen.example")
    route: Final = respx_mock.post("https://octen.example/search").respond(json=_octen_body())

    response: Final = litellm.search(query="no matches", search_provider="octen")

    assert response.results == []
    assert route.calls.last.request.headers["x-api-key"] == "environment-key"


async def test_asearch_uses_an_explicit_key_at_a_custom_base(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://gateway.example/octen/search").respond(json=_octen_body())

    response: Final = await litellm.asearch(
        query="no matches",
        search_provider="octen",
        api_key="custom-key",
        api_base="https://gateway.example/octen/",
    )

    assert response.results == []
    assert route.calls.last.request.headers["x-api-key"] == "custom-key"


@pytest.mark.parametrize("api_base", [OctenSearchConfig.OCTEN_API_BASE, "https://api.octen.ai/search-premier"])
def test_environment_key_is_sent_to_the_default_host(monkeypatch: pytest.MonkeyPatch, api_base: str) -> None:
    monkeypatch.setenv("OCTEN_API_KEY", "server-key")
    assert OctenSearchConfig().validate_environment({}, api_base=api_base)["x-api-key"] == "server-key"


def test_environment_key_cannot_be_sent_to_a_caller_selected_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OCTEN_API_KEY", "server-key")
    with pytest.raises(ValueError, match="Refusing to send"):
        OctenSearchConfig().validate_environment({}, api_base="https://untrusted.example")


@pytest.mark.parametrize("api_base", ["https://api.octen.ai.evil.example", "https://evil.example/api.octen.ai"])
def test_search_does_not_send_the_environment_key_to_a_lookalike_host(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("OCTEN_API_KEY", "server-key")
    route: Final = respx_mock.route().respond(json=_octen_body())

    with pytest.raises(openai.APIConnectionError, match="Refusing to send"):
        litellm.search(query="q", search_provider="octen", api_base=api_base, tier="premier")

    assert not route.called


def test_explicit_key_wins_and_headers_are_not_mutated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OCTEN_API_KEY", "server-key")
    original: Final = {"X-Request-ID": "request-1"}

    result: Final = OctenSearchConfig().validate_environment(
        original, api_key="caller-key", api_base="https://custom.example"
    )

    assert result == {"X-Request-ID": "request-1", "x-api-key": "caller-key", "Content-Type": "application/json"}
    assert original == {"X-Request-ID": "request-1"}


def test_missing_key_fails_before_network() -> None:
    with pytest.raises(ValueError, match="OCTEN_API_KEY"):
        OctenSearchConfig().validate_environment({})


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        '{"data": {}}',
        '{"data": {"results": null}}',
        '{"data": {"results": ["nope"]}}',
        '{"data": {"results": [{"url": 7}]}}',
    ],
)
def test_malformed_response_is_not_reported_as_empty_success(respx_mock: respx.MockRouter, body: str) -> None:
    respx_mock.post(OCTEN_SEARCH_URL).respond(text=body)
    with pytest.raises(openai.APIError, match="invalid search response") as error:
        litellm.search(query="query", search_provider="octen", api_key="key")
    assert error.value.status_code == 502


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("{}", "returned no data, request_id None"),
        ('{"data": null, "request_id": "r1"}', "returned no data, request_id 'r1'"),
        ('{"code": 0, "msg": "success"}', "returned no data"),
        (
            '{"code": 1001, "msg": "quota exhausted", "data": {"results": []}, "request_id": "r2"}',
            "failed with code 1001, msg 'quota exhausted', request_id 'r2'",
        ),
    ],
)
def test_failed_envelope_is_a_502_that_names_the_reason(respx_mock: respx.MockRouter, body: str, reason: str) -> None:
    respx_mock.post(OCTEN_SEARCH_URL).respond(text=body)
    with pytest.raises(openai.APIError, match=re.escape(f"Octen search {reason}")) as error:
        litellm.search(query="query", search_provider="octen", api_key="key")
    assert error.value.status_code == 502


def test_response_with_no_results_is_empty(respx_mock: respx.MockRouter) -> None:
    # A live query with no matches on 2026-12-09 returned code 0 and data.results [].
    respx_mock.post(OCTEN_SEARCH_URL).respond(json=_octen_body())
    response: Final = litellm.search(query="query", search_provider="octen", api_key="key")
    assert response.results == []
    assert response.object == "search"


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (400, "Invalid params. Param count must be at most 100"),
        (401, "Invalid API Key."),
        (403, "Insufficient balance in account"),
        (429, "Exceeding the rate limit"),
    ],
)
def test_upstream_http_errors_keep_status_and_message(respx_mock: respx.MockRouter, status: int, message: str) -> None:
    respx_mock.post(OCTEN_SEARCH_URL).respond(
        status_code=status, json={"code": status, "msg": message, "request_id": "req-err"}
    )
    with pytest.raises(openai.APIError, match=message) as error:
        litellm.search(query="query", search_provider="octen", api_key="key")
    assert error.value.status_code == status


def test_result_metadata_cannot_replace_standard_result_fields(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OCTEN_SEARCH_URL).respond(
        json={
            "code": 0,
            "msg": "success",
            "data": {
                "results": [
                    {
                        "title": "Page",
                        "url": "https://example.com",
                        "highlight": "Passage",
                        "snippet": "upstream",
                        "date": "upstream",
                        "last_updated": "upstream",
                    }
                ]
            },
            "results": "upstream",
            "object": "upstream",
        }
    )

    response: Final = litellm.search(query="query", search_provider="octen", api_key="key")

    assert isinstance(response, SearchResponse)
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {"title": "Page", "url": "https://example.com", "snippet": "Passage", "date": None, "last_updated": None}
        ],
    }


@pytest.mark.parametrize("tool_parameter", ["model", "search_tool_name"])
async def test_router_resolves_named_octen_tool_and_forwards_its_configuration(
    respx_mock: respx.MockRouter, tool_parameter: str
) -> None:
    route: Final = respx_mock.post("https://octen.example/search").respond(
        json=_octen_body({"title": "Page", "url": "https://example.com", "highlight": "Grounding"})
    )
    router: Final = litellm.Router(
        model_list=[],
        search_tools=[
            {
                "search_tool_name": "octen-search",
                "litellm_params": {
                    "search_provider": "octen",
                    "api_key": "tool-key",
                    "api_base": "https://octen.example",
                    "time_range": "month",
                },
            }
        ],
        num_retries=0,
    )

    response: Final = await router.asearch(**{tool_parameter: "octen-search"}, query="ground this", max_results=2)

    assert isinstance(response, SearchResponse)
    assert response.results[0].snippet == "Grounding"
    assert route.calls.last.request.headers["x-api-key"] == "tool-key"
    assert json.loads(route.calls.last.request.content) == {"query": "ground this", "count": 2, "time_range": "month"}


async def test_router_tool_with_premier_tier_uses_search_premier(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OCTEN_PREMIER_URL).respond(json=_octen_body())
    router: Final = litellm.Router(
        model_list=[],
        search_tools=[
            {
                "search_tool_name": "octen-premier",
                "litellm_params": {"search_provider": "octen", "api_key": "tool-key", "tier": "premier"},
            }
        ],
        num_retries=0,
    )

    await router.asearch(search_tool_name="octen-premier", query="ground this")

    assert json.loads(route.calls.last.request.content) == {"query": "ground this"}
