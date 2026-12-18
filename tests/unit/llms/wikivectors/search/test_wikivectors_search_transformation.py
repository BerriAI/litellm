import json
from collections.abc import Iterator
from typing import Final

import openai
import pytest
import respx

import litellm
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.wikivectors.search.transformation import WikiVectorsSearchConfig

WIKIVECTORS_SEARCH_URL: Final = "https://wikivectors.com/v1/search"


@pytest.fixture(autouse=True)
def wikivectors_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("WIKIVECTORS_KEY", raising=False)
    monkeypatch.delenv("WIKIVECTORS_API_KEY", raising=False)
    monkeypatch.delenv("WIKIVECTORS_API_BASE", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_unified_params_and_preserves_wikivectors_fields(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(WIKIVECTORS_SEARCH_URL).respond(
        json={
            "request_id": "req_123",
            "mode": "hybrid",
            "index_synced_at": "2026-12-16T15:00:00Z",
            "results": [
                {
                    "passage_id": 25634047,
                    "page_id": 66151,
                    "title": "Northern Lights",
                    "section": "",
                    "text": "An aurora is a natural light display in Earth's sky.",
                    "url": "https://en.wikipedia.org/wiki/Northern_Lights",
                    "permalink": "https://en.wikipedia.org/w/index.php?title=Northern_Lights&oldid=1391368534",
                    "revision_id": 1391368534,
                    "license": "CC BY-SA 4.0",
                    "attribution": "Wikipedia contributors, CC BY-SA 4.0",
                    "score": 0.91,
                    "match": 0.94,
                    "exact_title_match": True,
                    "description": "Natural light display in the sky",
                    "wikidata_id": "Q40609",
                    "revised_at": "2026-12-16T14:00:00Z",
                    "text_changed_at": "2026-12-10T09:15:00Z",
                },
                {
                    "title": "Geomagnetic storm",
                    "text": "Temporary disturbance of the Earth's magnetosphere.",
                    "permalink": "https://en.wikipedia.org/w/index.php?title=Geomagnetic_storm&oldid=999",
                    "revised_at": "2026-12-15T12:00:00Z",
                    "flags": ["citation needed"],
                },
            ],
        }
    )
    params: Final = {
        "max_results": 3,
        "min_match": 0.65,
        "max_age_days": 30,
        "rerank": True,
        "one_per_page": True,
    }
    before: Final = params.copy()

    response: Final = litellm.search(
        query=["northern", "lights"],
        search_provider="wikivectors",
        api_key="wv_live_caller",
        **params,
    )

    assert params == before
    assert route.calls.last.request.headers["authorization"] == "Bearer wv_live_caller"
    assert route.calls.last.request.headers["content-type"] == "application/json"
    assert json.loads(route.calls.last.request.content) == {
        "query": "northern lights",
        "limit": 3,
        "min_match": 0.65,
        "max_age_days": 30,
        "rerank": True,
        "one_per_page": True,
    }
    assert response.model_dump() == {
        "object": "search",
        "request_id": "req_123",
        "mode": "hybrid",
        "index_synced_at": "2026-12-16T15:00:00Z",
        "results": [
            {
                "title": "Northern Lights",
                "url": "https://en.wikipedia.org/wiki/Northern_Lights",
                "snippet": "An aurora is a natural light display in Earth's sky.",
                "date": "2026-12-10T09:15:00Z",
                "last_updated": "2026-12-16T14:00:00Z",
                "passage_id": 25634047,
                "page_id": 66151,
                "section": "",
                "permalink": "https://en.wikipedia.org/w/index.php?title=Northern_Lights&oldid=1391368534",
                "revision_id": 1391368534,
                "license": "CC BY-SA 4.0",
                "attribution": "Wikipedia contributors, CC BY-SA 4.0",
                "score": 0.91,
                "match": 0.94,
                "exact_title_match": True,
                "description": "Natural light display in the sky",
                "wikidata_id": "Q40609",
            },
            {
                "title": "Geomagnetic storm",
                "url": "https://en.wikipedia.org/w/index.php?title=Geomagnetic_storm&oldid=999",
                "snippet": "Temporary disturbance of the Earth's magnetosphere.",
                "date": "2026-12-15T12:00:00Z",
                "last_updated": "2026-12-15T12:00:00Z",
                "permalink": "https://en.wikipedia.org/w/index.php?title=Geomagnetic_storm&oldid=999",
                "flags": ["citation needed"],
            },
        ],
    }


def test_native_limit_overrides_max_results_and_strips_control_params() -> None:
    params: Final = {
        "max_results": 3,
        "limit": 7,
        "api_key": "must-not-be-sent-in-body",
        "drop_params": True,
    }
    before: Final = params.copy()

    assert WikiVectorsSearchConfig().transform_search_request("Ada Lovelace", params) == {
        "query": "Ada Lovelace",
        "limit": 7,
    }
    assert params == before


@pytest.mark.parametrize("param_name", ["country", "search_domain_filter", "max_tokens_per_page"])
def test_unsupported_unified_params_rejected_unless_drop_params_enabled(
    respx_mock: respx.MockRouter, param_name: str
) -> None:
    route: Final = respx_mock.post(WIKIVECTORS_SEARCH_URL).respond(json={"results": []})
    extra: Final[dict[str, object]] = {
        param_name: ["en.wikipedia.org"] if param_name == "search_domain_filter" else ("US" if param_name == "country" else 512)
    }

    with pytest.raises(openai.BadRequestError, match=param_name):
        litellm.search(query="q", search_provider="wikivectors", api_key="wv_live_k", **extra)
    assert not route.called

    litellm.search(query="q", search_provider="wikivectors", api_key="wv_live_k", drop_params=True, **extra)
    assert json.loads(route.calls.last.request.content) == {"query": "q"}


def test_key_precedence_and_fallback_between_wikivectors_key_and_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WIKIVECTORS_API_KEY", "wv_live_fallback")
    fallback_headers: Final = WikiVectorsSearchConfig().validate_environment({})
    assert fallback_headers["Authorization"] == "Bearer wv_live_fallback"

    monkeypatch.setenv("WIKIVECTORS_KEY", "wv_live_primary")
    primary_headers: Final = WikiVectorsSearchConfig().validate_environment({})
    assert primary_headers["Authorization"] == "Bearer wv_live_primary"

    caller_headers: Final = WikiVectorsSearchConfig().validate_environment({}, api_key="wv_live_caller")
    assert caller_headers["Authorization"] == "Bearer wv_live_caller"


@pytest.mark.parametrize(
    ("raw_key", "expected_token"),
    [
        ('  "wv_live_quoted"  ', "wv_live_quoted"),
        ("'wv_live_single'", "wv_live_single"),
        ("Bearer wv_live_prefixed", "wv_live_prefixed"),
        ('  "bearer wv_live_mixed" ', "wv_live_mixed"),
    ],
)
def test_key_normalization_trims_quotes_and_optional_bearer_prefix(
    monkeypatch: pytest.MonkeyPatch, raw_key: str, expected_token: str
) -> None:
    monkeypatch.setenv("WIKIVECTORS_KEY", raw_key)
    headers: Final = WikiVectorsSearchConfig().validate_environment({})
    assert headers["Authorization"] == f"Bearer {expected_token}"


@pytest.mark.parametrize("raw_key", [None, "", "   ", '""', "Bearer   "])
def test_missing_or_blank_key_fails_before_network(
    monkeypatch: pytest.MonkeyPatch, raw_key: str | None
) -> None:
    if raw_key is not None:
        monkeypatch.setenv("WIKIVECTORS_KEY", raw_key)
    with pytest.raises(ValueError, match="WIKIVECTORS_KEY"):
        WikiVectorsSearchConfig().validate_environment({})


def test_environment_key_cannot_be_sent_to_untrusted_caller_api_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WIKIVECTORS_KEY", "wv_live_secret")
    with pytest.raises(ValueError, match="Refusing to send"):
        WikiVectorsSearchConfig().validate_environment({}, api_base="https://untrusted.example")


def test_explicit_key_works_with_custom_base_and_headers_not_mutated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WIKIVECTORS_KEY", "wv_live_server")
    original: Final = {"X-Request-ID": "req-1"}
    result: Final = WikiVectorsSearchConfig().validate_environment(
        original, api_key="wv_live_caller", api_base="https://custom.example"
    )
    assert result == {
        "X-Request-ID": "req-1",
        "Authorization": "Bearer wv_live_caller",
        "Content-Type": "application/json",
    }
    assert original == {"X-Request-ID": "req-1"}


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, WIKIVECTORS_SEARCH_URL),
        ("https://wikivectors.com", WIKIVECTORS_SEARCH_URL),
        ("https://wikivectors.com/", WIKIVECTORS_SEARCH_URL),
        ("https://wikivectors.com/v1", WIKIVECTORS_SEARCH_URL),
        ("https://wikivectors.com/v1/", WIKIVECTORS_SEARCH_URL),
        ("https://wikivectors.com/v1/search", WIKIVECTORS_SEARCH_URL),
        ("https://wikivectors.com/v1/search/", WIKIVECTORS_SEARCH_URL),
        ("https://gateway.example/wv", "https://gateway.example/wv/v1/search"),
        ("https://gateway.example/wv/", "https://gateway.example/wv/v1/search"),
    ],
)
def test_search_url_is_appended_once(api_base: str | None, expected: str) -> None:
    assert WikiVectorsSearchConfig().get_complete_url(api_base, {}) == expected


async def test_asearch_uses_env_api_base_and_fallback_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKIVECTORS_API_KEY", "wv_live_env_fallback")
    monkeypatch.setenv("WIKIVECTORS_API_BASE", "https://wv.example")
    route: Final = respx_mock.post("https://wv.example/v1/search").respond(
        json={"results": [], "mode": "keyword", "note": "query looks non-English"}
    )

    response: Final = await litellm.asearch(query="bonjour", search_provider="wikivectors")

    assert route.calls.last.request.headers["authorization"] == "Bearer wv_live_env_fallback"
    assert response.model_dump() == {
        "object": "search",
        "mode": "keyword",
        "note": "query looks non-English",
        "results": [],
    }


@pytest.mark.parametrize(
    "body",
    ["not json", '{"results": null}', '{"results": ["nope"]}', '{"results": [{"title": 7}]}'],
)
def test_malformed_response_raises_502(respx_mock: respx.MockRouter, body: str) -> None:
    respx_mock.post(WIKIVECTORS_SEARCH_URL).respond(text=body)
    with pytest.raises(openai.APIError, match="invalid search response") as error:
        litellm.search(query="query", search_provider="wikivectors", api_key="wv_live_k")
    assert error.value.status_code == 502


@pytest.mark.parametrize("status", [401, 402, 429])
def test_upstream_http_errors_keep_status(respx_mock: respx.MockRouter, status: int) -> None:
    respx_mock.post(WIKIVECTORS_SEARCH_URL).respond(
        status_code=status,
        json={"error": {"code": "rate_limited", "message": "upstream failure"}},
    )
    with pytest.raises(openai.APIError, match="upstream failure") as error:
        litellm.search(query="query", search_provider="wikivectors", api_key="wv_live_k")
    assert error.value.status_code == status


def test_result_metadata_cannot_replace_standard_result_fields(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(WIKIVECTORS_SEARCH_URL).respond(
        json={
            "results": [
                {
                    "title": "Ada Lovelace",
                    "url": "https://en.wikipedia.org/wiki/Ada_Lovelace",
                    "text": "English mathematician.",
                    "revised_at": "2026-12-16T01:00:00Z",
                    "snippet": "upstream",
                    "date": "upstream",
                    "last_updated": "upstream",
                }
            ],
            "object": "upstream",
        }
    )

    response: Final = litellm.search(query="Ada Lovelace", search_provider="wikivectors", api_key="wv_live_k")

    assert isinstance(response, SearchResponse)
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "Ada Lovelace",
                "url": "https://en.wikipedia.org/wiki/Ada_Lovelace",
                "snippet": "English mathematician.",
                "date": "2026-12-16T01:00:00Z",
                "last_updated": "2026-12-16T01:00:00Z",
            }
        ],
    }


@pytest.mark.parametrize("tool_parameter", ["model", "search_tool_name"])
async def test_router_resolves_named_wikivectors_tool_and_forwards_its_configuration(
    respx_mock: respx.MockRouter, tool_parameter: str
) -> None:
    route: Final = respx_mock.post("https://wv.example/v1/search").respond(
        json={"results": [{"title": "Ada Lovelace", "permalink": "https://en.wikipedia.org/w/index.php?title=Ada_Lovelace&oldid=1", "text": "English mathematician."}]}
    )
    router: Final = litellm.Router(
        model_list=[],
        search_tools=[
            {
                "search_tool_name": "wikivectors-search",
                "litellm_params": {
                    "search_provider": "wikivectors",
                    "api_key": "wv_live_tool",
                    "api_base": "https://wv.example",
                    "one_per_page": True,
                },
            }
        ],
        num_retries=0,
    )

    response: Final = await router.asearch(**{tool_parameter: "wikivectors-search"}, query="Ada Lovelace", max_results=2)

    assert isinstance(response, SearchResponse)
    assert response.results[0].snippet == "English mathematician."
    assert route.calls.last.request.headers["authorization"] == "Bearer wv_live_tool"
    assert json.loads(route.calls.last.request.content) == {
        "query": "Ada Lovelace",
        "limit": 2,
        "one_per_page": True,
    }
