from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult
from litellm.llms.serpwiz.search.transformation import SerpWizSearchConfig
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

_PAYLOAD = {
    "search_term": "litellm",
    "knowledge_panel": {"name": "LiteLLM", "description": {"text": "AI gateway"}},
    "ads": [{"title": "Ad", "url": "https://ads.example.com"}],
    "results": [
        {
            "position": 1,
            "rank": 1,
            "url": "https://example.com/litellm",
            "title": "LiteLLM",
            "description": "Call every LLM API",
            "date": "Jan 15, 2025",
            "sitelinks": [{"title": "Docs", "url": "https://example.com/docs"}],
        },
        {"position": 2, "rank": 2, "url": "https://example.com/docs", "title": "Docs", "description": "Docs"},
        {"position": 3, "rank": 3, "url": "https://example.com/blog", "title": "Blog", "description": "Blog"},
    ],
    "related_keywords": {"keywords": [{"position": 1, "keyword": "litellm proxy"}]},
    "next_page": 2,
}


def _search_get_mock() -> MagicMock:
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = _PAYLOAD
    return response


@pytest.mark.asyncio
async def test_serpwiz_search_sends_get_with_query_params_and_api_key_header(monkeypatch):
    monkeypatch.setenv("SERPWIZ_API_KEY", "test-api-key")
    monkeypatch.delenv("SERPWIZ_API_BASE", raising=False)

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.get",
        new_callable=AsyncMock,
        return_value=_search_get_mock(),
    ) as mock_get:
        response = await litellm.asearch(
            query="litellm",
            search_provider="serpwiz",
            max_results=2,
            country="US",
            search_domain_filter=["example.com", "example.org"],
            hl="en",
            page=2,
        )

    url = urlsplit(mock_get.call_args.kwargs["url"])
    assert f"{url.scheme}://{url.netloc}{url.path}" == "https://api.serpwiz.com/v1/google/search"
    assert parse_qs(url.query) == {
        "q": ["(litellm) (site:example.com OR site:example.org)"],
        "gl": ["us"],
        "hl": ["en"],
        "page": ["2"],
    }
    assert mock_get.call_args.kwargs["headers"]["X-API-Key"] == "test-api-key"
    assert response.results == [
        SearchResult(
            title="LiteLLM", url="https://example.com/litellm", snippet="Call every LLM API", date="Jan 15, 2025"
        ),
        SearchResult(title="Docs", url="https://example.com/docs", snippet="Docs"),
    ]


def test_serpwiz_missing_api_key_is_rejected(monkeypatch):
    monkeypatch.delenv("SERPWIZ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="SERPWIZ_API_KEY"):
        SerpWizSearchConfig().validate_environment(headers={})


def test_serpwiz_custom_api_base_keeps_search_route():
    config = SerpWizSearchConfig()
    data = config.transform_search_request(query=["a", "b"], optional_params={})

    url = config.get_complete_url(api_base="https://proxy.example.com/", optional_params={}, data=data)

    assert url == "https://proxy.example.com/v1/google/search?q=a+b"


def _transform(payload: object, optional_params: dict | None = None) -> SearchResponse:
    return SerpWizSearchConfig().transform_search_response(
        raw_response=httpx.Response(200, json=payload), logging_obj=None, optional_params=optional_params
    )


def test_serpwiz_results_keep_provider_order_and_ignore_other_sections():
    response = _transform(_PAYLOAD)

    assert response.object == "search"
    assert [result.url for result in response.results] == [
        "https://example.com/litellm",
        "https://example.com/docs",
        "https://example.com/blog",
    ]


@pytest.mark.parametrize(("max_results", "expected"), [(0, 0), (1, 1), (3, 3), (25, 3)])
def test_serpwiz_max_results_caps_returned_results(max_results, expected):
    assert len(_transform(_PAYLOAD, {"max_results": max_results}).results) == expected


def test_serpwiz_result_without_optional_fields_gets_empty_defaults():
    assert _transform({"results": [{"position": 1}]}).results == [SearchResult(title="", url="", snippet="")]


@pytest.mark.parametrize(
    "payload",
    [{}, {"results": []}, {"results": ""}, {"error": {"code": "unauthorized", "message": "Missing API key"}}],
)
def test_serpwiz_response_without_results_is_empty(payload):
    assert _transform(payload).results == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("title", None), ("url", None), ("description", ["snippet"]), ("date", 1736899200)],
)
def test_serpwiz_result_with_field_of_wrong_type_is_rejected(field, value):
    result = {"title": "T", "url": "https://example.com", "description": "S", field: value}

    with pytest.raises(ValidationError):
        _transform({"results": [result]})


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)
