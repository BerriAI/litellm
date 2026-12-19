from unittest.mock import Mock
from urllib.parse import parse_qs

import httpx
import pytest

from litellm.llms.thordata.search.transformation import ThordataSearchConfig
from litellm.types.utils import SearchProviders
from litellm.utils import ProviderConfigManager


def test_provider_is_registered():
    config = ProviderConfigManager.get_provider_search_config(SearchProviders("thordata"))
    assert isinstance(config, ThordataSearchConfig)


def test_form_submission(monkeypatch):
    monkeypatch.setenv("THORDATA_SERP_API_KEY", "test-key")
    config = ThordataSearchConfig()
    headers = config.validate_environment({})
    assert headers == {
        "Authorization": "Bearer test-key",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    params = {"country": "US", "max_results": 3, "search_domain_filter": ["example.org"]}
    payload = config.transform_search_request("café & tea", params)
    url = config.get_complete_url(None, params, payload)
    assert url == "https://scraperapi.thordata.com/request"
    _, body = config.sign_request({}, params, payload, url)
    assert parse_qs(body.decode("ascii")) == {
        "engine": ["google"],
        "q": ["(café & tea) (site:example.org)"],
        "json": ["1"],
        "gl": ["us"],
        "num": ["3"],
    }


def test_unexpected_api_base_is_rejected(monkeypatch):
    monkeypatch.setenv("THORDATA_SERP_API_KEY", "test-key")
    with pytest.raises(ValueError, match="official API URL"):
        ThordataSearchConfig().validate_environment({}, api_base="https://example.org")


def test_organic_results_are_normalized_and_limited():
    response = httpx.Response(
        200,
        json={
            "code": 200,
            "organic": [
                {"title": "Example", "link": "https://example.org", "description": "A result"},
                {"title": "Second", "link": "https://example.com"},
            ],
        },
    )
    result = ThordataSearchConfig().transform_search_response(
        response, Mock(), optional_params={"max_results": 1}
    )
    assert len(result.results) == 1
    assert result.results[0].title == "Example"
    assert result.results[0].url == "https://example.org"
    assert result.results[0].snippet == "A result"


def test_upstream_error_is_not_treated_as_empty_results():
    with pytest.raises(ValueError, match="unsuccessful search"):
        ThordataSearchConfig().transform_search_response(
            httpx.Response(200, json={"code": 429}), Mock()
        )


def test_no_organic_results():
    result = ThordataSearchConfig().transform_search_response(
        httpx.Response(200, json={"code": 200}), Mock()
    )
    assert result.results == []
