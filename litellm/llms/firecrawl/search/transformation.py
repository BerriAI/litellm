"""
Calls Firecrawl's /search endpoint to search the web.

Firecrawl API Reference: https://docs.firecrawl.dev/api-reference/endpoint/search
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Literal, TypedDict

import httpx
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.search.transformation import (
    BaseSearchConfig,
    SearchResponse,
    SearchResult,
)
from litellm.secret_managers.main import get_secret_str

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_VALUES: Final = TypeAdapter(Iterable[object], config=ConfigDict(hide_input_in_errors=True))


class _FirecrawlSearchRequestRequired(TypedDict):
    """Required fields for Firecrawl Search API request."""

    query: str  # Required - search query


class FirecrawlSearchRequest(_FirecrawlSearchRequestRequired, total=False):
    """
    Firecrawl Search API request format.
    Based on: https://docs.firecrawl.dev/api-reference/endpoint/search
    """

    limit: int  # Optional - maximum number of results to return (default 5, max 100)
    sources: list[str]  # Optional - sources to search ('web', 'images', 'news'), default ['web']
    categories: list[dict[str, str]]  # Optional - categories to filter by (github, research, pdf)
    tbs: str  # Optional - time-based search parameter
    location: str  # Optional - location parameter for geo-targeting
    country: str  # Optional - ISO country code (default 'US')
    timeout: int  # Optional - timeout in milliseconds (default 60000)
    ignoreInvalidURLs: bool  # Optional - exclude invalid URLs (default false)
    scrapeOptions: dict  # Optional - options for scraping search results
    lane: ReadOnly[Literal["instant", "ultra"]]
    domainTools: ReadOnly[bool]
    toolDetail: ReadOnly[Literal["compact", "summary", "full"]]
    includeDomains: ReadOnly[Sequence[str]]
    excludeDomains: ReadOnly[Sequence[str]]
    date: ReadOnly[Mapping[str, str]]
    safe: ReadOnly[bool]
    highlights: ReadOnly[bool | Mapping[str, int]]
    enterprise: ReadOnly[Sequence[Literal["anon", "zdr"]]]
    threatProtection: ReadOnly[Mapping[str, object]]


_FIRECRAWL_REQUEST_FIELDS: Final = FirecrawlSearchRequest.__required_keys__ | FirecrawlSearchRequest.__optional_keys__


class FirecrawlSearchConfig(BaseSearchConfig):
    FIRECRAWL_API_BASE = "https://api.firecrawl.dev/v2"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Firecrawl"

    def accepted_native_params(self) -> frozenset[str]:
        return _FIRECRAWL_REQUEST_FIELDS

    def validate_environment(
        self,
        headers: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Validate environment and return headers.
        """
        api_key = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("FIRECRAWL_API_KEY",),
            base_env_var="FIRECRAWL_API_BASE",
            default_api_base=self.FIRECRAWL_API_BASE,
        )
        if not api_key:
            raise ValueError("FIRECRAWL_API_KEY is not set. Set `FIRECRAWL_API_KEY` environment variable.")
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict,
        data: dict[str, object] | list[dict] | None = None,
        **kwargs: object,
    ) -> str:
        """
        Get complete URL for Search endpoint.
        """
        return ensure_api_route(api_base or get_secret_str("FIRECRAWL_API_BASE") or self.FIRECRAWL_API_BASE, "search")

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Transform Search request to Firecrawl API format.

        Transforms Perplexity unified spec parameters:
        - query → query (same)
        - max_results → limit
        - search_domain_filter → (not directly supported, can use scrapeOptions)
        - country → country
        - max_tokens_per_page → (not applicable, ignored)

        All other Firecrawl-specific parameters are passed through as-is.

        Args:
            query: Search query (string or list of strings). Firecrawl only supports single string queries.
            optional_params: Optional parameters for the request

        Returns:
            Dict with typed request data following FirecrawlSearchRequest spec
        """
        if isinstance(query, list):
            # Firecrawl only supports single string queries, join with spaces
            query = " ".join(query)

        request_data: Final[FirecrawlSearchRequest] = {
            "query": query,
        }

        # Transform Perplexity unified spec parameters to Firecrawl format
        if "max_results" in optional_params:
            request_data["limit"] = optional_params["max_results"]

        if "country" in optional_params:
            request_data["country"] = optional_params["country"]

        # Convert to dict before dynamic key assignments
        result_data: Final = dict(request_data)

        # pass through all other parameters as-is
        for param, value in optional_params.items():
            if param not in self.get_supported_perplexity_optional_params() and param not in result_data:
                result_data[param] = value

        # By default, request markdown content if not explicitly specified
        # Firecrawl doesn't return content unless explicitly requested via scrapeOptions
        if "scrapeOptions" not in result_data:
            result_data["scrapeOptions"] = {
                "formats": ["markdown"],
                "onlyMainContent": True,
            }

        return result_data

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,
    ) -> SearchResponse:
        """
        Transform Firecrawl API response to LiteLLM unified SearchResponse format.

        Supports both response formats:

        Firecrawl Cloud (v2):
            {"data": {"web": [...], "news": [...]}}

        Firecrawl Self-Hosted (v1):
            {"success": true, "data": [{"url": "...", "title": "...", ...}, ...]}

        Args:
            raw_response: Raw httpx response from Firecrawl API
            logging_obj: Logging object for tracking

        Returns:
            SearchResponse with standardized format
        """
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())

        # Transform results to SearchResult objects
        results: Final = []

        data: Final = response_json.get("data", {})

        if isinstance(data, list):
            # Self-hosted Firecrawl (v1) format: data is a flat list of results
            for raw_result in _JSON_VALUES.validate_python(data):
                result = _JSON_OBJECT.validate_python(raw_result)
                snippet = result.get("markdown") or result.get("description", "")
                search_result = SearchResult.model_validate(
                    {
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "snippet": snippet,
                        "date": None,
                        "last_updated": None,
                    }
                )
                results.append(search_result)
        elif isinstance(data, dict):
            # Firecrawl Cloud (v2) format: data is a dict with web/news keys
            sections: Final = _JSON_OBJECT.validate_python(data)
            web_results: Final = _JSON_VALUES.validate_python(sections.get("web", []))

            for raw_result in web_results:
                result = _JSON_OBJECT.validate_python(raw_result)
                # Use markdown if available, otherwise fall back to description
                snippet = result.get("markdown") or result.get("description", "")

                search_result = SearchResult.model_validate(
                    {
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "snippet": snippet,
                        "date": None,
                        "last_updated": None,
                    }
                )
                results.append(search_result)

            # Process news results if available (they have date field)
            news_results: Final = _JSON_VALUES.validate_python(sections.get("news", []))
            for raw_result in news_results:
                result = _JSON_OBJECT.validate_python(raw_result)
                snippet = result.get("markdown") or result.get("snippet", "")

                search_result = SearchResult.model_validate(
                    {
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "snippet": snippet,
                        "date": result.get("date"),  # News results include date
                        "last_updated": None,
                    }
                )
                results.append(search_result)

        return SearchResponse(
            results=results,
            object="search",
        )
