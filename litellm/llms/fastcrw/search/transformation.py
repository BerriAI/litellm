"""
Calls fastCRW's /v1/search endpoint to search the web.

fastCRW is a Firecrawl-compatible web data engine (single Rust binary; self-host
or cloud). The search response uses the Firecrawl-compatible envelope
{ "success": true, "data": [ { "title", "url", "description", "markdown"? } ] }.

fastCRW API Reference: https://fastcrw.com/docs/rest-api
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, TypedDict

import httpx2 as httpx
from pydantic import ConfigDict, TypeAdapter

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


class _FastCRWSearchRequestRequired(TypedDict):
    """Required fields for fastCRW Search API request."""

    query: str  # Required - search query


class FastCRWSearchRequest(_FastCRWSearchRequestRequired, total=False):
    """
    fastCRW Search API request format.
    Based on: https://fastcrw.com/docs/rest-api
    """

    limit: int  # Optional - maximum number of results to return
    sources: list[str]  # Optional - sources to search ('web', 'images'), default ['web']
    scrapeOptions: dict  # Optional - options for scraping search results


class FastCRWSearchConfig(BaseSearchConfig):
    FASTCRW_API_BASE = "https://fastcrw.com/api/v1"

    @staticmethod
    def ui_friendly_name() -> str:
        return "fastCRW"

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
            key_env_vars=("CRW_API_KEY",),
            base_env_var="CRW_API_BASE",
            default_api_base=self.FASTCRW_API_BASE,
        )
        if not api_key:
            raise ValueError("CRW_API_KEY is not set. Set `CRW_API_KEY` environment variable.")
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: Mapping[str, object],
        data: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None,
        **kwargs: object,
    ) -> str:
        """
        Get complete URL for Search endpoint.
        """
        return ensure_api_route(api_base or get_secret_str("CRW_API_BASE") or self.FASTCRW_API_BASE, "search")

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Transform Search request to fastCRW API format.

        Transforms Perplexity unified spec parameters:
        - query -> query (same)
        - max_results -> limit

        All other fastCRW-specific parameters are passed through as-is.

        Args:
            query: Search query (string or list of strings). fastCRW only supports single string queries.
            optional_params: Optional parameters for the request

        Returns:
            Dict with typed request data following FastCRWSearchRequest spec
        """
        if isinstance(query, list):
            # fastCRW only supports single string queries, join with spaces
            query = " ".join(query)

        request_data: Final[FastCRWSearchRequest] = {
            "query": query,
        }

        # Transform Perplexity unified spec parameters to fastCRW format
        if "max_results" in optional_params:
            request_data["limit"] = optional_params["max_results"]

        # Convert to dict before dynamic key assignments
        result_data: Final = dict(request_data)

        # pass through all other parameters as-is
        for param, value in optional_params.items():
            if param not in self.get_supported_perplexity_optional_params() and param not in result_data:
                result_data[param] = value

        # By default, request markdown content if not explicitly specified
        # fastCRW doesn't return content unless explicitly requested via scrapeOptions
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
        Transform fastCRW API response to LiteLLM unified SearchResponse format.

        fastCRW (Firecrawl-compatible) returns:
            {"success": true, "data": [{"url": "...", "title": "...", "description": "...", "markdown"?: "..."}, ...]}

        Args:
            raw_response: Raw httpx response from fastCRW API
            logging_obj: Logging object for tracking

        Returns:
            SearchResponse with standardized format
        """
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())

        results: Final[list[SearchResult]] = []

        data: Final = response_json.get("data", [])

        if isinstance(data, list):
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

        return SearchResponse(
            results=results,
            object="search",
        )
