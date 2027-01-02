"""
Calls Perplexity's /search endpoint to search the web.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, TypedDict

import httpx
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


class _PerplexitySearchRequestRequired(TypedDict):
    """Required fields for Perplexity Search API request."""

    query: str | list[str]  # Required - search query or queries


class PerplexitySearchRequest(_PerplexitySearchRequestRequired, total=False):
    """
    Perplexity Search API request format.
    Based on: https://docs.perplexity.ai/api-reference/search-post
    """

    max_results: int  # Optional - maximum number of results (1-20), default 10
    search_domain_filter: list[str]  # Optional - list of domains to filter (max 20)
    max_tokens_per_page: int  # Optional - max tokens per page, default 1024
    country: str  # Optional - country code filter (e.g., 'US', 'GB', 'DE')


class PerplexitySearchConfig(BaseSearchConfig):
    PERPLEXITY_API_BASE = "https://api.perplexity.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Perplexity"

    def max_search_domain_filter_entries(self) -> int | None:
        return 20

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
            key_env_vars=("PERPLEXITYAI_API_KEY",),
            base_env_var="PERPLEXITY_API_BASE",
            default_api_base=self.PERPLEXITY_API_BASE,
        )
        if not api_key:
            raise ValueError("PERPLEXITYAI_API_KEY is not set. Set `PERPLEXITYAI_API_KEY` environment variable.")
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"
        if not any(name.lower() == "x-pplx-integration" for name in headers):
            headers["X-Pplx-Integration"] = "litellm"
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
        return ensure_api_route(api_base or get_secret_str("PERPLEXITY_API_BASE") or self.PERPLEXITY_API_BASE, "search")

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict[str, object],
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Transform Search request to Perplexity API format.

        Note: LiteLLM's native spec is the perplexity search spec.

        There's no transformation needed for the request data.

        https://docs.perplexity.ai/api-reference/search-post

        Args:
            query: Search query (string or list of strings)
            optional_params: Provider parameters, forwarded unchanged when not None.

        Returns:
            Dict with typed request data following PerplexitySearchRequest spec
        """
        request_data: Final[PerplexitySearchRequest] = {
            "query": query,
        }

        return {
            **{key: value for key, value in optional_params.items() if value is not None},
            **request_data,
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,
    ) -> SearchResponse:
        """
        Transform Perplexity API response to standard SearchResponse format.

        Args:
            raw_response: Raw httpx response from Perplexity API
            logging_obj: Logging object for tracking

        Returns:
            SearchResponse with standardized format
        """
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())

        # Transform results to SearchResult objects
        results: Final[list[SearchResult]] = []
        for raw_result in _JSON_VALUES.validate_python(response_json.get("results", [])):
            result = _JSON_OBJECT.validate_python(raw_result)
            search_result = SearchResult.model_validate(
                {
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "snippet": result.get("snippet", ""),
                    "date": result.get("date"),
                    "last_updated": result.get("last_updated"),
                }
            )
            results.append(search_result)

        return SearchResponse(
            results=results,
            object="search",
        )
