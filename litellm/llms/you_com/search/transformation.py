"""
Calls You.com's /v1/search endpoint to search the web.

You.com API Reference: https://you.com/docs/api-reference/search/v1-search
OpenAPI spec:          https://you.com/specs/openapi_search_v1.yaml
"""

from collections.abc import Mapping, Sequence
from typing import Final, TypedDict

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import decoded_json_object, iter_items, subscript
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.search.transformation import (
    BaseSearchConfig,
    SearchResponse,
    SearchResult,
)
from litellm.secret_managers.main import get_secret_str

_DECODED_JSON: Final = TypeAdapter(object)


class _YouComSearchRequestRequired(TypedDict):
    """Required fields for You.com Search API request."""

    query: str


class YouComSearchRequest(_YouComSearchRequestRequired, total=False):
    """
    You.com Search API request format.
    Based on: https://you.com/specs/openapi_search_v1.yaml
    """

    count: int
    country: str
    language: str
    freshness: str
    include_domains: list[str]
    exclude_domains: list[str]
    safesearch: str


class YouComSearchConfig(BaseSearchConfig):
    # Keyed tier (higher rate limits): authenticate with X-API-Key.
    YOU_COM_API_BASE = "https://ydc-index.io"
    # Keyless free tier: IP-throttled (100 queries/day) and requires no auth.
    # Used automatically when YOUCOM_API_KEY is not set.
    YOU_COM_FREE_API_BASE = "https://api.you.com/v1/agents/search"

    @staticmethod
    def ui_friendly_name() -> str:
        return "You.com"

    def domain_filter_params(self) -> frozenset[str]:
        return frozenset(("search_domain_filter", "include_domains", "exclude_domains"))

    def validate_environment(
        self,
        headers: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Set headers for the You.com Search API.

        If YOUCOM_API_KEY (or an explicit api_key) is present, use the keyed
        endpoint with the `X-API-Key` header. Otherwise fall through to the
        keyless free tier; no auth header is required.
        """
        api_key = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("YOUCOM_API_KEY",),
            base_env_var="YOUCOM_API_BASE",
            default_api_base=self.YOU_COM_API_BASE,
        )
        headers["Content-Type"] = "application/json"
        # Pin Accept-Encoding to identity: the keyless `api.you.com/v1/agents/search`
        # endpoint advertises gzip content-encoding but returns body bytes the
        # decoder rejects, which surfaces as httpx.DecodingError through litellm's
        # http handler. Identity is harmless on the keyed endpoint.
        headers.setdefault("Accept-Encoding", "identity")
        if api_key:
            headers["X-API-Key"] = api_key
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: Mapping[str, object],
        data: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None,
        **kwargs: object,
    ) -> str:
        """
        Pick the endpoint based on whether an API key is configured.

        - api_base explicit override     -> use it as-is (normalized)
        - YOUCOM_API_KEY set             -> keyed endpoint (ydc-index.io/v1/search)
        - no key                         -> keyless free tier (api.you.com/v1/agents/search)
        """
        if api_base is None:
            api_base = get_secret_str("YOUCOM_API_BASE")

        if api_base is None:
            api_key: Final = kwargs.get("api_key") or get_secret_str("YOUCOM_API_KEY")
            if api_key:
                api_base = self.YOU_COM_API_BASE
            else:
                # Keyless free tier already includes the full path.
                return self.YOU_COM_FREE_API_BASE

        api_base = api_base.rstrip("/")

        if not api_base.endswith("/v1/search") and not api_base.endswith("/v1/agents/search"):
            api_base = join_api_base(api_base, "v1/search")

        return api_base

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Transform Search request to You.com API format.

        Perplexity unified spec → You.com mappings:
        - query                 → query
        - max_results           → count
        - search_domain_filter  → include_domains
        - country               → country
        - max_tokens_per_page   → (not applicable, ignored)
        """
        if isinstance(query, list):
            query = " ".join(query)

        request_data: Final[YouComSearchRequest] = {
            "query": query,
        }

        if "max_results" in optional_params:
            request_data["count"] = optional_params["max_results"]

        if "search_domain_filter" in optional_params:
            request_data["include_domains"] = optional_params["search_domain_filter"]

        if "country" in optional_params:
            request_data["country"] = optional_params["country"].lower()

        result_data: Final = dict(request_data)

        for param, value in optional_params.items():
            if param not in self.get_supported_perplexity_optional_params() and param not in result_data:
                result_data[param] = value

        return result_data

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,
    ) -> SearchResponse:
        """
        Transform You.com API response to LiteLLM unified SearchResponse format.

        You.com → LiteLLM mappings (for both `results.web[]` and `results.news[]`):
        - title       → SearchResult.title
        - url         → SearchResult.url
        - snippets[0] → SearchResult.snippet (falls back to `description`)
        - page_age    → SearchResult.date
        """
        response_json: Final = decoded_json_object(_DECODED_JSON.validate_python(raw_response.json()))
        raw_results: Final = decoded_json_object(response_json.get("results") or {})

        web_results: Final[object] = raw_results.get("web") or []
        news_results: Final[object] = raw_results.get("news") or []

        results: Final[list[SearchResult]] = []
        for entry in list(iter_items(web_results)) + list(iter_items(news_results)):
            item = decoded_json_object(entry)
            snippets = item.get("snippets") or []
            snippet = subscript(snippets, 0) if snippets else item.get("description", "")
            results.append(
                SearchResult.model_validate(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "snippet": snippet,
                        "date": item.get("page_age"),
                        "last_updated": None,
                    }
                )
            )

        return SearchResponse(
            results=results,
            object="search",
        )
