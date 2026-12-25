"""
Calls SerpWiz's Google Search endpoint.

SerpWiz API Reference: https://serpwiz.com/docs/google-search
"""

from collections.abc import Iterable, Mapping
from typing import Final, Literal, TypedDict
from urllib.parse import urlencode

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
_PARAMS_KEY: Final = "_serpwiz_params"


class _SerpWizSearchRequestRequired(TypedDict):
    q: str


class SerpWizSearchRequest(_SerpWizSearchRequestRequired, total=False):
    """
    SerpWiz Google Search query parameters.
    Based on: https://serpwiz.com/docs/google-search
    """

    gl: str
    hl: str
    page: int
    tbs: str
    lr: str
    cr: str


class SerpWizSearchConfig(BaseSearchConfig):
    SERPWIZ_API_BASE = "https://api.serpwiz.com"

    @staticmethod
    def ui_friendly_name() -> str:
        return "SerpWiz"

    def get_http_method(self) -> Literal["GET", "POST"]:
        return "GET"

    def validate_environment(
        self,
        headers: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        api_key = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("SERPWIZ_API_KEY",),
            base_env_var="SERPWIZ_API_BASE",
            default_api_base=self.SERPWIZ_API_BASE,
        )
        if not api_key:
            raise ValueError("SERPWIZ_API_KEY is not set. Set `SERPWIZ_API_KEY` environment variable.")
        headers["X-API-Key"] = api_key
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],
        data: dict | list[dict] | None = None,
        **kwargs: object,
    ) -> str:
        api_base = api_base or get_secret_str("SERPWIZ_API_BASE") or self.SERPWIZ_API_BASE
        url: Final = ensure_api_route(api_base, "v1/google/search")
        if isinstance(data, dict) and _PARAMS_KEY in data:
            return f"{url}?{urlencode(data[_PARAMS_KEY], doseq=True)}"
        return url

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Unified params map as:
        - search_domain_filter -> site: clauses appended to `q`
        - country -> `gl` (lowercased)
        - max_results -> results are truncated, SerpWiz returns up to 10 per `page`
        """
        if isinstance(query, list):
            query = " ".join(query)

        request_data: Final[SerpWizSearchRequest] = {"q": query}

        if "country" in optional_params:
            request_data["gl"] = optional_params["country"].lower()

        if "search_domain_filter" in optional_params:
            domains: Final = optional_params["search_domain_filter"]
            if isinstance(domains, list) and len(domains) > 0:
                domain_clauses: Final = " OR ".join(f"site:{d}" for d in domains)
                request_data["q"] = f"({request_data['q']}) ({domain_clauses})"

        params: Final = dict(request_data)
        for param, value in optional_params.items():
            if param not in self.get_supported_perplexity_optional_params() and param not in params:
                params[param] = value

        return {_PARAMS_KEY: params}

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj | None,
        optional_params: Mapping[str, object] | None = None,
        **kwargs: object,
    ) -> SearchResponse:
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())

        results: Final = [
            SearchResult.model_validate(
                {
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "snippet": result.get("description", ""),
                    "date": result.get("date"),
                    "last_updated": None,
                }
            )
            for result in map(
                _JSON_OBJECT.validate_python, _JSON_VALUES.validate_python(response_json.get("results", []))
            )
        ]

        max_results: Final = (optional_params or {}).get("max_results")

        return SearchResponse(
            results=results[:max_results] if isinstance(max_results, int) and max_results >= 0 else results,
            object="search",
        )
