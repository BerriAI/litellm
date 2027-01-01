"""Thordata SERP API adapter for Google organic results."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

import httpx
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import NotRequired, TypedDict

from litellm.llms.base_llm.search.transformation import (
    BaseSearchConfig,
    SearchResponse,
    SearchResult,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging

_RESPONSE_OBJECT: Final = TypeAdapter(
    Mapping[str, object], config=ConfigDict(hide_input_in_errors=True)
)


class _OrganicResult(TypedDict):
    title: str
    link: str
    description: NotRequired[str | None]


_ORGANIC_RESULTS: Final = TypeAdapter(
    list[_OrganicResult], config=ConfigDict(hide_input_in_errors=True)
)


class ThordataSearchConfig(BaseSearchConfig):
    API_URL = "https://scraperapi.thordata.com/request"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Thordata SERP API"

    def validate_environment(
        self,
        headers: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        if api_base is not None and api_base != self.API_URL:
            raise ValueError("Thordata search uses its official API URL.")
        token: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("THORDATA_SERP_API_KEY",),
            base_env_var=None,
            default_api_base=self.API_URL,
        )
        if not token:
            raise ValueError("Set the THORDATA_SERP_API_KEY environment variable.")
        return {
            **headers,
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/x-www-form-urlencoded",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],
        data: dict[str, object] | list[dict] | None = None,
        **kwargs: object,
    ) -> str:
        return self.API_URL

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict[str, object],
        **kwargs: object,
    ) -> dict[str, object]:
        search_query: Final = " ".join(query) if isinstance(query, list) else query
        domains: Final = optional_params.get("search_domain_filter")
        country: Final = optional_params.get("country")
        max_results: Final = optional_params.get("max_results")
        if isinstance(domains, list) and domains:
            sites: Final = " OR ".join(f"site:{domain}" for domain in domains)
            search_query_with_sites = f"({search_query}) ({sites})"
        else:
            search_query_with_sites = search_query

        return {
            "engine": "google",
            "q": search_query_with_sites,
            "json": 1,
            **({"gl": country.lower()} if isinstance(country, str) else {}),
            **({"num": min(max_results, 10)} if isinstance(max_results, int) else {}),
        }

    def sign_request(
        self,
        headers: dict[str, str],
        optional_params: dict[str, object],
        request_data: dict[str, object] | list[dict[str, object]],
        api_base: str,
        api_key: str | None = None,
    ) -> tuple[dict[str, str], bytes]:
        if not isinstance(request_data, dict):
            raise ValueError("Thordata search expects a single request body.")
        return headers, urlencode(request_data).encode("ascii")

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        **kwargs: object,
    ) -> SearchResponse:
        payload: Final = _RESPONSE_OBJECT.validate_python(raw_response.json())
        if payload.get("code", 200) != 200:
            raise ValueError("Thordata SERP API reported an unsuccessful search.")

        organic: Final = _ORGANIC_RESULTS.validate_python(payload.get("organic", []))
        optional_params: Final = kwargs.get("optional_params")
        max_results: Final = (
            optional_params.get("max_results") if isinstance(optional_params, dict) else None
        )
        limit: Final = min(max_results, 10) if isinstance(max_results, int) else 10
        return SearchResponse(
            results=[
                SearchResult(
                    title=result["title"],
                    url=result["link"],
                    snippet=result.get("description") or "",
                )
                for result in organic[:limit]
            ]
        )
