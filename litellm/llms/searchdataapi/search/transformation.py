"""
SearchData API Google SERP Search Provider.

Endpoint: GET https://api.searchdataapi.com/v1/search
Docs: https://searchdataapi.com/docs/search
Pricing: https://searchdataapi.com/pricing
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import urlencode

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping, decoded_json_object, iter_items
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import (
    BaseSearchConfig,
    SearchResponse,
    SearchResult,
)
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


SEARCHDATAAPI_BASE: Final = "https://api.searchdataapi.com"
SEARCHDATAAPI_SEARCH_PATH: Final = "/v1/search"
SEARCHDATAAPI_PARAMS_KEY: Final = "_searchdataapi_params"
_DEFAULT_LIMIT: Final = 10
_MIN_LIMIT: Final = 1
_MAX_LIMIT: Final = 100
_DECODED_JSON: Final = TypeAdapter(object)


def _append_domain_filters(query: str, domains: list[object]) -> str:
    cleaned = [str(d).strip() for d in domains if str(d).strip()]
    if not cleaned:
        return query
    clauses = " OR ".join(f"site:{domain}" for domain in cleaned)
    return f"({query}) ({clauses})"


class SearchDataAPISearchConfig(BaseSearchConfig):
    SEARCHDATAAPI_API_BASE: Final = SEARCHDATAAPI_BASE

    @staticmethod
    def ui_friendly_name() -> str:
        return "SearchData API"

    def get_http_method(self) -> Literal["GET", "POST"]:
        return "GET"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: passed directly to httpx
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("SEARCHDATAAPI_API_KEY",),
            base_env_var="SEARCHDATAAPI_API_BASE",
            default_api_base=self.SEARCHDATAAPI_API_BASE,
        )
        if not resolved_key:
            raise ValueError(
                "SEARCHDATAAPI_API_KEY is not set. Set `SEARCHDATAAPI_API_KEY` environment variable."
            )
        return {
            **headers,
            "Authorization": f"Bearer {resolved_key}",
            "Accept": "application/json",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: Mapping[str, object],
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        resolved_base: Final = (
            api_base or get_secret_str("SEARCHDATAAPI_API_BASE") or self.SEARCHDATAAPI_API_BASE
        )
        normalized_base: Final = (
            resolved_base.rstrip("/").removesuffix(SEARCHDATAAPI_SEARCH_PATH).removesuffix("/v1")
        )
        base_url: Final = ensure_api_route(normalized_base, SEARCHDATAAPI_SEARCH_PATH)

        if data and isinstance(data, dict) and SEARCHDATAAPI_PARAMS_KEY in data:
            raw_params = data[SEARCHDATAAPI_PARAMS_KEY]
            if isinstance(raw_params, Mapping):
                query_string: Final = urlencode(raw_params, doseq=True)
                return f"{base_url}?{query_string}"

        return base_url

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: dict[str, object],  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:
        query_text = " ".join(str(part) for part in query) if isinstance(query, list) else str(query)
        query_text = query_text.strip()
        if not query_text:
            raise ValueError("Search query cannot be empty.")

        domain_filter = optional_params.get("search_domain_filter")
        if isinstance(domain_filter, list) and len(domain_filter) > 0:
            query_text = _append_domain_filters(query_text, domain_filter)

        params: dict[str, object] = {"q": query_text}

        raw_limit = optional_params.get("max_results", optional_params.get("limit"))
        if raw_limit is not None:
            try:
                limit_val = int(str(raw_limit))
            except (TypeError, ValueError) as exc:
                raise BaseLLMException(
                    status_code=400,
                    message=f"max_results must be an integer between {_MIN_LIMIT} and {_MAX_LIMIT}, got {raw_limit!r}",
                ) from exc
            params["limit"] = max(_MIN_LIMIT, min(limit_val, _MAX_LIMIT))
        else:
            params["limit"] = _DEFAULT_LIMIT

        country = optional_params.get("country", optional_params.get("gl"))
        if isinstance(country, str) and country.strip():
            params["country"] = country.strip().lower()

        lang = optional_params.get("lang", optional_params.get("hl"))
        if isinstance(lang, str) and lang.strip():
            params["lang"] = lang.strip().lower()

        offset = optional_params.get("offset")
        if offset is not None:
            try:
                offset_val = int(str(offset))
            except (TypeError, ValueError) as exc:
                raise BaseLLMException(
                    status_code=400,
                    message=f"offset must be a non-negative integer, got {offset!r}",
                ) from exc
            if offset_val >= 0:
                params["offset"] = offset_val

        safe = optional_params.get("safe")
        if isinstance(safe, str) and safe.strip():
            params["safe"] = safe.strip().lower()

        fresh = optional_params.get("fresh")
        if isinstance(fresh, bool):
            if fresh:
                params["fresh"] = "1"
        elif isinstance(fresh, str) and fresh.strip().lower() in ("1", "true"):
            params["fresh"] = "1"

        cursor = optional_params.get("cursor")
        if isinstance(cursor, str) and cursor.strip():
            params["cursor"] = cursor.strip()

        return {SEARCHDATAAPI_PARAMS_KEY: params}

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj | None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        if raw_response.status_code < 200 or raw_response.status_code >= 300:
            raise BaseLLMException(
                status_code=raw_response.status_code,
                message=f"SearchData API returned HTTP {raw_response.status_code}: {raw_response.text}",
                headers=dict(raw_response.headers),
            )

        try:
            response_json: Final = decoded_json_object(
                _DECODED_JSON.validate_python(raw_response.json())
            )
        except (ValueError, ValidationError) as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"SearchData API returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc

        data_block = as_str_mapping(response_json.get("data"))
        if data_block is not None and "organic_results" in data_block:
            raw_organic = data_block.get("organic_results")
        else:
            raw_organic = response_json.get("organic_results", [])

        results: list[SearchResult] = []
        for item in map(decoded_json_object, iter_items(raw_organic)):
            raw_date = item.get("published_at")
            if raw_date is None:
                raw_date = item.get("date")
            date_str = str(raw_date) if raw_date is not None and str(raw_date).strip() else None
            results.append(
                SearchResult.model_validate(
                    {
                        "title": str(item.get("title") or ""),
                        "url": str(item.get("url") or item.get("link") or ""),
                        "snippet": str(item.get("snippet") or item.get("description") or ""),
                        "date": date_str,
                        "last_updated": None,
                    }
                )
            )

        return SearchResponse(
            results=results,
            object="search",
        )
