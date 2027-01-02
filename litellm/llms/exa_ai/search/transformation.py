"""
Calls Exa AI's /search endpoint to search the web.

Exa AI API Reference: https://docs.exa.ai/reference/search
"""

from collections.abc import Iterable, Mapping
from typing import Final

import httpx2 as httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.cost.search.providers.exa_ai import EXA_AI_PRICING_CONTEXT, exa_ai_pricing_context, exa_ai_reported_cost
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.hidden_params import set_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.search.transformation import (
    BaseSearchConfig,
    SearchResponse,
    SearchResult,
)
from litellm.llms.exa_ai.search.types import ExaAISearchRequest
from litellm.secret_managers.main import get_secret_str

__all__ = ["ExaAISearchConfig", "ExaAISearchRequest"]

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_VALUES: Final = TypeAdapter(Iterable[object], config=ConfigDict(hide_input_in_errors=True))
_STRS: Final = TypeAdapter(Iterable[str], config=ConfigDict(hide_input_in_errors=True))
_RESPONSE_METADATA_FIELDS: Final = frozenset(
    {
        "requestId",
        "costDollars",
        "searchTime",
        "decisions",
        "warnings",
        "notices",
        "output",
        "resolvedSearchType",
        "context",
    }
)
_RESULT_EXTRA_FIELDS: Final = frozenset(
    {"author", "id", "image", "favicon", "highlights", "summary", "extras", "score"}
)
_SUBPAGE_FIELDS: Final = frozenset(
    {
        "title",
        "url",
        "publishedDate",
        "author",
        "id",
        "image",
        "favicon",
        "text",
        "highlights",
        "highlightScores",
        "summary",
        "extras",
    }
)
_ENTITY_FIELDS: Final = frozenset({"id", "type", "version", "properties"})
_PUBLIC_ENTITY_TYPES: Final = ("company", "person", "publication", "product")


class ExaAISearchConfig(BaseSearchConfig):
    EXA_AI_API_BASE = "https://api.exa.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Exa AI"

    def domain_filter_params(self) -> frozenset[str]:
        return frozenset(("search_domain_filter", "includeDomains", "excludeDomains"))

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
            key_env_vars=("EXA_API_KEY",),
            base_env_var="EXA_API_BASE",
            default_api_base=self.EXA_AI_API_BASE,
        )
        if not api_key:
            raise ValueError("EXA_API_KEY is not set. Set `EXA_API_KEY` environment variable.")
        headers["x-api-key"] = api_key
        headers["Content-Type"] = "application/json"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: object,
        data: object = None,
        **kwargs: object,
    ) -> str:
        """
        Get complete URL for Search endpoint.
        """
        return ensure_api_route(api_base or get_secret_str("EXA_API_BASE") or self.EXA_AI_API_BASE, "search")

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: Mapping[str, object],
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Transform Search request to Exa AI API format.

        Transforms Perplexity unified spec parameters:
        - query → query (same)
        - max_results → numResults
        - search_domain_filter → includeDomains
        - country → userLocation
        - max_tokens_per_page → (not applicable, ignored)

        All other Exa-specific parameters are passed through as-is.

        Args:
            query: Search query (string or list of strings). Exa AI only supports single string queries.
            optional_params: Optional parameters for the request

        Returns:
            Dict with typed request data following ExaAISearchRequest spec
        """
        mapped: Final = {
            target: optional_params[source]
            for source, target in (
                ("max_results", "numResults"),
                ("search_domain_filter", "includeDomains"),
                ("country", "userLocation"),
            )
            if source in optional_params
        }
        provider_params: Final = {
            key: value
            for key, value in optional_params.items()
            if key not in self.get_supported_perplexity_optional_params() and key not in mapped and key != "query"
        }
        return {
            "query": " ".join(query) if isinstance(query, list) else query,
            **mapped,
            **provider_params,
            **({"contents": {"text": True}} if "contents" not in provider_params else {}),
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,
    ) -> SearchResponse:
        """
        Transform Exa AI API response to LiteLLM unified SearchResponse format.

        Exa AI → LiteLLM mappings:
        - results[].title → SearchResult.title
        - results[].url → SearchResult.url
        - results[].text → SearchResult.snippet
        - results[].highlights → SearchResult.snippet (fallback when "text" is absent)
        - results[].summary → SearchResult.snippet (fallback when "text" and "highlights" are absent)
        - results[].publishedDate → SearchResult.date
        - No last_updated field in Exa AI response (set to None)
        - results[].highlightScores → SearchResult.highlight_scores, set only when Exa returned it
        - documented result fields and legacy score → SearchResult extras
        - documented response fields such as requestId and costDollars → SearchResponse.provider_metadata

        Args:
            raw_response: Raw httpx response from Exa AI API
            logging_obj: Logging object for tracking

        Returns:
            SearchResponse with standardized format
        """
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
        params: Final = _JSON_OBJECT.validate_python(kwargs.get("optional_params") or {})
        envelope: Final = {key: value for key, value in response_json.items() if key in _RESPONSE_METADATA_FIELDS}
        pricing: Final = exa_ai_pricing_context(params)
        response: Final = SearchResponse.model_validate(
            {
                "results": [
                    _transform_result(value)
                    for value in _JSON_VALUES.validate_python(response_json.get("results") or [])
                ],
                "object": "search",
                "provider_metadata": {
                    **envelope,
                    **({EXA_AI_PRICING_CONTEXT: pricing} if pricing and exa_ai_reported_cost(envelope) is None else {}),
                },
            }
        )
        set_hidden_params(response, dict(pricing))
        return response


def _subpages(values: Iterable[object]) -> list[dict[str, object]]:
    return [
        {key: value for key, value in subpage.items() if key in _SUBPAGE_FIELDS}
        for item in values
        if (subpage := as_str_mapping(item)) is not None
    ]


def _public_entities(values: Iterable[object]) -> list[dict[str, object]]:
    return [
        {key: value for key, value in entity.items() if key in _ENTITY_FIELDS}
        for item in values
        if (entity := as_str_mapping(item)) is not None and entity.get("type") in _PUBLIC_ENTITY_TYPES
    ]


def _transform_result(raw_result: object) -> SearchResult:
    result: Final = _JSON_OBJECT.validate_python(raw_result)
    subpages: Final = as_object_list(result.get("subpages"))
    entities: Final = as_object_list(result.get("entities"))
    return SearchResult.model_validate(
        {
            **{key: value for key, value in result.items() if key in _RESULT_EXTRA_FIELDS},
            **({"subpages": _subpages(subpages)} if subpages is not None else {}),
            **({"entities": _public_entities(entities)} if entities is not None else {}),
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "snippet": result.get("text")
            or "\n\n".join(_STRS.validate_python(result.get("highlights") or []))
            or result.get("summary")
            or "",
            "date": result.get("publishedDate"),
            "last_updated": None,
            **({"highlight_scores": result["highlightScores"]} if "highlightScores" in result else {}),
        }
    )
