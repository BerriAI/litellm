"""
Gainflow Search API.

Endpoint: POST https://api.gainflow.ai/v1/search
Docs: https://docs.gainflow.ai/features/search
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_API_VERSION: Final = "/v1"
_SEARCH_ROUTE: Final = f"{_API_VERSION}/search"
_NOT_REQUEST_FIELDS: Final = frozenset({"api_key", "drop_params"})
_CHARACTERS_PER_TOKEN: Final = 4
_MIN_SNIPPET_CHARACTERS: Final = 100
_MAX_SNIPPET_CHARACTERS: Final = 4000
_TOKENS_PER_PAGE: Final[TypeAdapter[int]] = TypeAdapter(int)


class _GainflowResult(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    title: str = ""
    url: str = ""
    snippet: str = ""
    published_at: str | None = None


class _GainflowData(BaseModel):
    model_config = ConfigDict(frozen=True)

    results: tuple[_GainflowResult, ...] = ()


class _GainflowMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str | None = None


class _GainflowSearchResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: _GainflowData
    meta: _GainflowMeta = _GainflowMeta()


def _extra_fields(model: BaseModel, reserved: Mapping[str, object]) -> MappingProxyType[str, object]:
    extra: Final[Mapping[str, object]] = model.model_extra or {}
    return MappingProxyType({key: value for key, value in extra.items() if key not in reserved})


def _snippet_characters(requested: object) -> int:
    try:
        tokens: Final = _TOKENS_PER_PAGE.validate_python(requested)
    except ValidationError as exc:
        raise BaseLLMException(
            status_code=400, message=f"max_tokens_per_page must be an integer, got {requested!r}"
        ) from exc
    return min(max(tokens * _CHARACTERS_PER_TOKEN, _MIN_SNIPPET_CHARACTERS), _MAX_SNIPPET_CHARACTERS)


class GainflowSearchConfig(BaseSearchConfig):
    GAINFLOW_API_BASE: Final = "https://api.gainflow.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Gainflow"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("GAINFLOW_API_KEY",),
            base_env_var=None,
            default_api_base=self.GAINFLOW_API_BASE,
        )
        if not resolved_key:
            raise ValueError("GAINFLOW_API_KEY is not set. Set `GAINFLOW_API_KEY` environment variable.")
        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        base: Final = (api_base or self.GAINFLOW_API_BASE).rstrip("/").removesuffix(_SEARCH_ROUTE)
        return ensure_api_route(base.removesuffix(_API_VERSION), _SEARCH_ROUTE)

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        """
        Unified params -> Gainflow body: ``query`` (a list is joined with spaces), ``max_results`` -> ``limit``,
        ``search_domain_filter`` -> ``include_domains``, ``country`` upper-cased, and ``max_tokens_per_page`` ->
        ``max_snippet_chars`` at 4 characters a token within Gainflow's 100 to 4,000 range. Native params
        (``freshness``, ``category``, ``language``, ``exclude_domains``, ``max_age_sec``, ``scrape_options``) pass
        through and override a mapped key of the same name.
        """
        country: Final = optional_params.get("country")
        mapped: Final = {
            "limit": optional_params.get("max_results"),
            "include_domains": optional_params.get("search_domain_filter"),
            "country": country.upper() if isinstance(country, str) else country,
            "max_snippet_chars": (
                _snippet_characters(optional_params["max_tokens_per_page"])
                if optional_params.get("max_tokens_per_page") is not None
                else None
            ),
        }
        native: Final = {
            key: value
            for key, value in optional_params.items()
            if key not in self.get_supported_perplexity_optional_params() | _NOT_REQUEST_FIELDS
        }
        return {
            **{key: value for key, value in mapped.items() if value is not None},
            **native,
            "query": " ".join(query) if isinstance(query, list) else query,
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        try:
            parsed: Final = _GainflowSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"Gainflow returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        request_id: Final = {"request_id": parsed.meta.request_id} if parsed.meta.request_id is not None else {}
        return SearchResponse.model_validate(
            {
                **request_id,
                "object": "search",
                "results": [
                    SearchResult.model_validate(
                        {
                            **_extra_fields(result, SearchResult.model_fields),
                            "title": result.title,
                            "url": result.url,
                            "snippet": result.snippet,
                            "date": result.published_at,
                            "last_updated": None,
                        }
                    )
                    for result in parsed.data.results
                ],
            }
        )
