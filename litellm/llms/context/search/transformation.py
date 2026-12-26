"""
Context.dev Search API.

Endpoint: POST https://api.context.dev/v1/search
Docs: https://docs.context.dev/api-reference/web-scraping/search
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_API_VERSION: Final = "/v1"
_SEARCH_ROUTE: Final = f"{_API_VERSION}/search"
_BODY_API_KEY: Final = "api_key"
_DROP_PARAMS: Final = "drop_params"
_MIN_LIMIT: Final = 1
_MAX_LIMIT: Final = 100


class _ContextResult(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    url: str = ""
    title: str = ""
    description: str = ""
    published_at: str | None = None
    highlights: tuple[str, ...] = ()


class _ContextSearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    results: tuple[_ContextResult, ...] = ()
    next_cursor: str | None = None


def _reject_country(params: Mapping[str, object]) -> None:
    if "country" in params and not drops_unsupported_params(params.get(_DROP_PARAMS)):
        raise BaseLLMException(
            status_code=400,
            message="Context.dev has no country filter. Remove `country`, or set `drop_params` to drop it.",
        )


def _search_result(item: _ContextResult) -> SearchResult:
    passages: Final = tuple(h for h in item.highlights if h)
    snippet: Final = "\n".join(passages) if passages else item.description
    return SearchResult.model_validate(
        {
            "title": item.title or item.url,
            "url": item.url,
            "snippet": snippet,
            "date": item.published_at,
            "last_updated": None,
        }
    )


class ContextSearchConfig(BaseSearchConfig):
    CONTEXT_API_BASE: Final = "https://api.context.dev"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Context.dev"

    def validate_environment(
        self,
        headers: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("CONTEXT_DEV_API_KEY", "CONTEXT_API_KEY"),
            base_env_var="CONTEXT_API_BASE",
            default_api_base=self.CONTEXT_API_BASE,
        )
        if not resolved_key:
            raise ValueError(
                "CONTEXT_DEV_API_KEY is not set. Set `CONTEXT_DEV_API_KEY` environment variable."
            )
        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: Mapping[str, object],
        data: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        resolved_base: Final = api_base or get_secret_str("CONTEXT_API_BASE") or self.CONTEXT_API_BASE
        return ensure_api_route(resolved_base.rstrip("/").removesuffix(_API_VERSION), _SEARCH_ROUTE)

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: Mapping[str, object],
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        """Map unified LiteLLM search params to Context.dev ``POST /v1/search``."""
        _reject_country(optional_params)
        query_text: Final = " ".join(query) if isinstance(query, list) else query
        blocked: Final = self.get_supported_perplexity_optional_params() | {_BODY_API_KEY, _DROP_PARAMS}
        native: Final = {key: value for key, value in optional_params.items() if key not in blocked}

        index_cfg: dict[str, object] = dict(as_str_mapping(native.get("index")) or {"id": "web"})
        if "search_domain_filter" in optional_params and "includeDomains" not in index_cfg:
            index_cfg["includeDomains"] = optional_params["search_domain_filter"]

        body: dict[str, object] = {**native, "query": query_text, "index": index_cfg}
        if "max_results" in optional_params and "limit" not in body:
            raw_limit = optional_params["max_results"]
            if isinstance(raw_limit, int) and not isinstance(raw_limit, bool):
                body["limit"] = max(_MIN_LIMIT, min(raw_limit, _MAX_LIMIT))
        return body

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        try:
            parsed: Final = _ContextSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"Context.dev returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        return SearchResponse.model_validate(
            {
                "object": "search",
                "results": [_search_result(item) for item in parsed.results],
            }
        )
