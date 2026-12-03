from __future__ import annotations

from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

import httpx
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging

_API_BASE: Final = "https://api.desearch.ai"
_DOMAINS: Final = TypeAdapter(tuple[str, ...])
DESEARCH_COST_USD: Final = "desearch_cost_usd"


class _DesearchResult(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    title: str
    url: str
    published_date: str | None = None
    highlights: tuple[str, ...] | None = None


class _DesearchResponse(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    results: tuple[_DesearchResult, ...]
    cost_usd: float = Field(ge=0, allow_inf_nan=False)


def _max_results(value: object) -> int:
    if value is None:
        return 10
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 20:
        raise BaseLLMException(status_code=400, message="max_results must be an integer from 1 to 20.")
    return value


class DesearchSearchConfig(BaseSearchConfig):
    @staticmethod
    def ui_friendly_name() -> str:
        return "Desearch"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig signature
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig signature
    ) -> dict[str, object]:  # mutable-ok: outbound HTTP headers
        if api_base is not None and urlsplit(api_base).scheme != "https":
            raise ValueError("Desearch API connections require HTTPS.")
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("DESEARCH_API_KEY",),
            base_env_var=None,
            default_api_base=_API_BASE,
        )
        if resolved_key is None:
            raise ValueError("Set the DESEARCH_API_KEY environment variable or pass api_key.")
        return {
            **{key: value for key, value in headers.items() if key.lower() not in ("authorization", "content-type")},
            "Authorization": resolved_key,
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig signature
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: BaseSearchConfig signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig signature
    ) -> str:
        return ensure_api_route(api_base or _API_BASE, "search")

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig signature
    ) -> dict[str, object]:  # mutable-ok: outbound HTTP JSON payload
        max_results: Final = _max_results(optional_params.get("max_results"))
        count: Final = next(size for size in (10, 15, 20) if size >= max_results)
        domains: Final = _DOMAINS.validate_python(optional_params.get("search_domain_filter", ()))
        included: Final = tuple(domain for domain in domains if domain and not domain.startswith("-"))
        excluded: Final = tuple(domain[1:] for domain in domains if domain.startswith("-") and len(domain) > 1)
        payload: Final[dict[str, object]] = {  # mutable-ok: outbound HTTP JSON payload
            "query": " ".join(query) if isinstance(query, list) else query,
            "count": count,
        }
        if included:
            payload["include_domains"] = included
        if excluded:
            payload["exclude_domains"] = excluded
        return payload

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: Logging,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig signature
    ) -> SearchResponse:
        try:
            parsed: Final = _DesearchResponse.model_validate_json(raw_response.content)
        except ValidationError:
            raise BaseLLMException(status_code=502, message="Desearch returned an invalid search response.") from None
        params: Final = as_str_mapping(kwargs.get("optional_params"))
        max_results: Final = _max_results(params.get("max_results") if params is not None else None)
        result: Final = SearchResponse(
            results=[
                SearchResult(
                    title=item.title,
                    url=item.url,
                    snippet=" ".join(item.highlights or ()),
                    date=item.published_date,
                )
                for item in parsed.results[:max_results]
            ],
        )
        result.hidden_params[DESEARCH_COST_USD] = parsed.cost_usd
        return result

    def get_http_error_class(self, error: httpx.HTTPStatusError) -> Exception:
        status: Final = error.response.status_code
        message: Final = f"Desearch search failed with HTTP {status}."
        request: Final = httpx.Request("POST", f"{_API_BASE}/search")
        response: Final = httpx.Response(status, request=request, json={"error": message})
        return BaseLLMException(status_code=status, message=message, request=request, response=response)
