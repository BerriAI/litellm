from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class _EpochalResult(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    title: str
    url: str
    snippet: str
    published_at: str | None = None


class _EpochalResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    results: tuple[_EpochalResult, ...]


_DOMAINS: Final = TypeAdapter(tuple[str, ...])


def _extra_fields(model: BaseModel, reserved: Mapping[str, object]) -> MappingProxyType[str, object]:
    extra: Final[Mapping[str, object]] = model.model_extra or {}
    return MappingProxyType({key: value for key, value in extra.items() if key not in reserved})


def _domain_filters(domains: object) -> MappingProxyType[str, object]:
    if domains is None:
        return MappingProxyType({})
    parsed: Final = _DOMAINS.validate_python(domains)
    split: Final = MappingProxyType(
        {
            "domains": [domain for domain in parsed if domain and not domain.startswith("-")],
            "exclude_domains": [domain[1:] for domain in parsed if domain.startswith("-") and len(domain) > 1],
        }
    )
    return MappingProxyType({key: value for key, value in split.items() if value})


class EpochalSearchConfig(BaseSearchConfig):
    DEFAULT_API_BASE: Final = "https://api.epochal.com"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Epochal"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: HTTP handler requires a dict
        if urlsplit(api_base or get_secret_str("EPOCHAL_API_BASE") or self.DEFAULT_API_BASE).scheme != "https":
            raise ValueError("Epochal search requires an HTTPS api_base")
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("EPOCHAL_API_KEY",),
            base_env_var="EPOCHAL_API_BASE",
            default_api_base=self.DEFAULT_API_BASE,
        )
        if not resolved_key:
            raise ValueError("Set EPOCHAL_API_KEY or pass api_key for Epochal search")
        return {
            **headers,
            "x-api-key": resolved_key,
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: BaseSearchConfig interface
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        base: Final = (api_base or get_secret_str("EPOCHAL_API_BASE") or self.DEFAULT_API_BASE).rstrip("/")
        return base if base.endswith("/v1/search") else f"{base}/v1/search"

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: HTTP handler requires a JSON dict
        country: Final = optional_params.get("country")
        mapped: Final = MappingProxyType(
            {
                "num_results": optional_params.get("max_results"),
                "location": country.upper() if isinstance(country, str) else None,
            }
        )
        native: Final = MappingProxyType(
            {
                key: value
                for key, value in optional_params.items()
                if key not in self.get_supported_perplexity_optional_params()
            }
        )
        return {
            **MappingProxyType({key: value for key, value in mapped.items() if value is not None}),
            **_domain_filters(optional_params.get("search_domain_filter")),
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
            parsed: Final = _EpochalResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"Epochal returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        return SearchResponse.model_validate(
            {
                **_extra_fields(parsed, SearchResponse.model_fields),
                "results": [
                    SearchResult.model_validate(
                        {
                            **_extra_fields(result, SearchResult.model_fields),
                            "title": result.title,
                            "url": result.url,
                            "snippet": result.snippet,
                            "date": result.published_at or None,
                            "last_updated": None,
                        }
                    )
                    for result in parsed.results
                ],
            }
        )
