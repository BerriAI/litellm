from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

import httpx
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_COUNTRIES: Final = MappingProxyType(
    {
        "AR": "argentina",
        "AU": "australia",
        "BR": "brazil",
        "CA": "canada",
        "CO": "colombia",
        "FR": "france",
        "DE": "germany",
        "IN": "india",
        "ID": "indonesia",
        "JP": "japan",
        "KR": "south korea",
        "MX": "mexico",
        "NG": "nigeria",
        "PH": "philippines",
        "ES": "spain",
        "GB": "united kingdom",
        "US": "united states",
    }
)
_PASSTHROUGH_PARAMS: Final = frozenset(("from", "needContent", "contentMaxChars", "needMarkdown", "highlights", "rank"))
_FILTERS: Final = TypeAdapter(dict[str, object])
_DOMAINS: Final = TypeAdapter(tuple[str, ...])
_HTTP_URL: Final = TypeAdapter(AnyHttpUrl)


class _QueritStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    error_code: int | None = Field(default=None, ge=100, le=599)
    search_id: int | None = None

    def diagnostic_id(self) -> str:
        return f" [search_id: {self.search_id}]" if self.search_id is not None else ""


class _QueritHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str | None = None
    title: str | None = None
    snippet: str | None = None
    page_age: str | None = None
    site_name: str | None = None
    site_icon: str | None = None
    sentence: tuple[str, ...] | None = None
    highlights: tuple[str, ...] | None = None
    snippet_markdown: tuple[str, ...] | None = None
    content_markdown: str | None = None


class _QueritResults(BaseModel):
    model_config = ConfigDict(frozen=True)

    result: tuple[_QueritHit, ...] = ()


class _QueritCost(BaseModel):
    model_config = ConfigDict(frozen=True)

    currency: str
    total: float = Field(ge=0, allow_inf_nan=False)


class _QueritResponse(_QueritStatus):
    results: object = None
    took: str | None = None
    cost: object = None


def _standard_result(hit: _QueritHit) -> SearchResult | None:
    if not hit.url:
        return None
    try:
        _HTTP_URL.validate_python(hit.url)
    except ValidationError:
        return None
    return SearchResult.model_validate(
        {
            **hit.model_dump(mode="json", exclude_none=True),
            "title": hit.title or hit.url,
            "snippet": hit.snippet or "",
            "date": hit.page_age,
            "last_updated": hit.page_age,
        }
    )


def _sites_filter(value: object) -> Mapping[str, tuple[str, ...]]:
    if value is None:
        return {}
    domains: Final = _DOMAINS.validate_python(value)
    include: Final = tuple(domain for domain in domains if domain and not domain.startswith("-"))
    exclude: Final = tuple(domain[1:] for domain in domains if domain.startswith("-") and len(domain) > 1)
    return {key: values for key, values in (("include", include), ("exclude", exclude)) if values}


def _country_filter(value: object) -> Mapping[str, Mapping[str, tuple[str]]]:
    if value is None:
        return {}
    country: Final = _COUNTRIES.get(value.strip().upper()) if isinstance(value, str) else None
    if country is None:
        raise ValueError("Querit search requires a supported two-letter country code.")
    return {"countries": {"include": (country,)}}


def _search_error(status: _QueritStatus, http_status: int, headers: Mapping[str, str]) -> BaseLLMException:
    provider_code: Final = status.error_code
    code: Final = provider_code if provider_code is not None and provider_code != 200 else http_status
    return BaseLLMException(
        status_code=code,
        message=f"Querit search failed with status {code}.{status.diagnostic_id()}",
        headers=dict(headers),
    )


class QueritSearchConfig(BaseSearchConfig):
    DEFAULT_API_BASE: Final = "https://api.querit.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Querit"

    def forwarded_litellm_params(self) -> frozenset[str]:
        return _PASSTHROUGH_PARAMS | frozenset(("count", "filters"))

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: HTTP handler requires a dict
        base: Final = api_base or self.DEFAULT_API_BASE
        endpoint: Final = urlsplit(base)
        if endpoint.scheme != "https" or not endpoint.hostname:
            raise ValueError("Querit search requires an HTTPS api_base.")
        if endpoint.username is not None or "?" in base or "#" in base:
            raise ValueError("The Querit api_base must omit credentials, a query, and a fragment.")
        key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("QUERIT_API_KEY",),
            base_env_var=None,
            default_api_base=self.DEFAULT_API_BASE,
        )
        if not key or not key.strip():
            raise ValueError("Set QUERIT_API_KEY or pass api_key for Querit search.")
        return {
            **{name: value for name, value in headers.items() if name.lower() not in ("authorization", "content-type")},
            "Authorization": f"Bearer {key.strip()}",
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: BaseSearchConfig interface
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        base: Final = (api_base or self.DEFAULT_API_BASE).rstrip("/")
        if base.endswith("/v1/search"):
            return base
        return f"{base}/search" if base.endswith("/v1") else f"{base}/v1/search"

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: HTTP handler requires a JSON dict
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Querit search requires a single non-empty query string.")
        native: Final = {
            key: value
            for key, value in optional_params.items()
            if key in _PASSTHROUGH_PARAMS and (value is not None or key == "contentMaxChars")
        }
        count: Final = optional_params.get("max_results", optional_params.get("count"))
        native_filters: Final = optional_params.get("filters")
        filters: Final = _FILTERS.validate_python(native_filters) if native_filters is not None else {}
        sites: Final = _sites_filter(optional_params.get("search_domain_filter")) if "sites" not in filters else {}
        geo: Final = _country_filter(optional_params.get("country")) if "geo" not in filters else {}
        mapped_filters: Final = {**({"sites": sites} if sites else {}), **({"geo": geo} if geo else {}), **filters}
        return {
            "query": query,
            **({"count": count} if count is not None else {}),
            **({"filters": mapped_filters} if mapped_filters else {}),
            **native,
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        headers: Final = dict(raw_response.headers)
        if not raw_response.is_success:
            raise self.get_error_class(raw_response.text, raw_response.status_code, headers)
        try:
            response: Final = _QueritResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502, message="Querit returned an invalid search response.", headers=headers
            ) from exc
        if response.error_code not in (None, 200):
            raise _search_error(response, raw_response.status_code, headers)
        if response.error_code != 200 or response.results is None:
            raise BaseLLMException(
                status_code=502,
                message=f"Querit returned an incomplete search response.{response.diagnostic_id()}",
                headers=headers,
            )
        try:
            results: Final = _QueritResults.model_validate(response.results)
            cost: Final = _QueritCost.model_validate(response.cost) if response.cost is not None else None
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"Querit returned an invalid search response.{response.diagnostic_id()}",
                headers=headers,
            ) from exc
        return SearchResponse.model_validate(
            {
                "results": [result for result in map(_standard_result, results.result) if result is not None],
                **({"search_id": str(response.search_id)} if response.search_id is not None else {}),
                **({"took": response.took} if response.took is not None else {}),
                **({"cost": cost.model_dump()} if cost is not None else {}),
            }
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str],  # mutable-ok: BaseSearchConfig interface
    ) -> BaseLLMException:
        try:
            status: Final = _QueritStatus.model_validate_json(error_message)
        except ValidationError:
            return _search_error(_QueritStatus(), status_code, headers)
        return _search_error(status, status_code, headers)
