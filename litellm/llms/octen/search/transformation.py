"""
Octen Web Search API, and Web Search Premier with ``tier="premier"``.

Endpoints: POST https://api.octen.ai/search, POST https://api.octen.ai/search-premier
Docs: https://docs.octen.ai/api-reference/search, https://docs.octen.ai/api-reference/search-premier
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_SEARCH_ROUTE: Final = "/search"
_PREMIER_ROUTE: Final = "/search-premier"
_TIER: Final = "tier"
_PREMIER_TIER: Final = "premier"
_BODY_API_KEY: Final = "api_key"
_DROP_PARAMS: Final = "drop_params"


class _OctenResult(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    title: str | None = None
    url: str | None = None
    highlight: str | None = None
    full_content: str | None = None
    time_published: str | None = None
    time_last_crawled: str | None = None


class _OctenData(BaseModel):
    model_config = ConfigDict(frozen=True)

    results: tuple[_OctenResult, ...]


class _OctenSearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    code: int | None = None
    msg: str | None = None
    data: _OctenData | None = None


def _extra_fields(model: BaseModel) -> Mapping[str, object]:
    extra: Final[Mapping[str, object]] = model.model_extra or {}
    return MappingProxyType(dict(extra))


def _reject_country(params: Mapping[str, object]) -> None:
    if "country" in params and not drops_unsupported_params(params.get(_DROP_PARAMS)):
        raise BaseLLMException(
            status_code=400,
            message="Octen has no country filter. Remove `country`, or set `drop_params` to drop it.",
        )


def _reject_unknown_tier(params: Mapping[str, object]) -> None:
    tier: Final = params.get(_TIER)
    if tier is not None and tier != _PREMIER_TIER:
        raise BaseLLMException(
            status_code=400,
            message=f'Octen `tier` takes only "{_PREMIER_TIER}", for Web Search Premier. Remove `tier` for Web Search.',
        )


def _route(params: Mapping[str, object]) -> str:
    return _PREMIER_ROUTE if params.get(_TIER) == _PREMIER_TIER else _SEARCH_ROUTE


def _route_url(api_base: str, route: str) -> str:
    """Put ``route`` on the base's path in place of any route already there, keeping the host and query."""
    parts: Final = urlsplit(api_base)
    path: Final = parts.path.rstrip("/")
    root: Final = next(
        (path.removesuffix(known) for known in (_PREMIER_ROUTE, _SEARCH_ROUTE) if path.endswith(known)), path
    )
    return urlunsplit(parts._replace(path=root + route))


def _mapped_fields(params: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    count: Final = (("count", params["max_results"]),) if "max_results" in params else ()
    domains: Final = (("include_domains", params["search_domain_filter"]),) if "search_domain_filter" in params else ()
    return count + domains


def _highlight(native: object, params: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    """``max_tokens_per_page`` sets ``highlight.max_tokens`` unless a native ``highlight`` sets its own. ``enable`` is
    sent too, because Octen turns highlights off when a ``highlight`` object omits it."""
    if "max_tokens_per_page" not in params:
        return ()
    ceiling: Final = {"enable": True, "max_tokens": params["max_tokens_per_page"]}
    if native is None:
        return (("highlight", ceiling),)
    options: Final = as_str_mapping(native)
    if options is None:
        return ()
    return (("highlight", {**ceiling, **options}),)


def _search_result(result: _OctenResult) -> SearchResult:
    full_content: Final = {"full_content": result.full_content} if result.full_content else {}
    return SearchResult.model_validate(
        {
            **_extra_fields(result),
            **full_content,
            "title": result.title or "",
            "url": result.url or "",
            "snippet": result.highlight or result.full_content or "",
            "date": result.time_published or None,
            "last_updated": result.time_last_crawled or None,
        }
    )


class OctenSearchConfig(BaseSearchConfig):
    OCTEN_API_BASE: Final = "https://api.octen.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Octen"

    def domain_filter_params(self) -> frozenset[str]:
        return frozenset(("search_domain_filter", "include_domains", "exclude_domains"))

    def max_search_domain_filter_entries(self) -> int | None:
        return 1200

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
            key_env_vars=("OCTEN_API_KEY",),
            base_env_var="OCTEN_API_BASE",
            default_api_base=self.OCTEN_API_BASE,
        )
        if not resolved_key:
            raise ValueError("OCTEN_API_KEY is not set. Set `OCTEN_API_KEY` environment variable.")
        return {**headers, "x-api-key": resolved_key, "Content-Type": "application/json"}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: Mapping[str, object],
        data: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        resolved_base: Final = api_base or get_secret_str("OCTEN_API_BASE") or self.OCTEN_API_BASE
        return _route_url(resolved_base, _route(optional_params))

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: Mapping[str, object],
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        """Native Octen params pass through and win over a mapped key of the same name. ``tier`` picks the route."""
        _reject_country(optional_params)
        _reject_unknown_tier(optional_params)
        query_text: Final = " ".join(query) if isinstance(query, list) else query
        blocked: Final = self.get_supported_perplexity_optional_params() | {_BODY_API_KEY, _DROP_PARAMS, _TIER}
        native: Final = {key: value for key, value in optional_params.items() if key not in blocked}
        mapped: Final = dict(_mapped_fields(optional_params))
        highlight: Final = dict(_highlight(native.get("highlight"), optional_params))
        return {**mapped, **native, **highlight, "query": query_text}

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        try:
            parsed: Final = _OctenSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"Octen returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        if parsed.code or parsed.data is None:
            reason: Final = f"failed with code {parsed.code}, msg {parsed.msg!r}" if parsed.code else "returned no data"
            request_id: Final = (parsed.model_extra or {}).get("request_id")
            raise BaseLLMException(
                status_code=502,
                message=f"Octen search {reason}, request_id {request_id!r}",
                headers=dict(raw_response.headers),
            )
        return SearchResponse.model_validate(
            {
                **_extra_fields(parsed),
                "object": "search",
                "results": [_search_result(result) for result in parsed.data.results],
            }
        )
