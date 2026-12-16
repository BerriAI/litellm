"""
WikiVectors Search API.

Endpoint: POST https://wikivectors.com/v1/search
Docs: https://wikivectors.com/docs/search
OpenAPI: https://wikivectors.com/openapi.json
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_API_VERSION: Final = "/v1"
_SEARCH_ROUTE: Final = f"{_API_VERSION}/search"
_KEY_ENV_VARS: Final = ("WIKIVECTORS_KEY", "WIKIVECTORS_API_KEY")
_BASE_ENV_VAR: Final = "WIKIVECTORS_API_BASE"
_BODY_API_KEY: Final = "api_key"
_DROP_PARAMS: Final = "drop_params"
_UNSUPPORTED_UNIFIED_PARAMS: Final = ("country", "search_domain_filter", "max_tokens_per_page")
_RESULT_FIELDS: Final = frozenset({"title", "url", "text", "revised_at", "text_changed_at", "snippet", "date", "last_updated"})
_RESPONSE_FIELDS: Final = frozenset({"results", "object"})


class _WikiVectorsResult(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    title: str | None = None
    url: str | None = None
    permalink: str | None = None
    text: str | None = None
    revised_at: str | None = None
    text_changed_at: str | None = None


class _WikiVectorsSearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    results: tuple[_WikiVectorsResult, ...] = ()


def _extra_fields(model: BaseModel, reserved: frozenset[str]) -> MappingProxyType[str, object]:
    extra: Final[Mapping[str, object]] = model.model_extra or {}
    return MappingProxyType({key: value for key, value in extra.items() if key not in reserved})


def _clean_api_key(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if s.lower() == "bearer":
        return None
    if len(s) >= 7 and s[:6].lower() == "bearer" and s[6].isspace():
        s = s[6:].strip()
    return s or None


def _reject_unsupported_params(params: Mapping[str, object]) -> None:
    if drops_unsupported_params(params.get(_DROP_PARAMS)):
        return
    for name in _UNSUPPORTED_UNIFIED_PARAMS:
        if name in params:
            raise BaseLLMException(
                status_code=400,
                message=f"WikiVectors has no `{name}` filter. Remove `{name}`, or set `drop_params=True` to drop it.",
            )


def _search_result(item: _WikiVectorsResult) -> SearchResult:
    extras: Final = _extra_fields(item, _RESULT_FIELDS)
    permalink: Final = {"permalink": item.permalink} if item.permalink is not None else {}
    return SearchResult.model_validate(
        {
            **extras,
            **permalink,
            "title": item.title or "",
            "url": item.url or item.permalink or "",
            "snippet": item.text or "",
            "date": item.text_changed_at or item.revised_at,
            "last_updated": item.revised_at,
        }
    )


class WikiVectorsSearchConfig(BaseSearchConfig):
    WIKIVECTORS_API_BASE: Final = "https://wikivectors.com"

    @staticmethod
    def ui_friendly_name() -> str:
        return "WikiVectors"

    def domain_filter_params(self) -> frozenset[str]:
        return frozenset()

    def _resolve_api_key(self, caller_api_key: str | None, caller_api_base: str | None) -> str:
        caller_key: Final = _clean_api_key(caller_api_key)
        if caller_key:
            return caller_key
        for env_var in _KEY_ENV_VARS:
            env_key = _clean_api_key(get_secret_str(env_var))
            if env_key:
                self._assert_trusted_api_base_for_server_credential(
                    caller_api_base, self.WIKIVECTORS_API_BASE, _BASE_ENV_VAR, env_var
                )
                return env_key
        raise ValueError(
            "WIKIVECTORS_KEY is not set. Set `WIKIVECTORS_KEY` (or `WIKIVECTORS_API_KEY`) environment variable."
        )

    def validate_environment(
        self,
        headers: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx
        resolved_key: Final = self._resolve_api_key(api_key, api_base)
        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: Mapping[str, object],
        data: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        resolved_base: Final = api_base or get_secret_str(_BASE_ENV_VAR) or self.WIKIVECTORS_API_BASE
        return ensure_api_route(resolved_base.rstrip("/").removesuffix(_API_VERSION), _SEARCH_ROUTE)

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: Mapping[str, object],
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        """
        Unified params -> WikiVectors body: `query` (a list is joined with spaces),
        `max_results` -> `limit` (a native `limit` overrides it). Unsupported unified
        filters (`country`, `search_domain_filter`, `max_tokens_per_page`) raise 400
        unless `drop_params` is set. Native params (`limit`, `min_match`, `max_age_days`,
        `rerank`, `one_per_page`) pass through cleanly.
        """
        _reject_unsupported_params(optional_params)
        query_text: Final = " ".join(query) if isinstance(query, list) else query
        blocked: Final = self.get_supported_perplexity_optional_params() | {_BODY_API_KEY, _DROP_PARAMS}
        native: Final = {key: value for key, value in optional_params.items() if key not in blocked}
        mapped: Final = {"limit": optional_params["max_results"]} if "max_results" in optional_params and "limit" not in native else {}
        return {**mapped, **native, "query": query_text}

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        try:
            parsed: Final = _WikiVectorsSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"WikiVectors returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        return SearchResponse.model_validate(
            {
                **_extra_fields(parsed, _RESPONSE_FIELDS),
                "object": "search",
                "results": [_search_result(item) for item in parsed.results],
            }
        )
