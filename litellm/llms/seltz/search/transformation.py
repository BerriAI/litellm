"""
Seltz Search API.

Endpoint: POST https://api.seltz.ai/v1/search
Docs: https://docs.seltz.ai/api-reference/search?utm_source=litellm&utm_medium=integration&utm_campaign=marketplace
OpenAPI: https://docs.seltz.ai/api-reference/openapi.json?utm_source=litellm&utm_medium=integration&utm_campaign=marketplace
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final

import httpx
from pydantic import AfterValidator, BaseModel, ConfigDict, JsonValue, StrictInt, TypeAdapter, ValidationError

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
_DOCUMENT_FIELDS: Final = frozenset({"url", "content", "published_date", "snippets", "properties"})
_RESPONSE_FIELDS: Final = frozenset({"documents", "request_id", "results", "object"})
_DEFAULT_TOKENS_PER_PAGE: Final = 1024
_TOKENS_PER_PAGE: Final[TypeAdapter[int]] = TypeAdapter(StrictInt | Annotated[str, AfterValidator(int)])
_CHARACTERS_PER_TOKEN: Final = 4
_MIN_CONTENT_CHARACTERS: Final = 100
_MAX_CONTENT_CHARACTERS: Final = 1_000_000


class _SeltzSnippet(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str | None = None


class _SeltzDocument(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    url: str | None = None
    content: str | None = None
    published_date: str | None = None
    snippets: tuple[_SeltzSnippet, ...] = ()
    properties: Mapping[str, JsonValue] | None = None


class _SeltzSearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    documents: tuple[_SeltzDocument, ...] = ()
    request_id: str | None = None


def _extra_fields(model: BaseModel, reserved: frozenset[str]) -> MappingProxyType[str, object]:
    extra: Final[Mapping[str, object]] = model.model_extra or {}
    return MappingProxyType({key: value for key, value in extra.items() if key not in reserved})


def _tokens_per_page(params: Mapping[str, object]) -> int:
    requested: Final = params.get("max_tokens_per_page")
    if requested is None:
        return _DEFAULT_TOKENS_PER_PAGE
    try:
        return _TOKENS_PER_PAGE.validate_python(requested)
    except ValidationError as exc:
        raise BaseLLMException(
            status_code=400, message=f"max_tokens_per_page must be an integer, got {requested!r}"
        ) from exc


def _content_characters(params: Mapping[str, object]) -> int:
    return min(max(_tokens_per_page(params) * _CHARACTERS_PER_TOKEN, _MIN_CONTENT_CHARACTERS), _MAX_CONTENT_CHARACTERS)


def _bounded_fields(fields: object, characters: int) -> tuple[tuple[str, object], ...]:
    """Seltz returns page text when ``fields`` is absent, sets neither ``content`` nor ``snippets`` (null counts as
    unset), or sets ``content`` to true or to options, so the ceiling goes into ``content`` in exactly those cases."""
    ceiling: Final = {"max_characters_per_result": characters}
    if fields is None:
        return (("fields", {"content": ceiling}),)
    selected: Final = as_str_mapping(fields)
    if selected is None:
        return ()
    content: Final = selected.get("content")
    if content is True or (content is None and selected.get("snippets") is None):
        return (("fields", {**selected, "content": ceiling}),)
    options: Final = as_str_mapping(content)
    if options is None:
        return ()
    return (("fields", {**selected, "content": {**ceiling, **options}}),)


def _mapped_fields(params: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    max_results: Final = (("max_results", params["max_results"]),) if "max_results" in params else ()
    domains: Final = (("include_domains", params["search_domain_filter"]),) if "search_domain_filter" in params else ()
    return max_results + domains


def _reject_country(params: Mapping[str, object]) -> None:
    if "country" in params and not drops_unsupported_params(params.get(_DROP_PARAMS)):
        raise BaseLLMException(
            status_code=400,
            message="Seltz has no country filter. Remove `country`, or set `drop_params` to drop it.",
        )


def _search_result(document: _SeltzDocument) -> SearchResult:
    passages: Final = tuple(snippet.text for snippet in document.snippets if snippet.text)
    content: Final = {"content": document.content} if passages and document.content is not None else {}
    properties: Final = {"properties": document.properties} if document.properties is not None else {}
    return SearchResult.model_validate(
        {
            **_extra_fields(document, _DOCUMENT_FIELDS),
            **content,
            **properties,
            "title": document.url or "",
            "url": document.url or "",
            "snippet": "\n".join(passages) if passages else document.content or "",
            "date": document.published_date,
            "last_updated": None,
        }
    )


class SeltzSearchConfig(BaseSearchConfig):
    SELTZ_API_BASE: Final = "https://api.seltz.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Seltz"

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
            key_env_vars=("SELTZ_API_KEY",),
            base_env_var="SELTZ_API_BASE",
            default_api_base=self.SELTZ_API_BASE,
        )
        if not resolved_key:
            raise ValueError("SELTZ_API_KEY is not set. Set `SELTZ_API_KEY` environment variable.")
        return {**headers, "x-api-key": resolved_key, "Content-Type": "application/json"}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        resolved_base: Final = api_base or get_secret_str("SELTZ_API_BASE") or self.SELTZ_API_BASE
        return ensure_api_route(resolved_base.rstrip("/").removesuffix(_API_VERSION), _SEARCH_ROUTE)

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: dict[str, object],  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        """
        Unified params -> Seltz body: ``query`` (a list is joined with spaces), ``max_results`` kept,
        ``search_domain_filter`` -> ``include_domains``, ``max_tokens_per_page`` (1024 when unset, the unified
        search API's documented default) -> a per-result content ceiling of 4 characters a token within Seltz's
        100 to 1,000,000 range, also set inside a native ``fields`` that returns page text without its own
        ceiling. ``country`` has no Seltz field, so it is a 400 unless ``drop_params`` drops it. Native params
        (``scope``, ``tier``, ``exclude_domains``, ``from_date``, ``to_date``, ``fields``, ``include_domains``) pass
        through and override a mapped key of the same name.
        ``tier`` is forwarded as written. Seltz matches it without case or surrounding whitespace.
        """
        _reject_country(optional_params)
        query_text: Final = " ".join(query) if isinstance(query, list) else query
        blocked: Final = self.get_supported_perplexity_optional_params() | {_BODY_API_KEY, _DROP_PARAMS}
        native: Final = {key: value for key, value in optional_params.items() if key not in blocked}
        mapped: Final = {key: value for key, value in _mapped_fields(optional_params) if key not in native}
        fields: Final = dict(_bounded_fields(native.get("fields"), _content_characters(optional_params)))
        return {**mapped, **native, **fields, "query": query_text}

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        try:
            parsed: Final = _SeltzSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"Seltz returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        request_id: Final = {"request_id": parsed.request_id} if parsed.request_id is not None else {}
        return SearchResponse.model_validate(
            {
                **_extra_fields(parsed, _RESPONSE_FIELDS),
                **request_id,
                "object": "search",
                "results": [_search_result(document) for document in parsed.documents],
            }
        )
