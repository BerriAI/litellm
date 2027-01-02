"""
Calls a search tool registered on a LiteLLM proxy.
Endpoint: POST <proxy>/search/{search_tool_name}, or POST <proxy>/search with search_tool_name in the body
for a name holding a "/", since the proxy decodes %2F before matching the one-segment path route.
"""

from __future__ import annotations

from typing import Annotated, Final
from urllib.parse import urlsplit, urlunsplit

import httpx2 as httpx
from pydantic import Field, TypeAdapter, ValidationError

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, ensure_api_route, join_api_base
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse
from litellm.llms.litellm_proxy.search.cost_calculator import LITELLM_PROXY_REPORTED_COST_PARAM
from litellm.secret_managers.main import get_secret_str
from litellm.types.proxy.auth.special_headers import SpecialHeaders

_SEARCH_TOOL_NAME: Final = "search_tool_name"
_FORWARDED_LITELLM_PARAMS: Final = frozenset((_SEARCH_TOOL_NAME,))
_UNROUTABLE_TOOL_NAMES: Final = frozenset(("", ".", ".."))
_COST_HEADER: Final = "x-litellm-response-cost"
_HEADERS_REPLACING_THE_TOOL_KEY: Final = frozenset(
    (SpecialHeaders.openai_authorization.value.lower(), SpecialHeaders.custom_litellm_api_key.value.lower())
)
_REPORTED_COST: Final[TypeAdapter[float]] = TypeAdapter(Annotated[float, Field(ge=0, allow_inf_nan=False)])


class LiteLLMProxySearchConfig(BaseSearchConfig):
    @staticmethod
    def ui_friendly_name() -> str:
        return "LiteLLM Proxy"

    def forwarded_litellm_params(self) -> frozenset[str]:
        return _FORWARDED_LITELLM_PARAMS

    def dashboard_configurable(self) -> bool:
        return False

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig.validate_environment signature
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.validate_environment signature
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx as headers
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("LITELLM_PROXY_API_KEY",),
            base_env_var="LITELLM_PROXY_API_BASE",
            default_api_base=None,
        )
        auth: Final = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else {}
        caller_headers: Final = {
            name: value
            for name, value in headers.items()
            if not (auth and name.lower() in _HEADERS_REPLACING_THE_TOOL_KEY)
        }
        return {**caller_headers, "Content-Type": "application/json", **auth}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig.get_complete_url signature
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.get_complete_url signature
    ) -> str:
        resolved_base: Final = api_base or get_secret_str("LITELLM_PROXY_API_BASE")
        if not resolved_base:
            raise _bad_request(
                "Set api_base (or the LITELLM_PROXY_API_BASE environment variable) to the LiteLLM proxy URL."
            )
        tool_name: Final = optional_params.get(_SEARCH_TOOL_NAME)
        if not isinstance(tool_name, str) or tool_name in _UNROUTABLE_TOOL_NAMES:
            raise _bad_request(
                "Set search_tool_name to the name of a search tool registered on the LiteLLM proxy, "
                "in the call or in the litellm_params of a litellm_proxy search tool."
            )
        base: Final = urlsplit(resolved_base)
        tool_url: Final = _tool_url(urlunsplit(base._replace(query="", fragment="")), tool_name)
        return urlunsplit(urlsplit(tool_url)._replace(query=base.query, fragment=base.fragment))

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig.transform_search_request signature
        optional_params: dict[str, object],  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.transform_search_request signature
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        keeps_tool_name: Final = _names_tool_in_body(optional_params.get(_SEARCH_TOOL_NAME))
        return {
            "query": query,
            **{key: value for key, value in optional_params.items() if keeps_tool_name or key != _SEARCH_TOOL_NAME},
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.transform_search_response signature
    ) -> SearchResponse:
        logging_obj.optional_params = {  # rebind-ok: the search cost calculator reads optional_params for its cost
            **logging_obj.optional_params,  # pyright: ignore[reportUnknownMemberType]  # Logging leaves it an untyped dict
            LITELLM_PROXY_REPORTED_COST_PARAM: _reported_cost(raw_response),
        }
        return SearchResponse.model_validate_json(raw_response.content)


def _reported_cost(raw_response: httpx.Response) -> float | None:
    try:
        return _REPORTED_COST.validate_python(raw_response.headers.get(_COST_HEADER))
    except ValidationError:
        return None


def _tool_url(base_url: str, tool_name: str) -> str:
    if _names_tool_in_body(tool_name):
        return ensure_api_route(base_url, "search")
    tool_segment: Final = encode_url_path_segment(tool_name, field_name=_SEARCH_TOOL_NAME)
    tool_route: Final = f"search/{tool_segment}"
    base_path: Final = urlsplit(base_url.rstrip("/")).path
    if base_path.endswith("/search") and not base_path.endswith(f"/{tool_route}"):
        return join_api_base(base_url, tool_segment)
    return ensure_api_route(base_url, tool_route)


def _names_tool_in_body(tool_name: object) -> bool:
    return isinstance(tool_name, str) and "/" in tool_name


def _bad_request(message: str) -> BadRequestError:
    return BadRequestError(message=message, model="litellm_proxy/search", llm_provider="litellm_proxy")
