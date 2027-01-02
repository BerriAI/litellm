import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, cast
from urllib.parse import unquote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_logger
from litellm.constants import AZURE_DEFAULT_RESPONSES_API_VERSION
from litellm.litellm_core_utils.core_helpers import dict_from_pairs
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    prompt_cache_breakpoint_within,
)
from litellm.litellm_core_utils.url_utils import encode_url_path_segment
from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
from litellm.llms.azure.common_utils import BaseAzureLLM
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.llms.base_llm.chat.transformation import BaseLLMException, RelayOnlyBodyLLMException
from litellm.llms.base_llm.responses.transformation import SUMMARY_ONLY_REASONING_FIELD_VALUES, ReasoningFieldValues
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig, list_input_items_query_params
from litellm.types.llms.openai import *
from litellm.types.responses.main import *
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_DECODED_JSON: Final = TypeAdapter(object)
_AZURE_RESPONSES_PROMPT_CACHE_BREAKPOINT: Final = TypeAdapter(AzureResponsesPromptCacheBreakpoint)


_DATED_GA_API_VERSION: Final = re.compile(r"\d{4}-\d{2}-\d{2}")
_FOUNDRY_PROJECT_V1_RESPONSES_PATH: Final = re.compile(r"/api/projects/[^/]+/openai/v1/responses$")
_DATED_API_VERSION: Final = re.compile(r"\d{4}-\d{2}-\d{2}(?:-preview)?")
_MIN_RESPONSES_API_DATE: Final = "2025-03-01"


def _predates_responses_api(api_version: str | None) -> bool:
    return (
        api_version is not None
        and _DATED_API_VERSION.fullmatch(api_version) is not None
        and api_version[:10] < _MIN_RESPONSES_API_DATE
    )


def _query_param(params: Mapping[str, str], name: str) -> str | None:
    return params.get(name)


def _str_param(litellm_params: Mapping[str, object], key: str) -> str | None:
    value: Final = litellm_params.get(key)
    return value if isinstance(value, str) and value else None


def _resolve_responses_api_version(api_base: str | None, litellm_params: Mapping[str, object]) -> str | None:
    responses_api_version: Final = _str_param(litellm_params, "responses_api_version")
    if responses_api_version is not None:
        return responses_api_version
    api_version: Final = _str_param(litellm_params, "api_version")
    if api_base is not None and "api-version" in httpx.URL(api_base).params:
        return api_version
    if _predates_responses_api(api_version):
        return None
    if api_version is not None and _DATED_GA_API_VERSION.fullmatch(api_version):
        return AZURE_DEFAULT_RESPONSES_API_VERSION
    return api_version


_DEPLOYMENT_SCOPED_PATH: Final = re.compile(r"/openai/deployments/[^/]+(?:/.*)?$")
_DEPLOYMENT_IN_PATH: Final = re.compile(r"/openai/deployments/([^/]+)")


class _ConfiguredBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    api_base: object = None
    base_url: object = None


def _deployment_named_by_base(litellm_params: object) -> str | None:
    configured: Final = _ConfiguredBase.model_validate(litellm_params)
    host: Final = next((h for h in (configured.api_base, configured.base_url) if isinstance(h, str) and h), None)
    base: Final = BaseAzureLLM.resolve_azure_api_base(host)
    named: Final = None if base is None else _DEPLOYMENT_IN_PATH.search(urlsplit(base).path)
    return None if named is None else unquote(named.group(1))


def _resource_level_base(api_base: str) -> str:
    parts: Final = urlsplit(api_base)
    return parts._replace(path=_DEPLOYMENT_SCOPED_PATH.sub("", parts.path)).geturl()


def _v1_responses_url(api_base: str) -> httpx.URL:
    parsed_url: Final = httpx.URL(api_base)
    path: Final = _DEPLOYMENT_SCOPED_PATH.sub("", parsed_url.path).rstrip("/")
    root: Final = next(
        (
            path.removesuffix(route)
            for route in ("/openai/v1/responses", "/openai/responses", "/openai/v1")
            if path.endswith(route)
        ),
        path,
    )
    return parsed_url.copy_with(path=f"{root}/openai/v1/responses", query=None)


def _with_responses_api_version(api_base: str | None, litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({**litellm_params, "api_version": _resolve_responses_api_version(api_base, litellm_params)})


def _without_rejected_api_version(url: str, api_version: str | None) -> str:
    parsed_url: Final = httpx.URL(url)
    if not (
        BaseAzureLLM.is_api_version_opt_out(api_version) or _FOUNDRY_PROJECT_V1_RESPONSES_PATH.search(parsed_url.path)
    ):
        return url
    return str(parsed_url.copy_with(params=parsed_url.params.remove("api-version")))


_AZURE_REJECTED_INPUT_FIELDS: Final = MappingProxyType(
    {"message": frozenset({"status"}), "reasoning": frozenset({"status"})}
)
_AZURE_REJECTED_INPUT_FIELDS_UNDER_DROP_PARAMS: Final = MappingProxyType(
    {**_AZURE_REJECTED_INPUT_FIELDS, "reasoning": frozenset({"status", "content"})}
)


def _without_fields_azure_rejects(item: object, rejected_fields: Mapping[str, frozenset[str]]) -> object:
    if not is_str_keyed_mapping(item):
        return item
    rejected: Final = rejected_fields.get(str(item.get("type")), frozenset())
    return {key: value for key, value in item.items() if key not in rejected} if rejected else item


class AzureOpenAIResponsesAPIConfig(OpenAIResponsesAPIConfig):
    error_exception_class: ClassVar[type[BaseLLMException]] = RelayOnlyBodyLLMException

    # Parameters not supported by Azure Responses API
    AZURE_UNSUPPORTED_PARAMS = ["context_management"]

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.AZURE

    def starts_background_runs(self, model: str, api_base: str | None) -> bool:
        return True

    @staticmethod
    def _is_gpt_5_model(model: str) -> bool:
        return AzureOpenAIGPT5Config.is_model_gpt_5_model(model)

    def _prompt_cache_breakpoint_to_wire(
        self, litellm_params: GenericLiteLLMParams, reads_breakpoints: bool, known_support: bool | None
    ) -> Callable[[object], object]:
        if reads_breakpoints or known_support is True:
            return partial(prompt_cache_breakpoint_within, _AZURE_RESPONSES_PROMPT_CACHE_BREAKPOINT)
        return super()._prompt_cache_breakpoint_to_wire(litellm_params, reads_breakpoints, known_support)

    @staticmethod
    def _supports_reasoning_effort_none(model: str) -> bool:
        return AzureOpenAIGPT5Config.supports_reasoning_effort_level(model, "none")

    @staticmethod
    def _effort_level_is_disabled(model: str, level: str) -> bool:
        return AzureOpenAIGPT5Config.row_disables_reasoning_effort_level(model, level)

    @staticmethod
    def _effort_resolves_to_none(model: str, effort: str | None) -> bool:
        return AzureOpenAIGPT5Config.effort_resolves_to_none(model, effort)

    def deployment_names_wrap_openai_models(self) -> bool:
        return True

    def unresolved_model_reasoning_field_values(self, model: str) -> ReasoningFieldValues | None:
        return SUMMARY_ONLY_REASONING_FIELD_VALUES if self._is_gpt_5_model(model) else None

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Azure Responses API does not support context_management (compaction).
        """
        base_supported_params: Final = super().get_supported_openai_params(model)
        return [param for param in base_supported_params if param not in self.AZURE_UNSUPPORTED_PARAMS]

    def validate_environment(self, headers: dict, model: str, litellm_params: GenericLiteLLMParams | None) -> dict:
        return BaseAzureLLM.base_validate_azure_environment(headers=headers, litellm_params=litellm_params)

    def get_stripped_model_name(self, model: str) -> str:
        return (
            model.replace("responses/", "")
            .replace("o_series/", "")
            .replace("azure_ai/", "")
            .replace(AzureOpenAIGPT5Config.GPT5_SERIES_ROUTE, "")
        )

    def _validate_input_param(
        self, input: str | ResponseInputParam, *, drop_params: bool = False
    ) -> str | ResponseInputParam:
        validated_input: Final = super()._validate_input_param(input, drop_params=drop_params)
        if not isinstance(validated_input, list):
            return validated_input
        rejected_fields: Final = (
            _AZURE_REJECTED_INPUT_FIELDS_UNDER_DROP_PARAMS if drop_params else _AZURE_REJECTED_INPUT_FIELDS
        )
        sanitized_items: Final = [_without_fields_azure_rejects(item, rejected_fields) for item in validated_input]
        return cast("ResponseInputParam", sanitized_items)  # cast-ok: items keep their shape minus rejected fields

    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> dict:
        """No transform applied since inputs are in OpenAI spec already"""
        stripped_model_name: Final = self.get_stripped_model_name(model)

        # Azure Responses API requires flattened tools (params at top level, not nested in 'function')
        if "tools" in response_api_optional_request_params and isinstance(
            response_api_optional_request_params["tools"], list
        ):
            new_tools: Final[list[object]] = []
            for tool in response_api_optional_request_params["tools"]:
                if isinstance(tool, dict) and "function" in tool:
                    new_tool: dict[object, object] = deepcopy(tool)
                    function_data = new_tool.pop("function")
                    new_tool.update(dict_from_pairs(function_data))
                    new_tools.append(new_tool)
                else:
                    new_tools.append(tool)
            response_api_optional_request_params["tools"] = new_tools

        return super().transform_responses_api_request(
            model=stripped_model_name,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def model_sent_upstream(self, model: str, litellm_params: GenericLiteLLMParams) -> str:
        return _deployment_named_by_base(litellm_params) or model

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Constructs a complete URL for the API request.

        Args:
        - api_base: Base URL, e.g.,
            "https://litellm8397336933.openai.azure.com"
            OR
            "https://litellm8397336933.openai.azure.com/openai/responses?api-version=2024-05-01-preview"
        - model: Model name.
        - optional_params: Additional query parameters, including "api_version".
        - stream: If streaming is required (optional).

        Returns:
        - A complete URL string, e.g.,
        "https://litellm8397336933.openai.azure.com/openai/responses?api-version=2024-05-01-preview"
        """
        configured_base: Final = BaseAzureLLM.resolve_azure_api_base(api_base)
        base: Final = None if configured_base is None else _resource_level_base(configured_base)
        parsed_url: Final = httpx.URL(base) if base is not None else None
        resolved_api_base: Final = (
            str(parsed_url.copy_with(params=parsed_url.params.remove("api-version")))
            if parsed_url is not None
            and (
                _predates_responses_api(_query_param(parsed_url.params, "api-version"))
                or _str_param(litellm_params, "responses_api_version") is not None
            )
            else base
        )
        responses_params: Final = _with_responses_api_version(resolved_api_base, litellm_params)
        parsed_base: Final = urlsplit(resolved_api_base or "")
        path: Final = parsed_base.path.rstrip("/")
        api_version: Final = _str_param(responses_params, "api_version")
        if path.endswith(("/openai/v1", "/openai/v1/responses")) or BaseAzureLLM.is_api_version_opt_out(api_version):
            responses_path: Final = (
                f"{path}/responses" if path.endswith("/openai/v1") else path.removesuffix("/openai/responses")
            )
            return _without_rejected_api_version(
                BaseAzureLLM.get_base_azure_url(
                    api_base=parsed_base._replace(path=responses_path).geturl(),
                    litellm_params=responses_params,
                    route="/openai/v1/responses",
                    default_api_version=AZURE_DEFAULT_RESPONSES_API_VERSION,
                ),
                api_version,
            )

        return _without_rejected_api_version(
            BaseAzureLLM.get_base_azure_url(
                api_base=resolved_api_base,
                litellm_params=responses_params,
                route="/openai/responses",
                default_api_version=AZURE_DEFAULT_RESPONSES_API_VERSION,
            ),
            api_version,
        )

    def supports_native_websocket(self) -> bool:
        return True

    def get_websocket_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Azure Responses WebSocket endpoint is at /openai/v1/responses with no
        api-version query param. Auth is via Authorization header, model is sent
        in the response.create body — not the URL.
        """
        if api_base is None:
            raise ValueError("api_base is required for Azure WebSocket")

        v1_url: Final = _v1_responses_url(api_base)
        return str(v1_url.copy_with(scheme="wss" if v1_url.scheme == "https" else "ws"))

    def model_in_websocket_url(self) -> bool:
        # Azure sends the model in the response.create body, not the URL
        return False

    def compact_url(self, api_base: str) -> str:
        params: Final = httpx.URL(api_base).params
        api_version: Final = next(iter(params.get_list("api-version")), None)
        v1_params: Final = params if BaseAzureLLM.is_azure_v1_api_version(api_version) else params.remove("api-version")
        return super().compact_url(str(_v1_responses_url(api_base).copy_with(params=v1_params)))

    #########################################################
    ########## DELETE RESPONSE API TRANSFORMATION ##############
    #########################################################
    def _construct_url_for_response_id_in_path(self, api_base: str, response_id: str, path_suffix: str = "") -> str:
        """
        Constructs a URL for the API request with the response_id in the path.
        """
        from urllib.parse import urlparse, urlunparse

        # Parse the URL to separate its components
        parsed_url: Final = urlparse(api_base)

        # Insert the response_id at the end of the path component
        # Remove trailing slash if present to avoid double slashes
        path: Final = parsed_url.path.rstrip("/")
        encoded_response_id: Final = encode_url_path_segment(response_id, field_name="response_id")
        new_path: Final = f"{path}/{encoded_response_id}{path_suffix}"

        # Reconstruct the URL with all original components but with the modified path
        constructed_url: Final = urlunparse(
            (
                parsed_url.scheme,  # http, https
                parsed_url.netloc,  # domain name, port
                new_path,
                parsed_url.params,  # parameters
                parsed_url.query,  # query string
                parsed_url.fragment,  # fragment
            )
        )
        return constructed_url

    def transform_delete_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> tuple[str, dict[str, object]]:
        """
        Transform the delete response API request into a URL and data

        Azure OpenAI API expects the following request:
        - DELETE /openai/responses/{response_id}?api-version=xxx

        This function handles URLs with query parameters by inserting the response_id
        at the correct location (before any query parameters).
        """
        delete_url: Final = self._construct_url_for_response_id_in_path(api_base=api_base, response_id=response_id)

        verbose_logger.debug("delete response url=%s", delete_url)
        return delete_url, {}

    #########################################################
    ########## GET RESPONSE API TRANSFORMATION ###############
    #########################################################
    def transform_get_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> tuple[str, dict[str, str]]:
        """
        Transform the get response API request into a URL and data

        OpenAI API expects the following request
        - GET /v1/responses/{response_id}
        """
        get_url: Final = self._construct_url_for_response_id_in_path(api_base=api_base, response_id=response_id)
        data: Final[dict[str, str]] = {}
        verbose_logger.debug("get response url=%s", get_url)
        return get_url, data

    def transform_list_input_items_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
        after: str | None = None,
        before: str | None = None,
        include: list[str] | None = None,
        limit: int = 20,
        order: Literal["asc", "desc"] = "desc",
    ) -> tuple[str, dict[str, object]]:
        url: Final = self._construct_url_for_response_id_in_path(
            api_base=api_base, response_id=response_id, path_suffix="/input_items"
        )
        verbose_logger.debug("list input items url=%s", url)
        return url, list_input_items_query_params(after=after, before=before, include=include, limit=limit, order=order)

    #########################################################
    ########## CANCEL RESPONSE API TRANSFORMATION ##########
    #########################################################
    def transform_cancel_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> tuple[str, dict[str, object]]:
        """
        Transform the cancel response API request into a URL and data

        Azure OpenAI API expects the following request:
        - POST /openai/responses/{response_id}/cancel?api-version=xxx

        This function handles URLs with query parameters by inserting the response_id
        at the correct location (before any query parameters).
        """
        cancel_url: Final = self._construct_url_for_response_id_in_path(
            api_base=api_base, response_id=response_id, path_suffix="/cancel"
        )

        data: Final[dict[str, object]] = {}
        verbose_logger.debug("cancel response url=%s", cancel_url)
        return cancel_url, data

    def transform_cancel_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """
        Transform the cancel response API response into a ResponsesAPIResponse
        """
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            from litellm.llms.azure.chat.gpt_transformation import AzureOpenAIError

            raise AzureOpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        return ResponsesAPIResponse.model_validate(raw_response_json)
