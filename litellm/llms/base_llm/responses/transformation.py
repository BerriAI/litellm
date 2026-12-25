import types
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, cast, get_args

import httpx

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.openai import (
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamingResponse,
)
from litellm.types.responses.main import *
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    from ..chat.transformation import BaseLLMException as _BaseLLMException

    LiteLLMLoggingObj = _LiteLLMLoggingObj
    BaseLLMException = _BaseLLMException
else:
    LiteLLMLoggingObj = Any
    BaseLLMException = Any

ReasoningSummaryLevel: TypeAlias = Literal["auto", "concise", "detailed"]
ReasoningFieldValues: TypeAlias = Mapping[str, frozenset[str | None] | None]
REASONING_SUMMARY_VALUES: Final = frozenset((*get_args(ReasoningSummaryLevel), None))
SUMMARY_ONLY_REASONING_FIELD_VALUES: Final[ReasoningFieldValues] = types.MappingProxyType(
    {"summary": REASONING_SUMMARY_VALUES}
)
STANDARD_MODE_WITHOUT_CONTEXT_REASONING_FIELD_VALUES: Final[ReasoningFieldValues] = types.MappingProxyType(
    {**SUMMARY_ONLY_REASONING_FIELD_VALUES, "mode": frozenset({"standard"})}
)
STANDARD_MODE_REASONING_FIELD_VALUES: Final[ReasoningFieldValues] = types.MappingProxyType(
    {**STANDARD_MODE_WITHOUT_CONTEXT_REASONING_FIELD_VALUES, "context": None}
)
ANY_REASONING_FIELD_VALUES: Final[ReasoningFieldValues] = types.MappingProxyType(
    {**SUMMARY_ONLY_REASONING_FIELD_VALUES, "mode": None, "context": None, "experimental": None}
)


def _without_custom_tool_call_namespace(item: object) -> object:
    fields: Final = as_str_mapping(item)
    if not isinstance(fields, dict) or fields.get("type") != "custom_tool_call":
        return item
    return {key: value for key, value in fields.items() if key != "namespace"}


def _strip_custom_tool_call_namespace(request_input: object) -> object:
    items: Final = as_object_list(request_input)
    return request_input if items is None else [_without_custom_tool_call_namespace(item) for item in items]


class BaseResponsesAPIConfig(ABC):
    def __init__(self):
        pass

    @property
    @abstractmethod
    def custom_llm_provider(self) -> LlmProviders:
        pass

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("__")
            and not k.startswith("_abc")
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                ),
            )
            and v is not None
        }

    def supports_native_file_search(self) -> bool:
        """Return True if this provider handles the file_search tool natively.

        Override in provider subclasses that support file_search without
        LiteLLM emulation (e.g. OpenAI, Azure OpenAI).
        """
        return False

    def supports_encrypted_agent_messages(self) -> bool:
        return False

    def supports_streamed_retrieval(self) -> bool:
        return self.custom_llm_provider in (LlmProviders.OPENAI, LlmProviders.AZURE, LlmProviders.AZURE_AI)

    def requires_bracketed_include(self) -> bool:
        return self.custom_llm_provider in (
            LlmProviders.OPENAI,
            LlmProviders.AZURE,
            LlmProviders.AZURE_AI,
            LlmProviders.VOLCENGINE,
        )

    def sign_request(
        self,
        headers: dict,
        optional_params: dict[str, object],
        request_data: dict[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes | None]:
        """Sign the request after the body is finalized.

        Default is a no-op (returns headers unchanged, no signed body). Providers
        whose endpoint requires request signing (e.g. Bedrock Mantle SigV4)
        override this and return the signed body bytes so the handler sends those
        exact bytes.
        """
        return headers, None

    def sign_stored_response_request(
        self,
        method: str,
        url: str,
        headers: dict[str, object],  # mutable-ok: the HTTP handler sends this dict
        litellm_params: GenericLiteLLMParams,
        body: bytes = b"",
    ) -> dict[str, object]:  # mutable-ok: the HTTP handler sends this dict
        """Sign a retrieve, delete, cancel, or list-input-items request. ``url`` carries the final query string."""
        return headers

    @abstractmethod
    def get_supported_openai_params(self, model: str) -> list[str]:
        pass

    def auto_reasoning_summary(self) -> ReasoningSummaryLevel:
        """The ``reasoning.summary`` LiteLLM's opt-in auto summary asks this provider for."""
        return "detailed"

    def reasoning_field_values(self) -> ReasoningFieldValues | None:
        return None

    def deployment_names_wrap_openai_models(self) -> bool:
        return False

    def starts_background_runs(self, model: str, api_base: str | None) -> bool:
        return False

    def unresolved_model_reasoning_field_values(self, model: str) -> ReasoningFieldValues | None:
        return None

    def ignores_unsupported_reasoning_fields(self) -> bool:
        return False

    @abstractmethod
    def map_openai_params(
        self,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        pass

    @abstractmethod
    def validate_environment(
        self, headers: dict[str, object], model: str, litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, str]:
        return {}

    def pin_provider_owned_headers(
        self,
        headers: dict[str, object],  # mutable-ok: legacy HTTP handler methods require a dict of headers
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, object]:  # mutable-ok: legacy HTTP handler methods require a dict of headers
        """Runs after caller extra_headers are merged, so a provider can keep headers the caller must not replace."""
        return headers

    @abstractmethod
    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        if api_base is None:
            raise ValueError("api_base is required")
        return api_base

    @abstractmethod
    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> dict[str, object]:
        pass

    async def async_transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> dict[str, object]:
        return self.transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    @abstractmethod
    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        pass

    @abstractmethod
    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: dict,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIStreamingResponse:
        """
        Transform a parsed streaming response chunk into a ResponsesAPIStreamingResponse
        """

    #########################################################
    ########## DELETE RESPONSE API TRANSFORMATION ##############
    #########################################################
    @abstractmethod
    def transform_delete_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, object]]:
        pass

    @abstractmethod
    def transform_delete_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> DeleteResponseResult:
        pass

    #########################################################
    ########## END DELETE RESPONSE API TRANSFORMATION #######
    #########################################################

    #########################################################
    ########## GET RESPONSE API TRANSFORMATION ###############
    #########################################################
    @abstractmethod
    def transform_get_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, str]]:
        pass

    @abstractmethod
    def transform_get_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        pass

    #########################################################
    ########## LIST INPUT ITEMS API TRANSFORMATION ##########
    #########################################################
    @abstractmethod
    def transform_list_input_items_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
        after: str | None = None,
        before: str | None = None,
        include: list[str] | None = None,
        limit: int = 20,
        order: Literal["asc", "desc"] = "desc",
    ) -> tuple[str, dict[str, object]]:
        pass

    @abstractmethod
    def transform_list_input_items_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> dict[str, object]:
        pass

    #########################################################
    ########## END GET RESPONSE API TRANSFORMATION ##########
    #########################################################

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        from ..chat.transformation import BaseLLMException

        raise BaseLLMException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
    ) -> bool:
        """Returns True if litellm should fake a stream for the given model and stream value"""
        return False

    def may_answer_stream_with_json(self) -> bool:
        return False

    def supports_native_websocket(self) -> bool:
        """
        Returns True if the provider has a native WebSocket endpoint for Responses API.

        Providers with native websocket support can connect directly to wss:// endpoints.
        Providers without native support will use the ManagedResponsesWebSocketHandler
        which makes HTTP streaming calls and forwards events over the websocket.

        Default: False (use managed websocket handler)
        """
        return False

    def get_websocket_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Return the wss:// URL for the provider's native Responses WebSocket endpoint.

        Defaults to converting the HTTP URL from get_complete_url. Providers whose
        WebSocket path differs from their HTTP path (e.g. Azure uses
        /openai/v1/responses without api-version) should override this.
        """
        http_url: Final = self.get_complete_url(api_base=api_base, litellm_params=litellm_params)
        return http_url.replace("https://", "wss://").replace("http://", "ws://")

    def model_in_websocket_url(self) -> bool:
        """
        Return True if the model should be appended as a ?model= query param to
        the WebSocket URL. Providers that identify the model via the request body
        (e.g. Azure Responses API) should override this to return False.
        """
        return True

    #########################################################
    ########## CANCEL RESPONSE API TRANSFORMATION ##########
    #########################################################
    @abstractmethod
    def transform_cancel_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, object]]:
        pass

    @abstractmethod
    def transform_cancel_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        pass

    #########################################################
    ########## END CANCEL RESPONSE API TRANSFORMATION #######
    #########################################################

    #########################################################
    ########## COMPACT RESPONSE API TRANSFORMATION ##########
    #########################################################
    @abstractmethod
    def transform_compact_response_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, object]]:
        pass

    @abstractmethod
    def transform_compact_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        pass

    #########################################################
    ########## END COMPACT RESPONSE API TRANSFORMATION ######
    #########################################################

    @staticmethod
    def strip_custom_tool_call_namespace_from_responses_input(
        input: str | ResponseInputParam,
    ) -> str | ResponseInputParam:
        """
        Remove ``namespace`` from ``custom_tool_call`` input items.
        """
        if not isinstance(input, list):
            return input
        return cast(ResponseInputParam, [_without_custom_tool_call_namespace(item) for item in input])

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: GenericLiteLLMParams,
    ) -> Mapping[str, object]:
        return extra_body

    @staticmethod
    def normalize_responses_api_request_dict(data: dict[str, object]) -> dict[str, object]:
        """Apply provider-agnostic fixes to an outbound Responses API request dict."""
        if not isinstance(data, dict) or "input" not in data:
            return data
        return {**data, "input": _strip_custom_tool_call_namespace(data["input"])}
