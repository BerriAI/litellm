import types
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

import httpx

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.google_genai.main import (
        GenerateContentConfigDict,
        GenerateContentContentListUnionDict,
        GenerateContentResponse,
        ToolConfigDict,
    )
else:
    GenerateContentConfigDict = Any
    GenerateContentContentListUnionDict = Any
    GenerateContentResponse = Any
    LiteLLMLoggingObj = Any
    ToolConfigDict = Any

from litellm.types.router import GenericLiteLLMParams

GENERATE_CONTENT_REQUEST_TOP_LEVEL_FIELDS: Final = (
    "safetySettings",
    "toolConfig",
    "cachedContent",
    "labels",
    "continuationToken",
)


class BaseGoogleGenAIGenerateContentConfig(ABC):
    """Base configuration class for Google GenAI generate_content functionality"""

    def __init__(self):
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

    @abstractmethod
    def get_supported_generate_content_optional_params(self, model: str) -> list[str]:
        """
        Get the list of supported Google GenAI parameters for the model.

        Args:
            model: The model name

        Returns:
            List of supported parameter names
        """
        raise NotImplementedError("get_supported_generate_content_optional_params is not implemented")

    def get_generate_content_request_top_level_fields(self) -> tuple[str, ...]:
        """
        Native Google ``GenerateContentRequest`` fields that sit at the top level
        (siblings of ``generationConfig``) rather than inside it. The proxy forwards
        these verbatim from a native request so ``generateContent`` is a drop-in for
        Google's REST API.

        Excludes ``contents``, ``model`` and ``tools`` (dedicated params),
        ``systemInstruction`` (dedicated extraction) and ``generationConfig`` (mapped
        to ``config``).
        """
        return GENERATE_CONTENT_REQUEST_TOP_LEVEL_FIELDS

    def transform_top_level_request_fields(
        self,
        request_fields: Mapping[str, object] | None,
        litellm_params: GenericLiteLLMParams,
    ) -> Mapping[str, object] | None:
        return request_fields

    def transform_caller_headers(self, headers: Mapping[str, object]) -> Mapping[str, object]:
        return headers

    @abstractmethod
    def map_generate_content_optional_params(
        self,
        generate_content_config_dict: GenerateContentConfigDict,
        model: str,
        *,
        drop_params: bool = False,
    ) -> dict[str, object]:
        """
        Map Google GenAI parameters to provider-specific format.

        Args:
            generate_content_optional_params: Optional parameters for generate content
            model: The model name

        Returns:
            Mapped parameters for the provider
        """
        raise NotImplementedError("map_generate_content_optional_params is not implemented")

    @abstractmethod
    def validate_environment(
        self,
        api_key: str | None,
        headers: dict[str, object] | None,
        model: str,
        litellm_params: GenericLiteLLMParams | dict[str, object] | None,
    ) -> dict[str, object]:
        """
        Validate the environment and return headers for the request.

        Args:
            api_key: API key
            headers: Existing headers
            model: The model name
            litellm_params: LiteLLM parameters

        Returns:
            Updated headers
        """
        raise NotImplementedError("validate_environment is not implemented")

    def sync_get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],
        stream: bool,
    ) -> tuple[dict[str, object], str]:
        """
        Sync version of get_auth_token_and_url.

        Args:
            api_base: Base API URL
            model: The model name
            litellm_params: LiteLLM parameters
            stream: Whether this is a streaming call

        Returns:
            Tuple of headers and API base
        """
        raise NotImplementedError("sync_get_auth_token_and_url is not implemented")

    async def get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],
        stream: bool,
    ) -> tuple[dict[str, object], str]:
        """
        Get the complete URL for the request.

        Args:
            api_base: Base API URL
            model: The model name
            litellm_params: LiteLLM parameters

        Returns:
            Tuple of headers and API base
        """
        raise NotImplementedError("get_auth_token_and_url is not implemented")

    @abstractmethod
    def transform_generate_content_request(
        self,
        model: str,
        contents: GenerateContentContentListUnionDict,
        tools: ToolConfigDict | None,
        generate_content_config_dict: dict[str, object],
        system_instruction: object | None = None,
    ) -> dict[str, object]:
        """
        Transform the request parameters for the generate content API.

        Args:
            model: The model name
            contents: Input contents
            tools: Tools
            generate_content_config_dict: Generation config parameters
            system_instruction: Optional system instruction

        Returns:
            Transformed request data
        """

    @abstractmethod
    def transform_generate_content_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> GenerateContentResponse:
        """
        Transform the raw response from the generate content API.

        Args:
            model: The model name
            raw_response: Raw HTTP response

        Returns:
            Transformed response data
        """

    def answers_through_chat_completion(
        self, request_kwargs: Mapping[str, object], generation_config: Mapping[str, object]
    ) -> bool:
        """Whether this request goes through the chat completion path instead of the native call."""
        return False

    def stream_event_error(self, event: bytes) -> Exception | None:
        """The upstream error a stream event carries, for providers that report failures inside a 200 stream."""
        return None

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> Exception:
        """
        Get the appropriate exception class for the error.

        Args:
            error_message: Error message
            status_code: HTTP status code
            headers: Response headers

        Returns:
            Exception instance
        """
        from litellm.llms.base_llm.chat.transformation import BaseLLMException

        return BaseLLMException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
