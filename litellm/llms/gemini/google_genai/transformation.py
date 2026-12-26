"""
Transformation for Calling Google models in their native format.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast

import httpx
from pydantic import JsonValue

import litellm
from litellm._logging import verbose_logger
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.google_genai.transformation import (
    BaseGoogleGenAIGenerateContentConfig,
)
from litellm.llms.vertex_ai.common_utils import (
    build_vertex_schema,
    gemini_row_flag,
    has_const,
    supports_response_json_schema,
    with_enums_that_fit,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    DropParam,
    VertexLLM,
    gemini_candidate_count,
    gemini_image_output,
    native_candidate_request,
    native_response_modalities,
    without_image_modality,
)
from litellm.types.router import GenericLiteLLMParams

if TYPE_CHECKING:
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
    ToolConfigDict = Any

from ..common_utils import get_api_key_from_env


class _JsonResponse(Protocol):
    def json(self) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


class GoogleGenAIConfig(BaseGoogleGenAIGenerateContentConfig, VertexLLM):
    """
    Configuration for calling Google models in their native format.
    """

    ##############################
    # Constants
    ##############################
    XGOOGLE_API_KEY = "x-goog-api-key"
    ##############################

    @property
    def custom_llm_provider(self) -> Literal["gemini", "vertex_ai"]:
        return "gemini"

    def __init__(self):
        super().__init__()
        VertexLLM.__init__(self)

    def get_supported_generate_content_optional_params(self, model: str) -> list[str]:
        """
        Get the list of supported Google GenAI parameters for the model.

        Args:
            model: The model name

        Returns:
            List of supported parameter names
        """
        return [
            "http_options",
            "system_instruction",
            "temperature",
            "top_p",
            "top_k",
            "candidate_count",
            "max_output_tokens",
            "stop_sequences",
            "response_logprobs",
            "logprobs",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "response_mime_type",
            "response_schema",
            "response_json_schema",
            "routing_config",
            "model_selection_config",
            "safety_settings",
            "tools",
            "tool_config",
            "labels",
            "cached_content",
            "response_modalities",
            "media_resolution",
            "speech_config",
            "audio_timestamp",
            "automatic_function_calling",
            "thinking_config",
            "image_config",
        ]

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
        from litellm.llms.vertex_ai.gemini.transformation import (
            camel_to_snake,
            snake_to_camel,
        )

        _generate_content_config_dict: Final[dict[str, object]] = {}
        supported_google_genai_params: Final = self.get_supported_generate_content_optional_params(model)
        # Create a set with both camelCase and snake_case versions for faster lookup
        supported_params_set: Final = set(supported_google_genai_params)
        supported_params_set.update(snake_to_camel(p) for p in supported_google_genai_params)
        supported_params_set.update(camel_to_snake(p) for p in supported_google_genai_params if "_" not in p)

        for param, value in self.with_supported_output(generate_content_config_dict, model, drop_params).items():
            # Google GenAI API expects camelCase, so we'll always output in camelCase
            # Check if param (or its variants) is supported
            param_snake = camel_to_snake(param)
            param_camel = snake_to_camel(param)

            # Check if param is supported in any format
            is_supported = (
                param in supported_google_genai_params
                or param_snake in supported_google_genai_params
                or param_camel in supported_google_genai_params
            )

            if is_supported:
                # Always output in camelCase for Google GenAI API
                output_key = param_camel if param != param_camel else param
                _generate_content_config_dict[output_key] = value
        return _generate_content_config_dict

    def with_supported_output(
        self, generation_config: Mapping[str, object], model: str, drop_params: bool
    ) -> Mapping[str, object]:
        image_output: Final = gemini_image_output(
            model,
            "responseModalities",
            native_candidate_request(generation_config).asks_for_image,
            drop_params,
            self.custom_llm_provider,
        )
        if isinstance(image_output, UnsupportedParamsError):
            raise image_output
        config: Final = (
            generation_config
            if image_output == "forward"
            else self._without_image_output(generation_config, model, image_output)
        )
        request: Final = native_candidate_request(config)
        candidate_count: Final = gemini_candidate_count(model, request, drop_params, False, self.custom_llm_provider)
        if isinstance(candidate_count, UnsupportedParamsError):
            raise candidate_count
        if candidate_count == "forward":
            return config
        verbose_logger.warning(
            "Dropping %s=%s for %s. %s", request.param, config[request.param], model, candidate_count.reason
        )
        return {key: value for key, value in config.items() if key != request.param}

    @staticmethod
    def _without_image_output(
        generation_config: Mapping[str, object], model: str, drop: DropParam
    ) -> Mapping[str, object]:
        verbose_logger.warning("Dropping image from responseModalities for %s. %s", model, drop.reason)
        kept: Final = without_image_modality(native_response_modalities(generation_config) or ())
        return {
            key: kept if key in ("responseModalities", "response_modalities") else value
            for key, value in generation_config.items()
            if kept or key not in ("responseModalities", "response_modalities")
        }

    def validate_environment(
        self,
        api_key: str | None,
        headers: dict[str, object] | None,
        model: str,
        litellm_params: GenericLiteLLMParams | dict[str, object] | None,
    ) -> dict[str, object]:
        default_headers: Final[dict[str, object]] = {
            "Content-Type": "application/json",
        }
        # Use the passed api_key first, then fall back to litellm_params and environment
        gemini_api_key: Final = api_key or self._get_google_ai_studio_api_key(dict(litellm_params or {}))
        if isinstance(gemini_api_key, dict):
            default_headers.update(gemini_api_key)
        elif gemini_api_key is not None:
            default_headers[self.XGOOGLE_API_KEY] = gemini_api_key
        if headers is not None:
            default_headers.update(headers)

        return default_headers

    def _get_google_ai_studio_api_key(self, litellm_params: dict) -> str | None:
        return (
            litellm_params.pop("api_key", None)
            or litellm_params.pop("gemini_api_key", None)
            or get_api_key_from_env()
            or litellm.api_key
        )

    def _get_common_auth_components(
        self,
        litellm_params: dict[str, object],
    ) -> tuple[str | None, str | None, str | None]:
        """
        Get common authentication components used by both sync and async methods.

        Returns:
            Tuple of (vertex_credentials, vertex_project, vertex_location)
        """
        vertex_credentials: Final = self.get_vertex_ai_credentials(litellm_params)
        vertex_project: Final = self.get_vertex_ai_project(litellm_params)
        vertex_location: Final = self.get_vertex_ai_location(litellm_params)
        return vertex_credentials, vertex_project, vertex_location

    def _build_final_headers_and_url(
        self,
        model: str,
        auth_header: str | None,
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_credentials: str | None,
        stream: bool,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> tuple[dict[str, object], str]:
        """
        Build final headers and API URL from auth components.
        """
        gemini_api_key: Final = self._get_google_ai_studio_api_key(litellm_params)

        auth_header, api_base = self._get_token_and_url(
            model=model,
            gemini_api_key=gemini_api_key,
            auth_header=auth_header,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=stream,
            custom_llm_provider=self.custom_llm_provider,
            api_base=api_base,
            should_use_v1beta1_features=True,
        )

        headers: Final = self.validate_environment(
            api_key=auth_header,
            headers=None,
            model=model,
            litellm_params=litellm_params,
        )

        return headers, api_base

    def sync_get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],
        stream: bool,
    ) -> tuple[dict[str, object], str]:
        """
        Sync version of get_auth_token_and_url.
        """
        (
            vertex_credentials,
            vertex_project,
            vertex_location,
        ) = self._get_common_auth_components(litellm_params)

        _auth_header, vertex_project = self._ensure_access_token(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider=self.custom_llm_provider,
        )

        return self._build_final_headers_and_url(
            model=model,
            auth_header=_auth_header,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=stream,
            api_base=api_base,
            litellm_params=litellm_params,
        )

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
        (
            vertex_credentials,
            vertex_project,
            vertex_location,
        ) = self._get_common_auth_components(litellm_params)

        _auth_header, vertex_project = await self._ensure_access_token_async(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider=self.custom_llm_provider,
        )

        return self._build_final_headers_and_url(
            model=model,
            auth_header=_auth_header,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=stream,
            api_base=api_base,
            litellm_params=litellm_params,
        )

    @staticmethod
    def _normalize_response_schema(
        generate_content_config_dict: dict[str, object], model: str, custom_llm_provider: str | None = None
    ) -> None:
        schema_key: Final = next(
            (k for k in ("responseSchema", "response_schema") if k in generate_content_config_dict),
            None,
        )
        json_schema_key: Final = next(
            (k for k in ("responseJsonSchema", "response_json_schema") if k in generate_content_config_dict),
            None,
        )

        if schema_key is None:
            return

        value: Final = generate_content_config_dict[schema_key]
        if not isinstance(value, dict):
            return

        if supports_response_json_schema(model, custom_llm_provider):
            if json_schema_key is not None:
                generate_content_config_dict.pop(schema_key)
                return
            generate_content_config_dict.pop(schema_key)
            new_json_schema_key = "response_json_schema" if schema_key == "response_schema" else "responseJsonSchema"
            generate_content_config_dict[new_json_schema_key] = value
        else:
            if json_schema_key is not None:
                generate_content_config_dict.pop(json_schema_key)
            generate_content_config_dict[schema_key] = with_enums_that_fit(
                lambda send_integer_enums, pin_consts: build_vertex_schema(
                    parameters=deepcopy(value),
                    add_property_ordering=True,
                    send_integer_enums=send_integer_enums,
                    pin_consts=pin_consts,
                ),
                gemini_row_flag(model, "gemini_supports_integer_enums", custom_llm_provider=custom_llm_provider),
                has_const(cast(JsonValue, value)),  # cast-ok: response schemas are JSON request data
            )

    def transform_generate_content_request(
        self,
        model: str,
        contents: GenerateContentContentListUnionDict,
        tools: ToolConfigDict | None,
        generate_content_config_dict: dict[str, object],
        system_instruction: object | None = None,
    ) -> dict[str, object]:
        from litellm.types.google_genai.main import (
            GenerateContentConfigDict,
            GenerateContentRequestDict,
        )

        self._normalize_response_schema(generate_content_config_dict, model, self.custom_llm_provider)

        typed_generate_content_request: Final = GenerateContentRequestDict(
            model=model,
            contents=contents,
            tools=tools,
            generationConfig=GenerateContentConfigDict(**generate_content_config_dict),
        )

        request_dict: Final = cast(dict, typed_generate_content_request)

        if system_instruction is not None:
            request_dict["systemInstruction"] = system_instruction
        return request_dict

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
        from litellm.types.google_genai.main import GenerateContentResponse

        try:
            decoded: Final = _json_body(raw_response)
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming generate content response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        logging_obj.model_call_details["httpx_response"] = raw_response
        response: Final = self.convert_citation_sources_to_citations(
            cast(dict[str, object], decoded)  # cast-ok: the body passes through unvalidated, as before it was typed
        )

        return GenerateContentResponse(**response)

    def convert_citation_sources_to_citations(self, response: dict) -> dict[str, object]:
        """
        Convert citation sources to citations.
        API's camelCase citationSources becomes the SDK's snake_case citations
        """
        if "candidates" in response:
            for candidate in response["candidates"]:
                if "citationMetadata" in candidate and isinstance(candidate["citationMetadata"], dict):
                    citation_metadata = candidate["citationMetadata"]
                    # Transform citationSources to citations to match expected schema
                    if "citationSources" in citation_metadata:
                        citation_metadata["citations"] = citation_metadata.pop("citationSources")
        return response
