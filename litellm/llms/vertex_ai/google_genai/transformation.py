"""
Transformation for Calling Google models in their native format.
"""

from collections.abc import Mapping
from typing import Final, Literal

from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig
from litellm.llms.vertex_ai.common_utils import vertex_top_level_request_fields
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import gemini_with_supported_output
from litellm.llms.vertex_ai.request_labels import without_caller_labels_header
from litellm.types.router import GenericLiteLLMParams


class VertexAIGoogleGenAIConfig(GoogleGenAIConfig):
    """
    Configuration for calling Google models in their native format.
    """

    HEADER_NAME = "Authorization"
    BEARER_PREFIX = "Bearer"

    @property
    def custom_llm_provider(self) -> Literal["gemini", "vertex_ai"]:
        return "vertex_ai"

    def validate_environment(
        self,
        api_key: str | None,
        headers: dict | None,
        model: str,
        litellm_params: GenericLiteLLMParams | Mapping[str, object] | None,
    ) -> dict:
        default_headers: Final = {
            "Content-Type": "application/json",
        }

        if api_key is not None:
            default_headers[self.HEADER_NAME] = f"{self.BEARER_PREFIX} {api_key}"
        if headers is not None:
            default_headers.update(headers)

        return default_headers

    def transform_top_level_request_fields(
        self,
        request_fields: Mapping[str, object] | None,
        litellm_params: GenericLiteLLMParams,
    ) -> Mapping[str, object] | None:
        return vertex_top_level_request_fields(request_fields, litellm_params)

    def transform_caller_headers(self, headers: Mapping[str, object]) -> Mapping[str, object]:
        return without_caller_labels_header(headers)

    def _camel_to_snake(self, camel_str: str) -> str:
        """Convert camelCase to snake_case"""
        import re

        return re.sub(r"(?<!^)(?=[A-Z])", "_", camel_str).lower()

    def map_generate_content_optional_params(
        self,
        generate_content_config_dict: Mapping[str, object],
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

        _generate_content_config_dict: Final[dict[str, object]] = {}

        for param, value in gemini_with_supported_output(
            model, generate_content_config_dict, drop_params, self.custom_llm_provider
        ).items():
            camel_case_key = self._camel_to_snake(param)
            _generate_content_config_dict[camel_case_key] = value
        return _generate_content_config_dict

    def transform_generate_content_request(
        self,
        model: str,
        contents: object,
        tools: object | None,
        generate_content_config_dict: dict[str, object],
        system_instruction: object | None = None,
    ) -> dict[str, object]:
        """
        Transform the generate content request for Vertex AI.
        Since Vertex AI natively supports Google GenAI format, we can pass most fields directly.
        """
        if generate_content_config_dict:
            self._normalize_response_schema(generate_content_config_dict, model, self.custom_llm_provider)

        # Build the request in Google GenAI format that Vertex AI expects
        result: Final = {
            "model": model,
            "contents": contents,
        }

        # Add tools if provided
        if tools:
            result["tools"] = tools

        # Add systemInstruction if provided
        if system_instruction:
            result["systemInstruction"] = system_instruction

        # Handle generationConfig - Vertex AI expects it in the same format
        if generate_content_config_dict:
            result["generationConfig"] = generate_content_config_dict

        return result
