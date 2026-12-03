from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.images.fan_out import image_request_count
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)
from litellm.llms.gemini.common_utils import (
    get_gemini_image_generation_config,
    get_gemini_image_web_search_requests,
    is_gemini_image_model,
    map_gemini_image_tools_params,
    map_openai_image_params_to_gemini,
)
from litellm.llms.gemini.empty_image_response import empty_image_response_error
from litellm.llms.gemini.image_usage_transformation import (
    transform_gemini_image_usage,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.gemini import GeminiImageGenerationRequest
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIImageGenerationOptionalParams,
)
from litellm.types.utils import ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_CONTAINER: Final[TypeAdapter[Mapping[str, object] | str | Sequence[object]]] = TypeAdapter(
    Mapping[str, object] | str | Sequence[object], config=ConfigDict(hide_input_in_errors=True)
)


class GoogleImageGenConfig(BaseImageGenerationConfig):
    DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"

    def get_supported_openai_params(self, model: str) -> list[OpenAIImageGenerationOptionalParams]:
        """
        Google AI Imagen API supported parameters
        https://ai.google.dev/gemini-api/docs/imagen
        """
        supported_params: Final = ["n", "size"]
        if is_gemini_image_model(model):
            supported_params.extend(["imageConfig", "tools", "web_search_options"])
        return supported_params

    def get_native_response_format(self, model: str) -> Literal["b64_json"]:
        return "b64_json"

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        mapped_params = map_openai_image_params_to_gemini(
            params=non_default_params,
            model=model,
            supported_params=self.get_supported_openai_params(model),
            optional_params=optional_params,
        )
        if is_gemini_image_model(model):
            mapped_params = map_gemini_image_tools_params(non_default_params, mapped_params)
        return mapped_params

    def get_request_count(self, model: str, optional_params: Mapping[str, object]) -> int:
        if not is_gemini_image_model(model):
            return 1
        return image_request_count(optional_params.get("sampleCount"), model=model, llm_provider="gemini")

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete url for the request

        Gemini 2.5 Flash Image Preview: :generateContent
        Other Imagen models: :predict
        """
        complete_url: str = api_base or get_secret_str("GEMINI_API_BASE") or self.DEFAULT_BASE_URL

        # Gemini Flash Image Preview models use generateContent endpoint
        if is_gemini_image_model(model):
            complete_url = join_api_base(complete_url, f"models/{model}:generateContent")
        else:
            # All other Imagen models use predict endpoint
            complete_url = join_api_base(complete_url, f"models/{model}:predict")

        return complete_url

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        final_api_key: Final[str | None] = api_key or get_secret_str("GEMINI_API_KEY")
        if not final_api_key:
            raise ValueError("GEMINI_API_KEY is not set")

        headers["x-goog-api-key"] = final_api_key
        headers["Content-Type"] = "application/json"
        return headers

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: dict,
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        """
        Transform the image generation request to Gemini format

        For Gemini 2.5 Flash Image Preview, use the standard Gemini format with response_modalities:
        {
          "contents": [
            {
              "parts": [
                {"text": "Generate an image of..."}
              ]
            }
          ],
          "generationConfig": {
            "response_modalities": ["IMAGE", "TEXT"]
          }
        }
        """
        # For Gemini Flash Image Preview models, use standard Gemini format
        if is_gemini_image_model(model):
            request_body: Final[dict[str, object]] = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": get_gemini_image_generation_config(
                    model=model,
                    optional_params=optional_params,
                ),
            }
            if tools := optional_params.get("tools"):
                request_body["tools"] = tools
            if tool_config := optional_params.get("toolConfig"):
                request_body["toolConfig"] = tool_config
            return request_body
        else:
            # For other Imagen models, use the original Imagen format
            from litellm.types.llms.gemini import (
                GeminiImageGenerationInstance,
                GeminiImageGenerationParameters,
            )

            request_body_obj: Final[GeminiImageGenerationRequest] = GeminiImageGenerationRequest(
                instances=[GeminiImageGenerationInstance(prompt=prompt)],
                parameters=GeminiImageGenerationParameters(**optional_params),
            )
            return request_body_obj.model_dump(exclude_none=True)

    def _transform_image_usage(self, usage_metadata: object):
        return transform_gemini_image_usage(_JSON_DICT.validate_python(usage_metadata))

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        """
        Transform Google AI Imagen response to litellm ImageResponse format
        """
        try:
            response_data: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming image generation response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        if not model_response.data:
            model_response.data = []

        # Handle different response formats based on model
        if is_gemini_image_model(model):
            # Gemini Flash Image Preview models return in candidates format
            response_object: Final = _JSON_OBJECT.validate_python(response_data)
            candidates: Final = _JSON_CONTAINER.validate_python(response_object.get("candidates", []))
            for candidate in candidates:
                content = _JSON_OBJECT.validate_python(_JSON_OBJECT.validate_python(candidate).get("content", {}))
                parts = _JSON_CONTAINER.validate_python(content.get("parts", []))
                for raw_part in parts:
                    part = raw_part if isinstance(raw_part, str) else _JSON_CONTAINER.validate_python(raw_part)
                    # Look for inlineData with image
                    if "inlineData" in part:
                        part_object = _JSON_OBJECT.validate_python(part)
                        inline_data = _JSON_CONTAINER.validate_python(part_object["inlineData"])
                        if "data" in inline_data:
                            thought_sig = part_object.get("thoughtSignature")
                            model_response.data.append(
                                ImageObject(
                                    b64_json=_JSON_OBJECT.validate_python(inline_data)["data"],
                                    url=None,
                                    provider_specific_fields=(
                                        {"thought_signature": thought_sig} if thought_sig else None
                                    ),
                                )
                            )

            # Extract usage metadata for Gemini models
            if "usageMetadata" in response_object:
                model_response.usage = transform_gemini_image_usage(
                    _JSON_DICT.validate_python(response_object["usageMetadata"])
                )
            web_search_requests: Final = get_gemini_image_web_search_requests(response_object)
            if web_search_requests and model_response.usage is not None:
                setattr(model_response.usage, "web_search_requests", web_search_requests)
            if not model_response.data:
                raise empty_image_response_error(response_object, model, "gemini", raw_response, model_response)
        else:
            # Original Imagen format - predictions with generated images
            predictions: Final = _JSON_OBJECTS.validate_python(
                _JSON_OBJECT.validate_python(response_data).get("predictions", [])
            )
            for prediction in predictions:
                # Google AI returns base64 encoded images in the prediction
                model_response.data.append(
                    ImageObject(
                        b64_json=prediction.get("bytesBase64Encoded", None),
                        url=None,  # Google AI returns base64, not URLs
                    )
                )
        return model_response
