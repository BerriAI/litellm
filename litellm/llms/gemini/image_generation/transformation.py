from collections.abc import Mapping, Sequence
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
    map_gemini_image_tools_params,
)
from litellm.llms.gemini.empty_image_response import empty_image_response_error
from litellm.llms.gemini.image_params import (
    GEMINI_IMAGE_GENERATION_PARAMS,
    gemini_image_config,
    map_gemini_image_params,
    raise_unsupported_image_param,
)
from litellm.llms.gemini.image_usage_transformation import (
    transform_gemini_image_usage,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import UnsupportedImageParam
from litellm.types.llms.openai import AllMessageValues, OpenAIImageGenerationOptionalParams
from litellm.types.utils import ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_CONTAINER: Final[TypeAdapter[Mapping[str, object] | str | Sequence[object]]] = TypeAdapter(
    Mapping[str, object] | str | Sequence[object], config=ConfigDict(hide_input_in_errors=True)
)


class GoogleImageGenConfig(BaseImageGenerationConfig):
    DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"

    def get_supported_openai_params(self, model: str) -> list[OpenAIImageGenerationOptionalParams]:
        return list(GEMINI_IMAGE_GENERATION_PARAMS)

    def get_native_response_format(self, model: str) -> Literal["b64_json"]:
        return "b64_json"

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        params: Final = {key: value for key, value in non_default_params.items() if key not in optional_params}
        image_params: Final = map_gemini_image_params(params, model, drop_params, "gemini")
        if isinstance(image_params, UnsupportedImageParam):
            raise_unsupported_image_param(image_params, model, "gemini")
        image_config: Final = gemini_image_config(image_params)
        return map_gemini_image_tools_params(
            non_default_params,
            {
                **({"sampleCount": params["n"]} if "n" in params else {}),
                **({"imageConfig": dict(image_config)} if image_config else {}),
            },
        )

    def get_request_count(self, model: str, optional_params: Mapping[str, object]) -> int:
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
        complete_url: Final[str] = api_base or get_secret_str("GEMINI_API_BASE") or self.DEFAULT_BASE_URL
        return join_api_base(complete_url, f"models/{model}:generateContent")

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
                                provider_specific_fields=({"thought_signature": thought_sig} if thought_sig else None),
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
        return model_response
