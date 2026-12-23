from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

import httpx
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.litellm_core_utils.url_utils import encode_url_path_segments, join_api_base
from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)
from litellm.secret_managers.main import get_secret_str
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


class FalImageProviderSpecificFields(TypedDict, total=False):
    width: ReadOnly[int]
    height: ReadOnly[int]
    content_type: ReadOnly[str]


_FAL_IMAGE_DATA: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_JSON_VALUE: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))


def fal_images_to_image_objects(images: object) -> tuple[ImageObject, ...]:
    if not isinstance(images, list):
        return ()

    def to_image_object(image_data: object) -> ImageObject:
        if isinstance(image_data, Mapping):
            image_map: Final = _FAL_IMAGE_DATA.validate_python(image_data)
            url: Final = image_map.get("url")
            b64_json: Final = image_map.get("b64_json")
            width: Final = image_map.get("width")
            height: Final = image_map.get("height")
            content_type: Final = image_map.get("content_type")
            provider_specific_fields: Final[FalImageProviderSpecificFields] = {
                **({"width": width} if isinstance(width, int) and type(width) is int and width > 0 else {}),
                **({"height": height} if isinstance(height, int) and type(height) is int and height > 0 else {}),
                **({"content_type": content_type} if isinstance(content_type, str) else {}),
            }
            return ImageObject(
                url=url if isinstance(url, str) else None,
                b64_json=b64_json if isinstance(b64_json, str) else None,
                provider_specific_fields=provider_specific_fields or None,
            )
        return ImageObject(url=image_data if isinstance(image_data, str) else None, b64_json=None)

    return tuple(to_image_object(image_data) for image_data in images if isinstance(image_data, (Mapping, str)))


class FalAIBaseConfig(BaseImageGenerationConfig):
    """
    Base configuration for Fal AI image generation models.
    Handles common functionality like URL construction and authentication.
    """

    DEFAULT_BASE_URL: str = "https://fal.run"
    IMAGE_GENERATION_ENDPOINT: str = ""
    MODEL_FAMILY_ROOTS: tuple[str, ...] = ()

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        base_url: Final = api_base or get_secret_str("FAL_AI_API_BASE") or self.DEFAULT_BASE_URL
        if self.IMAGE_GENERATION_ENDPOINT:
            return join_api_base(base_url, self._endpoint_for_model(model))
        if urlsplit(base_url).path.strip("/"):
            return base_url.rstrip("/")
        return join_api_base(base_url, encode_url_path_segments(model.strip("/"), field_name="model"))

    def _endpoint_for_model(self, model: str) -> str:
        path: Final = encode_url_path_segments(model.strip("/"), field_name="model")
        names_default_endpoint: Final = path.lower().removeprefix(
            "fal-ai/"
        ) == self.IMAGE_GENERATION_ENDPOINT.removeprefix("fal-ai/")
        if names_default_endpoint or not path.lower().startswith(self.MODEL_FAMILY_ROOTS):
            return self.IMAGE_GENERATION_ENDPOINT
        return path

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        final_api_key: Final[str | None] = api_key or get_secret_str("FAL_AI_API_KEY")
        if not final_api_key:
            raise ValueError("FAL_AI_API_KEY is not set")

        headers["Authorization"] = f"Key {final_api_key}"
        return headers

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        """
        Transform the image generation response to the litellm image response
        """
        try:
            response_data: Final = _JSON_VALUE.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming image generation response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        if not model_response.data:
            model_response.data = []

        response_object: Final = _JSON_OBJECT.validate_python(response_data)
        single_image: Final = response_object.get("image")
        images: Final[object] = response_object.get("images") or (
            [_FAL_IMAGE_DATA.validate_python(single_image)] if isinstance(single_image, Mapping) else ()
        )
        model_response.data.extend(fal_images_to_image_objects(images))
        return model_response


class FalAIImageGenerationConfig(FalAIBaseConfig):
    """
    Default Fal AI image generation configuration for generic models.
    """

    def get_supported_openai_params(self, model: str) -> list[OpenAIImageGenerationOptionalParams]:
        """
        Get supported OpenAI parameters for fal.ai image generation
        """
        return [
            "n",
            "response_format",
            "size",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_params: Final = self.get_supported_openai_params(model)
        for k in non_default_params:
            if k not in optional_params:
                if k in supported_params:
                    optional_params[k] = non_default_params[k]
                elif drop_params:
                    pass
                else:
                    raise ValueError(
                        f"Parameter {k} is not supported for model {model}. Supported parameters are {supported_params}. Set drop_params=True to drop unsupported parameters."
                    )

        return optional_params

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        """
        Transform the image generation request to the fal.ai image generation request body
        """
        fal_ai_image_generation_request_body: Final = {
            "prompt": prompt,
            **optional_params,
        }
        return fal_ai_image_generation_request_body
