"""
OpenRouter image generation through its dedicated Image API (POST /api/v1/images)

https://openrouter.ai/docs/guides/overview/multimodal/image-generation
"""

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.llms.openrouter.image_generation.transformation import OpenRouterImageGenerationConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
else:
    LiteLLMLoggingObj = Any

# Every model on GET https://openrouter.ai/api/v1/images/models was called on /chat/completions on 2026-12-01.
# These answered 404 "... cannot be used with the chat/completions endpoint. Use the /api/v1/images endpoint instead."
IMAGES_API_ONLY_MODELS: Final = frozenset(
    {
        "black-forest-labs/flux-3-image",
        "black-forest-labs/flux-3-image-klein",
        "krea/k3-edit",
        "krea/krea-2-large",
        "krea/krea-2-medium",
        "krea/krea-2-medium-turbo",
        "meta/muse-image",
        "minimax/minimax-h3-image",
        "minimax/minimax-h3-image-highspeed",
        "openai/gpt-image-1",
        "openai/gpt-image-2",
        "openai/gpt-image-2.5-flare",
        "openai/gpt-image-2.5-sunburst",
        "openai/gpt-image-2.6-flare",
        "openai/gpt-image-2.6-sunburst",
        "qwen/qwen-image-2.1-pro",
        "qwen/qwen-image-2.1-turbo",
        "qwen/qwen-image-3",
        "qwen/qwen-image-3-pro",
        "tencent/hy-image-v3.5-preview",
        "tencent/hy-world-2.1-panorama",
    }
)

_DECODED_JSON: Final = TypeAdapter(object)
_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_IMAGES: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_OPTIONAL_STR: Final = TypeAdapter(str | None, config=ConfigDict(strict=True, hide_input_in_errors=True))
_DALLE_QUALITY_ALIASES: Final[Mapping[str, str]] = {"standard": "medium", "hd": "high"}


def requires_images_api(model: str) -> bool:
    return model.removeprefix("openrouter/") in IMAGES_API_ONLY_MODELS


def images_api_url(api_base: str | None) -> str:
    return ensure_api_route(
        api_base or get_secret_str("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1", "images"
    )


def map_images_api_param(key: str, value: object, config: OpenRouterImageGenerationConfig) -> dict[str, object]:
    """
    `quality` reaches the models with a quality knob (GPT Image) and `resolution` reaches the ones
    with resolution tiers (Flux, Qwen). A model ignores the one it does not support.
    """
    if key == "size":
        return {"aspect_ratio": config._map_size_to_aspect_ratio(str(value))}
    if key == "quality":
        resolution: Final = config._map_quality_to_image_size(str(value))
        return {
            "quality": _DALLE_QUALITY_ALIASES.get(str(value), value),
            **({"resolution": resolution} if resolution else {}),
        }
    return {key: value}


def images_api_objects(data: object) -> list[ImageObject]:
    return [
        ImageObject(b64_json=b64_json, url=url, revised_prompt=None)
        for image in _IMAGES.validate_python(data)
        for b64_json, url in [
            (_OPTIONAL_STR.validate_python(image.get("b64_json")), _OPTIONAL_STR.validate_python(image.get("url")))
        ]
        if b64_json or url
    ]


class OpenRouterImagesAPIGenerationConfig(OpenRouterImageGenerationConfig):
    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        supported_params: Final = self.get_supported_openai_params(model)
        return {
            **optional_params,
            **{
                mapped_key: mapped_value
                for key, value in non_default_params.items()
                if key in supported_params or not drop_params
                for mapped_key, mapped_value in map_images_api_param(key, value, self).items()
            },
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return images_api_url(api_base)

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        return {**optional_params, "model": model, "prompt": prompt}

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
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise OpenRouterException(
                message=f"Error parsing OpenRouter response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        try:
            response_object: Final = _JSON_DICT.validate_python(response_json)
            model_response.data = [*(model_response.data or []), *images_api_objects(response_object.get("data") or [])]
            self._set_usage_and_cost(model_response, response_object, model)
            return model_response
        except Exception as e:
            raise OpenRouterException(
                message=f"Error transforming OpenRouter image generation response: {e}",
                status_code=500,
                headers={},
            )
