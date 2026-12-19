"""
OpenRouter image generation through its dedicated Image API (POST /api/v1/images)

https://openrouter.ai/docs/guides/overview/multimodal/image-generation
"""

from collections.abc import Callable, Iterable, Mapping
from itertools import chain
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.unparseable_response import parse_failure_reason
from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.llms.openrouter.image_generation.transformation import OpenRouterImageGenerationConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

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
_OPTIONAL_STR: Final[TypeAdapter[str | None]] = TypeAdapter(
    str | None, config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_CHAT_ENDPOINT: Final = "/v1/chat/completions"
_DALLE_QUALITY_ALIASES: Final[Mapping[str, str]] = {"standard": "medium", "hd": "high"}


def requires_images_api(model: str) -> bool:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    bare_model: Final = model.removeprefix("openrouter/")
    model_info: Final = lookup_model_info_for_registration(bare_model, "openrouter")
    endpoints: Final = None if isinstance(model_info, ModelInfoLookupMiss) else model_info.get("supported_endpoints")
    if endpoints:
        return _CHAT_ENDPOINT not in endpoints
    return bare_model in IMAGES_API_ONLY_MODELS


def images_api_url(api_base: str | None) -> str:
    base: Final = api_base or get_secret_str("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1"
    return ensure_api_route(base.rstrip("/").removesuffix("/chat/completions"), "images")


def images_api_param(key: str, value: object, to_aspect_ratio: Callable[[str], str]) -> Mapping[str, object]:
    if key in ("size", "quality") and value == "auto":
        return {}
    if key == "size":
        return {"aspect_ratio": to_aspect_ratio(str(value))}
    if key == "quality":
        return {"quality": _DALLE_QUALITY_ALIASES.get(str(value), value)}
    return {key: value}


def _image_object(image: Mapping[str, object]) -> ImageObject:
    return ImageObject(
        b64_json=_OPTIONAL_STR.validate_python(image.get("b64_json")),
        url=_OPTIONAL_STR.validate_python(image.get("url")),
        revised_prompt=None,
    )


def images_api_objects(data: object) -> tuple[ImageObject, ...]:
    images: Final = tuple(_image_object(image) for image in _IMAGES.validate_python(data))
    return tuple(image for image in images if image.b64_json or image.url)


class OpenRouterImagesAPIGenerationConfig(OpenRouterImageGenerationConfig):
    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        supported_params: Final = frozenset[str](self.get_supported_openai_params(model))
        sent_params: Final = tuple(
            (key, value) for key, value in non_default_params.items() if key in supported_params or not drop_params
        )
        return {
            **optional_params,
            **dict(
                chain.from_iterable(
                    images_api_param(key, value, self._map_size_to_aspect_ratio).items() for key, value in sent_params
                )
            ),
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
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        return {**optional_params, "model": model, "prompt": prompt}

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except ValueError as e:
            raise OpenRouterException(
                message=f"Error parsing OpenRouter response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        try:
            response_object: Final = _JSON_DICT.validate_python(response_json)
            images: Final = images_api_objects(response_object.get("data") or [])
            model_response.data = [  # rebind-ok: the handler passes in the response object to fill
                *(model_response.data or []),
                *images,
            ]
            self._set_usage_and_cost(  # pyright: ignore[reportUnknownMemberType]  # the parent takes a bare dict
                model_response, response_object, model
            )
        except (ValueError, TypeError, AttributeError) as e:
            raise OpenRouterException(
                message=f"Error transforming OpenRouter image generation response: {parse_failure_reason(e)}",
                status_code=500,
                headers={},
            ) from None

        return model_response
