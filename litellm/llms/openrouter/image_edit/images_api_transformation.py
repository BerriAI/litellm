"""
OpenRouter image editing through its dedicated Image API (POST /api/v1/images)

The source images go in `input_references` as base64 data URLs

https://openrouter.ai/docs/guides/overview/multimodal/image-generation
"""

import base64
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final

import httpx
from httpx._types import RequestFiles
from pydantic import ConfigDict, TypeAdapter

from litellm.images.utils import ImageEditRequestUtils
from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.llms.openrouter.image_edit.transformation import (
    OpenRouterImageEditConfig,
    _OpenRouterImageEditResponseRoot,  # pyright: ignore[reportPrivateUsage]  # the usage shape is the same on both APIs
)
from litellm.llms.openrouter.image_generation.images_api_transformation import (
    images_api_objects,
    images_api_param,
    images_api_url,
)
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import FileTypes, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_DECODED_JSON: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))


class OpenRouterImagesAPIEditConfig(OpenRouterImageEditConfig):
    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        supported_params: Final = frozenset(self.get_supported_openai_params(model))
        return dict(
            chain.from_iterable(
                images_api_param(key, value, self._map_size_to_aspect_ratio, self._map_quality_to_image_size).items()
                for key, value in image_edit_optional_params.items()
                if key in supported_params
            )
        )

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        return images_api_url(api_base)

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:  # mutable-ok: inherited contract
        images: Final = image if isinstance(image, list) else [image]
        return {
            **image_edit_optional_request_params,
            "model": model,
            "prompt": prompt or "",
            "input_references": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            f"data:{ImageEditRequestUtils.get_image_content_type(img)};base64,"
                            f"{base64.b64encode(self._read_image_bytes(img)).decode('utf-8')}"
                        )
                    },
                }
                for img in images
                if img is not None
            ],
        }, []

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ImageResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except ValueError as e:
            raise OpenRouterException(
                message=f"Error parsing OpenRouter response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        model_response: Final = ImageResponse()

        try:
            payload: Final = _OpenRouterImageEditResponseRoot.model_validate(response_json).root
            images: Final = images_api_objects(_JSON_OBJECT.validate_python(response_json).get("data") or [])
        except ValueError as e:
            raise OpenRouterException(
                message=f"Error transforming OpenRouter image edit response: {e}",
                status_code=500,
                headers={},
            )

        model_response.data = [*images]
        self._set_usage_and_cost(model_response, payload, model)
        return model_response
