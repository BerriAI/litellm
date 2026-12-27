from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx2 as httpx
from httpx2._types import RequestFiles
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.images.utils import image_to_data_url
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.fal_ai.image_generation.gpt_image_2_transformation import (
    map_gpt_image_quality,
    map_gpt_image_size,
)
from litellm.llms.fal_ai.image_generation.transformation import fal_images_to_image_objects
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import FileTypes, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_JSON_VALUE: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
DEFAULT_BASE_URL: Final[str] = "https://fal.run"
EDIT_SUFFIX: Final[str] = "/edit"
SUPPORTED_OPENAI_PARAMS: Final[tuple[str, ...]] = ("background", "mask", "n", "quality", "size")
PARAM_TRANSLATION: Final[Mapping[str, str]] = MappingProxyType(
    {
        "background": "background",
        "n": "num_images",
        "quality": "quality",
        "size": "image_size",
    }
)


def _first(value: object) -> object:
    return value[0] if isinstance(value, list) and value else value


class FalAIImageEditConfig(BaseImageEditConfig):
    """
    Image edits served through Fal AI's ``/edit`` endpoints, e.g. openai/gpt-image-2.5/flare/edit.

    Fal expects a JSON body with ``image_urls`` (and an optional ``mask_url``) rather than multipart
    uploads, so local files are sent inline as base64 data URLs.
    """

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class contract returns a list
        return list(SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return {
            PARAM_TRANSLATION.get(key, key): self._translate_value(key, value, model)
            for key, value in image_edit_optional_params.items()
            if value is not None
        }

    def _translate_value(self, key: str, value: object, model: str) -> object:
        if key == "size":
            return map_gpt_image_size(value)
        if key == "quality":
            return map_gpt_image_quality(value, model)
        return value

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        final_api_key: Final = api_key or get_secret_str("FAL_AI_API_KEY")
        if not final_api_key:
            raise ValueError("FAL_AI_API_KEY is not set")
        return {**headers, "Authorization": f"Key {final_api_key}"}

    def use_multipart_form_data(self) -> bool:
        return False

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        base_url: Final = (api_base or get_secret_str("FAL_AI_API_BASE") or DEFAULT_BASE_URL).rstrip("/")
        endpoint: Final = model if model.endswith(EDIT_SUFFIX) else f"{model}{EDIT_SUFFIX}"
        return f"{base_url}/{endpoint}"

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        images: Final = tuple(img for img in (image if isinstance(image, list) else (image,)) if img is not None)
        if not images:
            raise litellm.BadRequestError(
                message="Fal AI image edit requires at least one input image",
                model=model,
                llm_provider="fal_ai",
            )
        mask: Final = _first(image_edit_optional_request_params.get("mask"))
        mask_field: Final[Mapping[str, str]] = (
            MappingProxyType({"mask_url": image_to_data_url(mask)}) if mask is not None else MappingProxyType({})
        )
        provider_params: Final[Mapping[str, object]] = MappingProxyType(
            {key: value for key, value in image_edit_optional_request_params.items() if key != "mask"}
        )
        request_body: Final[dict[str, object]] = {  # mutable-ok: base class contract returns a dict
            "prompt": prompt,
            "image_urls": tuple(image_to_data_url(img) for img in images),
            **mask_field,
            **provider_params,
        }
        return request_body, ()

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ImageResponse:
        try:
            response_json: Final = _JSON_VALUE.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error parsing Fal AI image edit response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        model_response: Final = ImageResponse()
        model_response.data = list(
            fal_images_to_image_objects(_JSON_OBJECT.validate_python(response_json).get("images", ()))
        )
        return model_response
