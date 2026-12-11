from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter
from typing_extensions import override

from litellm.images.utils import image_to_data_url
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.volcengine.image_generation.transformation import (
    ARK_IMAGE_PARAMS,
    ark_image_generation_url,
    ark_image_headers,
    ark_image_params,
    ark_image_request,
    ark_image_request_count,
    ark_image_response,
    drop_params_requested,
)
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.generic_litellm_params import GenericLiteLLMParams
from litellm.types.utils import ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_ARK_IMAGE_EDIT_PARAMS: Final = tuple(param for param in ARK_IMAGE_PARAMS if param != "image")
_IMAGES: Final = TypeAdapter(tuple[object, ...])


class VolcEngineImageEditConfig(BaseImageEditConfig):
    @override
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: inherited contract
        return list(_ARK_IMAGE_EDIT_PARAMS)

    @override
    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        return dict(ark_image_params(image_edit_optional_params, model, drop_params))

    @override
    def get_request_count(self, model: str, image_edit_optional_request_params: Mapping[str, object]) -> int:
        return ark_image_request_count(image_edit_optional_request_params, model)

    @override
    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        return dict(ark_image_headers(headers, api_key, model))

    @override
    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        return ark_image_generation_url(api_base)

    @override
    def use_multipart_form_data(self) -> bool:
        return False

    @override
    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: object,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:  # mutable-ok: inherited contract
        images: Final = _IMAGES.validate_python(image) if isinstance(image, list) else (image,)
        return {
            **ark_image_request(
                model, prompt, image_edit_optional_request_params, drop_params_requested(litellm_params.drop_params)
            ),
            "image": [image_to_data_url(item) for item in images if item is not None],
        }, []

    @override
    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ImageResponse:
        return ark_image_response(raw_response)
