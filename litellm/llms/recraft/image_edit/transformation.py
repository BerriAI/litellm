from collections.abc import Mapping, Sequence
from io import BufferedReader
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter

from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.core_helpers import decoded_json_object, iter_items
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.llms.recraft import RecraftImageEditRequestParams
from litellm.types.responses.main import *
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import FileTypes, ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_DECODED_JSON: Final = TypeAdapter(object)


@runtime_checkable
class _SupportsStrKeyLookup(Protocol):
    def __getitem__(self, key: str, /) -> object: ...


def _json_field(value: object, key: str) -> object:
    if isinstance(value, _SupportsStrKeyLookup):
        return value[key]
    raise TypeError(f"'{type(value).__name__}' object is not subscriptable")


def _image_object(image_data: object) -> ImageObject:
    fields: Final = decoded_json_object(image_data)
    return ImageObject(url=fields.get("url", None), b64_json=fields.get("b64_json", None))


class RecraftImageEditConfig(BaseImageEditConfig):
    DEFAULT_BASE_URL: str = "https://external.api.recraft.ai"
    IMAGE_EDIT_ENDPOINT: str = "v1/images/imageToImage"
    DEFAULT_STRENGTH: float = 0.2

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Supported OpenAI parameters that can be mapped to Recraft image edit API.

        Based on Recraft API docs: https://www.recraft.ai/docs#image-to-image
        """
        return [
            "n",  # Maps to n (number of images)
            "response_format",  # Maps to response_format (url or b64_json)
            "style",  # Maps to style parameter
            # Recraft-only fields from https://www.recraft.ai/docs/api-reference/tools/image-to-image.md
            "strength",
            "negative_prompt",
            "style_id",
        ]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        Map OpenAI image edit parameters to Recraft parameters.
        Reuses OpenAI logic but filters to supported params only.
        """
        # Start with all params like OpenAI does
        all_params: Final = dict(image_edit_optional_params)

        # Filter to only supported Recraft parameters
        supported_params: Final = self.get_supported_openai_params(model)
        filtered_params: Final = {k: v for k, v in all_params.items() if k in supported_params}

        return filtered_params

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        base_url: Final = api_base or get_secret_str("RECRAFT_API_BASE") or self.DEFAULT_BASE_URL
        return join_api_base(base_url, self.IMAGE_EDIT_ENDPOINT)

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        final_api_key: Final[str | None] = api_key or get_secret_str("RECRAFT_API_KEY")
        if not final_api_key:
            raise ValueError("RECRAFT_API_KEY is not set")

        headers["Authorization"] = f"Bearer {final_api_key}"
        return headers

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: dict,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        """
        Transform the image edit request to Recraft's multipart form format.
        Reuses OpenAI file handling logic but adapts for Recraft API structure.

        https://www.recraft.ai/docs#image-to-image
        """

        request_params: Final = {
            "model": model,
            "strength": image_edit_optional_request_params.pop("strength", self.DEFAULT_STRENGTH),
            **image_edit_optional_request_params,
        }
        if prompt is not None:
            request_params["prompt"] = prompt

        request_body: Final = RecraftImageEditRequestParams(**request_params)
        #########################################################
        # Reuse OpenAI logic: Separate images as `files` and send other parameters as `data`
        #########################################################
        files_list: Final = self._get_image_files_for_request(image=image) if image is not None else []
        data_without_images: Final = {k: v for k, v in request_body.items() if k != "image"}

        return data_without_images, files_list

    def _get_image_files_for_request(
        self,
        image: FileTypes | Sequence[FileTypes | None] | None,
    ) -> list[tuple[str, Any]]:
        files_list: Final[list[tuple[str, Any]]] = []

        # Handle single image (Recraft expects single image, not array)
        if image:
            # OpenAI wraps images in arrays, but for Recraft we need single image
            if isinstance(image, list):
                _image = image[0] if image else None  # Take first image for Recraft
            else:
                _image = image

            if _image is not None:
                image_content_type: Final[str] = ImageEditRequestUtils.get_image_content_type(_image)
                if isinstance(_image, BufferedReader):
                    files_list.append(("image", (_image.name, _image, image_content_type)))
                else:
                    files_list.append(("image", ("image.png", _image, image_content_type)))

        return files_list

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        model_response: Final = ImageResponse()
        try:
            response_data: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming image edit response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        if not model_response.data:
            model_response.data = []

        for image_data in iter_items(_json_field(response_data, "data")):
            model_response.data.append(_image_object(image_data))

        return model_response
