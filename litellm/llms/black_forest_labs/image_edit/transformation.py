"""
Black Forest Labs Image Edit Configuration

Handles transformation between OpenAI-compatible format and Black Forest Labs API format
for image editing endpoints (flux-kontext-pro, flux-kontext-max, etc.).

API Reference: https://docs.bfl.ai/
"""

import base64
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Protocol

import httpx
from httpx._types import RequestFiles
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.core_helpers import as_object_list, has_attributes
from litellm.litellm_core_utils.url_utils import async_safe_get, join_api_base, safe_get
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import FileTypes, ImageObject, ImageResponse

from ..common_utils import (
    DEFAULT_API_BASE,
    IMAGE_EDIT_MODELS,
    BlackForestLabsError,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


@with_config(ConfigDict(extra="allow", strict=True))
class _BflSample(TypedDict):
    sample: NotRequired[ReadOnly[str | None]]


@with_config(ConfigDict(extra="allow", strict=True))
class _BflPolledResult(TypedDict):
    result: NotRequired[ReadOnly[_BflSample]]


_BFL_POLLED_RESULT_ADAPTER: Final = TypeAdapter(_BflPolledResult)
_DECODED_JSON: Final = TypeAdapter(object)
_UNTYPED_VALUE: Final = TypeAdapter(object)


class _BinaryReadable(Protocol):
    def read(self) -> bytes: ...


class _Tellable(Protocol):
    def tell(self) -> int: ...


class _Seekable(Protocol):
    def seek(self, offset: int, /) -> object: ...


_BFL_REQUEST_PARAMS: Final = (
    "seed",
    "output_format",
    "safety_tolerance",
    "prompt_upsampling",
    "aspect_ratio",
    "steps",
    "guidance",
    "grow_mask",
    "top",
    "bottom",
    "left",
    "right",
)


class BlackForestLabsImageEditConfig(BaseImageEditConfig):
    """
    Configuration for Black Forest Labs image editing.

    Supports:
    - flux-kontext-pro: General image editing with prompts
    - flux-kontext-max: Premium quality editing
    - flux-pro-1.0-fill: Inpainting with mask
    - flux-pro-1.0-expand: Outpainting (expand image borders)

    Note: HTTP requests and polling are handled by the handler (handler.py).
    This class only handles data transformation.
    """

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Return list of OpenAI params supported by Black Forest Labs.

        Note: BFL uses different parameter names, these are mapped in map_openai_params.
        """
        return [
            "mask",
            "seed",
            "output_format",
            "safety_tolerance",
            "prompt_upsampling",
            "aspect_ratio",
            "steps",
            "guidance",
            "grow_mask",
            "top",
            "bottom",
            "left",
            "right",
        ]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        Map OpenAI parameters to Black Forest Labs parameters.

        BFL-specific params are passed through directly.
        """
        optional_params: Final[dict[str, object]] = {}
        params: Final[Mapping[str, object]] = image_edit_optional_params
        for param in _BFL_REQUEST_PARAMS:
            if (value := params.get(param)) is not None:
                optional_params[param] = value

        # Set default output format
        if "output_format" not in optional_params:
            optional_params["output_format"] = "png"

        return optional_params

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        """
        Validate environment and set up headers for Black Forest Labs.

        BFL uses x-key header for authentication.
        """
        final_api_key: Final[str | None] = (
            api_key or get_secret_str("BFL_API_KEY") or get_secret_str("BLACK_FOREST_LABS_API_KEY")
        )

        if not final_api_key:
            raise BlackForestLabsError(
                status_code=401,
                message="BFL_API_KEY is not set. Please set it via environment variable or pass api_key parameter.",
            )

        headers["x-key"] = final_api_key
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"

        return headers

    def use_multipart_form_data(self) -> bool:
        """
        BFL uses JSON requests, not multipart/form-data.
        """
        return False

    def _get_model_endpoint(self, model: str) -> str:
        """
        Get the API endpoint for a given model.
        """
        # Remove provider prefix if present (e.g., "black_forest_labs/flux-kontext-pro")
        model_name = model.lower()
        if "/" in model_name:
            model_name = model_name.split("/")[-1]

        # Check if model is in our mapping
        if model_name in IMAGE_EDIT_MODELS:
            return IMAGE_EDIT_MODELS[model_name]

        raise ValueError(
            f"Unknown BFL image edit model: {model_name}. Supported models: {list(IMAGE_EDIT_MODELS.keys())}"
        )

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Get the complete URL for the Black Forest Labs API request.
        """
        base_url: Final = api_base or get_secret_str("BFL_API_BASE") or DEFAULT_API_BASE

        endpoint: Final = self._get_model_endpoint(model)
        return join_api_base(base_url, endpoint)

    def _read_image_bytes(
        self,
        image: object,
        depth: int = 0,
        max_depth: int = DEFAULT_MAX_RECURSE_DEPTH,
    ) -> bytes:
        """Read image bytes from various input types."""
        if depth > max_depth:
            raise ValueError(
                f"Max recursion depth {max_depth} reached while reading image bytes for Black Forest Labs image edit."
            )
        if isinstance(image, bytes):
            return image
        elif (image_list := as_object_list(image)) is not None:
            return self._read_image_bytes(image_list[0], depth=depth + 1, max_depth=max_depth)
        elif isinstance(image, str):
            if image.startswith(("http://", "https://")):
                response: Final = safe_get(litellm.module_level_client, image, timeout=60.0)
                response.raise_for_status()
                return response.content
            else:
                raise ValueError(
                    "Unsupported image input: plain string values that are not URLs are not accepted. "
                    "Provide image bytes or a file-like object."
                )
        elif has_attributes(image, _BinaryReadable, "read"):
            pos: Final = image.tell() if has_attributes(image, _Tellable, "tell") else 0
            if has_attributes(image, _Seekable, "seek"):
                image.seek(0)
            data: Final = image.read()
            if has_attributes(image, _Seekable, "seek"):
                image.seek(pos)
            return data
        else:
            raise ValueError(
                f"Unsupported image type: {type(image)}. Expected bytes, str (URL or file path), or file-like object."
            )

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        """
        Transform OpenAI-style request to Black Forest Labs request format.

        BFL uses JSON body with base64-encoded images, not multipart/form-data.
        """
        # Read and encode image
        image_bytes: Final = self._read_image_bytes(image)
        b64_image: Final = base64.b64encode(image_bytes).decode("utf-8")

        # Build request body
        request_body: Final[dict[str, object]] = {
            "prompt": prompt,
            "input_image": b64_image,
        }

        for key, value in image_edit_optional_request_params.items():
            if key in _BFL_REQUEST_PARAMS and value is not None:
                request_body[key] = value

        # Handle mask if provided (for inpainting)
        if "mask" in image_edit_optional_request_params:
            mask: Final = _UNTYPED_VALUE.validate_python(image_edit_optional_request_params["mask"])
            mask_bytes: Final = self._read_image_bytes(mask)
            request_body["mask"] = base64.b64encode(mask_bytes).decode("utf-8")

        # BFL uses JSON, not multipart - return empty files
        return request_body, ()

    async def async_transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        downloaded_image: Final = await self._fetch_remote_image(image)
        downloaded_mask: Final = await self._fetch_remote_image(image_edit_optional_request_params.get("mask"))
        return self.transform_image_edit_request(
            model=model,
            prompt=prompt,
            image=image if downloaded_image is None else downloaded_image,
            image_edit_optional_request_params=(
                dict(image_edit_optional_request_params)
                if downloaded_mask is None
                else {**image_edit_optional_request_params, "mask": downloaded_mask}
            ),
            litellm_params=litellm_params,
            headers=dict(headers),
        )

    async def _fetch_remote_image(self, image: object) -> bytes | None:
        candidate: Final = image[0] if isinstance(image, list) and image else image
        if not isinstance(candidate, str) or not candidate.startswith(("http://", "https://")):
            return None
        response: Final = await async_safe_get(litellm.module_level_aclient, candidate, timeout=60.0)
        response.raise_for_status()
        return response.content

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        """
        Transform Black Forest Labs response to OpenAI-compatible ImageResponse.

        This is called with the FINAL polled response (after handler does polling).
        The response contains: {"status": "Ready", "result": {"sample": "https://..."}}
        """
        try:
            raw_response_data: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise BlackForestLabsError(
                status_code=raw_response.status_code,
                message=f"Error parsing BFL response: {e}",
            )

        try:
            response_data: Final = _BFL_POLLED_RESULT_ADAPTER.validate_python(raw_response_data)
        except ValidationError as e:
            raise BlackForestLabsError(
                status_code=500,
                message=unparseable_response_message(raw_response, e),
            ) from None

        # Get image URL from result
        image_url: Final = response_data.get("result", {}).get("sample")
        if not image_url:
            raise BlackForestLabsError(
                status_code=500,
                message="No image URL in BFL result",
            )

        # Build ImageResponse
        return ImageResponse(
            created=int(time.time()),
            data=[ImageObject(url=image_url)],
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BlackForestLabsError:
        """Return the appropriate error class for Black Forest Labs."""
        return BlackForestLabsError(
            status_code=status_code,
            message=error_message,
        )
