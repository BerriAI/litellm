"""
Bedrock Stability AI Image Edit Transformation

Handles transformation between OpenAI-compatible format and Bedrock Stability AI Image Edit API format.

Supported models:
- stability.stable-conservative-upscale-v1:0
- stability.stable-creative-upscale-v1:0
- stability.stable-fast-upscale-v1:0
- stability.stable-outpaint-v1:0
- stability.stable-image-control-sketch-v1:0
- stability.stable-image-control-structure-v1:0
- stability.stable-image-erase-object-v1:0
- stability.stable-image-inpaint-v1:0
- stability.stable-image-remove-background-v1:0
- stability.stable-image-search-recolor-v1:0
- stability.stable-image-search-replace-v1:0
- stability.stable-image-style-guide-v1:0
- stability.stable-style-transfer-v1:0

API Reference: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html
"""

import base64
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter

from litellm.images.utils import read_upload_from_start
from litellm.litellm_core_utils.core_helpers import decoded_json_object, has_attributes, iter_items, json_contains
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.llms.stability import (
    OPENAI_SIZE_TO_STABILITY_ASPECT_RATIO,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import FileTypes, ImageObject, ImageResponse
from litellm.utils import get_model_info

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_DECODED_JSON: Final = TypeAdapter(object)


class _BinaryReadable(Protocol):
    def read(self) -> bytes: ...


@runtime_checkable
class _SupportsGetItem(Protocol):
    def __getitem__(self, key: str | int, /) -> object: ...


def _subscript(value: object, key: str | int) -> object:
    if isinstance(value, _SupportsGetItem):
        return value[key]
    raise TypeError(f"'{type(value).__name__}' object is not subscriptable")


class BedrockStabilityImageEditConfig(BaseImageEditConfig):
    """
    Configuration for Bedrock Stability AI image edit.

    Supports all Stability image edit operations through Bedrock.
    """

    @classmethod
    def _is_stability_edit_model(cls, model: str | None = None) -> bool:
        """
        Returns True if the model is a Bedrock Stability edit model.

        Bedrock Stability edit models follow this pattern:
            stability.stable-conservative-upscale-v1:0
            stability.stable-creative-upscale-v1:0
            stability.stable-fast-upscale-v1:0
            stability.stable-outpaint-v1:0
            stability.stable-image-inpaint-v1:0
            stability.stable-image-erase-object-v1:0
            etc.
        """
        if model:
            model_lower: Final = model.lower()
            if "stability." in model_lower and any(
                [
                    "upscale" in model_lower,
                    "outpaint" in model_lower,
                    "inpaint" in model_lower,
                    "erase" in model_lower,
                    "remove-background" in model_lower,
                    "search-recolor" in model_lower,
                    "search-replace" in model_lower,
                    "control-sketch" in model_lower,
                    "control-structure" in model_lower,
                    "style-guide" in model_lower,
                    "style-transfer" in model_lower,
                ]
            ):
                return True
        return False

    @classmethod
    def is_stability_edit_model(
        cls,
        model: str | None = None,
    ) -> bool:
        return cls._is_stability_edit_model(model)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: base passes response headers as a dict
    ) -> BedrockError:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Return list of OpenAI params supported by Bedrock Stability.
        """
        return [
            "n",  # Number of images (Stability always returns 1, we can loop)
            "size",  # Maps to aspect_ratio
            "response_format",  # b64_json or url (Stability only returns b64)
            "mask",
        ]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        Map OpenAI parameters to Bedrock Stability parameters.

        OpenAI -> Stability mappings:
        - size -> aspect_ratio
        - n -> (handled separately, Stability returns 1 image per request)
        """
        supported_params: Final = self.get_supported_openai_params(model)
        # Define mapping from OpenAI params to Stability params
        param_mapping: Final = {
            "size": "aspect_ratio",
            # "n" and "response_format" are handled separately
        }

        # Create a copy to not mutate original - convert TypedDict to regular dict
        mapped_params: Final[dict[str, object]] = dict(image_edit_optional_params)

        for k, v in image_edit_optional_params.items():
            if k in param_mapping:
                # Map param if mapping exists and value is valid
                if k == "size" and v in OPENAI_SIZE_TO_STABILITY_ASPECT_RATIO:
                    mapped_params[param_mapping[k]] = OPENAI_SIZE_TO_STABILITY_ASPECT_RATIO[v]
                # Don't copy "size" itself to final dict
            elif k == "n":
                # Store for logic but do not add to outgoing params
                mapped_params["_n"] = v
            elif k == "response_format":
                # Only b64 supported at Stability; store for postprocessing
                mapped_params["_response_format"] = v
            elif k not in supported_params:
                if not drop_params:
                    raise ValueError(
                        f"Parameter {k} is not supported for model {model}. "
                        f"Supported parameters are {supported_params}. "
                        f"Set drop_params=True to drop unsupported parameters."
                    )
                # Otherwise, param will simply be dropped
            else:
                # param is supported and not mapped, keep as-is
                continue

        # Remove OpenAI params that have been mapped unless they're in stability
        for mapped in ["size", "n", "response_format"]:
            mapped_params.pop(mapped, None)

        return mapped_params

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
        Transform OpenAI-style request to Bedrock Stability request format.

        Returns the request body dict that will be JSON-encoded by the handler.
        """
        # Build Bedrock Stability request
        data: Final[dict[str, object]] = {
            "output_format": "png",  # Default to PNG
        }

        # Add prompt only if provided (some models don't require it)
        if prompt is not None and prompt != "":
            data["prompt"] = prompt

        # Convert image to base64 if provided
        if image is not None:
            image_b64: str
            if has_attributes(image, _BinaryReadable, "read") and callable(getattr(image, "read", None)):
                # File-like object (e.g., BufferedReader from open())
                image_bytes: Final = read_upload_from_start(image)
                image_b64 = base64.b64encode(image_bytes).decode("utf-8")
            elif isinstance(image, bytes):
                # Raw bytes
                image_b64 = base64.b64encode(image).decode("utf-8")
            elif isinstance(image, str):
                # Already a base64 string
                image_b64 = image
            else:
                # Try to handle as bytes
                image_b64 = base64.b64encode(bytes(image)).decode("utf-8")

            # For style-transfer models, map image to init_image
            model_lower: Final = model.lower()
            if "style-transfer" in model_lower:
                data["init_image"] = image_b64
            else:
                data["image"] = image_b64

        # Add optional params (already mapped in map_openai_params)
        for key, value in image_edit_optional_request_params.items():
            # Skip internal params (prefixed with _)
            if key.startswith("_") or value is None:
                continue

            # File-like optional params (mask, init_image, style_image, etc.)
            if key in ["mask", "init_image", "style_image"]:
                # Handle case where value might be in a list
                file_value = value
                if isinstance(value, list) and len(value) > 0:
                    file_value = value[0]

                if has_attributes(file_value, _BinaryReadable, "read") and callable(getattr(file_value, "read", None)):
                    file_bytes = read_upload_from_start(file_value)
                elif isinstance(file_value, bytes):
                    file_bytes = file_value
                elif isinstance(file_value, str):
                    # Already a base64 string
                    data[key] = file_value
                    continue
                else:
                    file_bytes = file_value

                if isinstance(file_bytes, bytes):
                    file_b64 = base64.b64encode(file_bytes).decode("utf-8")
                else:
                    file_b64 = str(file_bytes)
                data[key] = file_b64
                continue

            # Numeric fields that need to be converted to int/float
            numeric_int_fields = ["left", "right", "up", "down", "seed"]
            numeric_float_fields = [
                "strength",
                "creativity",
                "control_strength",
                "grow_mask",
                "fidelity",
                "composition_fidelity",
                "style_strength",
                "change_strength",
            ]

            if key in numeric_int_fields:
                # Convert to int (these are pixel values for outpaint)
                try:
                    data[key] = int(value)
                except (ValueError, TypeError):
                    data[key] = value
            elif key in numeric_float_fields:
                # Convert to float
                try:
                    data[key] = float(value)
                except (ValueError, TypeError):
                    data[key] = value

            # Supported text fields
            elif key in [
                "negative_prompt",
                "aspect_ratio",
                "output_format",
                "model",
                "mode",
                "style_preset",
                "select_prompt",
                "search_prompt",
            ]:
                data[key] = value

        return data, {}

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        """
        Transform Bedrock Stability response to OpenAI-compatible ImageResponse.

        Bedrock returns: {"images": ["base64..."], "finish_reasons": [null], "seeds": [123]}
        OpenAI expects: {"data": [{"b64_json": "base64..."}], "created": timestamp}
        """
        try:
            response_data: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error parsing Bedrock Stability response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        # Check for errors in response
        if json_contains(response_data, "errors"):
            raise self.get_error_class(
                error_message=f"Bedrock Stability error: {_subscript(response_data, 'errors')}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        # Check finish_reasons
        response_fields: Final = decoded_json_object(response_data)
        finish_reasons: Final = response_fields.get("finish_reasons", [])
        if finish_reasons and _subscript(finish_reasons, 0):
            raise self.get_error_class(
                error_message=f"Bedrock Stability error: {_subscript(finish_reasons, 0)}",
                status_code=400,
                headers=raw_response.headers,
            )

        model_response: Final = ImageResponse()
        if not model_response.data:
            model_response.data = []

        # Extract images from response
        images: Final = response_fields.get("images", [])
        if images:
            for image_b64 in iter_items(images):
                if image_b64:
                    model_response.data.append(
                        ImageObject(
                            b64_json=image_b64,
                            url=None,
                            revised_prompt=None,
                        )
                    )

        if not hasattr(model_response, "_hidden_params"):
            model_response.hidden_params = {}
        additional_headers: Final = cast(  # cast-ok: provider headers are stored as a mutable mapping
            dict[str, object], model_response.hidden_params.setdefault("additional_headers", {})
        )

        # Set cost based on model
        model_info: Final = get_model_info(model, custom_llm_provider="bedrock")
        cost_per_image: Final = model_info.get("output_cost_per_image", 0)
        if cost_per_image is not None:
            additional_headers["llm_provider-x-litellm-response-cost"] = float(cost_per_image)

        return model_response

    def use_multipart_form_data(self) -> bool:
        """
        Bedrock Stability uses JSON format, not multipart/form-data.
        """
        return False

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Get the complete URL for the Bedrock Image Edit API.

        For Bedrock, this is handled by the handler which constructs the endpoint URL
        based on the model ID and AWS region. This method is required by the base class
        but the actual URL construction happens in BedrockImageEdit.image_edit().

        Returns a placeholder - the real endpoint is constructed in the handler.
        """
        # Bedrock URLs are constructed in the handler using boto3
        # This is a placeholder for the abstract method requirement
        return "bedrock://image-edit"

    def validate_environment(
        self,
        headers: dict,
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict:
        """
        Validate environment for Bedrock Stability image edit.

        For Bedrock, AWS credentials are managed by the BaseAWSLLM class.
        This method validates that headers are properly set up.

        Args:
            headers: The request headers to validate/update
            model: The model name being used
            api_key: Optional API key (not used for Bedrock, which uses AWS credentials)

        Returns:
            Updated headers dict
        """
        if headers is None:
            headers = {}

        # Bedrock uses AWS credentials, not API keys
        # Headers are set up by the handler's get_request_headers() method
        # This just ensures basic headers are present
        if "Content-Type" not in headers:
            headers["Content-Type"] = "application/json"

        return headers
