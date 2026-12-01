"""
OpenRouter Image Edit Support

OpenRouter provides image editing through chat completion endpoints.
The source image is sent as a base64 data URL in the message content,
and the response contains edited images in the message's images array.

Request format:
{
    "model": "google/gemini-2.5-flash-image",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
            {"type": "text", "text": "Edit this image by..."}
        ]
    }],
    "modalities": ["image", "text"]
}

Response format:
{
    "choices": [{
        "message": {
            "content": "Here is the edited image.",
            "role": "assistant",
            "images": [{
                "image_url": {"url": "data:image/png;base64,..."},
                "type": "image_url"
            }]
        }
    }],
    "usage": {
        "completion_tokens": 1299,
        "prompt_tokens": 300,
        "total_tokens": 1599,
        "completion_tokens_details": {"image_tokens": 1290},
        "cost": 0.0387243
    }
}
"""

import base64
from collections.abc import Mapping, Sequence
from io import BufferedReader, BytesIO
from typing import TYPE_CHECKING, Any, Final, cast

import httpx
from httpx._types import RequestFiles
from pydantic import ConfigDict, RootModel, TypeAdapter, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    FileTypes,
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_DECODED_JSON: Final = TypeAdapter(object)


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _ImageUrl(TypedDict):
    url: ReadOnly[NotRequired[str | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _Image(TypedDict):
    image_url: ReadOnly[NotRequired[_ImageUrl]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _Message(TypedDict):
    images: ReadOnly[NotRequired[Sequence[_Image]]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _Choice(TypedDict):
    message: ReadOnly[NotRequired[_Message]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _TokensDetails(TypedDict):
    image_tokens: ReadOnly[NotRequired[int | float]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _Usage(TypedDict):
    prompt_tokens: ReadOnly[NotRequired[int | float]]
    total_tokens: ReadOnly[NotRequired[int | float]]
    completion_tokens_details: ReadOnly[NotRequired[_TokensDetails]]
    prompt_tokens_details: ReadOnly[NotRequired[_TokensDetails | None]]
    cost: ReadOnly[NotRequired[int | float | str | None]]
    cost_details: ReadOnly[NotRequired[Mapping[str, object] | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _OpenRouterImageEditResponse(TypedDict):
    choices: ReadOnly[NotRequired[Sequence[_Choice]]]
    usage: ReadOnly[NotRequired[_Usage | None]]
    model: ReadOnly[NotRequired[object]]


class _OpenRouterImageEditResponseRoot(RootModel[_OpenRouterImageEditResponse]):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)


class OpenRouterImageEditConfig(BaseImageEditConfig):
    """
    Configuration for OpenRouter image editing via chat completions.

    OpenRouter uses the chat completions endpoint for image editing.
    The source image is sent as a base64 data URL in the message content,
    and the response contains edited images in the message's images array.
    """

    def get_supported_openai_params(self, model: str) -> list[str]:
        return ["size", "quality", "n"]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_params: Final = self.get_supported_openai_params(model)
        mapped_params: Final[dict[str, object]] = {}
        image_config: Final[dict[str, str]] = {}

        for key, value in image_edit_optional_params.items():
            if key in supported_params:
                if key == "size":
                    if "image_config" not in mapped_params:
                        mapped_params["image_config"] = image_config
                    image_config["aspect_ratio"] = self._map_size_to_aspect_ratio(cast(str, value))
                elif key == "quality":
                    image_size = self._map_quality_to_image_size(cast(str, value))
                    if image_size:
                        if "image_config" not in mapped_params:
                            mapped_params["image_config"] = image_config
                        image_config["image_size"] = image_size
                else:
                    mapped_params[key] = value

        return mapped_params

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        api_key = api_key or litellm.api_key or get_secret_str("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        headers.update(
            {
                "Authorization": f"Bearer {api_key}",
            }
        )
        return headers

    def use_multipart_form_data(self) -> bool:
        """OpenRouter uses JSON requests, not multipart/form-data."""
        return False

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        base_url: Final = api_base or get_secret_str("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1"
        return ensure_api_route(base_url, "chat/completions")

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        content_parts: Final[list[dict[str, object]]] = []

        # Add source image(s) as base64 data URLs
        if image is not None:
            images: Final = image if isinstance(image, list) else [image]
            for img in images:
                if img is None:
                    continue
                mime_type = ImageEditRequestUtils.get_image_content_type(img)
                image_bytes = self._read_image_bytes(img)
                b64_data = base64.b64encode(image_bytes).decode("utf-8")
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64_data}"},
                    }
                )

        # Add the text prompt
        if prompt:
            content_parts.append({"type": "text", "text": prompt})

        request_body: Final[dict[str, object]] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": content_parts,
                }
            ],
            "modalities": ["image", "text"],
        }

        # Add mapped optional params (image_config, n, etc.)
        for key, value in image_edit_optional_request_params.items():
            if key not in ("model", "messages", "modalities"):
                request_body[key] = value

        empty_files: Final = cast(RequestFiles, [])
        return request_body, empty_files

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise OpenRouterException(
                message=f"Error parsing OpenRouter response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        model_response: Final = ImageResponse()
        model_response.data = []

        try:
            payload: Final = _OpenRouterImageEditResponseRoot.model_validate(response_json).root
            choices: Final = payload.get("choices", [])

            for choice in choices:
                message = choice.get("message", {})
                images = message.get("images", [])

                for image_data in images:
                    image_url_obj = image_data.get("image_url", {})
                    image_url = image_url_obj.get("url")

                    if image_url:
                        if image_url.startswith("data:"):
                            # Extract base64 data from data URL
                            parts = image_url.split(",", 1)
                            b64_data = parts[1] if len(parts) > 1 else None

                            model_response.data.append(
                                ImageObject(
                                    b64_json=b64_data,
                                    url=None,
                                    revised_prompt=None,
                                )
                            )
                        else:
                            model_response.data.append(
                                ImageObject(
                                    b64_json=None,
                                    url=image_url,
                                    revised_prompt=None,
                                )
                            )

        except Exception as e:
            raise OpenRouterException(
                message=f"Error transforming OpenRouter image edit response: {e}",
                status_code=500,
                headers={},
            )

        self._set_usage_and_cost(model_response, payload, model)
        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OpenRouterException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    # Private helper methods

    def _map_size_to_aspect_ratio(self, size: str) -> str:
        """
        Map OpenAI size format to OpenRouter aspect_ratio format.

        Uses the same mapping as image generation since OpenRouter
        handles both through the same chat completions endpoint.
        """
        size_to_aspect_ratio: Final = {
            "256x256": "1:1",
            "512x512": "1:1",
            "1024x1024": "1:1",
            "1536x1024": "3:2",
            "1792x1024": "16:9",
            "1024x1536": "2:3",
            "1024x1792": "9:16",
            "auto": "1:1",
        }
        return size_to_aspect_ratio.get(size, "1:1")

    def _map_quality_to_image_size(self, quality: str) -> str | None:
        """
        Map OpenAI quality to OpenRouter image_size format.

        Uses the same mapping as image generation since OpenRouter
        handles both through the same chat completions endpoint.
        """
        quality_to_image_size: Final = {
            "low": "1K",
            "standard": "1K",
            "medium": "2K",
            "high": "4K",
            "hd": "4K",
            "auto": "1K",
        }
        return quality_to_image_size.get(quality)

    def _set_usage_and_cost(
        self,
        model_response: ImageResponse,
        payload: _OpenRouterImageEditResponse,
        model: str,
    ) -> None:
        """Extract and set usage and cost information from OpenRouter response."""
        usage_data: Final = payload.get("usage", {})
        if usage_data:
            prompt_tokens: Final = usage_data.get("prompt_tokens", 0)
            total_tokens: Final = usage_data.get("total_tokens", 0)

            completion_tokens_details: Final = usage_data.get("completion_tokens_details", {})
            image_tokens: Final = completion_tokens_details.get("image_tokens", 0)

            # For image edit, input may include image tokens
            input_image_tokens = 0
            prompt_tokens_details: Final = usage_data.get("prompt_tokens_details", {})
            if prompt_tokens_details:
                input_image_tokens = prompt_tokens_details.get("image_tokens", 0)

            model_response.usage = ImageUsage(
                input_tokens=prompt_tokens,
                input_tokens_details=ImageUsageInputTokensDetails(
                    image_tokens=input_image_tokens,
                    text_tokens=prompt_tokens - input_image_tokens,
                ),
                output_tokens=image_tokens,
                total_tokens=total_tokens,
            )

            cost: Final = usage_data.get("cost")
            if cost is not None:
                if not hasattr(model_response, "_hidden_params"):
                    model_response.hidden_params = {}
                additional_headers: Final = cast(  # cast-ok: provider headers are stored as a mutable mapping
                    dict[str, object], model_response.hidden_params.setdefault("additional_headers", {})
                )
                additional_headers["llm_provider-x-litellm-response-cost"] = float(cost)

            cost_details: Final = usage_data.get("cost_details", {})
            if cost_details:
                response_cost_details: Final = cast(  # cast-ok: provider cost details are stored as a mutable mapping
                    dict[str, object], model_response.hidden_params.setdefault("response_cost_details", {})
                )
                response_cost_details.update(cost_details)

        model_response.hidden_params["model"] = payload.get("model", model)

    def _read_image_bytes(self, image: object) -> bytes:
        """Read raw bytes from various image input types."""
        if isinstance(image, bytes):
            return image
        if isinstance(image, BytesIO):
            current_pos = image.tell()
            image.seek(0)
            data = image.read()
            image.seek(current_pos)
            return data
        if isinstance(image, BufferedReader):
            current_pos = image.tell()
            image.seek(0)
            data = image.read()
            image.seek(current_pos)
            return data
        raise ValueError("Unsupported image type for OpenRouter image edit.")


class OpenRouterImagesAPIImageEditConfig(BaseImageEditConfig):
    """
    Configuration for OpenRouter dedicated image-only models using POST /api/v1/images
    with `input_references` for image-to-image / editing requests.
    """

    def get_supported_openai_params(self, model: str) -> list[str]:
        return ["size", "quality", "n", "response_format", "background"]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_params: Final = self.get_supported_openai_params(model)
        mapped_params: Final[dict[str, object]] = {}
        for key, value in image_edit_optional_params.items():
            if key in supported_params and value is not None:
                mapped_params[key] = value
        return mapped_params

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        api_key = api_key or litellm.api_key or get_secret_str("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        headers.update({"Authorization": f"Bearer {api_key}"})
        return headers

    def use_multipart_form_data(self) -> bool:
        return False

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        base_url: Final = api_base or get_secret_str("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1"
        return ensure_api_route(base_url, "images")

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        request_body: Final[dict[str, object]] = {"model": model}
        if prompt is not None:
            request_body["prompt"] = prompt

        if image is not None:
            images: Final = (
                image
                if isinstance(image, Sequence) and not isinstance(image, (bytes, bytearray, str, tuple))
                else [image]
            )
            input_references: Final[list[dict[str, object]]] = []
            for img in images:
                if img is None:
                    continue
                if isinstance(img, str) and (
                    img.startswith(("http://", "https://", "data:"))
                ):
                    url_value = img
                else:
                    mime_type = ImageEditRequestUtils.get_image_content_type(img)
                    image_bytes = self._read_image_bytes(img)
                    b64_data = base64.b64encode(image_bytes).decode("utf-8")
                    url_value = f"data:{mime_type};base64,{b64_data}"
                input_references.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": url_value},
                    }
                )
            if input_references:
                request_body["input_references"] = input_references

        for key, value in image_edit_optional_request_params.items():
            if key not in ("model", "prompt", "image"):
                request_body[key] = value

        empty_files: Final = cast(RequestFiles, [])
        return request_body, empty_files

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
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
        model_response.data = []

        if not isinstance(response_json, Mapping):
            raise OpenRouterException(
                message="Invalid response format from OpenRouter images endpoint",
                status_code=500,
                headers={},
            )

        data_items = response_json.get("data", [])
        if isinstance(data_items, list):
            for item in data_items:
                if not isinstance(item, Mapping):
                    continue
                b64_json = item.get("b64_json") if isinstance(item.get("b64_json"), str) else None
                url = item.get("url") if isinstance(item.get("url"), str) else None
                revised_prompt = (
                    item.get("revised_prompt") if isinstance(item.get("revised_prompt"), str) else None
                )
                if b64_json or url:
                    model_response.data.append(
                        ImageObject(
                            b64_json=b64_json,
                            url=url,
                            revised_prompt=revised_prompt,
                        )
                    )

        usage_data = response_json.get("usage")
        if isinstance(usage_data, Mapping):
            cost = usage_data.get("cost")
            if isinstance(cost, (int, float)):
                if not hasattr(model_response, "_hidden_params"):
                    model_response.hidden_params = {}
                additional_headers: Final = cast(
                    dict[str, object], model_response.hidden_params.setdefault("additional_headers", {})
                )
                additional_headers["llm_provider-x-litellm-response-cost"] = float(cost)

        model_response.hidden_params["model"] = response_json.get("model", model)
        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OpenRouterException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def _read_image_bytes(self, image: object) -> bytes:
        if isinstance(image, tuple) and len(image) >= 2:
            return self._read_image_bytes(image[1])
        if isinstance(image, bytes):
            return image
        if isinstance(image, (BytesIO, BufferedReader)):
            current_pos = image.tell()
            image.seek(0)
            data = image.read()
            image.seek(current_pos)
            return data
        raise ValueError("Unsupported image type for OpenRouter image edit.")
