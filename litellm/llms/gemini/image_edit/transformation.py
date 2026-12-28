import base64
from collections.abc import Mapping, Sequence
from io import BufferedReader, BytesIO
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast

import httpx
from httpx._types import RequestFiles

import litellm
from litellm.images.fan_out import image_request_count
from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.core_helpers import decoded_json_object
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.gemini.common_utils import get_gemini_image_generation_config
from litellm.llms.gemini.empty_image_response import empty_image_response_error
from litellm.llms.gemini.image_edit_references import (
    async_transform_with_image_references,
    image_reference_parts,
    image_reference_urls,
)
from litellm.llms.gemini.image_params import (
    GEMINI_IMAGE_EDIT_PARAMS,
    gemini_image_config,
    map_gemini_image_params,
    raise_unsupported_image_param,
)
from litellm.llms.gemini.image_usage_transformation import (
    transform_gemini_image_usage,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams, UnsupportedImageParam
from litellm.types.llms.vertex_ai import GenerateContentResponseBody
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    FileTypes,
    ImageObject,
    ImageResponse,
    OpenAIImage,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class _JsonResponse(Protocol):
    def json(self) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


class GeminiImageEditConfig(BaseImageEditConfig):
    DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"
    SUPPORTED_PARAMS: tuple[str, ...] = GEMINI_IMAGE_EDIT_PARAMS

    def get_supported_openai_params(self, model: str) -> list[str]:
        return list(self.SUPPORTED_PARAMS)

    def get_native_response_format(self, model: str) -> Literal["b64_json"]:
        return "b64_json"

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        params: Final[Mapping[str, object]] = image_edit_optional_params
        image_params: Final = map_gemini_image_params(params, model, drop_params, "gemini")
        if isinstance(image_params, UnsupportedImageParam):
            raise_unsupported_image_param(image_params, model, "gemini")
        references: Final = image_reference_urls(params, drop_params)
        if isinstance(references, UnsupportedImageParam):
            raise_unsupported_image_param(references, model, "gemini")
        image_config: Final = gemini_image_config(image_params)
        return {
            **({"sampleCount": params["n"]} if "n" in params else {}),
            **({"imageConfig": dict(image_config)} if image_config else {}),
            **({"images": references} if references else {}),
        }

    def get_request_count(self, model: str, image_edit_optional_request_params: Mapping[str, object]) -> int:
        return image_request_count(
            image_edit_optional_request_params.get("sampleCount"), model=model, llm_provider="gemini"
        )

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        final_api_key: Final[str | None] = api_key or get_secret_str("GEMINI_API_KEY")
        if not final_api_key:
            raise ValueError("GEMINI_API_KEY is not set")

        headers["x-goog-api-key"] = final_api_key
        headers["Content-Type"] = "application/json"
        return headers

    def use_multipart_form_data(self) -> bool:
        """Gemini uses JSON requests, not multipart/form-data."""
        return False

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        base_url: Final = api_base or get_secret_str("GEMINI_API_BASE") or self.DEFAULT_BASE_URL
        return join_api_base(base_url, f"models/{model}:generateContent")

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        inline_parts: Final = self._prepare_inline_image_parts(image) if image else []
        reference_parts: Final = image_reference_parts(
            image_edit_optional_request_params, model=model, custom_llm_provider="gemini"
        )
        if not inline_parts and not reference_parts:
            raise litellm.BadRequestError(
                message="Gemini image edit requires at least one image.",
                model=model,
                llm_provider="gemini",
            )

        text_parts: Final = [{"text": prompt}] if prompt is not None and prompt != "" else []
        parts: Final = [*inline_parts, *reference_parts, *text_parts]

        contents: Final = [
            {
                "parts": parts,
            }
        ]

        request_body: Final[dict[str, object]] = {"contents": contents}

        request_body["generationConfig"] = get_gemini_image_generation_config(
            model=model,
            optional_params=image_edit_optional_request_params,
        )

        empty_files: Final = cast(RequestFiles, [])
        return request_body, empty_files

    async def async_transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        return await async_transform_with_image_references(
            image_edit_optional_request_params,
            "gemini",
            lambda params: self.transform_image_edit_request(
                model=model,
                prompt=prompt,
                image=image,
                image_edit_optional_request_params=params,
                litellm_params=litellm_params,
                headers=headers,
            ),
        )

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        model_response: Final = ImageResponse()
        try:
            response_json: Final = _json_body(raw_response)
        except Exception as exc:
            raise self.get_error_class(
                error_message=f"Error transforming image edit response: {exc}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        payload: Final = cast(  # cast-ok: the body passes through unvalidated, as before it was typed
            GenerateContentResponseBody, response_json
        )
        candidates: Final = payload.get("candidates", [])
        data_list: Final[list[ImageObject]] = []

        for candidate in candidates:
            content = candidate.get("content", {})
            parts = content.get("parts", [])
            for part in parts:
                inline_data = part.get("inlineData")
                image_data = inline_data.get("data") if inline_data else None
                if image_data:
                    data_list.append(
                        ImageObject(
                            b64_json=image_data,
                            url=None,
                        )
                    )

        model_response.data = cast(list[OpenAIImage], data_list)
        if "usageMetadata" in payload:
            model_response.usage = transform_gemini_image_usage(dict(decoded_json_object(payload["usageMetadata"])))
        if not data_list:
            raise empty_image_response_error(payload, model, "gemini", raw_response, model_response)
        return model_response

    def _prepare_inline_image_parts(self, image: FileTypes | Sequence[FileTypes | None]) -> list[dict[str, object]]:
        images: Sequence[object]
        if isinstance(image, list):
            images = image
        else:
            images = [image]

        inline_parts: Final[list[dict[str, object]]] = []
        for img in images:
            if img is None:
                continue

            mime_type = ImageEditRequestUtils.get_image_content_type(img)
            image_bytes = self._read_all_bytes(img)
            inline_parts.append(
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": base64.b64encode(image_bytes).decode("utf-8"),
                    }
                }
            )

        return inline_parts

    def _read_all_bytes(self, image: object) -> bytes:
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
        raise ValueError("Unsupported image type for Gemini image edit.")
