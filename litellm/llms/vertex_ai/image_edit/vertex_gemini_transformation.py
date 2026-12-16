import base64
import json
import os
from collections.abc import Mapping, Sequence
from io import BufferedReader, BytesIO
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast

import httpx
from httpx._types import RequestFiles
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.images.fan_out import image_request_count
from litellm.images.utils import ImageEditRequestUtils
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.gemini.empty_image_response import empty_image_response_error
from litellm.llms.gemini.image_edit_references import (
    async_transform_with_image_references,
    image_reference_parts,
    image_reference_urls,
)
from litellm.llms.gemini.image_usage_transformation import transform_gemini_image_usage
from litellm.llms.vertex_ai.common_utils import (
    get_vertex_base_url,
    vertex_top_level_request_fields,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexLLM
from litellm.llms.vertex_ai.gemini_image_params import (
    map_vertex_gemini_image_params,
    raise_unsupported_image_param,
    vertex_gemini_image_config,
)
from litellm.llms.vertex_ai.request_labels import caller_labels_header_names, vertex_request_label_fields
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import (
    IMAGE_CONFIG_FIELDS,
    ImageEditOptionalRequestParams,
    UnsupportedImageParam,
)
from litellm.types.llms.vertex_ai import (
    GenerateContentResponseBody,
    HttpxContentType,
    HttpxPartType,
    PartType,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import FileTypes, ImageObject, ImageResponse

_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class _GenerateContentSource(Protocol):
    """An HTTP response whose JSON body is a Gemini ``generateContent`` result."""

    def json(self) -> GenerateContentResponseBody: ...


def _generate_content_payload(response: _GenerateContentSource) -> GenerateContentResponseBody:
    return response.json()


def _explicit_vertex_project(litellm_params: GenericLiteLLMParams) -> str | None:
    project: Final = litellm_params.get("vertex_project") or litellm_params.get("vertex_ai_project")
    return project if isinstance(project, str) else None


def _explicit_vertex_credentials(litellm_params: GenericLiteLLMParams) -> str | None:
    credentials: Final = litellm_params.get("vertex_credentials") or litellm_params.get("vertex_ai_credentials")
    if isinstance(credentials, str):
        return credentials
    return json.dumps(credentials) if isinstance(credentials, dict) else None


class VertexAIGeminiImageEditConfig(BaseImageEditConfig, VertexLLM):
    """
    Vertex AI Gemini Image Edit Configuration

    Uses generateContent API for Gemini models on Vertex AI
    """

    SUPPORTED_PARAMS: list[str] = [
        "n",
        "size",
        *IMAGE_CONFIG_FIELDS,
        "aspectRatio",
        "aspect_ratio",
        "imageSize",
        "image_size",
        "images",
    ]

    def __init__(self) -> None:
        BaseImageEditConfig.__init__(self)
        VertexLLM.__init__(self)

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
        image_params: Final = map_vertex_gemini_image_params(params, model, drop_params)
        if isinstance(image_params, UnsupportedImageParam):
            raise_unsupported_image_param(image_params, model)
        references: Final = image_reference_urls(params, drop_params, accepts_gcs=True)
        if isinstance(references, UnsupportedImageParam):
            raise_unsupported_image_param(references, model)
        return {
            **({"n": params["n"]} if "n" in params else {}),
            **image_params,
            **({"images": references} if references else {}),
        }

    def get_request_count(self, model: str, image_edit_optional_request_params: Mapping[str, object]) -> int:
        return image_request_count(image_edit_optional_request_params.get("n"), model=model, llm_provider="vertex_ai")

    def _resolve_vertex_project(self) -> str | None:
        return (
            getattr(self, "_vertex_project", None)
            or os.environ.get("VERTEXAI_PROJECT")
            or getattr(litellm, "vertex_project", None)
            or get_secret_str("VERTEXAI_PROJECT")
        )

    def _resolve_vertex_location(self) -> str | None:
        return (
            getattr(self, "_vertex_location", None)
            or os.environ.get("VERTEXAI_LOCATION")
            or os.environ.get("VERTEX_LOCATION")
            or getattr(litellm, "vertex_location", None)
            or get_secret_str("VERTEXAI_LOCATION")
            or get_secret_str("VERTEX_LOCATION")
        )

    def _resolve_vertex_credentials(self) -> str | None:
        return (
            getattr(self, "_vertex_credentials", None)
            or os.environ.get("VERTEXAI_CREDENTIALS")
            or getattr(litellm, "vertex_credentials", None)
            or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            or get_secret_str("VERTEXAI_CREDENTIALS")
        )

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        headers = headers or {}
        litellm_params = litellm_params or {}

        # If a custom api_base is provided, skip credential validation
        # This allows users to use proxies or mock endpoints without needing Vertex AI credentials
        _api_base: Final = litellm_params.get("api_base") or api_base
        if _api_base is not None:
            return headers

        # First check litellm_params (where vertex_ai_project/vertex_ai_credentials are passed)
        # then fall back to environment variables and other sources
        vertex_project: Final = self.safe_get_vertex_ai_project(litellm_params) or self._resolve_vertex_project()
        vertex_credentials = self.safe_get_vertex_ai_credentials(litellm_params) or self._resolve_vertex_credentials()
        access_token, _ = self._ensure_access_token(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider="vertex_ai",
        )
        return self.set_headers(access_token, headers)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Get the complete URL for Vertex AI Gemini generateContent API
        """
        # Use the model name as provided, handling vertex_ai prefix
        model_name = model
        if model.startswith("vertex_ai/"):
            model_name = model.replace("vertex_ai/", "")

        # If a custom api_base is provided, use it directly
        # This allows users to use proxies or mock endpoints
        if api_base:
            return api_base.rstrip("/")

        # First check litellm_params (where vertex_ai_project/vertex_ai_location are passed)
        # then fall back to environment variables and other sources
        vertex_project: Final = self.safe_get_vertex_ai_project(litellm_params) or self._resolve_vertex_project()
        vertex_location: Final = self.safe_get_vertex_ai_location(litellm_params) or self._resolve_vertex_location()

        if not vertex_project or not vertex_location:
            raise ValueError("vertex_project and vertex_location are required for Vertex AI")

        base_url: Final = get_vertex_base_url(vertex_location)

        return f"{base_url}/v1/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/{model_name}:generateContent"

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        for name in caller_labels_header_names(headers):
            del headers[name]  # rebind-ok: the handler posts this dict, so a caller-set labels header must go
        inline_parts: Final = self._prepare_inline_image_parts(image) if image else []
        reference_parts: Final = image_reference_parts(
            image_edit_optional_request_params,
            model=model,
            custom_llm_provider="vertex_ai",
            vertex_project=_explicit_vertex_project(litellm_params),
            vertex_credentials=_explicit_vertex_credentials(litellm_params),
        )
        if not inline_parts and not reference_parts:
            raise litellm.BadRequestError(
                message="Vertex AI Gemini image edit requires at least one image.",
                model=model,
                llm_provider="vertex_ai",
            )

        # Build parts list with image and prompt (if provided)
        text_parts: Final[tuple[HttpxPartType, ...]] = (
            ({"text": prompt},) if prompt is not None and prompt != "" else ()
        )
        parts: Final[tuple[HttpxPartType | PartType, ...]] = (*inline_parts, *reference_parts, *text_parts)

        # Correct format for Vertex AI Gemini image editing
        contents: Final[dict[str, object]] = {"role": "USER", "parts": parts}

        image_config: Final = vertex_gemini_image_config(image_edit_optional_request_params)
        generation_config: Final[dict[str, object]] = {
            "responseModalities": ["IMAGE"],
            **({"imageConfig": image_config} if image_config else {}),
        }

        label_fields: Final = (
            vertex_top_level_request_fields({"labels": litellm_params.get("labels")}, litellm_params)
            if vertex_request_label_fields()
            else None
        )
        request_body: Final[dict[str, object]] = {
            "contents": contents,
            "generationConfig": generation_config,
            **(label_fields or {}),
        }

        payload: Final = json.dumps(request_body)
        empty_files: Final = cast(RequestFiles, [])
        return cast(tuple[dict[str, object], RequestFiles], (payload, empty_files))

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
            "vertex_ai",
            lambda params: self.transform_image_edit_request(
                model=model,
                prompt=prompt,
                image=image,
                image_edit_optional_request_params=dict(params),
                litellm_params=litellm_params,
                headers=dict(headers),
            ),
        )

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        try:
            response_json: Final = _generate_content_payload(raw_response)
        except Exception as exc:
            raise self.get_error_class(
                error_message=f"Error transforming image edit response: {exc}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        candidates: Final = response_json.get("candidates", [])
        contents: Final[list[HttpxContentType]] = [
            candidate["content"] for candidate in candidates if "content" in candidate
        ]
        parts: Final[list[HttpxPartType]] = [part for content in contents for part in content.get("parts", [])]
        data_list: Final[list[ImageObject]] = [
            ImageObject(b64_json=b64_json, url=None)
            for part in parts
            if (inline_data := part.get("inlineData")) and (b64_json := inline_data.get("data"))
        ]

        usage_metadata: Final = _JSON_DICT.validate_python(response_json.get("usageMetadata") or {})
        traffic_type: Final = usage_metadata.get("trafficType") if usage_metadata else None
        model_response: Final = ImageResponse(
            data=data_list,
            usage=transform_gemini_image_usage(usage_metadata) if usage_metadata else None,
            hidden_params={"provider_specific_fields": {"traffic_type": traffic_type}}
            if isinstance(traffic_type, str) and traffic_type
            else {},
        )
        if not data_list:
            raise empty_image_response_error(response_json, model, "vertex_ai", raw_response, model_response)
        return model_response

    def _prepare_inline_image_parts(self, image: FileTypes | Sequence[FileTypes | None]) -> list[HttpxPartType]:
        images: Final[Sequence[object]] = image if isinstance(image, list) else [image]
        return [
            {
                "inlineData": {
                    "mimeType": ImageEditRequestUtils.get_image_content_type(img),
                    "data": base64.b64encode(self._read_all_bytes(img)).decode("utf-8"),
                }
            }
            for img in images
            if img is not None
        ]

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
        raise ValueError("Unsupported image type for Vertex AI Gemini image edit.")
