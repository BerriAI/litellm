import base64
import os
from collections.abc import Mapping, Sequence
from io import BufferedReader
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.core_helpers import as_object_list, keyword_arguments
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.llms.openai import FileTypes
from litellm.types.router import GenericLiteLLMParams
from litellm.utils import ImageResponse

from ..common_utils import OpenAIError
from ..workload_identity import resolve_openai_bearer_token

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


_DECODED_JSON: Final = TypeAdapter(object)
_UPLOAD_TUPLE: Final = TypeAdapter(tuple[object, ...])
_UPLOAD_LIST: Final = TypeAdapter(list[object])


class _ImageResponseFields(TypedDict, total=False, extra_items=object):
    pass


def _upload_file_name(upload: object, default_name: str) -> object:
    if isinstance(upload, os.PathLike):
        return Path(upload).name
    if isinstance(upload, BufferedReader) and isinstance(upload.name, str):
        return Path(upload.name).name
    return default_name


def _upload_content(upload: object) -> object:
    return Path(upload).read_bytes() if isinstance(upload, os.PathLike) else upload


def _as_upload_tuple(upload: object) -> tuple[object, ...] | None:
    raw: Final[object] = upload
    if not isinstance(upload, tuple):
        return None
    return _UPLOAD_TUPLE.validate_python(raw)


def _first_upload(upload: object) -> object:
    raw: Final[object] = upload
    if not isinstance(upload, list):
        return upload
    uploads: Final = _UPLOAD_LIST.validate_python(raw)
    return uploads[0] if uploads else None


def _build_upload_part(upload: object, default_name: str) -> tuple[object, ...]:
    parts: Final = _as_upload_tuple(upload)
    if parts is not None and 2 <= len(parts) <= 4:
        raw_name: Final[object] = parts[0]
        content: Final[object] = _upload_content(parts[1])
        resolved_name: Final[object] = raw_name if raw_name is not None else _upload_file_name(parts[1], default_name)
        raw_type: Final[object] = parts[2] if len(parts) >= 3 else None
        resolved_type: Final[object] = (
            raw_type if raw_type is not None else ImageEditRequestUtils.get_image_content_type(content)
        )
        if len(parts) == 4:
            return (resolved_name, content, resolved_type, parts[3])
        return (resolved_name, content, resolved_type)
    upload_content: Final = _upload_content(upload)
    image_content_type: Final = ImageEditRequestUtils.get_image_content_type(upload_content)
    return (_upload_file_name(upload, default_name), upload_content, image_content_type)


def _is_uploaded_file(value: object) -> bool:
    return value is not None and not isinstance(value, Mapping)


def _has_uploaded_file(value: object) -> bool:
    items: Final = as_object_list(value)
    return any(map(_is_uploaded_file, items)) if items is not None else _is_uploaded_file(value)


def _to_data_url(upload: object) -> str:
    part: Final = _build_upload_part(upload, "image.png")
    content, content_type = part[1], part[2]
    if hasattr(content, "read"):
        position: Final = content.tell()
        content.seek(0)
        raw = content.read()
        content.seek(position)  # leave the input intact for retries and fallbacks
    else:
        raw = content
    return f"data:{content_type};base64,{base64.b64encode(raw).decode()}"


def _as_reference(upload: object) -> object:
    return upload if isinstance(upload, Mapping) else {"image_url": _to_data_url(upload)}


def _from_reference(reference: object) -> object:
    url: Final = reference.get("image_url") if isinstance(reference, Mapping) else reference
    if not isinstance(url, str):
        return reference
    header, _, payload = url.partition(",")
    if not (header.startswith("data:") and header.endswith(";base64")):
        raise ValueError("multipart image edits accept files or base64 data URLs, not remote URLs or file IDs")
    content_type: Final = header[len("data:") : -len(";base64")]
    extension: Final = content_type.rpartition("/")[2] or "png"
    return (f"image.{extension}", base64.b64decode(payload, validate=True), content_type)


class OpenAIImageEditConfig(BaseImageEditConfig):
    """
    Base configuration for OpenAI image edit API.
    Used for models like gpt-image-1 that support multiple images.
    """

    request_format: str | None = None

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseImageEditConfig contract
        """
        All OpenAI Image Edits params are supported
        """
        return [
            "image",
            "prompt",
            "background",
            "input_fidelity",
            "markup",
            "mask",
            "model",
            "n",
            "partial_images",
            "quality",
            "response_format",
            "size",
            "user",
            "extra_headers",
            "extra_query",
            "extra_body",
            "timeout",
        ]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """No mapping applied since inputs are in OpenAI spec already"""
        return dict(image_edit_optional_params)

    def _add_image_to_files(
        self,
        files_list: list[tuple[str, object]],
        image: object,
        field_name: str,
        default_name: str = "image.png",
    ) -> None:
        """Add an image to the files list with appropriate content type"""
        files_list.append((field_name, _build_upload_part(image, default_name)))

    def uses_json_body(
        self,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
    ) -> bool:
        if self.request_format is not None:
            return self.request_format == "json"
        return super().uses_json_body(image, image_edit_optional_request_params) or (
            "images" in image_edit_optional_request_params
            and not _has_uploaded_file(image)
            and not _has_uploaded_file(image_edit_optional_request_params.get("mask"))
            and not _has_uploaded_file(image_edit_optional_request_params.get("markup"))
        )

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> tuple[dict[str, object], RequestFiles]:
        """
        Transform image edit request to OpenAI API format.

        Handles multipart/form-data for images. Uses "image[]" field name
        to support multiple images (e.g., for gpt-image-1).
        """
        # Build request params, only including non-None values
        request_dict = MappingProxyType[str, object](
            {
                **({"model": model} if model else {}),
                **image_edit_optional_request_params,
                **({"image": image} if image is not None else {}),
                **({"prompt": prompt} if prompt is not None else {}),
            }
        )
        if self.uses_json_body(image, request_dict):
            body: Final = {key: value for key, value in request_dict.items() if key != "image"}
            if self.request_format == "json":
                uploads: Final = image if isinstance(image, list) else [image]
                references: Final = [_as_reference(item) for item in uploads if item is not None]
                if references:
                    body["images"] = [*body.get("images", []), *references]
                for name in ("mask", "markup"):
                    if _first_upload(body.get(name)) is not None:
                        body[name] = _as_reference(_first_upload(body[name]))
            return body, []

        #########################################################
        # Separate images, masks, and markup as `files` and send other parameters as `data`
        #########################################################
        _image_list = request_dict.get("image")
        if self.request_format == "multipart":
            uploads: Final = _image_list if isinstance(_image_list, list) else [_image_list]
            try:
                _image_list = [item for item in uploads if item is not None] + [
                    _from_reference(item) for item in request_dict.get("images") or []
                ]
                request_dict = {
                    key: _from_reference(value) if key in ("mask", "markup") else value
                    for key, value in request_dict.items()
                    if key != "images"
                }
            except ValueError as e:
                raise litellm.BadRequestError(
                    message=str(e), model=model, llm_provider=litellm_params.custom_llm_provider or "openai"
                )
        single_file_uploads: Final = (
            ("mask", _first_upload(request_dict.get("mask"))),
            ("markup", _first_upload(request_dict.get("markup"))),
        )
        not_a_file_field: Final = next(
            (field_name for field_name, upload in single_file_uploads if isinstance(upload, (Mapping, str))), None
        )
        if not_a_file_field is not None:
            raise litellm.BadRequestError(
                message=(
                    f"'{not_a_file_field}' must be an uploaded image file, such as bytes, an open file or a "
                    "pathlib.Path. A JSON image reference or a string cannot be sent in a multipart image edit."
                ),
                model=model,
                llm_provider=litellm_params.custom_llm_provider or "openai",
            )
        data_without_files: Final = {k: v for k, v in request_dict.items() if k not in ["image", "mask", "markup"]}
        files_list: Final[list[tuple[str, Any]]] = []

        # Handle image parameter
        if _image_list is not None:
            image_list: Final = [_image_list] if not isinstance(_image_list, list) else _image_list

            for _image in image_list:
                if _image is not None:
                    self._add_image_to_files(
                        files_list=files_list,
                        image=_image,
                        field_name="image[]",
                    )
        for field_name, upload in single_file_uploads:
            if upload is not None:
                self._add_image_to_files(
                    files_list=files_list,
                    image=upload,
                    field_name=field_name,
                    default_name=f"{field_name}.png",
                )

        return data_without_files, files_list

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        """No transform applied since outputs are in OpenAI spec already"""
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        return ImageResponse(**_ImageResponseFields(**keyword_arguments(raw_response_json, ImageResponse)))

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        bearer_token: Final = resolve_openai_bearer_token(
            api_key=api_key, api_base=api_base, litellm_params=litellm_params
        )
        headers.update({"Authorization": f"Bearer {bearer_token}"})
        return headers

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Get the endpoint for OpenAI responses API
        """
        api_base = (
            api_base
            or litellm.api_base
            or get_secret_str("OPENAI_BASE_URL")
            or get_secret_str("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        )

        return join_api_base(api_base, "images/edits")
