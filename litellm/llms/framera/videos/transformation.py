"""
Framera films through the `/v1/videos` API. A film is created with `POST /v1/videos`, polled with
`GET /v1/jobs/{id}`, and its MP4 is downloaded from the finished job's output URL. The job carries its own price,
reported as `provider_reported_cost_usd`.

Docs: https://developer.framera.ai
"""

import math
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final, Literal
from urllib.parse import quote

import httpx
from httpx._types import FileContent, RequestFiles
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.constants import FRAMERA_MAX_OUTPUT_DOWNLOAD_BYTES
from litellm.litellm_core_utils.url_utils import async_safe_get, safe_get
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.videos.async_task_utils import unsupported_video_fields
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    HTTPResponseLimitError,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared HTTP factory lacks typed params
    get_httpx_client,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # shared HTTP factory is private
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.types.videos.main import CharacterObject, VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider, encode_video_id_with_provider

_FRAMERA_PROVIDER: Final[str] = LlmProviders.FRAMERA.value
_DEFAULT_API_BASE: Final = "https://api.framera.ai"
_ASPECT_RATIOS: Final = frozenset({"16:9", "9:16", "1:1", "21:9", "4:3", "3:4"})
_RESOLUTION_TIERS: Final = ((480, "480p"), (720, "720p"))
_TOP_RESOLUTION: Final = "1080p"
_STATUS_MAP: Final[Mapping[str, str]] = MappingProxyType(
    {"queued": "queued", "running": "in_progress", "succeeded": "completed", "failed": "failed", "cancelled": "failed"}
)


class FrameraError(BaseLLMException):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)


class _Price(_FrozenModel):
    amount: float


class _Output(_FrozenModel):
    type: str
    url: str


class _JobError(_FrozenModel):
    code: str | None = None
    message: str


class _Job(_FrozenModel):
    id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    model: str | None = None
    duration_seconds: int | None = Field(default=None, alias="durationSeconds")
    resolution: str | None = None
    price: _Price | None = None
    outputs: tuple[_Output, ...] = ()
    error: _JobError | None = None
    created_at: str | None = Field(default=None, alias="createdAt")
    completed_at: str | None = Field(default=None, alias="completedAt")


class _ErrorBody(_FrozenModel):
    error: _JobError


_JOB: Final = TypeAdapter(_Job)
_ERROR_BODY: Final = TypeAdapter(_ErrorBody)
_IMAGE_URL_OBJECT: Final = TypeAdapter(dict[str, object])


def _invalid(message: str) -> FrameraError:
    return FrameraError(status_code=400, message=message, headers=None)


def _job(raw_response: httpx.Response) -> _Job:
    try:
        return _JOB.validate_json(raw_response.content)
    except ValidationError as error:
        raise FrameraError(
            status_code=raw_response.status_code,
            message=f"Framera returned an unexpected response: {raw_response.text[:500]}",
            headers=raw_response.headers,
        ) from error


def _timestamp(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _duration(seconds: object) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float, str)):
        raise _invalid("Framera seconds must be a whole number of seconds")
    try:
        value: Final = float(seconds)
    except (ValueError, OverflowError) as error:
        raise _invalid("Framera seconds must be a whole number of seconds") from error
    if not math.isfinite(value) or not value.is_integer():
        raise _invalid("Framera seconds must be a whole number of seconds")
    return int(value)


def _resolution(short_side: int) -> str:
    return next((name for limit, name in _RESOLUTION_TIERS if short_side <= limit), _TOP_RESOLUTION)


def _size_params(size: object) -> Mapping[str, str]:
    if not isinstance(size, str):
        return MappingProxyType({})
    normalized: Final = size.strip().lower()
    if normalized in {"480p", "720p", "1080p"}:
        return MappingProxyType({"resolution": normalized})
    width_text, _, height_text = normalized.partition("x")
    if not (width_text.isdecimal() and height_text.isdecimal()) or int(width_text) <= 0 or int(height_text) <= 0:
        return MappingProxyType({})
    width: Final = int(width_text)
    height: Final = int(height_text)
    divisor: Final = math.gcd(width, height)
    ratio: Final = f"{width // divisor}:{height // divisor}"
    return MappingProxyType(
        {"resolution": _resolution(min(width, height)), **({"aspectRatio": ratio} if ratio in _ASPECT_RATIOS else {})}
    )


def _image_url(image: object) -> str:
    if isinstance(image, str):
        return image
    try:
        image_url: Final = _IMAGE_URL_OBJECT.validate_python(image).get("image_url")
        found: Final = (
            image_url if isinstance(image_url, str) else _IMAGE_URL_OBJECT.validate_python(image_url).get("url")
        )
    except ValidationError as error:
        raise _invalid("Framera needs a public image URL (or an upload_ id) for images") from error
    if not isinstance(found, str) or not found:
        raise _invalid("Framera needs a public image URL (or an upload_ id) for images")
    return found


def _image_params(params: VideoCreateOptionalRequestParams) -> Mapping[str, object]:
    frames: Final = tuple(params.get("frame_images") or ())
    first: Final = next((_image_url(frame) for frame in frames if frame["frame_type"] == "first_frame"), None)
    last: Final = next((_image_url(frame) for frame in frames if frame["frame_type"] == "last_frame"), None)
    reference: Final = params.get("input_reference")
    opening: Final = first if first is not None else (_image_url(reference) if reference is not None else None)
    references: Final = tuple(_image_url(item) for item in params.get("input_references") or ())
    return MappingProxyType(
        {
            **({"image": opening} if opening is not None else {}),
            **({"endImage": last} if last is not None else {}),
            **({"references": {"images": list(references)}} if references else {}),
        }
    )


def _video_object(job: _Job, model: str | None, custom_llm_provider: str | None) -> VideoObject:
    failed: Final = job.status in ("failed", "cancelled")
    usage: Final = {
        key: value
        for key, value in (
            ("duration_seconds", float(job.duration_seconds) if job.duration_seconds is not None else None),
            ("video_resolution", job.resolution),
            ("provider_reported_cost_usd", job.price.amount if job.price is not None else None),
        )
        if value is not None
    }
    return VideoObject(
        id=encode_video_id_with_provider(job.id, custom_llm_provider or _FRAMERA_PROVIDER, model or job.model),
        object="video",
        status=_STATUS_MAP[job.status],
        created_at=_timestamp(job.created_at),
        completed_at=_timestamp(job.completed_at),
        model=model or job.model,
        seconds=str(job.duration_seconds) if job.duration_seconds is not None else None,
        size=job.resolution,
        error=(
            {"code": (job.error.code if job.error else None) or "framera_error", "message": _failure(job)}
            if failed
            else None
        ),
        usage=usage,
    )


def _failure(job: _Job) -> str:
    return job.error.message if job.error is not None else f"The Framera film {job.status}"


def _video_url(raw_response: httpx.Response) -> str:
    job: Final = _job(raw_response)
    if job.status in ("failed", "cancelled"):
        raise FrameraError(status_code=422, message=_failure(job), headers=raw_response.headers)
    url: Final = next((output.url for output in job.outputs if output.type == "video"), None)
    if job.status != "succeeded" or url is None:
        raise FrameraError(
            status_code=409, message=f"The Framera film is not ready yet ({job.status})", headers=raw_response.headers
        )
    return url


def _download_too_large(url: str, error: HTTPResponseLimitError) -> FrameraError:
    return FrameraError(
        status_code=502, message=f"The Framera film at {url} is too large to download: {error}", headers=None
    )


def _get_framera_async_httpx_client() -> AsyncHTTPHandler:
    return get_async_httpx_client(llm_provider=LlmProviders.FRAMERA)


class FrameraVideoConfig(BaseVideoConfig):
    def __init__(
        self,
        sync_client_factory: Callable[[], HTTPHandler] = get_httpx_client,
        async_client_factory: Callable[[], AsyncHTTPHandler] = _get_framera_async_httpx_client,
    ) -> None:
        super().__init__()
        self._sync_client_factory: Final = sync_client_factory
        self._async_client_factory: Final = async_client_factory

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: base class contract returns a plain list
        return ["model", "prompt", "input_reference", "seconds", "size", "user", "extra_headers"]

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: base class contract returns a plain dict
        unsupported: Final = unsupported_video_fields(
            video_create_optional_params,
            model,
            _FRAMERA_PROVIDER,
            drop_params,
            frozenset({"duration", "aspect_ratio", "frame_images", "input_references", "generate_audio"}),
        )
        native: Final = frozenset({"duration", "aspect_ratio", "frame_images", "input_references", "generate_audio"})
        handled: Final = frozenset(self.get_supported_openai_params(model)) | native | unsupported
        seconds: Final = video_create_optional_params.get("duration", video_create_optional_params.get("seconds"))
        aspect_ratio: Final = video_create_optional_params.get("aspect_ratio")
        generate_audio: Final = video_create_optional_params.get("generate_audio")
        return {
            **_size_params(video_create_optional_params.get("size")),
            **({"durationSeconds": _duration(seconds)} if seconds is not None else {}),
            **({"aspectRatio": aspect_ratio} if aspect_ratio is not None else {}),
            **({"sound": generate_audio} if generate_audio is not None else {}),
            **_image_params(video_create_optional_params),
            **{key: value for key, value in video_create_optional_params.items() if key not in handled},
        }

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: base class contract
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class contract returns a plain dict
        resolved_key: Final = (
            api_key
            or (litellm_params.api_key if litellm_params is not None else None)
            or get_secret_str("FRAMERA_API_KEY")
        )
        if not resolved_key:
            raise FrameraError(
                status_code=401,
                message="Framera API key is required. Set FRAMERA_API_KEY or pass api_key.",
                headers=None,
            )
        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: base class contract
    ) -> str:
        return (api_base or get_secret_str("FRAMERA_API_BASE") or _DEFAULT_API_BASE).rstrip("/")

    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict[str, object],  # mutable-ok: base class contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
    ) -> tuple[dict[str, object], RequestFiles, str]:  # mutable-ok: base class contract
        body: Final = {
            **{key: value for key, value in video_create_optional_request_params.items() if key != "model"},
            "model": model,
            "prompt": prompt,
        }
        return body, [], f"{api_base}/v1/videos"

    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: object,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: base class contract
    ) -> VideoObject:
        return _video_object(_job(raw_response), model, custom_llm_provider)

    @staticmethod
    def _job_url(video_id: str, api_base: str) -> str:
        job_id: Final = decode_video_id_with_provider(video_id).get("video_id") or video_id
        return f"{api_base}/v1/jobs/{quote(job_id, safe='')}"

    def transform_video_status_retrieve_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base class contract
        return self._job_url(video_id, api_base), {}

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        custom_llm_provider: str | None = None,
        client: HTTPHandler | None = None,
    ) -> VideoObject:
        return _video_object(_job(raw_response), None, custom_llm_provider)

    def transform_video_content_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
        variant: str | None = None,
    ) -> tuple[str, dict[str, str]]:  # mutable-ok: base class contract
        return self._job_url(video_id, api_base), {}

    def transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        client: HTTPHandler | None = None,
    ) -> bytes:
        url: Final = _video_url(raw_response)
        try:
            response: Final = safe_get(
                client if client is not None else self._sync_client_factory(),
                url,
                max_response_bytes=FRAMERA_MAX_OUTPUT_DOWNLOAD_BYTES,
            )
        except HTTPResponseLimitError as error:
            raise _download_too_large(url, error) from error
        _ = response.raise_for_status()
        return response.content

    async def async_transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        client: AsyncHTTPHandler | None = None,
    ) -> bytes:
        url: Final = _video_url(raw_response)
        try:
            response: Final = await async_safe_get(
                client if client is not None else self._async_client_factory(),
                url,
                max_response_bytes=FRAMERA_MAX_OUTPUT_DOWNLOAD_BYTES,
            )
        except HTTPResponseLimitError as error:
            raise _download_too_large(url, error) from error
        _ = response.raise_for_status()
        return response.content

    def transform_video_remix_request(
        self,
        video_id: str,
        prompt: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
        extra_body: dict[str, object] | None = None,  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base class contract
        raise NotImplementedError("video remix is not supported for Framera")

    def transform_video_remix_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        custom_llm_provider: str | None = None,
    ) -> VideoObject:
        raise NotImplementedError("video remix is not supported for Framera")

    def transform_video_list_request(
        self,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_query: dict[str, object] | None = None,  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base class contract
        raise NotImplementedError("video listing is not supported for Framera")

    def transform_video_list_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        custom_llm_provider: str | None = None,
    ) -> object:
        raise NotImplementedError("video listing is not supported for Framera")

    def transform_video_delete_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base class contract
        raise NotImplementedError("video delete is not supported for Framera")

    def transform_video_delete_response(self, raw_response: httpx.Response, logging_obj: object) -> VideoObject:
        raise NotImplementedError("video delete is not supported for Framera")

    def transform_video_create_character_request(
        self,
        name: str,
        video: object,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
    ) -> tuple[str, list[object]]:  # mutable-ok: base class contract
        raise NotImplementedError("video character creation is not supported for Framera")

    def transform_video_create_character_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
    ) -> CharacterObject:
        raise NotImplementedError("video character creation is not supported for Framera")

    def transform_video_get_character_request(
        self,
        character_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base class contract
        raise NotImplementedError("video character retrieval is not supported for Framera")

    def transform_video_get_character_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
    ) -> CharacterObject:
        raise NotImplementedError("video character retrieval is not supported for Framera")

    def transform_video_edit_request(
        self,
        prompt: str,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
        video_file: FileContent | None = None,
        extra_body: dict[str, object] | None = None,  # mutable-ok: base class contract
        prefetched_source_data: dict[str, object] | None = None,  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object], RequestFiles | None]:  # mutable-ok: base class contract
        raise NotImplementedError("video edit is not supported for Framera")

    def transform_video_edit_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: base class contract
    ) -> VideoObject:
        raise NotImplementedError("video edit is not supported for Framera")

    def transform_video_extension_request(
        self,
        prompt: str,
        video_id: str,
        seconds: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base class contract
        extra_body: dict[str, object] | None = None,  # mutable-ok: base class contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base class contract
        raise NotImplementedError("video extension is not supported for Framera")

    def transform_video_extension_response(
        self,
        raw_response: httpx.Response,
        logging_obj: object,
        custom_llm_provider: str | None = None,
    ) -> VideoObject:
        raise NotImplementedError("video extension is not supported for Framera")

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,  # mutable-ok: base class contract
    ) -> BaseLLMException:
        try:
            message: Final = _ERROR_BODY.validate_json(error_message).error.message
        except ValidationError:
            return FrameraError(status_code=status_code, message=error_message, headers=headers)
        return FrameraError(status_code=status_code, message=message, headers=headers)
