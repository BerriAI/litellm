from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import urlencode

import httpx
from httpx._types import RequestFiles
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import async_safe_get, encode_url_path_segment, join_api_base, safe_get
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.videos.async_task_utils import (
    input_reference_url,
    polled_video_models,
    routed_video_models,
    video_image_params,
)
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared factory leaves params untyped
    get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared factory leaves params untyped
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider, extract_original_video_id

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

_API_BASE: Final = "https://api-singapore.klingai.com"
_STATUS: Final = MappingProxyType(
    {"submitted": "queued", "processing": "in_progress", "succeeded": "completed", "failed": "failed"}
)
_RATIOS: Final = frozenset({"21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive"})


class _Frame(BaseModel, frozen=True):
    role: Literal["first_frame", "last_frame"]
    image_url: Mapping[str, str]


class _Settings(BaseModel, frozen=True):
    duration: int = 30
    resolution: Literal["480p", "1080p"] = "1080p"
    aspect_ratio: str | None = None


class _Output(BaseModel, frozen=True):
    type: str
    url: str | None = None
    duration: str | int | float | None = None


class _Task(BaseModel, frozen=True):
    id: str = Field(min_length=1, pattern=r"^[^,;]+$")
    status: str
    create_time: int | None = None
    update_time: int | None = None
    message: str | None = None
    outputs: tuple[_Output, ...] | None = None

    @property
    def video(self) -> _Output | None:
        return next((item for item in self.outputs or () if item.type == "video"), None)


class _Reply(BaseModel, frozen=True):
    code: int
    message: str | None = None
    request_id: str | None = None
    data: object = None


_FRAMES: Final = TypeAdapter(tuple[_Frame, ...])
_TASKS: Final = TypeAdapter(tuple[_Task, ...])


def _invalid(model: str, message: str) -> UnsupportedParamsError:
    return UnsupportedParamsError(message=message, model=model, llm_provider="kling")


def _seconds(model: str, value: object) -> int:
    text: Final = str(value)
    if not (text.isascii() and text.isdecimal() and len(text) <= 2 and 3 <= int(text) <= 45):
        raise _invalid(model, "Kling duration must be a whole number of seconds between 3 and 45.")
    return int(text)


def _dimensions(ratio: str, short: int) -> str:
    width, height = map(int, ratio.split(":"))
    scale: Final = short / (2 * min(width, height))
    return f"{2 * round(width * scale)}x{2 * round(height * scale)}"


def _size(model: str, size: object) -> tuple[str | None, str | None]:
    if size is None:
        return None, None
    value: Final = str(size).lower()
    if value in ("480p", "1080p"):
        return value, None
    for resolution, short in (("480p", 480), ("1080p", 1080)):
        for ratio in _RATIOS - {"adaptive"}:
            if value == _dimensions(ratio, short):
                return resolution, ratio
    raise _invalid(model, "Kling size must use a supported aspect ratio at 480p or 1080p.")


def _settings(model: str, params: Mapping[str, object], has_frames: bool) -> _Settings:
    seconds: Final = _seconds(model, params.get("seconds", params.get("duration", 30)))
    if "duration" in params and seconds != _seconds(model, params["duration"]):
        raise _invalid(model, "seconds and duration disagree.")
    size_resolution, size_ratio = _size(model, params.get("size"))
    resolution: Final = str(params.get("resolution", size_resolution or "1080p")).lower()
    if resolution not in ("480p", "1080p") or (size_resolution and resolution != size_resolution):
        raise _invalid(model, "Kling resolution must be 480p or 1080p and match size.")
    ratio: Final = params.get("aspect_ratio", None if has_frames else size_ratio)
    if has_frames and ratio is not None:
        raise _invalid(model, "The first frame determines the aspect ratio. Omit aspect_ratio.")
    if ratio is not None and (not isinstance(ratio, str) or ratio not in _RATIOS):
        raise _invalid(model, "Unsupported Kling aspect_ratio.")
    if ratio and size_ratio and ratio != size_ratio:
        raise _invalid(model, "Kling aspect_ratio and size disagree.")
    return _Settings(duration=seconds, resolution=resolution, aspect_ratio=ratio)


def _frame_url(model: str, image: object) -> str:
    try:
        url: Final = input_reference_url(image)
    except ValueError as exc:
        raise _invalid(model, str(exc)) from exc
    if url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
        return url.split(",", 1)[1]
    if not url.startswith(("http://", "https://")):
        raise _invalid(model, "Kling frames require a URL or a JPEG or PNG image.")
    return url


def _frames(model: str, params: Mapping[str, object], drop_params: bool) -> tuple[Mapping[str, str], ...]:
    reference: Final = params.get("input_reference")
    if reference is not None and "frame_images" not in params:
        return ({"type": "first_frame", "url": _frame_url(model, reference)},)
    if "frame_images" not in params:
        return ()
    media: Final = video_image_params(params, model, "kling", drop_params)
    frames: Final = _FRAMES.validate_python(media.get("content", ()))
    if not frames or frames[0].role != "first_frame":
        raise _invalid(model, "Kling requires a first_frame before an optional last_frame.")
    return tuple({"type": frame.role, "url": _frame_url(model, frame.image_url["url"])} for frame in frames)


def _task_url(api_base: str, video_id: str) -> str:
    task_id: Final = extract_original_video_id(video_id)
    if not task_id or "," in task_id:
        raise _invalid("", "Kling requires one task ID.")
    return join_api_base(api_base, "tasks") + "?" + urlencode({"task_ids": task_id})


def _error(status: int, message: str) -> BaseLLMException:
    request: Final = httpx.Request("GET", _API_BASE)
    return BaseLLMException(
        status_code=status,
        message=message,
        request=request,
        response=httpx.Response(status, request=request, text=message),
    )


def _task(response: httpx.Response, *, create: bool = False) -> _Task:
    try:
        reply: Final = _Reply.model_validate_json(response.content)
        if reply.code != 0:
            raise _error(
                402 if reply.code == 1102 else 429 if reply.code == 1303 else 400,
                f"Kling error {reply.code}: {reply.message} (request {reply.request_id})",
            )
        if create:
            created: Final = _Task.model_validate(reply.data)
            if created.status not in _STATUS:
                raise ValueError("Unknown Kling create status.")
            return created
        task_id: Final = response.request.url.params["task_ids"]
        tasks: Final = _TASKS.validate_python(reply.data)
    except ValidationError as exc:
        if create:
            raise ValueError("Malformed Kling create response.") from exc
        raise _error(502, "Malformed Kling task response.") from exc
    for task in tasks:
        if task.id == task_id:
            return task
    raise _error(404, "Kling task not found.")


def _video(task: _Task, model: str | None, served: str | None, settings: _Settings | None = None) -> VideoObject:
    status: Final = _STATUS.get(task.status)
    if status is None:
        raise _error(502, "Unknown Kling task status.")
    duration: Final = settings.duration if settings else task.video.duration if task.video else None
    return VideoObject(
        id=encode_video_id_with_provider(task.id, "kling", model, served),
        object="video",
        model=model,
        status=status,
        created_at=task.create_time // 1000 if task.create_time is not None else None,
        completed_at=task.update_time // 1000 if status == "completed" and task.update_time is not None else None,
        error={"message": task.message or "Kling video generation failed."} if status == "failed" else None,
        seconds=str(duration) if duration is not None else None,
        usage={"duration_seconds": settings.duration, "video_resolution": settings.resolution}
        if settings and status != "failed"
        else None,
    )


def _download_url(response: httpx.Response) -> str:
    task: Final = _task(response)
    if task.status not in _STATUS:
        raise _error(502, "Unknown Kling task status.")
    if task.status == "failed":
        raise _error(400, task.message or "Kling video generation failed.")
    if task.status != "succeeded":
        raise _error(400, "Kling video is not ready.")
    output: Final = task.video
    if not output or not output.url:
        raise _error(502, "Kling task was missing its video output.")
    return output.url


_LITELLM_CONTROLS: Final = frozenset({"drop_params", "additional_drop_params", "organization", "user"})


class KlingVideoConfig(BaseVideoConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseVideoConfig contract
        return [
            "model",
            "prompt",
            "seconds",
            "duration",
            "size",
            "resolution",
            "aspect_ratio",
            "input_reference",
            "frame_images",
            "extra_headers",
        ]

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseVideoConfig contract
        if not drop_params:
            return dict(video_create_optional_params)
        supported: Final = self.get_supported_openai_params(model)
        return {key: value for key, value in video_create_optional_params.items() if key in supported}

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseVideoConfig contract
        key: Final = (
            api_key or (litellm_params.api_key if litellm_params else None) or get_secret_str("KLING_AI_API_KEY")
        )
        if not key:
            raise _invalid(model, "Set KLING_AI_API_KEY or pass api_key for Kling video generation.")
        return {**headers, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: BaseVideoConfig contract
    ) -> str:
        return (api_base or _API_BASE).rstrip("/")

    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict[str, object],  # mutable-ok: BaseVideoConfig contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[dict[str, object], RequestFiles, str]:  # mutable-ok: BaseVideoConfig contract
        merged: Final = video_create_optional_request_params
        supported: Final = frozenset(self.get_supported_openai_params(model))
        allowed: Final = supported | _LITELLM_CONTROLS
        unsupported: Final = tuple(key for key, value in merged.items() if value is not None and key not in allowed)
        drop_params: Final = drops_unsupported_params(litellm_params.drop_params)
        if unsupported and not drop_params:
            raise _invalid(model, f"Kling video generation does not support {', '.join(unsupported)}.")
        params: Final = {key: value for key, value in merged.items() if key in supported and value is not None}
        if not prompt.strip():
            raise _invalid(model, "Kling requires a prompt.")
        frames: Final = _frames(model, params, drop_params)
        settings: Final = _settings(model, params, bool(frames))
        endpoint: Final = "image-to-video" if frames else "text-to-video"
        url: Final = join_api_base(api_base, f"{endpoint}/{encode_url_path_segment(model, field_name='model')}")
        return (
            {
                "settings": settings.model_dump(exclude_none=True),
                **({"contents": [{"type": "prompt", "text": prompt}, *frames]} if frames else {"prompt": prompt}),
            },
            (),
            url,
        )

    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: BaseVideoConfig contract
    ) -> VideoObject:
        settings: Final = _Settings.model_validate((request_data or {}).get("settings", {}))
        return _video(_task(raw_response, create=True), *(routed_video_models(logging_obj) or (model, None)), settings)

    def transform_video_status_retrieve_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        return _task_url(api_base, video_id), {}

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
        client: "HTTPHandler | None" = None,
    ) -> VideoObject:
        return _video(_task(raw_response), *polled_video_models(logging_obj))

    def transform_video_content_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        variant: str | None = None,
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        if variant not in (None, "video"):
            raise _invalid("", "Kling only supports the video variant.")
        return _task_url(api_base, video_id), {}

    def transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        client: "HTTPHandler | None" = None,
    ) -> bytes:
        response: Final = safe_get(client or get_httpx_client(), _download_url(raw_response))
        response.raise_for_status()
        return response.content

    async def async_transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        client: "AsyncHTTPHandler | None" = None,
    ) -> bytes:
        handler: Final = client or get_async_httpx_client(llm_provider=litellm.LlmProviders.KLING)
        response: Final = await async_safe_get(handler, _download_url(raw_response))
        response.raise_for_status()
        return response.content

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,  # mutable-ok: BaseVideoConfig contract
    ) -> BaseLLMException:
        try:
            code: Final = _Reply.model_validate_json(error_message).code
        except ValidationError:
            return BaseLLMException(status_code=status_code, message=error_message, headers=headers)
        return BaseLLMException(
            status_code=402 if code == 1102 else status_code, message=error_message, headers=headers
        )

    def transform_video_remix_request(
        self,
        video_id: str,
        prompt: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        extra_body: dict[str, object] | None = None,  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        raise NotImplementedError("Video remix is not supported by Kling.")

    def transform_video_remix_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
    ) -> VideoObject:
        raise NotImplementedError("Video remix is not supported by Kling.")

    def transform_video_list_request(
        self,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_query: dict[str, object] | None = None,  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        raise NotImplementedError("Kling supports video creation, status and content only.")

    def transform_video_list_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseVideoConfig contract
        raise NotImplementedError("Video list is not supported by Kling.")

    def transform_video_delete_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        raise NotImplementedError("Kling supports video creation, status and content only.")

    def transform_video_delete_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
    ) -> VideoObject:
        raise NotImplementedError("Video delete is not supported by Kling.")
