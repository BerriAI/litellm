import json
import re
from collections.abc import Mapping
from math import log
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeVar

import httpx
from httpx._types import RequestFiles
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import override

import litellm
from litellm.exceptions import AuthenticationError, UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import (
    async_safe_get,
    encode_url_path_segment,
    ensure_api_route,
    join_api_base,
    safe_get,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.videos.async_task_utils import (
    input_reference_url,
    polled_video_models,
    routed_video_models,
    video_image_params,
)
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    _get_httpx_client,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # house cached-client factory has no public alias and its stub leaves params untyped
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # factory stub leaves params untyped
)
from litellm.llms.tencent.image_generation.transformation import TOKENHUB_API_BASE
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider, extract_original_video_id

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging


_ParsedT = TypeVar("_ParsedT")


class TencentVideoError(BaseLLMException):
    pass


class _TaskError(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str | None = None
    message: str | None = None


class _TaskContent(BaseModel):
    model_config = ConfigDict(frozen=True)

    video_url: str | None = None
    last_frame_url: str | None = None


class _TaskUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_tokens: int | None = None
    completion_tokens: int | None = None


class _Task(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    id: str | None = None
    task_id: str | None = None
    status: str
    model: str | None = None
    error: _TaskError | None = None
    content: _TaskContent | None = None
    usage: _TaskUsage | None = None
    tokenhub_usage: _TaskUsage | None = None
    created_at: int | None = None
    updated_at: int | None = None
    completed_at: int | None = None
    resolution: str | None = None
    ratio: str | None = None
    duration: int | float | None = None


class _MediaUrl(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str


class _CallerMediaItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    type: Literal["image_url", "video_url", "audio_url"]
    image_url: _MediaUrl | None = None
    video_url: _MediaUrl | None = None
    audio_url: _MediaUrl | None = None
    role: Literal["first_frame", "last_frame", "reference_image", "reference_video", "reference_audio"] | None = None


class _TaskCreateResponse(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    id: str | None = None
    task_id: str | None = None
    status: str | None = None
    model: str | None = None
    created_at: int | None = None
    error: _TaskError | None = None


TOKENHUB_VIDEO_TASKS_PATH: Final = "/wand/vega-videos/tasks"
TOKENHUB_VIDEO_MODEL_PREFIX: Final = "wand-vega-video-"
TOKENHUB_VIDEO_DEFAULT_DURATION_SECONDS: Final = 5
TOKENHUB_VIDEO_RATIOS: Final = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive")

_NAMED_RATIOS: Final = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
_RATIO_BY_LOWER: Final = MappingProxyType({ratio.lower(): ratio for ratio in TOKENHUB_VIDEO_RATIOS})
_RESOLUTION_LITERAL_RE: Final = re.compile(r"^\d+[pPkK]$")
_TIER_BY_SHORTEST_SIDE: Final = MappingProxyType({768: "768P", 1080: "1080P", 1440: "2K", 2160: "4K"})
_TIER_BY_LONGEST_SIDE: Final = MappingProxyType({2048: "2K", 2560: "2K", 3840: "4K", 4096: "4K"})
_SHORTEST_SIDE_BY_TIER: Final = MappingProxyType({"768p": 768, "1080p": 1080, "2k": 1440, "4k": 2160})

_EMPTY_PARAMS: Final[dict[str, object]] = {}  # mutable-ok: BaseVideoConfig contract empty params
_TASK_ADAPTER: Final = TypeAdapter(_Task)
_TASK_CREATE_ADAPTER: Final = TypeAdapter(_TaskCreateResponse)
_CALLER_MEDIA_ITEM_ADAPTER: Final = TypeAdapter(_CallerMediaItem)
_CONTENT_LIST_ADAPTER: Final = TypeAdapter(tuple[dict[str, object], ...])
_OPTIONS_ADAPTER: Final = TypeAdapter(dict[str, object])
_DROP_KEYS_ADAPTER: Final = TypeAdapter(frozenset[str])

_STATUS_MAP: Final = MappingProxyType(
    {
        "queued": "queued",
        "running": "in_progress",
        "succeeded": "completed",
        "failed": "failed",
        "cancelled": "cancelled",
        "canceled": "cancelled",
        "expired": "failed",
    }
)
_PENDING_STATUSES: Final = frozenset({"queued", "running"})
_TERMINAL_STATUSES: Final = frozenset({"completed", "failed", "cancelled"})

_CREATE_PASSTHROUGH_KEYS: Final = (
    "resolution",
    "ratio",
    "duration",
    "options",
    "seed",
    "watermark",
    "generate_audio",
)
_REQUEST_METADATA: Final = frozenset({"model", "prompt", "user", "extra_headers", "extra_query", "extra_body"})
_UNSUPPORTED_BY_TENCENT: Final = frozenset({"characters", "image"})
_MAPPED_ELSEWHERE: Final = frozenset({*_REQUEST_METADATA, *_UNSUPPORTED_BY_TENCENT, "seconds", "size", "aspect_ratio"})
_LITELLM_CONTROLS: Final = frozenset({"drop_params", "additional_drop_params", "organization"})
_MAPPED_EXTRA_BODY_COPIES: Final = frozenset(
    {"size", "seconds", "user", "aspect_ratio", "frame_images", "input_references"}
)
_CREATE_HANDLED_KEYS: Final = frozenset(
    {
        *_CREATE_PASSTHROUGH_KEYS,
        "content",
        "input_reference",
        *_MAPPED_EXTRA_BODY_COPIES,
        *_LITELLM_CONTROLS,
    }
)


def is_tokenhub_video_model(model: str) -> bool:
    return model.removeprefix(f"{LlmProviders.TENCENT.value}/").startswith(TOKENHUB_VIDEO_MODEL_PREFIX)


def tokenhub_video_base_url(api_base: str | None) -> str:
    base: Final = api_base or get_secret_str("TENCENT_API_BASE") or TOKENHUB_API_BASE
    trimmed: Final = base.rstrip("/")
    if trimmed.endswith(TOKENHUB_VIDEO_TASKS_PATH):
        trimmed_base: Final = trimmed[: -len(TOKENHUB_VIDEO_TASKS_PATH)]
        return ensure_api_route(trimmed_base, "v1")
    return ensure_api_route(trimmed, "v1")


def tokenhub_video_tasks_url(api_base: str | None) -> str:
    return join_api_base(tokenhub_video_base_url(api_base), TOKENHUB_VIDEO_TASKS_PATH)


def _video_error(raw_response: httpx.Response, status_code: int, message: str) -> TencentVideoError:
    return TencentVideoError(
        status_code=raw_response.status_code if raw_response.status_code >= 400 else status_code,
        message=message,
        headers=raw_response.headers,
    )


def _parse(adapter: TypeAdapter[_ParsedT], raw_response: httpx.Response) -> _ParsedT:
    try:
        return adapter.validate_python(raw_response.json())
    except (json.JSONDecodeError, ValidationError) as e:
        raise _video_error(raw_response, 502, f"Unexpected Tencent video response: {e}") from e


def _unsupported(model: str, message: str) -> UnsupportedParamsError:
    return UnsupportedParamsError(message=message, model=model, llm_provider="tencent")


def _droppable(model: str, message: str) -> UnsupportedParamsError:
    return _unsupported(model, f"{message}, set drop_params=True to ignore it")


def _drops_params(litellm_params: GenericLiteLLMParams) -> bool:
    return litellm_params.drop_params is True or litellm.drop_params is True


def _additional_drop_keys(params: Mapping[str, object]) -> frozenset[str]:
    raw: Final = params.get("additional_drop_params")
    if isinstance(raw, (list, tuple, set, frozenset)):
        try:
            return _DROP_KEYS_ADAPTER.validate_python(raw)
        except ValidationError:
            return frozenset()
    return frozenset()


def _without(params: Mapping[str, object], keys: frozenset[str]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in params.items() if key not in keys})


def _duration_param(seconds: object) -> int | None:
    if isinstance(seconds, bool):
        return None
    if isinstance(seconds, int):
        return seconds
    if isinstance(seconds, float):
        return int(seconds) if seconds.is_integer() else None
    if isinstance(seconds, str):
        stripped: Final = seconds.strip()
        if stripped and stripped.lstrip("+-").isdigit():
            return int(stripped)
    return None


def _duration_fields(seconds: object, model: str, drop_params: bool) -> Mapping[str, object]:
    if seconds is None:
        return _EMPTY_PARAMS
    parsed: Final = _duration_param(seconds)
    if parsed is None or parsed <= 0:
        if drop_params:
            return _EMPTY_PARAMS
        raise _droppable(model, f"seconds/duration must be a positive whole number of seconds, got {seconds!r}")
    return MappingProxyType({"duration": parsed})


def _size_dimensions(size: str) -> tuple[int, int] | None:
    width_str, separator, height_str = size.lower().partition("x")
    if not separator or not (width_str.isdigit() and height_str.isdigit()):
        return None
    width: Final = int(width_str)
    height: Final = int(height_str)
    if width <= 0 or height <= 0:
        return None
    return width, height


def _ratio_value(ratio: str) -> float:
    width_str, _, height_str = ratio.partition(":")
    return int(width_str) / int(height_str)


def _ratio_from_dimensions(width: int, height: int) -> str:
    return min(_NAMED_RATIOS, key=lambda candidate: abs(log((width / height) / _ratio_value(candidate))))


def _resolution_from_dimensions(width: int, height: int) -> str:
    """Map pixel dimensions to a TokenHub resolution label without silently downgrading
    unsupported tiers (e.g. 1280x720 maps to ``"720P"`` so TokenHub answers 400 upstream
    rather than silently changing tiers)."""
    shortest: Final = min(width, height)
    longest: Final = max(width, height)
    if shortest in _TIER_BY_SHORTEST_SIDE:
        return _TIER_BY_SHORTEST_SIDE[shortest]
    if longest in _TIER_BY_LONGEST_SIDE:
        return _TIER_BY_LONGEST_SIDE[longest]
    return f"{shortest}P"


def _size_fields(size: object, model: str, drop_params: bool) -> Mapping[str, object]:
    if size is None:
        return _EMPTY_PARAMS
    if not isinstance(size, str) or not size.strip():
        if drop_params:
            return _EMPTY_PARAMS
        raise _droppable(model, f"invalid size: {size!r}")
    trimmed: Final = size.strip()
    ratio_match: Final = _RATIO_BY_LOWER.get(trimmed.lower())
    if ratio_match is not None:
        return MappingProxyType({"ratio": ratio_match})
    if _RESOLUTION_LITERAL_RE.match(trimmed):
        return MappingProxyType({"resolution": trimmed.upper()})
    dimensions: Final = _size_dimensions(trimmed)
    if dimensions is None:
        if drop_params:
            return _EMPTY_PARAMS
        raise _droppable(
            model,
            f"invalid size {size!r}; expected WxH (e.g. '1920x1080'), ratio (e.g. '16:9'), or tier (e.g. '1080P')",
        )
    width, height = dimensions
    return MappingProxyType(
        {
            "ratio": _ratio_from_dimensions(width, height),
            "resolution": _resolution_from_dimensions(width, height),
        }
    )


def _aspect_ratio_fields(aspect_ratio: object, model: str, drop_params: bool) -> Mapping[str, object]:
    if aspect_ratio is None:
        return _EMPTY_PARAMS
    if not isinstance(aspect_ratio, str) or not aspect_ratio.strip():
        if drop_params:
            return _EMPTY_PARAMS
        raise _droppable(model, f"invalid aspect_ratio: {aspect_ratio!r}")
    normalized: Final = _RATIO_BY_LOWER.get(aspect_ratio.strip().lower(), aspect_ratio.strip())
    return MappingProxyType({"ratio": normalized})


def _size_from_geometry(resolution: str | None, ratio: str | None) -> str | None:
    if not resolution or not ratio or ":" not in ratio:
        return None
    tier: Final = resolution.strip().lower()
    shortest_side: Final = _SHORTEST_SIDE_BY_TIER.get(tier)
    width_str, _, height_str = ratio.strip().partition(":")
    if shortest_side is None or not (width_str.isdigit() and height_str.isdigit()):
        return None
    ratio_width: Final = int(width_str)
    ratio_height: Final = int(height_str)
    if not ratio_width or not ratio_height:
        return None
    shortest_ratio_side: Final = min(ratio_width, ratio_height)
    return f"{-(-shortest_side * ratio_width // shortest_ratio_side)}x{-(-shortest_side * ratio_height // shortest_ratio_side)}"


def _supplied_content_items(supplied: object, model: str, drop_params: bool) -> tuple[dict[str, object], ...]:
    """Validate caller-supplied TokenHub ``content`` items.

    ``prompt`` is what LiteLLM input guardrails scan, so caller-supplied ``content`` may
    only carry media blocks (``image_url``, ``video_url``, ``audio_url``) and never text
    blocks that would bypass guardrails.
    """
    try:
        raw_items: Final = _CONTENT_LIST_ADAPTER.validate_python(supplied)
    except ValidationError:
        if drop_params:
            return ()
        raise _droppable(model, "content must be an array of TokenHub media items") from None

    validated: list[dict[str, object]] = []
    for raw_item in raw_items:
        if raw_item.get("type") == "text":
            if drop_params:
                continue
            raise _droppable(model, "content may only contain media items; put the text in prompt")
        try:
            media_item = _CALLER_MEDIA_ITEM_ADAPTER.validate_python(raw_item)
        except ValidationError:
            if drop_params:
                continue
            raise _droppable(
                model,
                "content items must be valid image_url, video_url, or audio_url objects; put the text in prompt",
            ) from None
        validated.append(media_item.model_dump(exclude_none=True))
    return tuple(validated)


def _sent_content(prompt: str, params: Mapping[str, object], model: str, drop_params: bool) -> list[dict[str, object]]:
    """Build the TokenHub ``content`` list: lead with ``prompt`` as the single text block, add
    ``input_reference`` as ``role="first_frame"`` unless already supplied, and pass through
    validated TokenHub media items (``last_frame``, ``reference_image``, ``reference_video``,
    ``reference_audio``)."""
    supplied_raw: Final = params.get("content")
    supplied: Final = _supplied_content_items(supplied_raw, model, drop_params) if supplied_raw is not None else ()
    items: list[dict[str, object]] = []
    if prompt:
        items.append({"type": "text", "text": prompt})

    reference: Final = params.get("input_reference")
    has_first_frame: Final = any(item.get("role") == "first_frame" for item in supplied)
    if reference is not None and not has_first_frame:
        try:
            url: Final = input_reference_url(reference)
        except ValueError as e:
            if not drop_params:
                raise _droppable(model, str(e)) from None
        else:
            items.append({"type": "image_url", "image_url": {"url": url}, "role": "first_frame"})

    items.extend(supplied)
    return items


def _seconds_label(seconds: object) -> str | None:
    if isinstance(seconds, float) and seconds.is_integer():
        return str(int(seconds))
    return None if seconds is None else str(seconds)


def _task_id(task: _Task | _TaskCreateResponse) -> str | None:
    return task.id or task.task_id


def _task_status(raw_status: str, raw_response: httpx.Response) -> str:
    status: Final = _STATUS_MAP.get(raw_status.strip().lower())
    if status is None:
        raise _video_error(raw_response, 502, f"Unknown Tencent video task status: {raw_status}")
    return status


def _task_usage(task: _Task) -> Mapping[str, object]:
    usage_obj: Final = task.usage or task.tokenhub_usage
    resolution: Final = task.resolution.strip().lower() if task.resolution else None
    return MappingProxyType(
        {
            key: value
            for key, value in (
                ("duration_seconds", float(task.duration) if task.duration is not None else None),
                ("video_resolution", resolution),
                ("total_tokens", usage_obj.total_tokens if usage_obj is not None else None),
            )
            if value is not None
        }
    )


def _video_object_from_task(task: _Task, raw_response: httpx.Response, model: str | None) -> VideoObject:
    task_id: Final = _task_id(task)
    if not task_id:
        raise _video_error(raw_response, 502, "Tencent video task response did not include an id")
    status: Final = _task_status(task.status, raw_response)
    usage: Final = _task_usage(task)
    seconds: Final = usage.get("duration_seconds")
    error: Final[dict[str, object] | None] = (  # mutable-ok: VideoObject.error is a dict field
        {key: value for key, value in (("code", task.error.code), ("message", task.error.message)) if value is not None}
        if task.error is not None
        else None
    )
    completed_at: Final = (
        (task.completed_at if task.completed_at is not None else task.updated_at)
        if status in _TERMINAL_STATUSES
        else None
    )
    return VideoObject(
        id=task_id,
        object="video",
        status=status,
        created_at=task.created_at,
        completed_at=completed_at,
        error=error,
        seconds=_seconds_label(seconds),
        size=_size_from_geometry(task.resolution, task.ratio),
        model=model or task.model,
        usage=dict(usage) if usage else None,
    )


def _video_url_from_task(task: _Task, raw_response: httpx.Response) -> str:
    if task.content is not None and task.content.video_url:
        return task.content.video_url
    status: Final = task.status.strip().lower()
    if status in _PENDING_STATUSES:
        raise _video_error(
            raw_response, 400, f"Video is still processing (status: {status}). Please wait and try again."
        )
    if task.error is not None and (task.error.message or task.error.code):
        raise _video_error(raw_response, 400, f"Video generation failed: {task.error.message or task.error.code}")
    if status == "expired":
        raise _video_error(raw_response, 400, "Video download URL expired.")
    if status in ("failed", "cancelled", "canceled"):
        raise _video_error(raw_response, 400, f"Video generation ended as {status} with no video URL.")
    raise _video_error(raw_response, 502, "Video URL not found in Tencent task response.")


def _build_cos_download_request(
    client: httpx.Client | httpx.AsyncClient,
    video_url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | httpx.Timeout | None = None,
    extensions: Mapping[str, object] | None = None,
) -> httpx.Request:
    """Build a raw GET request for a Tencent Cloud COS pre-signed URL.

    Passing ``video_url`` directly to ``build_request`` without ``params=...`` keeps
    COS signature query parameters (such as ``q-key-time=start;end``) byte-for-byte
    unmodified, and explicitly removes any ``Authorization`` header so TokenHub
    credentials are never sent to COS.
    """
    request: Final = client.build_request(
        "GET",
        video_url,
        headers=headers,
        timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
        extensions=extensions,
    )
    request.headers.pop("authorization", None)
    return request


class _RawCosFetcher:
    """``safe_get``-compatible sync fetcher that preserves COS pre-signed query strings verbatim."""

    def __init__(self, client: httpx.Client) -> None:
        self.client: Final = client

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> httpx.Response:
        del max_response_bytes
        request: Final = _build_cos_download_request(
            self.client, url, headers=headers, timeout=timeout, extensions=extensions
        )
        return self.client.send(request, follow_redirects=follow_redirects)


class _AsyncRawCosFetcher:
    """``async_safe_get``-compatible async fetcher that preserves COS pre-signed query strings verbatim."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client: Final = client

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> httpx.Response:
        del max_response_bytes
        request: Final = _build_cos_download_request(
            self.client, url, headers=headers, timeout=timeout, extensions=extensions
        )
        return await self.client.send(request, follow_redirects=follow_redirects)


class TencentVideoConfig(BaseVideoConfig):
    """Tencent TokenHub WAND video models (``wand-vega-video-*``) on ``/v1/videos``:
    create, status poll, and COS pre-signed content download."""

    @override
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseVideoConfig contract returns list
        return [
            "model",
            "prompt",
            "input_reference",
            "seconds",
            "size",
            "user",
            "extra_headers",
            "content",
            "frame_images",
            "input_references",
            "aspect_ratio",
            *_CREATE_PASSTHROUGH_KEYS,
        ]

    @override
    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseVideoConfig contract
        requested: Final = video_image_params(
            _without(video_create_optional_params, _additional_drop_keys(video_create_optional_params)),
            model,
            "tencent",
            drop_params,
        )
        if (
            not drop_params
            and requested.get("duration") is not None
            and requested.get("seconds") is not None
            and _duration_param(requested["duration"]) != _duration_param(requested["seconds"])
        ):
            raise _droppable(model, "duration and seconds must agree")
        unsupported: Final = next(
            (key for key, value in requested.items() if key in _UNSUPPORTED_BY_TENCENT and value is not None),
            None,
        )
        if unsupported is not None and not drop_params:
            raise _droppable(model, f"'{unsupported}' is not supported by Tencent video generation")
        passthrough: Final = MappingProxyType(
            {
                key: value
                for key, value in requested.items()
                if value is not None and key not in _MAPPED_ELSEWHERE and key != "duration"
            }
        )
        return {
            **_size_fields(requested.get("size"), model, drop_params),
            **_aspect_ratio_fields(requested.get("aspect_ratio"), model, drop_params),
            **passthrough,
            **_duration_fields(requested.get("duration", requested.get("seconds")), model, drop_params),
        }

    def _resolve_api_key(
        self,
        api_key: str | None,
        litellm_params: GenericLiteLLMParams | None,
        model: str,
    ) -> str:
        resolved_api_key: Final = (
            api_key
            or (litellm_params.api_key if litellm_params is not None and litellm_params.api_key else None)
            or get_secret_str("TENCENT_API_KEY")
        )
        if not resolved_api_key:
            raise AuthenticationError(
                message="TENCENT_API_KEY is not set. Set it in the environment or pass api_key.",
                llm_provider="tencent",
                model=model,
            )
        return resolved_api_key

    @override
    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseVideoConfig contract
        resolved_api_key: Final = self._resolve_api_key(api_key, litellm_params, model)
        headers.update({"Authorization": f"Bearer {resolved_api_key}", "Content-Type": "application/json"})
        return headers

    @override
    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        return tokenhub_video_base_url(api_base)

    @override
    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict[str, object],  # mutable-ok: BaseVideoConfig contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[dict[str, object], RequestFiles, str]:  # mutable-ok: BaseVideoConfig contract
        drop_params: Final = _drops_params(litellm_params)
        dropped_by_config: Final = _additional_drop_keys(video_create_optional_request_params)
        params: Final = _without(video_create_optional_request_params, dropped_by_config)

        unknown_fields: Final = tuple(
            sorted(key for key, value in params.items() if value is not None and key not in _CREATE_HANDLED_KEYS)
        )
        if unknown_fields and not drop_params:
            raise _droppable(model, f"litellm does not send {', '.join(unknown_fields)} to Tencent video generation")

        content: Final = _sent_content(prompt, params, model, drop_params)
        if not content:
            raise _unsupported(model, "Tencent video generation requires a prompt or content blocks")

        requested_duration: Final = params.get("duration")
        duration_fields: Final = _duration_fields(requested_duration, model, drop_params)

        options_raw: Final = params.get("options")
        options_fields: Mapping[str, object] = _EMPTY_PARAMS
        if options_raw is not None:
            try:
                options_fields = MappingProxyType({"options": _OPTIONS_ADAPTER.validate_python(options_raw)})
            except ValidationError:
                if not drop_params:
                    raise _droppable(model, "options must be a JSON object") from None

        passthrough_fields: Final = {
            key: params[key]
            for key in _CREATE_PASSTHROUGH_KEYS
            if key not in {"duration", "options"} and params.get(key) is not None
        }

        request_data: Final[dict[str, object]] = {  # mutable-ok: JSON request body
            "model": model,
            "content": content,
            **passthrough_fields,
            **duration_fields,
            **options_fields,
        }
        return request_data, (), tokenhub_video_tasks_url(api_base)

    @override
    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: BaseVideoConfig contract
    ) -> VideoObject:
        task: Final = _parse(_TASK_CREATE_ADAPTER, raw_response)
        task_id: Final = _task_id(task)
        if not task_id:
            message: Final = task.error.message if task.error is not None and task.error.message else "no task id"
            raise _video_error(raw_response, 400, f"Tencent did not return a video task id: {message}")
        requested: Final = request_data or _EMPTY_PARAMS
        status: Final = _task_status(task.status, raw_response) if task.status else "queued"
        duration: Final = _duration_param(requested.get("duration"))
        resolution: Final = requested.get("resolution")
        ratio: Final = requested.get("ratio")
        requested_model, served_model = routed_video_models(logging_obj) or (model, None)
        usage: Final = {
            key: value
            for key, value in (
                ("duration_seconds", float(duration) if duration is not None and duration > 0 else None),
                ("video_resolution", resolution.strip().lower() if isinstance(resolution, str) else None),
            )
            if value is not None
        }
        return VideoObject(
            id=encode_video_id_with_provider(task_id, custom_llm_provider, requested_model, served_model)
            if custom_llm_provider
            else task_id,
            object="video",
            status=status,
            created_at=task.created_at,
            model=model,
            seconds=_seconds_label(duration),
            size=_size_from_geometry(
                resolution if isinstance(resolution, str) else None,
                ratio if isinstance(ratio, str) else None,
            ),
            usage=usage or None,
        )

    @staticmethod
    def _task_url(video_id: str, api_base: str) -> str:
        original_task_id: Final = extract_original_video_id(video_id)
        encoded_task_id: Final = encode_url_path_segment(original_task_id, field_name="video_id")
        return f"{tokenhub_video_tasks_url(api_base)}/{encoded_task_id}"

    @override
    def transform_video_status_retrieve_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        return self._task_url(video_id, api_base), _EMPTY_PARAMS

    @override
    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
        client: "HTTPHandler | None" = None,
    ) -> VideoObject:
        task: Final = _parse(_TASK_ADAPTER, raw_response)
        model, served_model = polled_video_models(logging_obj)
        video_obj: Final = _video_object_from_task(task, raw_response, model)
        if custom_llm_provider:
            video_obj.id = encode_video_id_with_provider(video_obj.id, custom_llm_provider, model, served_model)
        return video_obj

    @override
    def transform_video_content_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        variant: str | None = None,
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        return self._task_url(video_id, api_base), _EMPTY_PARAMS

    @override
    def transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        client: "HTTPHandler | None" = None,
    ) -> bytes:
        video_url: Final = _video_url_from_task(_parse(_TASK_ADAPTER, raw_response), raw_response)
        httpx_client: Final[HTTPHandler] = client if client is not None else _get_httpx_client()
        video_response: Final = safe_get(_RawCosFetcher(httpx_client.client), video_url)
        video_response.raise_for_status()
        return video_response.content

    @override
    async def async_transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        client: "AsyncHTTPHandler | None" = None,
    ) -> bytes:
        video_url: Final = _video_url_from_task(_parse(_TASK_ADAPTER, raw_response), raw_response)
        async_httpx_client: Final[AsyncHTTPHandler] = (
            client if client is not None else get_async_httpx_client(llm_provider=litellm.LlmProviders.TENCENT)
        )
        video_response: Final = await async_safe_get(_AsyncRawCosFetcher(async_httpx_client.client), video_url)
        video_response.raise_for_status()
        return video_response.content

    @override
    def transform_video_remix_request(
        self,
        video_id: str,
        prompt: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
        extra_body: dict[str, object] | None = None,  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        raise NotImplementedError("Video remix is not supported by Tencent TokenHub.")

    @override
    def transform_video_remix_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
    ) -> VideoObject:
        raise NotImplementedError("Video remix is not supported by Tencent TokenHub.")

    @override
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
        raise NotImplementedError("Video list is not supported by Tencent TokenHub.")

    @override
    def transform_video_list_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
        custom_llm_provider: str | None = None,
    ) -> object:
        raise NotImplementedError("Video list is not supported by Tencent TokenHub.")

    @override
    def transform_video_delete_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: BaseVideoConfig contract
        raise NotImplementedError("Video delete is not supported by Tencent TokenHub.")

    @override
    def transform_video_delete_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "Logging",
    ) -> VideoObject:
        raise NotImplementedError("Video delete is not supported by Tencent TokenHub.")

    @override
    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,  # mutable-ok: BaseVideoConfig contract
    ) -> BaseLLMException:
        return TencentVideoError(status_code=status_code, message=error_message, headers=headers)
