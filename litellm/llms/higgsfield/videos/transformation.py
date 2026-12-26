import time
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.cost.video.pricing import video_output_cost_per_second
from litellm.litellm_core_utils.url_utils import async_safe_get, safe_get
from litellm.llms.base_llm.videos.async_task_utils import (
    input_reference_url,
    polled_video_models,
    routed_video_models,
    unsupported_video_fields,
)
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared HTTP factory lacks typed params
    get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared HTTP factory lacks typed params
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider, extract_original_video_id

from ..common_utils import (
    DEFAULT_DURATION_SECONDS,
    HiggsfieldEndpoint,
    HiggsfieldError,
    HiggsfieldRequest,
    async_estimate_cost,
    auth_headers,
    endpoint_of,
    estimate_cost,
    has_rate,
    json_object,
    parse_size,
    raise_for_error,
    read_request,
    readable_error,
    requested_ratio,
    resolve_api_base,
    status_url,
    submit_url,
    unsupported,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_Params: TypeAlias = dict[str, object]
_Headers: TypeAlias = dict[str, str]

_OPENAI_PARAMS: Final = frozenset({"model", "prompt", "input_reference", "seconds", "size", "user", "extra_headers"})
_LITELLM_OPTIONS: Final = frozenset({"drop_params", "additional_drop_params", "extra_query", "extra_body"})
_NOT_NATIVE: Final = _OPENAI_PARAMS | _LITELLM_OPTIONS
_NATIVE_OPENROUTER_FIELDS: Final = frozenset({"generate_audio", "aspect_ratio", "seed", "duration"})
_FIRST_FRAME_FIELDS: Final = frozenset({"image_url", "first_frame_url"})
_SHOTS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_MODE_RESOLUTIONS: Final[Mapping[str, str]] = MappingProxyType({"std": "720p", "pro": "1080p", "4k": "4k"})
_LINES: Final[Mapping[str, int]] = MappingProxyType({"1k": 1080, "2k": 1440, "4k": 2160})


def _positive_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number: Final = float(value)
    except ValueError:
        return None
    return number if 0 < number < float("inf") else None


def _whole_seconds(value: object) -> int:
    seconds: Final = _positive_number(value)
    if seconds is None:
        raise HiggsfieldError(status_code=400, message="seconds must be a positive number")
    return int(seconds)


def _public_url(reference: object) -> str:
    url: Final = reference if isinstance(reference, str) else input_reference_url(reference)
    if not url.lower().startswith("https://"):
        raise HiggsfieldError(status_code=400, message="Higgsfield needs a public https URL for input_reference")
    return url


def _image_input(endpoint: HiggsfieldEndpoint | None, model: str, reference: object) -> Mapping[str, object]:
    if reference is None:
        return {}
    url: Final = _public_url(reference)
    field: Final = endpoint.image_field if endpoint is not None else "image_url"
    if field is None:
        raise HiggsfieldError(status_code=400, message=f"{model} takes no input_reference")
    return {field: [url] if field == "image_urls" else url}


def _lines(resolution: str) -> int | None:
    name: Final = resolution.lower()
    return _LINES.get(name) or (int(name.removesuffix("p")) if name.removesuffix("p").isdecimal() else None)


def _quality(
    endpoint: HiggsfieldEndpoint | None, model: str, size: tuple[int, int], drop_params: bool
) -> Mapping[str, object]:
    lines: Final = min(size)
    if endpoint is None:
        return {"resolution": f"{lines}p"}
    if endpoint.quality_modes:
        mode: Final = "std" if lines <= 720 else "pro" if lines <= 1080 else "4k"
        if mode not in endpoint.quality_modes and not drop_params:
            raise unsupported(f"{model} has no {lines}p output, only modes {', '.join(endpoint.quality_modes)}", model)
        return {"mode": mode if mode in endpoint.quality_modes else None}
    if not endpoint.resolutions:
        return {}
    resolution: Final = next((name for name in endpoint.resolutions if _lines(name) == lines), None)
    if resolution is None and not drop_params:
        raise unsupported(f"{model} has no {lines}p output, only {', '.join(endpoint.resolutions)}", model)
    return {"resolution": resolution}


def _ratio(
    endpoint: HiggsfieldEndpoint | None, model: str, size: object, first_frame: bool, drop_params: bool
) -> str | None:
    """A first frame sets the shape itself on the endpoints that take no aspect_ratio."""
    if first_frame and (endpoint is None or not endpoint.aspect_ratios):
        return None
    return requested_ratio(size, model, drop_params, endpoint)


def _duration(endpoint: HiggsfieldEndpoint | None, model: str, seconds: object, drop_params: bool) -> int | None:
    if seconds is None:
        return None
    if endpoint is None or endpoint.accepts_duration:
        return _whole_seconds(seconds)
    if drop_params:
        return None
    raise unsupported(f"{model} takes no seconds", model)


def _dearest(resolutions: Iterable[str]) -> str | None:
    return max(resolutions, key=lambda name: _lines(name) or 0, default=None)


def _resolution(endpoint: HiggsfieldEndpoint | None, body: Mapping[str, object]) -> str | None:
    """The resolution to bill. Only fields the endpoint has count, and a value it does not list is billed as the top one."""
    resolution: Final = body.get("resolution")
    if endpoint is None:
        return resolution if isinstance(resolution, str) else None
    if endpoint.quality_modes:
        mode: Final = body.get("mode")
        if mode is None:
            return None
        return _MODE_RESOLUTIONS[
            next((name for name in endpoint.quality_modes if name == mode), endpoint.quality_modes[-1])
        ]
    if resolution is None:
        return "480p" if endpoint.accepts_draft and body.get("draft") is True else None
    names: Final = {name.lower(): name for name in endpoint.resolutions}
    return names.get(str(resolution).lower()) or _dearest(endpoint.resolutions)


def _shot_seconds(body: Mapping[str, object]) -> float:
    if not body.get("multi_shots"):
        return 0
    try:
        shots: Final = _SHOTS.validate_python(body.get("multi_prompt"))
    except ValidationError:
        return 0
    return sum(_positive_number(shot.get("duration")) or 0 for shot in shots)


def _requested_seconds(endpoint: HiggsfieldEndpoint | None, body: Mapping[str, object]) -> float | None:
    if endpoint is not None and not endpoint.accepts_duration:
        return None
    seconds: Final = _positive_number(body.get("duration"))
    return seconds if seconds is not None and seconds >= 1 else None


def _billed_seconds(endpoint: HiggsfieldEndpoint | None, body: Mapping[str, object]) -> float:
    """Kling bills custom shots by the sum of their durations, so a longer sum wins over the duration field."""
    default: Final = endpoint.default_duration_seconds if endpoint is not None else DEFAULT_DURATION_SECONDS
    return max(_shot_seconds(body), _requested_seconds(endpoint, body) or default)


def _usage(model: str, body: Mapping[str, object]) -> _Params:
    endpoint: Final = endpoint_of(model)
    resolution: Final = _resolution(endpoint, body)
    return {
        "duration_seconds": _billed_seconds(endpoint, body),
        **({"video_resolution": resolution} if resolution is not None else {}),
    }


def _rate(rates: Mapping[str, float], resolution: str | None) -> float | None:
    return rates.get((resolution or "default").lower(), rates.get("default"))


def _cost_with_paid_options(model: str, body: Mapping[str, object]) -> float | None:
    """The published price when the request uses an option the plain per-second rate leaves out."""
    endpoint: Final = endpoint_of(model)
    options: Final = tuple(option for option in endpoint.paid_options if option.applies(body)) if endpoint else ()
    if not options:
        return None
    resolution: Final = _resolution(endpoint, body)
    row: Final = litellm.get_model_info(model=model, custom_llm_provider=litellm.LlmProviders.HIGGSFIELD.value)
    replaced: Final = tuple(
        rate for option in options if (rate := _rate(option.output_cost_per_second, resolution)) is not None
    )
    output_rate: Final = max(replaced) if replaced else video_output_cost_per_second(json_object(row), resolution) or 0
    inputs: Final = sum(
        option.input_seconds * (_rate(option.input_cost_per_second, resolution) or 0) + option.items_cost(body)
        for option in options
    )
    return _billed_seconds(endpoint, body) * output_rate + inputs


def _finished_video_url(raw_response: httpx.Response) -> str:
    finished: Final = read_request(raise_for_error(raw_response))
    if finished.failure is not None:
        raise HiggsfieldError(status_code=400, message=f"Video generation failed: {finished.failure}")
    if finished.status != "completed" or finished.video is None:
        raise HiggsfieldError(
            status_code=400, message=f"Video is not ready (status: {finished.status}). Poll it until it is completed."
        )
    return finished.video.url


class HiggsfieldVideoConfig(BaseVideoConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base-class signature
        return sorted(_OPENAI_PARAMS)

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> _Params:
        params: Final[Mapping[str, object]] = video_create_optional_params
        dropped: Final = unsupported_video_fields(
            video_create_optional_params, model, "higgsfield", drop_params, _NATIVE_OPENROUTER_FIELDS
        )
        size: Final = params.get("size")
        pixels: Final = parse_size(size)
        reference: Final = params.get("input_reference")
        endpoint: Final = endpoint_of(model)
        image: Final = _image_input(endpoint, model, reference)
        first_frame: Final = any(params.get(field) or image.get(field) for field in _FIRST_FRAME_FIELDS)
        translated: Final = {
            "duration": _duration(endpoint, model, params.get("seconds"), drop_params),
            "aspect_ratio": _ratio(endpoint, model, size, first_frame, drop_params),
            **(_quality(endpoint, model, pixels, drop_params) if pixels is not None else {}),
            **image,
        }
        native: Final = {key: value for key, value in params.items() if key not in _NOT_NATIVE and key not in dropped}
        return {**{key: value for key, value in translated.items() if value is not None}, **native}

    def validate_environment(
        self,
        headers: _Params,
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> _Params:
        return auth_headers(headers, api_key or (litellm_params.api_key if litellm_params is not None else None))

    def get_complete_url(self, model: str, api_base: str | None, litellm_params: _Params) -> str:
        return resolve_api_base(api_base)

    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: _Params,
        litellm_params: GenericLiteLLMParams,
        headers: _Params,
    ) -> tuple[_Params, RequestFiles, str]:
        body: Final[_Params] = {
            **({"prompt": prompt} if prompt else {}),
            **{key: value for key, value in video_create_optional_request_params.items() if key not in _NOT_NATIVE},
        }
        return body, [], submit_url(api_base, model)

    def estimate_video_create_cost(
        self,
        model: str,
        body: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        client: HTTPHandler,
        timeout: float | httpx.Timeout,
    ) -> float | None:
        quote: Final = estimate_cost(
            client,
            resolve_api_base(litellm_params.api_base),
            model,
            body,
            headers,
            timeout,
            has_other_price=has_rate(model, litellm_params.model_dump(exclude_none=True)),
        )
        return quote if quote is not None else _cost_with_paid_options(model, body)

    async def async_estimate_video_create_cost(
        self,
        model: str,
        body: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        client: AsyncHTTPHandler,
        timeout: float | httpx.Timeout,
    ) -> float | None:
        quote: Final = await async_estimate_cost(
            client,
            resolve_api_base(litellm_params.api_base),
            model,
            body,
            headers,
            timeout,
            has_other_price=has_rate(model, litellm_params.model_dump(exclude_none=True)),
        )
        return quote if quote is not None else _cost_with_paid_options(model, body)

    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
        custom_llm_provider: str | None = None,
        request_data: _Params | None = None,
    ) -> VideoObject:
        requested, served = routed_video_models(logging_obj) or (model, None)
        usage: Final = _usage(model, request_data or {})
        return self._video(
            read_request(raw_response),
            custom_llm_provider,
            requested,
            served,
            usage=usage,
            seconds=_requested_seconds(endpoint_of(model), request_data or {}),
        )

    def transform_video_status_retrieve_request(
        self, video_id: str, api_base: str, litellm_params: GenericLiteLLMParams, headers: _Headers
    ) -> tuple[str, _Params]:
        return status_url(api_base, extract_original_video_id(video_id)), {}

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
        custom_llm_provider: str | None = None,
        client: HTTPHandler | None = None,
    ) -> VideoObject:
        requested, served = polled_video_models(logging_obj)
        return self._video(read_request(raise_for_error(raw_response)), custom_llm_provider, requested, served)

    @staticmethod
    def _video(
        request: HiggsfieldRequest,
        provider: str | None,
        requested_model: str | None,
        served_model: str | None,
        usage: _Params | None = None,
        seconds: float | None = None,
    ) -> VideoObject:
        now: Final = int(time.time())
        completed: Final = request.status == "completed"
        return VideoObject(
            id=encode_video_id_with_provider(
                request.request_id, provider or litellm.LlmProviders.HIGGSFIELD.value, requested_model, served_model
            ),
            object="video",
            status="failed" if request.failure is not None else request.status,
            created_at=now,
            completed_at=now if completed else None,
            error={"code": request.status, "message": request.failure} if request.failure is not None else None,
            progress=100 if completed else 0,
            seconds=f"{seconds:g}" if seconds is not None else None,
            model=requested_model,
            usage=usage,
        )

    def transform_video_content_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: _Headers,
        variant: str | None = None,
    ) -> tuple[str, _Params]:
        return status_url(api_base, extract_original_video_id(video_id)), {}

    def transform_video_content_response(
        self, raw_response: httpx.Response, logging_obj: "LiteLLMLoggingObj", client: HTTPHandler | None = None
    ) -> bytes:
        download_client: Final = client or get_httpx_client()
        return raise_for_error(safe_get(download_client, _finished_video_url(raw_response))).content

    async def async_transform_video_content_response(
        self, raw_response: httpx.Response, logging_obj: "LiteLLMLoggingObj", client: AsyncHTTPHandler | None = None
    ) -> bytes:
        download_client: Final = client or get_async_httpx_client(llm_provider=litellm.LlmProviders.HIGGSFIELD)
        return raise_for_error(await async_safe_get(download_client, _finished_video_url(raw_response))).content

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,  # mutable-ok: base-class signature
    ) -> HiggsfieldError:
        return HiggsfieldError(status_code=status_code, message=readable_error(error_message), headers=headers)

    def transform_video_remix_request(
        self,
        video_id: str,
        prompt: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: _Headers,
        extra_body: _Params | None = None,
    ) -> tuple[str, _Params]:
        raise NotImplementedError("video remix is not supported for Higgsfield")

    def transform_video_remix_response(
        self, raw_response: httpx.Response, logging_obj: "LiteLLMLoggingObj", custom_llm_provider: str | None = None
    ) -> VideoObject:
        raise NotImplementedError("video remix is not supported for Higgsfield")

    def transform_video_list_request(
        self,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: _Headers,
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_query: _Params | None = None,
    ) -> tuple[str, _Params]:
        raise NotImplementedError("video listing is not supported for Higgsfield")

    def transform_video_list_response(
        self, raw_response: httpx.Response, logging_obj: "LiteLLMLoggingObj", custom_llm_provider: str | None = None
    ) -> object:
        raise NotImplementedError("video listing is not supported for Higgsfield")

    def transform_video_delete_request(
        self, video_id: str, api_base: str, litellm_params: GenericLiteLLMParams, headers: _Headers
    ) -> tuple[str, _Params]:
        raise NotImplementedError("video delete is not supported for Higgsfield")

    def transform_video_delete_response(
        self, raw_response: httpx.Response, logging_obj: "LiteLLMLoggingObj"
    ) -> VideoObject:
        raise NotImplementedError("video delete is not supported for Higgsfield")
