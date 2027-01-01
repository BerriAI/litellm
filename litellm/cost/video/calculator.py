from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.cost.shared.constants import VIDEO_POLL_CALL_TYPES
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.model_cost_table import published
from litellm.types.utils import ModelInfo

_VIDEO_USAGE_NUMBER: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)
_TOKENS_PER_MILLION: Final = 1_000_000
_VIDEO_COST_INFO: Final = TypeAdapter(Mapping[str, object])


@dataclass(frozen=True, slots=True)
class VideoGenerationCostRequest:
    model: str
    custom_llm_provider: str | None
    usage: object
    model_info: ModelInfo | None = None
    requested_model: str | None = None
    call_type: str | None = None


class VideoGenerationCostCalculator(Protocol):
    def calculate(self, request: VideoGenerationCostRequest) -> float: ...


class ProviderVideoGenerationCostCalculator:
    def calculate(self, request: VideoGenerationCostRequest) -> float:
        from litellm.cost.video.pricing import video_cost_per_million_tokens, video_generation_cost

        duration_seconds: Final = _VIDEO_USAGE_NUMBER.validate_python(
            _video_usage_value(request.usage, "duration_seconds")
        )
        provider_reported_cost: Final = _VIDEO_USAGE_NUMBER.validate_python(
            _video_usage_value(request.usage, "provider_reported_cost_usd")
        )
        resolution_value: Final = _video_usage_value(request.usage, "video_resolution")
        video_resolution: Final = str(resolution_value).strip().lower() if resolution_value is not None else None
        has_video_input: Final = _video_usage_value(request.usage, "has_video_input") is True
        rate_info: Final = (
            request.model_info
            if request.model_info is not None
            else _video_cost_info(request.model, request.custom_llm_provider)
        )
        token_rate: Final = (
            video_cost_per_million_tokens(rate_info, video_resolution, has_video_input)
            if rate_info is not None
            else None
        )

        if token_rate is not None:
            tokens: Final = _billed_video_tokens(request.usage)
            if tokens is None:
                verbose_logger.info(
                    "Video model %s bills by the tokens the task reports, which this response does not carry yet, "
                    "so the task settles at completion",
                    request.model,
                )
                return 0.0
            return tokens * token_rate / _TOKENS_PER_MILLION * _video_count(request.usage) + _video_input_image_cost(
                request.requested_model or request.model,
                request.custom_llm_provider,
                request.model_info,
                request.usage,
            )
        if request.call_type in VIDEO_POLL_CALL_TYPES:
            verbose_logger.info(
                "Polling video model %s costs nothing: it bills its tasks when they are created", request.model
            )
            return 0.0
        if request.model_info is None and provider_reported_cost is not None:
            return float(provider_reported_cost)
        if duration_seconds is not None:
            return video_generation_cost(
                model=request.model,
                duration_seconds=duration_seconds,
                custom_llm_provider=request.custom_llm_provider,
                model_info=request.model_info,
                video_resolution=video_resolution,
                has_video_input=has_video_input,
            ) * _video_count(request.usage) + _video_input_image_cost(
                request.requested_model or request.model, request.custom_llm_provider, request.model_info, request.usage
            )
        return default_video_cost_calculator(
            model=request.model,
            duration_seconds=0.0,
            custom_llm_provider=request.custom_llm_provider,
            model_info=request.model_info,
            video_resolution=video_resolution,
            has_video_input=has_video_input,
        ) * _video_count(request.usage)


def _video_usage_value(usage: object, field: str) -> object:
    fields: Final = as_str_mapping(usage)
    return fields.get(field) if fields is not None else attribute_or_none(usage, field)


def _billed_video_tokens(usage: object) -> float | None:
    """The tokens a provider bills a finished task by: its total, which counts a reference clip's own tokens when
    the task carries one, or the generated count for a provider that reports only that."""
    reported: Final = tuple(
        _VIDEO_USAGE_NUMBER.validate_python(_video_usage_value(usage, field))
        for field in ("total_tokens", "completion_tokens")
    )
    return next((tokens for tokens in reported if tokens is not None and tokens > 0), None)


def _video_count(usage: object) -> int:
    count: Final = _video_usage_value(usage, "video_count")
    return count if type(count) is int and count > 1 else 1


def _video_input_image_cost(
    model: str,
    custom_llm_provider: str | None,
    model_info: ModelInfo | None,
    usage: object,
) -> float:
    match usage:
        case {"billable_input_image_count": int(billable_input_images)} if billable_input_images > 0:
            deployment_rate: Final = model_info.get("input_cost_per_image") if model_info is not None else None
            image_rate: Final = (
                deployment_rate
                if deployment_rate is not None
                else litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider).get(
                    "input_cost_per_image"
                )
            )
            return billable_input_images * image_rate if isinstance(image_rate, (int, float)) else 0.0
        case _:
            return 0.0


def default_video_cost_calculator(
    model: str,
    duration_seconds: float,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    video_resolution: str | None = None,
    has_video_input: bool = False,
) -> float:
    from litellm.cost.video.pricing import video_clip_cost, video_output_cost_per_second

    cost_info: Final = (
        _VIDEO_COST_INFO.validate_python(model_info)
        if model_info is not None
        else _video_cost_info(model, custom_llm_provider)
    )
    if cost_info is None:
        raise Exception(f"Model not found in cost map for model={model}")

    clip_cost: Final = video_clip_cost(cost_info, duration_seconds, video_resolution)
    if clip_cost is not None:
        return clip_cost
    video_cost: Final = _VIDEO_USAGE_NUMBER.validate_python(cost_info.get("output_cost_per_video"))
    if video_cost is not None:
        return video_cost
    video_cost_per_second: Final = _VIDEO_USAGE_NUMBER.validate_python(
        cost_info.get("output_cost_per_video_per_second")
    )
    if video_cost_per_second is not None:
        return video_cost_per_second * duration_seconds
    output_cost_per_second: Final = video_output_cost_per_second(
        cost_info, video_resolution, has_video_input=has_video_input
    )
    if output_cost_per_second is not None:
        return output_cost_per_second * duration_seconds
    verbose_logger.info(
        "No cost information found for video model %s. Please add pricing to model_prices_and_context_window.json",
        model,
    )
    return 0.0


def _video_cost_info(model: str, custom_llm_provider: str | None) -> Mapping[str, object] | None:
    model_name_without_custom_llm_provider: Final = (
        model.replace(f"{custom_llm_provider}/", "")
        if custom_llm_provider and model.startswith(f"{custom_llm_provider}/")
        else None
    )
    base_model_name: Final = (
        f"{custom_llm_provider}/{model_name_without_custom_llm_provider}"
        if model_name_without_custom_llm_provider is not None
        else model
    )
    verbose_logger.debug("Looking up cost for video model: %s", base_model_name)
    models_to_check: Final = (
        base_model_name,
        model,
        model.split("/")[-1],
        model_name_without_custom_llm_provider,
        f"{custom_llm_provider}/{model}" if custom_llm_provider else None,
    )
    cost_map: Final = published()
    matched_model: Final = next(
        (candidate for candidate in models_to_check if candidate is not None and candidate in cost_map), None
    )
    return _VIDEO_COST_INFO.validate_python(cost_map[matched_model]) if matched_model is not None else None
