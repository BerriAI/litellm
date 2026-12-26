from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.model_cost_table import published
from litellm.types.utils import ModelInfo
from litellm.utils import get_model_info

_VIDEO_USAGE_NUMBER: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)
_VIDEO_COST_INFO: Final = TypeAdapter(Mapping[str, object])


@dataclass(frozen=True, slots=True)
class VideoGenerationCostRequest:
    model: str
    custom_llm_provider: str | None
    usage: object
    model_info: ModelInfo | None = None
    requested_model: str | None = None


class VideoGenerationCostCalculator(Protocol):
    def calculate(self, request: VideoGenerationCostRequest) -> float: ...


class ProviderVideoGenerationCostCalculator:
    def calculate(self, request: VideoGenerationCostRequest) -> float:
        duration_seconds: Final = _VIDEO_USAGE_NUMBER.validate_python(
            _video_usage_value(request.usage, "duration_seconds")
        )
        provider_reported_cost: Final = _VIDEO_USAGE_NUMBER.validate_python(
            _video_usage_value(request.usage, "provider_reported_cost_usd")
        )
        resolution_value: Final = _video_usage_value(request.usage, "video_resolution")
        video_resolution: Final = str(resolution_value).strip().lower() if resolution_value is not None else None

        if request.model_info is None and provider_reported_cost is not None:
            return float(provider_reported_cost)
        if duration_seconds is None:
            return default_video_cost_calculator(
                model=request.model,
                duration_seconds=0.0,
                custom_llm_provider=request.custom_llm_provider,
                model_info=request.model_info,
                video_resolution=video_resolution,
            ) * _video_count(request.usage)
        provider: Final = request.custom_llm_provider or "openai"
        row: Final = (
            request.model_info
            if request.model_info is not None
            else get_model_info(model=request.model, custom_llm_provider=provider)
        )
        billed_images: Final = _billed_input_images(request.usage)
        return row_video_cost(
            request.model,
            provider,
            # the input images are billed at the deployment's rate, or the one the requested model's row lists
            {**row, "input_cost_per_image": _input_image_rate(request)} if billed_images > 0 else row,
            duration_seconds,
            video_resolution,
            _video_count(request.usage),
            billed_images,
        )


def row_video_cost(
    model: str,
    custom_llm_provider: str,
    row: Mapping[str, object],
    duration_seconds: float,
    video_resolution: str | None,
    video_count: int = 1,
    billable_input_images: int = 0,
) -> float:
    """What the Rust cost core bills a video at the prices of ``row``: nothing for a row with no video price."""
    from litellm.cost.shared.rust_routes import rust_video_cost

    return (
        rust_video_cost(
            model,
            custom_llm_provider,
            duration_seconds,
            video_resolution,
            video_count,
            billable_input_images,
            dict(row),
        )
        or 0.0
    )


def _video_usage_value(usage: object, field: str) -> object:
    fields: Final = as_str_mapping(usage)
    return fields.get(field) if fields is not None else attribute_or_none(usage, field)


def _video_count(usage: object) -> int:
    count: Final = _video_usage_value(usage, "video_count")
    return count if type(count) is int and count > 1 else 1


def _billed_input_images(usage: object) -> int:
    match usage:
        case {"billable_input_image_count": int(count)} if count > 0:
            return int(count)
        case _:
            return 0


def _input_image_rate(request: VideoGenerationCostRequest) -> float | None:
    deployment_rate: Final = request.model_info.get("input_cost_per_image") if request.model_info is not None else None
    rate: Final = (
        deployment_rate
        if deployment_rate is not None
        else get_model_info(
            model=request.requested_model or request.model, custom_llm_provider=request.custom_llm_provider
        ).get("input_cost_per_image")
    )
    return rate if isinstance(rate, (int, float)) else None


def default_video_cost_calculator(
    model: str,
    duration_seconds: float,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    video_resolution: str | None = None,
) -> float:
    cost_info: Final = (
        _VIDEO_COST_INFO.validate_python(model_info)
        if model_info is not None
        else _video_cost_info(model, custom_llm_provider)
    )
    if cost_info is None:
        raise Exception(f"Model not found in cost map for model={model}")
    return row_video_cost(model, custom_llm_provider or "openai", cost_info, duration_seconds, video_resolution)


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
