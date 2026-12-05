from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.model_cost_table import published
from litellm.types.utils import ModelInfo

if TYPE_CHECKING:
    from litellm.cost.routes import CostRequest
    from litellm.cost.shared.candidates import Candidate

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
        from litellm.cost.video.pricing import video_generation_cost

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
        if duration_seconds is not None:
            return video_generation_cost(
                model=request.model,
                duration_seconds=duration_seconds,
                custom_llm_provider=request.custom_llm_provider,
                model_info=request.model_info,
                video_resolution=video_resolution,
            ) * _video_count(request.usage) + _video_input_image_cost(
                request.requested_model or request.model, request.custom_llm_provider, request.model_info, request.usage
            )
        return default_video_cost_calculator(
            model=request.model,
            duration_seconds=0.0,
            custom_llm_provider=request.custom_llm_provider,
            model_info=request.model_info,
            video_resolution=video_resolution,
        ) * _video_count(request.usage)


def _video_usage_value(usage: object, field: str) -> object:
    fields: Final = as_str_mapping(usage)
    return fields.get(field) if fields is not None else attribute_or_none(usage, field)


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
    output_cost_per_second: Final = video_output_cost_per_second(cost_info, video_resolution)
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


_VIDEO_COST_CALCULATOR: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()


def video_cost(request: CostRequest) -> float:
    from litellm.cost.shared.candidates import model_name_candidates, price_first_candidate
    from litellm.cost.shared.model_resolution import deployment_model_info
    from litellm.cost.shared.response_usage import with_known_usage_object

    response: Final = request.completion_response
    custom_llm_provider: Final = (
        request.pricing_provider if request.pricing_provider is not None else request.custom_llm_provider
    )

    def price(candidate: Candidate) -> float:
        return _VIDEO_COST_CALCULATOR.calculate(
            VideoGenerationCostRequest(
                model=candidate.model,
                custom_llm_provider=candidate.custom_llm_provider,
                usage=attribute_or_none(response, "usage"),
                model_info=deployment_model_info(
                    request.litellm_logging_obj, request.custom_pricing, request.router_model_id
                ),
                requested_model=request.model,
            )
        )

    candidates: Final = model_name_candidates(
        model=request.model,
        completion_response=response,
        custom_llm_provider=custom_llm_provider,
        custom_pricing=request.custom_pricing,
        base_model=request.base_model,
        router_model_id=request.router_model_id,
        region_name=request.region_name,
        optional_params=request.optional_params,
        litellm_logging_obj=request.litellm_logging_obj,
    )
    usage: Final = attribute_or_none(response, "usage")
    if isinstance(usage, BaseModel):
        with_known_usage_object(response, usage)
    return price_first_candidate(
        candidates,
        completion_response=response,
        custom_llm_provider=custom_llm_provider,
        pricing_provider=request.pricing_provider,
        region_name=request.region_name,
        litellm_logging_obj=request.litellm_logging_obj,
        price=price,
    )
