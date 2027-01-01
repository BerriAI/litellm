from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.cost.image.calculator import (
    ImageGenerationCost,
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.types.utils import ModelInfo
from litellm.utils import ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject

_IMAGE_COST_CALCULATOR: Final[ImageGenerationCostCalculator] = ProviderImageGenerationCostCalculator()


def image_generation_cost(
    model: str,
    pricing_provider: str | None,
    completion_response: ImageResponse,
    quality: str | None,
    n: int | None,
    size: str | None,
    optional_params: Mapping[str, object] | None,
    call_type: str,
    model_info: ModelInfo | None,
    vertex_location: str | None,
    service_tier: str | None,
    data_residency: str | None,
    include_breakdown: bool,
) -> ImageGenerationCost:
    return _IMAGE_COST_CALCULATOR.calculate(
        ImageGenerationCostRequest(
            model=model,
            custom_llm_provider=pricing_provider,
            completion_response=completion_response,
            quality=quality,
            n=n,
            size=size,
            optional_params=optional_params,
            call_type=call_type,
            model_info=model_info,
            vertex_location=vertex_location,
            service_tier=service_tier,
            data_residency=data_residency,
            include_breakdown=include_breakdown,
        )
    )


def billed_image_cost(
    cost: ImageGenerationCost,
    custom_llm_provider: str | None,
    discount_model: str | None,
    region_name: str | None,
    vertex_location: str | None,
    service_tier: str | None,
    data_residency: str | None,
    logging_obj: LitellmLoggingObject | None,
) -> float:
    adjusted: Final = adjusted_cost(cost.total_cost, custom_llm_provider, discount_model, region_name)
    if logging_obj is None:
        return adjusted.cost
    token_breakdown: Final = cost.token_breakdown
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=logging_obj,
        prompt_tokens_cost_usd_dollar=cost.input_cost,
        completion_tokens_cost_usd_dollar=cost.output_cost,
        cost_for_built_in_tools_cost_usd_dollar=cost.tool_cost,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=cost.total_cost,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
        cache_read_cost=None if token_breakdown is None else token_breakdown.cache_read_cost,
        cache_creation_cost=None if token_breakdown is None else token_breakdown.cache_creation_cost,
        reasoning_cost=None if token_breakdown is None else token_breakdown.reasoning_cost,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        billed_token_rates=None if token_breakdown is None else token_breakdown.rates,
    )
    return adjusted.cost
