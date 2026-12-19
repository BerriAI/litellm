from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from litellm.cost.image.calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.cost.shared.receipt import Breakdown, BreakdownRecorder, record_breakdown
from litellm.types.utils import ModelInfo
from litellm.utils import ImageResponse

_IMAGE_COST_CALCULATOR: Final[ImageGenerationCostCalculator] = ProviderImageGenerationCostCalculator()


def image_response_cost(
    model: str,
    custom_llm_provider: str | None,
    completion_response: ImageResponse,
    quality: str | None,
    n: int | None,
    size: str | None,
    optional_params: Mapping[str, object] | None,
    call_type: str,
    model_info: ModelInfo | None,
    vertex_location: str | None,
    service_tier: str | None,
    breakdown: BreakdownRecorder | None,
    discount_model: str | None,
    region_name: str | None,
) -> float:
    cost: Final = _IMAGE_COST_CALCULATOR.calculate(
        ImageGenerationCostRequest(
            model=model,
            custom_llm_provider=custom_llm_provider,
            completion_response=completion_response,
            quality=quality,
            n=n,
            size=size,
            optional_params=optional_params,
            call_type=call_type,
            model_info=model_info,
            vertex_location=vertex_location,
            service_tier=service_tier,
            include_breakdown=breakdown is not None,
        )
    )
    adjusted: Final = adjusted_cost(cost.total_cost, custom_llm_provider, discount_model, region_name)
    if breakdown is None:
        return adjusted.cost
    token_breakdown: Final = cost.token_breakdown
    record_breakdown(
        breakdown,
        Breakdown(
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
            vertex_location=vertex_location,
            billed_token_rates=None if token_breakdown is None else token_breakdown.rates,
        ),
    )
    return adjusted.cost
