from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.cost.image.calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.cost.image.svg_author import svg_author_deployment_of
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.types.utils import ModelInfo
from litellm.utils import ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject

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
    logging_obj: LitellmLoggingObject | None,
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
            svg_author=svg_author_deployment_of(logging_obj, completion_response),
            include_breakdown=logging_obj is not None,
        )
    )
    if logging_obj is None:
        return cost.total_cost
    token_breakdown: Final = cost.token_breakdown
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=logging_obj,
        prompt_tokens_cost_usd_dollar=cost.input_cost,
        completion_tokens_cost_usd_dollar=cost.output_cost,
        cost_for_built_in_tools_cost_usd_dollar=cost.tool_cost,
        total_cost_usd_dollar=cost.total_cost,
        cache_read_cost=None if token_breakdown is None else token_breakdown.cache_read_cost,
        cache_creation_cost=None if token_breakdown is None else token_breakdown.cache_creation_cost,
        reasoning_cost=None if token_breakdown is None else token_breakdown.reasoning_cost,
        service_tier=service_tier,
        vertex_location=vertex_location,
        billed_token_rates=None if token_breakdown is None else token_breakdown.rates,
    )
    return cost.total_cost
