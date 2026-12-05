from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel

from litellm.cost.image.calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.types.utils import ModelInfo
from litellm.utils import ImageResponse

if TYPE_CHECKING:
    from litellm.cost.routes import CostRequest
    from litellm.cost.shared.candidates import Candidate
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


def image_cost(request: CostRequest, response: ImageResponse) -> float:
    from litellm.cost.shared.candidates import model_name_candidates, price_first_candidate
    from litellm.cost.shared.model_resolution import deployment_model_info
    from litellm.cost.shared.response_costs import without_provider_stated_cost
    from litellm.cost.shared.response_usage import (
        get_usage_object,
        served_image_service_tier,
        with_known_usage_object,
    )

    custom_llm_provider: Final = (
        request.pricing_provider if request.pricing_provider is not None else request.custom_llm_provider
    )
    reported_usage: Final = get_usage_object(completion_response=response)
    service_tier: Final = served_image_service_tier(
        response, without_provider_stated_cost(reported_usage) if request.custom_pricing else reported_usage
    )

    def price(candidate: Candidate) -> float:
        return image_response_cost(
            model=candidate.model,
            custom_llm_provider=candidate.custom_llm_provider,
            completion_response=response,
            quality=request.quality,
            n=request.n,
            size=request.size,
            optional_params=request.optional_params,
            call_type=request.call_type,
            model_info=deployment_model_info(
                request.litellm_logging_obj, request.custom_pricing, request.router_model_id
            ),
            vertex_location=request.vertex_location,
            service_tier=service_tier,
            logging_obj=request.litellm_logging_obj,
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
    usage: Final[object] = response.usage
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
