from __future__ import annotations

from typing import Final

from litellm.cost.chat.token_route import token_cost
from litellm.cost.image.response import image_response_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import deployment_model_info
from litellm.cost.shared.reported_cost import adjusted_provider_billed_cost
from litellm.cost.shared.response_usage import served_image_service_tier
from litellm.litellm_core_utils.core_helpers import stated_upstream_usage_cost
from litellm.types.utils import ImageResponse


def image_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    if not isinstance(request.completion_response, ImageResponse):
        return token_cost(request, resolved)
    service_tier: Final = served_image_service_tier(request.completion_response, request.usage)
    stated_cost: Final = None if request.caller_set_prices else stated_upstream_usage_cost(request.completion_response)
    if stated_cost is not None:
        return adjusted_provider_billed_cost(
            reported_cost=stated_cost,
            custom_llm_provider=resolved.custom_llm_provider,
            pricing_provider=resolved.candidate.pricing_provider,
            model=request.custom_priced_request_model or resolved.model,
            region_name=resolved.region_name,
            litellm_logging_obj=request.litellm_logging_obj,
            usage=request.usage,
            call_type=request.call_type,
            service_tier=service_tier,
            data_residency=request.data_residency,
        )
    return image_response_cost(
        model=resolved.model,
        custom_llm_provider=resolved.custom_llm_provider,
        completion_response=request.completion_response,
        quality=request.quality,
        n=request.n,
        size=request.size,
        optional_params=request.optional_params,
        call_type=request.call_type,
        model_info=deployment_model_info(request.litellm_logging_obj, request.custom_pricing, request.router_model_id),
        vertex_location=request.vertex_location,
        service_tier=service_tier,
        logging_obj=request.litellm_logging_obj,
        discount_model=request.custom_priced_request_model or resolved.model,
        region_name=resolved.region_name,
    )
