from __future__ import annotations

from litellm.cost.chat.token_route import token_cost
from litellm.cost.image.response import image_response_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import deployment_model_info, pricing_provider_for_cost_candidate
from litellm.cost.shared.response_usage import served_image_service_tier
from litellm.types.utils import ImageResponse


def image_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    if not isinstance(request.completion_response, ImageResponse):
        return token_cost(request, resolved)
    return image_response_cost(
        model=resolved.model,
        custom_llm_provider=pricing_provider_for_cost_candidate(
            candidate_provider=resolved.candidate.pricing_provider,
            request_provider=resolved.candidate.request_provider,
            current_provider=resolved.custom_llm_provider,
        ),
        completion_response=request.completion_response,
        quality=request.quality,
        n=request.n,
        size=request.size,
        optional_params=request.optional_params,
        call_type=request.call_type,
        model_info=deployment_model_info(request.litellm_logging_obj, request.custom_pricing, request.router_model_id),
        vertex_location=request.vertex_location,
        service_tier=served_image_service_tier(request.completion_response, request.usage),
        logging_obj=request.litellm_logging_obj,
    )
