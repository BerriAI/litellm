from __future__ import annotations

from typing import Final

import litellm
from litellm.cost.chat.token_route import token_cost
from litellm.cost.image.calculator import ImageGenerationCost
from litellm.cost.image.response import billed_image_cost, image_generation_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import deployment_model_info, pricing_provider_for_cost_candidate
from litellm.cost.shared.response_usage import served_image_service_tier
from litellm.types.utils import ImageResponse


def image_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    if not isinstance(request.completion_response, ImageResponse):
        return token_cost(request, resolved)
    pricing_provider: Final = pricing_provider_for_cost_candidate(
        candidate_provider=resolved.candidate.pricing_provider,
        request_provider=resolved.candidate.request_provider,
        current_provider=resolved.custom_llm_provider,
    )
    service_tier: Final = served_image_service_tier(request.completion_response, request.usage)
    priced: Final = _image_cost_under(request, resolved, request.completion_response, pricing_provider, service_tier)
    cost: Final = (
        priced
        if priced.total_cost > 0 or pricing_provider == resolved.custom_llm_provider
        else _image_cost_under(
            request, resolved, request.completion_response, resolved.custom_llm_provider, service_tier
        )
    )
    return billed_image_cost(
        cost,
        custom_llm_provider=resolved.custom_llm_provider,
        discount_model=request.custom_priced_request_model or resolved.model,
        region_name=resolved.region_name,
        vertex_location=request.vertex_location,
        service_tier=service_tier,
        data_residency=request.data_residency,
        logging_obj=request.litellm_logging_obj,
    )


def _image_calculator_provider(pricing_provider: str | None) -> str | None:
    """A cost map row labels Vertex AI models "vertex_ai-<family>", and the image calculators are keyed by provider"""
    vertex_ai: Final = litellm.LlmProviders.VERTEX_AI.value
    return (
        vertex_ai if pricing_provider is not None and pricing_provider.startswith(f"{vertex_ai}-") else pricing_provider
    )


def _image_cost_under(
    request: CostRequest,
    resolved: ResolvedCandidate,
    completion_response: ImageResponse,
    pricing_provider: str | None,
    service_tier: str | None,
) -> ImageGenerationCost:
    calculator_provider: Final = _image_calculator_provider(pricing_provider)
    return image_generation_cost(
        model=(
            resolved.model
            if pricing_provider is None or calculator_provider == pricing_provider
            else resolved.model.removeprefix(f"{pricing_provider}/")
        ),
        pricing_provider=calculator_provider,
        completion_response=completion_response,
        quality=request.quality,
        n=request.n,
        size=request.size,
        optional_params=request.optional_params,
        call_type=request.call_type,
        model_info=deployment_model_info(request.litellm_logging_obj, request.custom_pricing, request.router_model_id),
        vertex_location=request.vertex_location,
        data_residency=request.data_residency,
        service_tier=service_tier,
        include_breakdown=request.litellm_logging_obj is not None,
    )
