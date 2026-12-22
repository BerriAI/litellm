from __future__ import annotations

from typing import Final

from litellm.cost.chat.token_route import token_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import deployment_model_info
from litellm.cost.shared.response_costs import billed_flat_cost
from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
    billable_units_cost,
    reports_billable_units,
)
from litellm.litellm_core_utils.core_helpers import attribute_or_none

_VIDEO_COST_CALCULATOR: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()


def video_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    base_cost: Final = _VIDEO_COST_CALCULATOR.calculate(
        VideoGenerationCostRequest(
            model=resolved.model,
            custom_llm_provider=resolved.custom_llm_provider,
            usage=attribute_or_none(request.completion_response, "usage"),
            model_info=deployment_model_info(
                request.litellm_logging_obj, request.custom_pricing, request.router_model_id
            ),
            requested_model=request.requested_model,
        )
    )
    return billed_flat_cost(
        base_cost,
        resolved.custom_llm_provider,
        request.custom_priced_request_model or resolved.model,
        request.litellm_logging_obj,
        resolved.region_name,
    )


def video_poll_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    usage: Final = attribute_or_none(request.completion_response, "usage")
    base_cost: Final = (
        billable_units_cost(
            VideoGenerationCostRequest(
                model=resolved.model,
                custom_llm_provider=resolved.custom_llm_provider,
                usage=usage,
                model_info=deployment_model_info(
                    request.litellm_logging_obj, request.custom_pricing, request.router_model_id
                )
                or request.model_info_override,
                requested_model=request.requested_model,
            )
        )
        if reports_billable_units(usage)
        else None
    )
    if base_cost is None:
        return token_cost(request, resolved)
    return billed_flat_cost(
        base_cost,
        resolved.custom_llm_provider,
        request.custom_priced_request_model or resolved.model,
        request.litellm_logging_obj,
        resolved.region_name,
    )
