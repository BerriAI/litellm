from __future__ import annotations

from typing import Final

from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import deployment_model_info
from litellm.cost.shared.response_costs import billed_flat_cost
from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    ProviderVideoStatusCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
    VideoStatusCostCalculator,
    VideoStatusCostRequest,
)
from litellm.litellm_core_utils.core_helpers import attribute_or_none

_VIDEO_COST_CALCULATOR: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
_VIDEO_STATUS_COST_CALCULATOR: Final[VideoStatusCostCalculator] = ProviderVideoStatusCostCalculator()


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


def video_status_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    base_cost: Final = _VIDEO_STATUS_COST_CALCULATOR.calculate(
        VideoStatusCostRequest(
            model=resolved.model,
            custom_llm_provider=resolved.custom_llm_provider,
            usage=attribute_or_none(request.completion_response, "usage"),
            model_info=deployment_model_info(
                request.litellm_logging_obj, request.custom_pricing, request.router_model_id
            ),
        )
    )
    return billed_flat_cost(
        base_cost,
        resolved.custom_llm_provider,
        request.custom_priced_request_model or resolved.model,
        request.litellm_logging_obj,
        resolved.region_name,
    )
