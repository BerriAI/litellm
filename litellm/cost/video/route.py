from __future__ import annotations

from typing import Final

from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import deployment_model_info
from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
)
from litellm.litellm_core_utils.core_helpers import attribute_or_none

_VIDEO_COST_CALCULATOR: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()


def video_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    return _VIDEO_COST_CALCULATOR.calculate(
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
