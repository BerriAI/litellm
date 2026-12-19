"""
Vertex AI Image Generation Cost Calculator
"""

from typing import Final

from litellm.cost.shared.image_token_cost import (
    ImageTokenCostReporter,
    calculate_image_response_cost_from_usage,
    calculate_image_response_web_search_cost,
    resolve_image_model_info,
)
from litellm.cost.shared.uplifts import get_vertex_regional_endpoint_uplift
from litellm.types.utils import ImageResponse, ModelInfo


def cost_calculator(
    model: str,
    image_response: ImageResponse,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
    service_tier: str | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
) -> float:
    """
    Vertex AI Image Generation Cost Calculator
    """
    _model_info: Final = resolve_image_model_info(
        model=model,
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    web_search_cost: Final = calculate_image_response_web_search_cost(
        image_response=image_response,
        custom_llm_provider="vertex_ai",
        model_info=_model_info,
    )

    token_based_cost: Final = calculate_image_response_cost_from_usage(
        model=model,
        image_response=image_response,
        custom_llm_provider="vertex_ai",
        model_info=_model_info,
        vertex_location=vertex_location,
        service_tier=service_tier,
        report_token_cost=report_token_cost,
    )
    if token_based_cost is not None:
        return token_based_cost + web_search_cost

    output_cost_per_image: Final[float] = _model_info.get("output_cost_per_image") or 0.0
    num_images: Final[int] = len(image_response.data) if image_response.data else 0
    uplift: Final = get_vertex_regional_endpoint_uplift(_model_info, vertex_location)
    return output_cost_per_image * num_images * uplift + web_search_cost
