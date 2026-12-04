from typing import Final

import pytest

from litellm.litellm_core_utils.llm_cost_calc.image_generation_cost_calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.types.utils import ImageObject, ImageResponse


@pytest.mark.parametrize("image_count", [1, 3])
def test_image_calculator_uses_deployment_prices_for_every_generated_image(image_count: int) -> None:
    calculator: Final[ImageGenerationCostCalculator] = ProviderImageGenerationCostCalculator()
    request: Final = ImageGenerationCostRequest(
        model="test-image",
        custom_llm_provider="openai",
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/image")] * image_count),
        model_info={"output_cost_per_image": 0.04},
        n=image_count,
        include_breakdown=True,
    )

    cost: Final = calculator.calculate(request)

    assert (cost.total_cost, cost.input_cost, cost.output_cost, cost.tool_cost, cost.token_breakdown) == (
        pytest.approx(image_count * 0.04),
        0.0,
        pytest.approx(image_count * 0.04),
        None,
        None,
    )
