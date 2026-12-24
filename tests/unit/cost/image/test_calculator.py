from typing import Final

import pytest

from litellm.cost.image.calculator import (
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


@pytest.mark.parametrize("custom_llm_provider", ["qwencloud", "qwen_ai_platform"])
def test_qwen_image_edit_bills_every_returned_image_and_each_billed_input_image(custom_llm_provider: str) -> None:
    response: Final = ImageResponse(data=[ImageObject(url="https://example.com/image")] * 3)
    response._hidden_params["billable_input_image_count"] = 2
    request: Final = ImageGenerationCostRequest(
        model="test-image-edit",
        custom_llm_provider=custom_llm_provider,
        completion_response=response,
        model_info={"output_cost_per_image": 0.07, "input_cost_per_image": 0.02},
        call_type="image_edit",
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    assert cost.total_cost == pytest.approx(3 * 0.07 + 2 * 0.02)
