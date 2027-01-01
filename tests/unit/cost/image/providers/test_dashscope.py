from typing import Final

import pytest

import litellm
from litellm.cost.image.providers.dashscope import cost_calculator as dashscope_image_cost_calculator
from litellm.types.utils import ImageResponse, ModelInfo


def test_a_boolean_input_image_count_is_not_billed_as_an_input_image() -> None:
    response: Final = litellm.ImageResponse(data=[{"url": "https://example.test/image.png"}])
    response.hidden_params = {"billable_input_image_count": True}

    cost: Final = dashscope_image_cost_calculator(
        model="qwen-image-cost-guard-test",
        image_response=response,
        model_info=ModelInfo(input_cost_per_image=0.004, output_cost_per_image=0.04),
    )

    assert cost == pytest.approx(0.04)
