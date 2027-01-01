from typing import Final

import pytest

from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
    _video_input_image_cost,
)


@pytest.mark.parametrize("video_count", [1, 3])
def test_video_calculator_prices_duration_and_input_images_separately(video_count: int) -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
    request: Final = VideoGenerationCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={"duration_seconds": 8, "video_count": video_count, "billable_input_image_count": 2},
        model_info={"output_cost_per_second": 0.2, "input_cost_per_image": 0.03},
    )

    cost: Final = calculator.calculate(request)

    assert cost == pytest.approx(8 * 0.2 * video_count + 2 * 0.03)


def test_video_calculator_preserves_the_provider_reported_total() -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
    request: Final = VideoGenerationCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={"duration_seconds": 8, "video_count": 3, "provider_reported_cost_usd": 0.75},
    )

    cost: Final = calculator.calculate(request)

    assert cost == 0.75


@pytest.mark.parametrize("image_count", [True, False])
def test_a_boolean_video_input_image_count_is_not_billed(image_count: bool) -> None:
    model_info: Final = {"input_cost_per_image": 0.01}
    usage: Final = {"billable_input_image_count": image_count}

    assert _video_input_image_cost(model="m", custom_llm_provider="dashscope", model_info=model_info, usage=usage) == 0
