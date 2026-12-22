from typing import Final

import pytest

from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
    billable_units_cost,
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


@pytest.mark.parametrize(
    ("usage", "model_info", "expected"),
    [
        pytest.param({"billable_units": 8}, {"output_cost_per_billable_unit": 0.08}, 8 * 0.08, id="units_times_rate"),
        pytest.param({"billable_units": 8}, {"output_cost_per_second": 0.2}, None, id="row_without_a_unit_rate"),
        pytest.param({"duration_seconds": 8}, {"output_cost_per_billable_unit": 0.08}, None, id="poll_without_units"),
        pytest.param(None, {"output_cost_per_billable_unit": 0.08}, None, id="poll_without_usage"),
    ],
)
def test_billable_units_cost_prices_only_reported_units_on_a_unit_priced_row(
    usage: dict[str, float] | None, model_info: dict[str, float], expected: float | None
) -> None:
    cost: Final = billable_units_cost(
        VideoGenerationCostRequest(model="test-video", custom_llm_provider="fal_ai", usage=usage, model_info=model_info)
    )

    assert cost == (pytest.approx(expected) if expected is not None else None)

