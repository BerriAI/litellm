from typing import Final

import pytest

from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    ProviderVideoStatusCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
    VideoStatusCostCalculator,
    VideoStatusCostRequest,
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
    ("usage", "expected"),
    [
        (
            {"input_video_duration_seconds": 3.0, "video_resolution": "720p", "duration_seconds": 8.0},
            3 * 0.0825,
        ),
        ({"input_video_duration_seconds": 3.0, "video_resolution": "1080p"}, 3 * 0.165),
        ({"input_video_duration_seconds": 3.0}, 3 * 0.165),
        ({"input_video_duration_seconds": 0.0, "video_resolution": "720p"}, 0.0),
        ({"duration_seconds": 8.0, "video_resolution": "720p"}, 0.0),
        (None, 0.0),
    ],
)
def test_video_status_calculator_bills_only_input_video_seconds(usage: object, expected: float) -> None:
    calculator: Final[VideoStatusCostCalculator] = ProviderVideoStatusCostCalculator()
    request: Final = VideoStatusCostRequest(
        model="test-video",
        custom_llm_provider="dashscope",
        usage=usage,
        model_info={
            "input_cost_per_second": 0.165,
            "input_cost_per_second_720p": 0.0825,
            "output_cost_per_second": 0.5,
            "output_cost_per_second_720p": 0.25,
        },
    )

    assert calculator.calculate(request) == pytest.approx(expected)


def test_video_status_calculator_ignores_a_provider_reported_total() -> None:
    calculator: Final[VideoStatusCostCalculator] = ProviderVideoStatusCostCalculator()
    request: Final = VideoStatusCostRequest(
        model="test-video",
        custom_llm_provider="dashscope",
        usage={"input_video_duration_seconds": 2.0, "provider_reported_cost_usd": 0.75},
        model_info={"input_cost_per_second": 0.1},
    )

    assert calculator.calculate(request) == pytest.approx(0.2)


def test_video_status_calculator_bills_nothing_when_no_input_rate_is_priced() -> None:
    calculator: Final[VideoStatusCostCalculator] = ProviderVideoStatusCostCalculator()
    request: Final = VideoStatusCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={"input_video_duration_seconds": 3.0, "duration_seconds": 5.0, "video_resolution": "720p"},
        model_info={"output_cost_per_second": 0.4},
    )

    assert calculator.calculate(request) == 0.0
