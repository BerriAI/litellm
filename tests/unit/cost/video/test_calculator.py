from typing import Final

import pytest

from litellm.cost.routes import VideoRoute, cost_route
from litellm.cost.shared.constants import VIDEO_POLL_CALL_TYPES
from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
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


_TOKEN_PRICED_VIDEO: Final = {
    "output_cost_per_second_480p": 0.05,
    "provider_specific_entry": {
        "video_output_cost_per_million_tokens": {"480p": 6.0},
        "video_input_cost_per_million_tokens": {"480p": 4.0},
    },
}


@pytest.mark.parametrize("call_type", sorted(VIDEO_POLL_CALL_TYPES))
def test_every_video_status_call_is_priced_by_the_video_route(call_type: str) -> None:
    assert cost_route(call_type) == VideoRoute()


def test_a_token_priced_video_bills_the_tokens_a_finished_task_reports() -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
    request: Final = VideoGenerationCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={
            "duration_seconds": 4,
            "video_resolution": "480p",
            "completion_tokens": 999,
            "total_tokens": 1_000_000,
        },
        model_info=_TOKEN_PRICED_VIDEO,  # pyright: ignore[reportArgumentType]  # a hand-written rate card stands in for ModelInfo
        call_type="video_retrieve",
    )

    assert calculator.calculate(request) == pytest.approx(6.0)


def test_a_video_input_task_bills_its_tokens_at_the_providers_lower_token_rate() -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
    request: Final = VideoGenerationCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={
            "duration_seconds": 4,
            "video_resolution": "480p",
            "has_video_input": True,
            "completion_tokens": 1_000_000,
        },
        model_info=_TOKEN_PRICED_VIDEO,  # pyright: ignore[reportArgumentType]  # a hand-written rate card stands in for ModelInfo
        call_type="video_retrieve",
    )

    assert calculator.calculate(request) == pytest.approx(4.0)


def test_a_token_priced_video_bills_nothing_at_create_and_settles_when_a_poll_reports_its_tokens() -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()

    created: Final = calculator.calculate(
        VideoGenerationCostRequest(
            model="test-video",
            custom_llm_provider="openai",
            usage={"duration_seconds": 4, "video_resolution": "480p"},
            model_info=_TOKEN_PRICED_VIDEO,  # pyright: ignore[reportArgumentType]  # a hand-written rate card stands in for ModelInfo
            call_type="video_generate",
        )
    )
    settled: Final = calculator.calculate(
        VideoGenerationCostRequest(
            model="test-video",
            custom_llm_provider="openai",
            usage={"duration_seconds": 4, "video_resolution": "480p", "total_tokens": 1_000_000},
            model_info=_TOKEN_PRICED_VIDEO,  # pyright: ignore[reportArgumentType]  # a hand-written rate card stands in for ModelInfo
            call_type="video_retrieve",
        )
    )

    assert created == 0.0
    assert settled == pytest.approx(6.0)


@pytest.mark.parametrize("call_type", sorted(VIDEO_POLL_CALL_TYPES))
def test_a_duration_priced_video_does_not_bill_again_on_a_status_poll(call_type: str) -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
    request: Final = VideoGenerationCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={"duration_seconds": 8, "video_resolution": "720p"},
        model_info={"output_cost_per_second": 0.2},
        call_type=call_type,
    )

    assert calculator.calculate(request) == 0.0


def test_a_duration_priced_video_still_bills_its_create_call() -> None:
    calculator: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()
    request: Final = VideoGenerationCostRequest(
        model="test-video",
        custom_llm_provider="openai",
        usage={"duration_seconds": 8},
        model_info={"output_cost_per_second": 0.2},
        call_type="video_generate",
    )

    assert calculator.calculate(request) == pytest.approx(1.6)
