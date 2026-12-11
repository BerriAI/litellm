from typing import Final

import pytest

import litellm
from litellm.cost.image.calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.types.utils import ImageObject, ImageResponse, ImageUsage, ImageUsageInputTokensDetails, ModelInfo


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


def _gpt_image_2_response() -> ImageResponse:
    return ImageResponse(
        data=[ImageObject(b64_json="aGk=")],
        usage=ImageUsage(
            input_tokens=11,
            output_tokens=196,
            total_tokens=207,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=11),
        ),
    )


@pytest.mark.parametrize(
    ("deployment_prices", "expected_cost"),
    [
        ({"output_cost_per_image": 0.123}, 0.123),
        ({"input_cost_per_image": 0.123}, 0.123),
        ({"input_cost_per_pixel": 1e-7}, 1024 * 1024 * 1e-7),
    ],
)
def test_gpt_image_deployment_unit_price_is_billed_instead_of_cost_map_token_rates(
    deployment_prices: ModelInfo, expected_cost: float
) -> None:
    request: Final = ImageGenerationCostRequest(
        model="gpt-image-2",
        custom_llm_provider="openai",
        completion_response=_gpt_image_2_response(),
        model_info=deployment_prices,
        size="1024x1024",
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    assert cost.total_cost == pytest.approx(expected_cost)


def test_gpt_image_deployment_without_prices_is_billed_from_cost_map_token_rates() -> None:
    request: Final = ImageGenerationCostRequest(
        model="gpt-image-2",
        custom_llm_provider="openai",
        completion_response=_gpt_image_2_response(),
        size="1024x1024",
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    rates: Final = litellm.get_model_info(model="gpt-image-2", custom_llm_provider="openai")
    assert cost.total_cost == pytest.approx(
        11 * rates["input_cost_per_token"] + 196 * rates["output_cost_per_image_token"]
    )


@pytest.mark.parametrize(
    ("deployment_prices", "expected_cost"),
    [
        ({"output_cost_per_image": 0.123}, 0.123),
        ({"input_cost_per_pixel": 1e-7}, 1024 * 1024 * 1e-7),
    ],
)
def test_gpt_image_deployment_unit_price_is_billed_when_the_only_known_size_is_auto(
    deployment_prices: ModelInfo, expected_cost: float
) -> None:
    response: Final = _gpt_image_2_response()
    response.size = "auto"
    request: Final = ImageGenerationCostRequest(
        model="gpt-image-2",
        custom_llm_provider="openai",
        completion_response=response,
        model_info=deployment_prices,
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    assert cost.total_cost == pytest.approx(expected_cost)


def test_gpt_image_deployment_pixel_price_uses_the_returned_size_when_the_requested_size_is_auto() -> None:
    response: Final = _gpt_image_2_response()
    response.size = "1254x1254"
    request: Final = ImageGenerationCostRequest(
        model="gpt-image-2",
        custom_llm_provider="openai",
        completion_response=response,
        model_info={"input_cost_per_pixel": 1e-7},
        size="auto",
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    assert cost.total_cost == pytest.approx(1254 * 1254 * 1e-7)
