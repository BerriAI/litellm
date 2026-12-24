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


@pytest.mark.parametrize("rust_enabled", [True, False])
def test_token_billed_image_on_a_deployments_own_prices_bills_the_same_from_rust_and_python(
    monkeypatch: pytest.MonkeyPatch, rust_enabled: bool
) -> None:
    from litellm.cost.image import dispatch

    rust_rows: Final[list[object]] = []
    rust_image_cost: Final = dispatch.rust_image_cost

    def priced_by_rust(model: str, provider: str, facts: object, row: object = None) -> float | None:
        cost: Final = rust_image_cost(model, provider, facts, row) if rust_enabled else None
        rust_rows.extend([row] if cost is not None else [])
        return cost

    monkeypatch.setattr(dispatch, "rust_image_cost", priced_by_rust)
    rust_image_receipt: Final = dispatch.rust_image_receipt

    def receipt_from_rust(model: str, provider: str, facts: object, row: object = None, **basis: object) -> object:
        receipt: Final = rust_image_receipt(model, provider, facts, row, **basis) if rust_enabled else None
        rust_rows.extend([row] if receipt is not None else [])
        return receipt

    monkeypatch.setattr(dispatch, "rust_image_receipt", receipt_from_rust)
    request: Final = ImageGenerationCostRequest(
        model="gpt-image-1",
        custom_llm_provider="openai",
        completion_response=ImageResponse(
            data=[ImageObject(url="https://example.com/image")],
            usage={
                "input_tokens": 10,
                "output_tokens": 30,
                "total_tokens": 40,
                "input_tokens_details": {"text_tokens": 10, "image_tokens": 0},
                "output_tokens_details": {"text_tokens": 0, "image_tokens": 30},
            },
        ),
        model_info={"input_cost_per_token": 0.001, "output_cost_per_image_token": 0.002},
        n=1,
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    assert (cost.total_cost, len(rust_rows)) == (pytest.approx(10 * 0.001 + 30 * 0.002), 1 if rust_enabled else 0)


@pytest.mark.parametrize("rust_enabled", [True, False])
@pytest.mark.parametrize(
    ("provider", "model", "model_info", "optional_params", "expected"),
    [
        pytest.param("fal_ai", "fal-ai/flux-pro/v1.1", {"output_cost_per_image": 0.07}, None, 2 * 0.07, id="fal_ai"),
        pytest.param(
            "tencent", "seedream-image-v5.0-flash", {"output_cost_per_image": 0.04}, None, 2 * 0.04, id="tencent"
        ),
    ],
)
def test_image_on_a_deployments_own_prices_bills_the_same_from_rust_and_python(
    monkeypatch: pytest.MonkeyPatch,
    rust_enabled: bool,
    provider: str,
    model: str,
    model_info: dict[str, object],
    optional_params: dict[str, object] | None,
    expected: float | None,
) -> None:
    from litellm.cost.image import dispatch

    rust_rows: Final[list[object]] = []
    rust_image_cost: Final = dispatch.rust_image_cost

    def priced_by_rust(model: str, provider: str, facts: object, row: object = None) -> float | None:
        cost: Final = rust_image_cost(model, provider, facts, row) if rust_enabled else None
        rust_rows.extend([row] if cost is not None else [])
        return cost

    monkeypatch.setattr(dispatch, "rust_image_cost", priced_by_rust)
    rust_image_receipt: Final = dispatch.rust_image_receipt

    def receipt_from_rust(model: str, provider: str, facts: object, row: object = None, **basis: object) -> object:
        receipt: Final = rust_image_receipt(model, provider, facts, row, **basis) if rust_enabled else None
        rust_rows.extend([row] if receipt is not None else [])
        return receipt

    monkeypatch.setattr(dispatch, "rust_image_receipt", receipt_from_rust)
    request: Final = ImageGenerationCostRequest(
        model=model,
        custom_llm_provider=provider,
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/image")] * 2),
        model_info=model_info,
        optional_params=optional_params,
        quality="low",
        n=2,
    )

    cost: Final = ProviderImageGenerationCostCalculator().calculate(request)

    assert (cost.total_cost, len(rust_rows)) == (pytest.approx(expected), 1 if rust_enabled else 0)


@pytest.mark.parametrize(
    ("provider", "model", "model_info", "optional_params", "expected"),
    [
        pytest.param(
            "runwayml",
            "gen4_image",
            {"output_cost_per_image_2K": 0.03},
            {"ratio": "1280:720"},
            2 * 0.05,
            id="runwayml_row_without_a_tier_price_bills_the_cost_map_tier",
        ),
        pytest.param(
            "xai", "grok-imagine-image", {"output_cost_per_image_1K": 0.03}, {"resolution": "1k"}, 2 * 0.03, id="xai"
        ),
        pytest.param(
            "volcengine", "doubao-seedream-4-0-260415", {"output_cost_per_image": 0.05}, None, 2 * 0.05, id="volcengine"
        ),
    ],
)
def test_image_on_a_deployments_own_prices_bills_from_rust_alone(
    provider: str,
    model: str,
    model_info: dict[str, object],
    optional_params: dict[str, object] | None,
    expected: float,
) -> None:
    request: Final = ImageGenerationCostRequest(
        model=model,
        custom_llm_provider=provider,
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/image")] * 2),
        model_info=model_info,
        optional_params=optional_params,
        quality="low",
        n=2,
    )

    assert ProviderImageGenerationCostCalculator().calculate(request).total_cost == pytest.approx(expected)
