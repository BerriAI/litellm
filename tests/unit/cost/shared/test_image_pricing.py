import pytest

from litellm.cost.shared.image_pricing import default_image_cost_calculator


@pytest.mark.parametrize("size", ["1024x1024", "18446744073709551616x1024"])
def test_image_is_billed_per_image_whatever_size_the_caller_names(size: str) -> None:
    per_image: float = 0.07
    cost = default_image_cost_calculator(
        "unmapped-image-model",
        custom_llm_provider="stability",
        n=3,
        size=size,
        model_info={"output_cost_per_image": per_image},  # pyright: ignore[reportArgumentType]  # only the price matters
    )
    assert cost == pytest.approx(3 * per_image)
