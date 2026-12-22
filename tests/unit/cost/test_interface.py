import pytest
from openai.types.image import Image

from litellm.cost.interface import (
    MeteredUnits,
    generated_images_cost,
    metered_cost,
    rerank_search_cost,
    rerank_token_cost,
)
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import ImageResponse, ModelInfo


def test_each_quantity_is_billed_at_its_own_rate():
    assert metered_cost(MeteredUnits(3, 0.25), MeteredUnits(5, 2.0)) == 10.75


def test_a_quantity_with_no_rate_costs_nothing_and_leaves_the_others_billed():
    assert metered_cost(MeteredUnits(1_000, None), MeteredUnits(2, 0.5)) == 1.0


def test_nothing_metered_costs_zero_dollars():
    assert metered_cost() == 0.0


@pytest.mark.parametrize(
    ("images", "rate", "expected"),
    [(3, 0.25, 0.75), (0, 0.25, 0.0), (3, None, 0.0)],
)
def test_every_generated_image_is_billed_at_the_output_image_rate(images: int, rate: float | None, expected: float):
    response = ImageResponse(data=[Image(b64_json="") for _ in range(images)])
    assert generated_images_cost(ModelInfo(output_cost_per_image=rate), response) == expected


@pytest.mark.parametrize(
    ("model_info", "billed_units", "expected"),
    [
        (ModelInfo(input_cost_per_query=0.5), RerankBilledUnits(search_units=3), 1.5),
        (ModelInfo(input_cost_per_query=0.0), RerankBilledUnits(search_units=3), 0.0),
        (ModelInfo(input_cost_per_query=0.5), RerankBilledUnits(search_units=0), 0.0),
        (ModelInfo(input_cost_per_query=0.5), RerankBilledUnits(total_tokens=3), None),
        (ModelInfo(input_cost_per_token=0.5), RerankBilledUnits(search_units=3), None),
        (None, RerankBilledUnits(search_units=3), None),
        (ModelInfo(input_cost_per_query=0.5), None, None),
    ],
)
def test_a_search_price_is_told_apart_from_a_free_search(
    model_info: ModelInfo | None, billed_units: RerankBilledUnits | None, expected: float | None
):
    assert rerank_search_cost(model_info, billed_units) == expected


@pytest.mark.parametrize(("token_unit", "expected"), [("input_tokens", 1.0), ("total_tokens", 2.5)])
def test_rerank_tokens_are_billed_on_the_unit_the_provider_meters(token_unit, expected: float):
    billed_units = RerankBilledUnits(input_tokens=4, total_tokens=10)
    assert rerank_token_cost(ModelInfo(input_cost_per_token=0.25), billed_units, token_unit) == expected


@pytest.mark.parametrize(
    ("model_info", "billed_units"),
    [
        (None, RerankBilledUnits(total_tokens=10)),
        (ModelInfo(input_cost_per_token=0.25), None),
        (ModelInfo(input_cost_per_token=0.25), RerankBilledUnits(search_units=1)),
        (ModelInfo(input_cost_per_token=None), RerankBilledUnits(total_tokens=10)),
    ],
)
def test_rerank_tokens_with_no_price_or_no_count_cost_zero(
    model_info: ModelInfo | None, billed_units: RerankBilledUnits | None
):
    assert rerank_token_cost(model_info, billed_units, "total_tokens") == 0.0
