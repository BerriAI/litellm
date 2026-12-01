from __future__ import annotations

from types import MappingProxyType
from typing import Final

import pytest
from exact_billing import (
    BilledCostBreakdown,
    BilledRow,
    BilledRowMetadata,
    ModelMapInformation,
    assert_billed,
    assert_billed_at_catalog_rate,
)
from models import CostMapEntry, TokenCharge, Usage

INPUT_RATE: Final = 2e-06
OUTPUT_RATE: Final = 7e-06
USAGE: Final = Usage(prompt_tokens=30, completion_tokens=5)
CHARGE: Final = TokenCharge(input_cost=30 * INPUT_RATE, output_cost=5 * OUTPUT_RATE)
CATALOG: Final = MappingProxyType(
    {"azure/gpt-5.4-nano": CostMapEntry(input_cost_per_token=INPUT_RATE, output_cost_per_token=OUTPUT_RATE)}
)
UNPRICED_ROW: Final = BilledRow(
    request_id="chatcmpl-unpriced", spend=CHARGE.total, prompt_tokens=30, completion_tokens=5
)


def _row(
    *,
    prompt_tokens: int = 30,
    completion_tokens: int = 5,
    input_cost: float = CHARGE.input_cost,
    output_cost: float = CHARGE.output_cost,
    spend: float = CHARGE.total,
    service_tier: str | None = None,
) -> BilledRow:
    return BilledRow(
        request_id="chatcmpl-billed",
        spend=spend,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        metadata=BilledRowMetadata(
            cost_breakdown=BilledCostBreakdown(
                input_cost=input_cost, output_cost=output_cost, service_tier=service_tier
            ),
            model_map_information=ModelMapInformation(model_map_key="azure/gpt-5.4-nano-2026-03-17"),
        ),
    )


class TestAssertBilled:
    def test_a_bill_matching_the_returned_usage_at_the_rates_passes(self) -> None:
        assert_billed(_row(), USAGE, CHARGE)

    @pytest.mark.parametrize(
        ("row", "message"),
        [
            (_row(prompt_tokens=31), "logged tokens"),
            (_row(completion_tokens=6), "logged tokens"),
            (_row(input_cost=CHARGE.input_cost * 1.01), "input_cost"),
            (_row(output_cost=CHARGE.output_cost * 1.01), "output_cost"),
            (_row(input_cost=CHARGE.output_cost, output_cost=CHARGE.input_cost), "input_cost"),
            (_row(spend=CHARGE.total * 1.01), "persisted spend"),
            (UNPRICED_ROW, "no cost breakdown"),
        ],
        ids=[
            "prompt-tokens", "completion-tokens", "input-cost", "output-cost", "swapped-rates", "spend", "no-breakdown"
        ],
    )
    def test_any_disagreeing_bill_fails_naming_the_field(self, row: BilledRow, message: str) -> None:
        with pytest.raises(AssertionError, match=message):
            assert_billed(row, USAGE, CHARGE)


class TestAssertBilledAtCatalogRate:
    def test_a_standard_tier_bill_at_the_catalog_row_passes(self) -> None:
        assert_billed_at_catalog_rate(_row(), USAGE, CATALOG, "azure/gpt-5.4-nano")

    def test_a_bill_at_another_rate_than_the_catalog_row_fails(self) -> None:
        with pytest.raises(AssertionError, match="input_cost"):
            assert_billed_at_catalog_rate(
                _row(input_cost=CHARGE.input_cost * 2), USAGE, CATALOG, "azure/gpt-5.4-nano"
            )

    def test_a_bill_on_another_service_tier_fails(self) -> None:
        with pytest.raises(AssertionError, match="tier 'priority'"):
            assert_billed_at_catalog_rate(_row(service_tier="priority"), USAGE, CATALOG, "azure/gpt-5.4-nano")

    def test_a_row_missing_from_the_catalog_fails(self) -> None:
        with pytest.raises(AssertionError, match=r"no azure/gpt-5\.4-mini row"):
            assert_billed_at_catalog_rate(_row(), USAGE, CATALOG, "azure/gpt-5.4-mini")

    def test_a_response_without_usage_fails(self) -> None:
        with pytest.raises(AssertionError, match="no usage"):
            assert_billed_at_catalog_rate(_row(), None, CATALOG, "azure/gpt-5.4-nano")


class TestModelMapKey:
    def test_reads_the_row_the_bill_names(self) -> None:
        assert _row().model_map_key == "azure/gpt-5.4-nano-2026-03-17"

    @pytest.mark.parametrize(
        "row",
        [BilledRow(), BilledRow(metadata=BilledRowMetadata())],
        ids=["no-metadata", "no-model-map-information"],
    )
    def test_a_row_without_model_map_information_names_none(self, row: BilledRow) -> None:
        assert row.model_map_key is None
