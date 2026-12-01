from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final
from xml.etree import ElementTree

import pytest
from exact_billing import (
    BilledCostBreakdown,
    BilledRow,
    BilledRowMetadata,
    ModelMapInformation,
    assert_billed,
    assert_billed_at_default_rate,
    billed_family_key,
)
from models import CostMapEntry, TokenCharge, Usage

pytest_plugins = ("pytester",)

E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"
PRICED_SUITE: Final = """
import os
from pathlib import Path
from types import MappingProxyType

import pytest
from e2e_http import Success, unwrap
from exact_billing import BilledCostBreakdown, BilledRow, BilledRowMetadata, assert_billed_at_default_rate
from models import ChatResponse, CostMapEntry, Usage
from proxy_client import (
    LoadedPrices,
    ObservedChat,
    PricesUnavailable,
    loaded_rows,
    selected_rates,
    stable_prices,
)

USAGE = Usage(prompt_tokens=30, completion_tokens=5)
CALLS = Path(os.environ["PRICED_CALLS"])


def _loaded(*rates):
    rows = {"priced-model": CostMapEntry(input_cost_per_token=rate, output_cost_per_token=rate) for rate in rates}
    return LoadedPrices(revision="blob-a", rows=MappingProxyType(rows))


def _billed_at(rate):
    breakdown = BilledCostBreakdown(input_cost=30 * rate, output_cost=5 * rate)
    return BilledRow(
        request_id="chatcmpl-1",
        spend=35 * rate,
        prompt_tokens=30,
        completion_tokens=5,
        metadata=BilledRowMetadata(cost_breakdown=breakdown),
    )


def _observed(request, before, after):
    with CALLS.open("a") as calls:
        calls.write(request.cls.__name__ + "\\n")
    response = Success(status_code=200, data=ChatResponse(id="chatcmpl-1", usage=USAGE))
    return ObservedChat(key="sk-observed", response=response, before=before, after=after)


class _PricedCall:
    def test_translation(self, basic_chat):
        assert unwrap(basic_chat.response).id == "chatcmpl-1"

    def test_default_price(self, basic_chat):
        rows = loaded_rows(stable_prices(basic_chat.before, basic_chat.after))
        assert_billed_at_default_rate(_billed_at(2e-06), USAGE, selected_rates(rows, "priced-model"))


class TestPricesChangedAcrossTheCall(_PricedCall):
    @pytest.fixture(scope="class")
    def basic_chat(self, request):
        return _observed(request, _loaded(2e-06), _loaded(3e-06))


class TestPricesUnavailable(_PricedCall):
    @pytest.fixture(scope="class")
    def basic_chat(self, request):
        unavailable = PricesUnavailable("billing replica does not serve /model/cost_map/source")
        return _observed(request, unavailable, unavailable)


class TestPricesMissing(_PricedCall):
    @pytest.fixture(scope="class")
    def basic_chat(self, request):
        return _observed(request, _loaded(), _loaded())


class TestStablePricesWrongBill(_PricedCall):
    @pytest.fixture(scope="class")
    def basic_chat(self, request):
        return _observed(request, _loaded(4e-06), _loaded(4e-06))


class TestStablePricesRightBill(_PricedCall):
    @pytest.fixture(scope="class")
    def basic_chat(self, request):
        return _observed(request, _loaded(2e-06), _loaded(2e-06))
"""

INPUT_RATE: Final = 2e-06
OUTPUT_RATE: Final = 7e-06
USAGE: Final = Usage(prompt_tokens=30, completion_tokens=5)
CHARGE: Final = TokenCharge(input_cost=30 * INPUT_RATE, output_cost=5 * OUTPUT_RATE)
RATES: Final = CostMapEntry(input_cost_per_token=INPUT_RATE, output_cost_per_token=OUTPUT_RATE)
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
    model_map_key: str = "azure/gpt-5.4-nano-2026-03-17",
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
            model_map_information=ModelMapInformation(model_map_key=model_map_key),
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


class TestAssertBilledAtDefaultRate:
    def test_a_standard_tier_bill_at_the_loaded_rates_passes(self) -> None:
        assert_billed_at_default_rate(_row(), USAGE, RATES)

    def test_a_bill_at_another_rate_than_the_loaded_row_fails(self) -> None:
        with pytest.raises(AssertionError, match="input_cost"):
            assert_billed_at_default_rate(_row(input_cost=CHARGE.input_cost * 2), USAGE, RATES)

    def test_a_bill_on_another_service_tier_skips_the_default_price(self) -> None:
        with pytest.raises(pytest.skip.Exception, match="tier 'priority'"):
            assert_billed_at_default_rate(_row(service_tier="priority"), USAGE, RATES)

    def test_cached_usage_skips_the_default_price(self) -> None:
        cached: Final = Usage(prompt_tokens=30, completion_tokens=5, cache_read_input_tokens=10)
        with pytest.raises(pytest.skip.Exception, match="cache tokens"):
            assert_billed_at_default_rate(_row(), cached, RATES)

    def test_a_response_without_usage_fails(self) -> None:
        with pytest.raises(AssertionError, match="no usage"):
            assert_billed_at_default_rate(_row(), None, RATES)


class TestBilledFamilyKey:
    @pytest.mark.parametrize(
        "model_map_key", ["azure/gpt-5.4-nano", "azure/gpt-5.4-nano-2026-03-17"], ids=["deployment-model", "dated"]
    )
    def test_a_bill_on_the_deployment_model_or_its_snapshot_selects_that_row(self, model_map_key: str) -> None:
        assert billed_family_key(_row(model_map_key=model_map_key), "azure/gpt-5.4-nano") == model_map_key

    def test_a_bill_on_another_model_fails_instead_of_skipping(self) -> None:
        with pytest.raises(AssertionError, match=r"azure/gpt-5\.4-mini"):
            _ = billed_family_key(_row(model_map_key="azure/gpt-5.4-mini"), "azure/gpt-5.4-nano")

    def test_a_bill_naming_no_row_leaves_the_price_unobservable(self) -> None:
        assert billed_family_key(BilledRow(), "azure/gpt-5.4-nano") is None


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


def _junit_outcomes(report: Path) -> Mapping[str, str]:
    cases: Final = ElementTree.parse(report).getroot().iter("testcase")
    return MappingProxyType({
        f"{case.get('classname', '').rpartition('.')[2]}::{case.get('name')}": next(
            (child.tag for child in case if child.tag in ("failure", "error", "skipped")), "passed"
        )
        for case in cases
    })


INNER_PLUGINS_OFF: Final = ("-p", "no:cacheprovider", "-p", "no:asyncio")


def _priced_suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> Path:
    calls: Final = pytester.path / "calls.log"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(E2E_DIR), str(E2E_DIR / "llm_translation"))))
    monkeypatch.setenv("PRICED_CALLS", str(calls))
    _ = (pytester.path / "test_priced_e2e.py").write_text(PRICED_SUITE)
    return calls


def test_junit_reports_the_pricing_node_apart_from_the_translation_it_shares_a_call_with(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: Final = _priced_suite(pytester, monkeypatch)
    report: Final = pytester.path / "report.xml"

    run: Final = pytester.runpytest_subprocess(*INNER_PLUGINS_OFF, f"--junitxml={report}")

    run.assert_outcomes(passed=6, skipped=3, failed=1)
    assert _junit_outcomes(report) == {
        "TestPricesChangedAcrossTheCall::test_translation": "passed",
        "TestPricesChangedAcrossTheCall::test_default_price": "skipped",
        "TestPricesUnavailable::test_translation": "passed",
        "TestPricesUnavailable::test_default_price": "skipped",
        "TestPricesMissing::test_translation": "passed",
        "TestPricesMissing::test_default_price": "skipped",
        "TestStablePricesWrongBill::test_translation": "passed",
        "TestStablePricesWrongBill::test_default_price": "failure",
        "TestStablePricesRightBill::test_translation": "passed",
        "TestStablePricesRightBill::test_default_price": "passed",
    }
    assert sorted(calls.read_text().split()) == [
        "TestPricesChangedAcrossTheCall",
        "TestPricesMissing",
        "TestPricesUnavailable",
        "TestStablePricesRightBill",
        "TestStablePricesWrongBill",
    ]


def test_the_pricing_node_makes_the_call_when_selected_first_or_alone(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: Final = _priced_suite(pytester, monkeypatch)
    pricing: Final = "test_priced_e2e.py::TestStablePricesRightBill::test_default_price"
    translation: Final = "test_priced_e2e.py::TestStablePricesRightBill::test_translation"

    pricing_first: Final = pytester.runpytest_subprocess(*INNER_PLUGINS_OFF, pricing, translation)
    pricing_first.assert_outcomes(passed=2)
    assert calls.read_text().split() == ["TestStablePricesRightBill"]

    calls.unlink()
    pricing_alone: Final = pytester.runpytest_subprocess(*INNER_PLUGINS_OFF, pricing)
    pricing_alone.assert_outcomes(passed=1)
    assert calls.read_text().split() == ["TestStablePricesRightBill"]
