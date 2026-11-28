from __future__ import annotations

from typing import Final

import pytest
from llm_translation.cost_oracle import (
    BilledUsage,
    CostLines,
    InconsistentUsage,
    InvalidRates,
    MissingUsage,
    Rates,
    UnpricedComponent,
    UnitUsage,
    chat_usage,
    gemini_usage,
    messages_usage,
    price,
    price_units,
    realtime_usage,
    responses_usage,
    same_cost,
    unit_usage,
)

RATES: Final = Rates(input=1.0, output=10.0, cache_read=0.1, cache_creation=1.25, reasoning=20.0)


def test_each_dimension_is_billed_at_its_own_rate() -> None:
    usage: Final = BilledUsage(
        input_tokens=1000, output_tokens=300, cache_read_tokens=600, cache_creation_tokens=100, reasoning_tokens=200
    )

    assert price(usage, RATES) == CostLines(
        fresh_input=300 * 1.0,
        cache_read=600 * 0.1,
        cache_creation=100 * 1.25,
        text_output=100 * 10.0,
        reasoning=200 * 20.0,
    )


def test_reasoning_without_a_declared_rate_is_billed_as_output() -> None:
    usage: Final = BilledUsage(input_tokens=10, output_tokens=50, reasoning_tokens=40)

    priced: Final = price(usage, Rates(input=1.0, output=10.0))

    assert isinstance(priced, CostLines) and priced.total == 10 * 1.0 + 50 * 10.0


def test_a_distinct_reasoning_rate_cannot_be_applied_without_a_reasoning_count() -> None:
    usage: Final = BilledUsage(input_tokens=10, output_tokens=50, reasoning_tokens=None)

    assert price(usage, RATES) == UnpricedComponent("reasoning", None)


def test_reasoning_rate_equal_to_output_prices_output_without_a_reasoning_count() -> None:
    usage: Final = BilledUsage(input_tokens=10, output_tokens=50, reasoning_tokens=None)

    priced: Final = price(usage, Rates(input=1.0, output=10.0, reasoning=10.0))

    assert isinstance(priced, CostLines) and priced.total == 10 + 500


def test_cache_reads_without_a_declared_rate_borrow_the_input_rate() -> None:
    priced: Final = price(
        BilledUsage(input_tokens=100, output_tokens=1, cache_read_tokens=40), Rates(input=2.0, output=10.0)
    )

    assert isinstance(priced, CostLines) and priced.total == 100 * 2.0 + 10.0


AUDIO_USAGE: Final = BilledUsage(
    input_tokens=100,
    output_tokens=50,
    cache_read_tokens=20,
    input_audio_tokens=30,
    cached_audio_tokens=10,
    output_audio_tokens=20,
)


def test_audio_tokens_bill_at_their_declared_audio_rates() -> None:
    rates: Final = Rates(
        input=1.0, output=10.0, cache_read=0.5, input_audio=4.0, output_audio=40.0, cache_read_audio=2.0
    )

    priced: Final = price(AUDIO_USAGE, rates)

    assert isinstance(priced, CostLines)
    assert (priced.fresh_input, priced.cache_read, priced.text_output) == (60 * 1.0, 10 * 0.5, 30 * 10.0)
    assert (priced.audio_input, priced.audio_cache_read, priced.audio_output) == (20 * 4.0, 10 * 2.0, 20 * 40.0)


def test_audio_tokens_without_declared_audio_rates_borrow_the_text_rates() -> None:
    priced: Final = price(AUDIO_USAGE, Rates(input=1.0, output=10.0, cache_read=0.5))

    assert isinstance(priced, CostLines)
    assert (priced.audio_input, priced.audio_cache_read, priced.audio_output) == (20 * 1.0, 10 * 0.5, 20 * 10.0)
    assert priced.total == 60 * 1.0 + 10 * 0.5 + 30 * 10.0 + 20 * 1.0 + 10 * 0.5 + 20 * 10.0


def test_cache_writes_without_a_declared_rate_borrow_the_input_rate() -> None:
    priced: Final = price(
        BilledUsage(input_tokens=100, output_tokens=1, cache_creation_tokens=40), Rates(input=2.0, output=10.0)
    )

    assert isinstance(priced, CostLines) and priced.cache_creation == 40 * 2.0 and priced.fresh_input == 60 * 2.0


@pytest.mark.parametrize(("per_prompt", "billed"), [(False, 3 * 0.5), (True, 1 * 0.5)])
def test_grounding_bills_per_query_or_once_per_grounded_prompt(per_prompt: bool, billed: float) -> None:
    priced: Final = price(
        BilledUsage(input_tokens=10, output_tokens=1, grounding_requests=3),
        Rates(input=1.0, output=1.0, grounding_request=0.5, grounding_per_prompt=per_prompt),
    )

    assert isinstance(priced, CostLines) and priced.grounding == billed


def test_grounding_without_a_declared_rate_is_unpriced() -> None:
    priced: Final = price(
        BilledUsage(input_tokens=10, output_tokens=1, grounding_requests=2), Rates(input=1.0, output=1.0)
    )

    assert priced == UnpricedComponent("grounding", 2)


def test_a_negative_rate_is_refused() -> None:
    priced: Final = price(BilledUsage(input_tokens=1, output_tokens=1), Rates(input=1.0, output=-1.0))

    assert isinstance(priced, InvalidRates)


def test_messages_input_is_normalized_to_include_cache_tokens() -> None:
    assert messages_usage(
        input_tokens=12, output_tokens=5, cache_read_input_tokens=4000, cache_creation_input_tokens=300
    ) == BilledUsage(
        input_tokens=4312, output_tokens=5, cache_read_tokens=4000, cache_creation_tokens=300, reasoning_tokens=None
    )


def test_chat_and_responses_input_already_include_cache_tokens() -> None:
    expected: Final = BilledUsage(input_tokens=4312, output_tokens=5, cache_read_tokens=4000, reasoning_tokens=2)

    assert (
        chat_usage(
            prompt_tokens=4312, completion_tokens=5, cached_tokens=4000, cache_creation_tokens=None, reasoning_tokens=2
        )
        == expected
    )
    assert responses_usage(input_tokens=4312, output_tokens=5, cached_tokens=4000, reasoning_tokens=2) == expected


@pytest.mark.parametrize(
    ("prompt_tokens", "completion_tokens", "missing"),
    [(None, 5, "input tokens"), (5, None, "output tokens")],
)
def test_missing_input_or_output_count_is_never_read_as_zero(
    prompt_tokens: int | None, completion_tokens: int | None, missing: str
) -> None:
    assert chat_usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=None,
        cache_creation_tokens=None,
        reasoning_tokens=None,
    ) == MissingUsage(missing)


@pytest.mark.parametrize(
    ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"),
    [(-1, None, 5, None), (10, 11, 5, None), (10, None, 5, 6), (10, None, 5, -1)],
)
def test_impossible_usage_is_refused(
    prompt_tokens: int, cached_tokens: int | None, completion_tokens: int, reasoning_tokens: int | None
) -> None:
    normalized: Final = chat_usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        cache_creation_tokens=None,
        reasoning_tokens=reasoning_tokens,
    )

    assert isinstance(normalized, InconsistentUsage)


@pytest.mark.parametrize(
    ("actual", "expected", "same"),
    [(1.0000001, 1.0, True), (1.00001, 1.0, False), (None, 0.0, False), (0.0, 0.0, True)],
)
def test_same_cost_tolerates_float_noise_only(actual: float | None, expected: float, same: bool) -> None:
    assert same_cost(actual, expected) is same


@pytest.mark.parametrize(("total", "output"), [(10 + 30, 30), (10 + 30 + 20, 30 + 20)])
def test_gemini_thoughts_are_added_only_when_candidates_exclude_them(total: int, output: int) -> None:
    normalized: Final = gemini_usage(
        prompt_tokens=10,
        candidates_tokens=30,
        thoughts_tokens=20,
        cached_tokens=None,
        tool_use_prompt_tokens=None,
        total_tokens=total,
    )

    assert isinstance(normalized, BilledUsage) and normalized.output_tokens == output


def test_gemini_tool_use_prompt_tokens_bill_as_input() -> None:
    normalized: Final = gemini_usage(
        prompt_tokens=10,
        candidates_tokens=5,
        thoughts_tokens=None,
        cached_tokens=None,
        tool_use_prompt_tokens=7,
        total_tokens=22,
    )

    assert isinstance(normalized, BilledUsage) and normalized.input_tokens == 17


def test_units_bill_at_the_unit_rate_and_missing_counts_stay_missing() -> None:
    usage: Final = unit_usage(3, "page")

    assert isinstance(usage, UnitUsage) and price_units(usage, 0.25) == 0.75
    assert unit_usage(None, "image") == MissingUsage("image count")


def test_realtime_usage_whose_audio_and_cache_counts_overlap_past_the_input_is_inconsistent() -> None:
    usage: Final = realtime_usage(
        input_tokens=100,
        output_tokens=10,
        input_audio_tokens=80,
        cached_tokens=50,
        cached_audio_tokens=20,
        output_audio_tokens=0,
    )

    assert isinstance(usage, InconsistentUsage)


def test_realtime_usage_with_room_for_its_audio_and_cache_counts_bills_the_text_remainder() -> None:
    usage: Final = realtime_usage(
        input_tokens=100,
        output_tokens=10,
        input_audio_tokens=60,
        cached_tokens=50,
        cached_audio_tokens=10,
        output_audio_tokens=0,
    )

    assert isinstance(usage, BilledUsage)
    priced: Final = price(usage, Rates(input=1.0, output=10.0, cache_read=0.5))
    assert isinstance(priced, CostLines) and priced.fresh_input == 0.0 and priced.audio_input == 50 * 1.0


def test_a_negative_grounding_count_is_refused_not_billed_as_none() -> None:
    usage: Final = chat_usage(
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=None,
        cache_creation_tokens=None,
        reasoning_tokens=None,
        grounding_requests=-1,
    )

    assert isinstance(usage, InconsistentUsage)


def _realtime(**overrides: int | None) -> object:
    counts: Final = {
        "input_tokens": 100,
        "output_tokens": 40,
        "input_audio_tokens": 20,
        "cached_tokens": 30,
        "cached_audio_tokens": 10,
        "output_audio_tokens": 10,
        **overrides,
    }
    return realtime_usage(
        input_tokens=counts["input_tokens"],
        output_tokens=counts["output_tokens"],
        input_audio_tokens=counts["input_audio_tokens"],
        cached_tokens=counts["cached_tokens"],
        cached_audio_tokens=counts["cached_audio_tokens"],
        output_audio_tokens=counts["output_audio_tokens"],
    )


def test_consistent_realtime_usage_carries_every_audio_count() -> None:
    usage: Final = _realtime()

    assert usage == BilledUsage(
        input_tokens=100,
        output_tokens=40,
        cache_read_tokens=30,
        input_audio_tokens=20,
        cached_audio_tokens=10,
        output_audio_tokens=10,
    )


@pytest.mark.parametrize(
    ("overrides", "failure"),
    [
        pytest.param({"input_audio_tokens": -1}, "negative audio", id="negative_input_audio"),
        pytest.param({"output_audio_tokens": -1}, "negative audio", id="negative_output_audio"),
        pytest.param({"cached_tokens": 5}, "cached audio", id="cached_audio_above_cached"),
        pytest.param({"input_audio_tokens": 5}, "cached audio", id="cached_audio_above_audio_input"),
        pytest.param({"input_audio_tokens": 120, "cached_tokens": 30}, "exceed their totals", id="audio_above_input"),
        pytest.param({"output_audio_tokens": 50}, "exceed", id="audio_above_output"),
    ],
)
def test_realtime_audio_counts_that_cannot_fit_their_totals_are_refused(
    overrides: dict[str, int], failure: str
) -> None:
    usage: Final = _realtime(**overrides)

    assert isinstance(usage, InconsistentUsage) and failure in usage.reason


@pytest.mark.parametrize("missing", ["input_tokens", "output_tokens"])
def test_realtime_usage_missing_a_total_stays_missing(missing: str) -> None:
    assert isinstance(_realtime(**{missing: None}), MissingUsage)


@pytest.mark.parametrize(
    ("prompt", "candidates"),
    [pytest.param(None, 5, id="no_prompt_count"), pytest.param(10, None, id="no_candidates_count")],
)
def test_gemini_usage_missing_a_count_stays_missing(prompt: int | None, candidates: int | None) -> None:
    usage: Final = gemini_usage(
        prompt_tokens=prompt,
        candidates_tokens=candidates,
        thoughts_tokens=None,
        cached_tokens=None,
        tool_use_prompt_tokens=None,
        total_tokens=15,
    )

    assert isinstance(usage, MissingUsage)


SESSIONS: Final = BilledUsage(input_tokens=100, output_tokens=20, code_interpreter_sessions=2)


def test_code_interpreter_sessions_bill_at_the_declared_session_fee() -> None:
    priced: Final = price(SESSIONS, Rates(input=1.0, output=10.0, code_interpreter_session=0.5))

    assert isinstance(priced, CostLines)
    assert (priced.code_interpreter, priced.total) == (2 * 0.5, 100 * 1.0 + 20 * 10.0 + 2 * 0.5)


def test_code_interpreter_sessions_without_a_declared_fee_are_unpriced() -> None:
    assert price(SESSIONS, Rates(input=1.0, output=10.0)) == UnpricedComponent("code_interpreter", 2)


def test_a_negative_session_fee_is_refused() -> None:
    assert isinstance(price(SESSIONS, Rates(input=1.0, output=10.0, code_interpreter_session=-0.5)), InvalidRates)


def test_a_negative_unit_count_or_rate_is_refused_and_a_zero_rate_bills_nothing() -> None:
    pages: Final = unit_usage(3, "page")

    assert isinstance(unit_usage(-1, "page"), InconsistentUsage)
    assert isinstance(pages, UnitUsage)
    assert isinstance(price_units(pages, -0.01), InvalidRates)
    assert price_units(pages, 0.0) == 0.0
