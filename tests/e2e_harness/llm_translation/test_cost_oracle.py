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
    chat_usage,
    messages_usage,
    price,
    responses_usage,
    same_cost,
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


@pytest.mark.parametrize(
    ("usage", "component"),
    [
        (BilledUsage(input_tokens=100, output_tokens=1, cache_read_tokens=40), "cache_read"),
        (BilledUsage(input_tokens=100, output_tokens=1, cache_creation_tokens=40), "cache_creation"),
    ],
)
def test_cache_tokens_without_a_declared_rate_are_unpriced(usage: BilledUsage, component: str) -> None:
    priced: Final = price(usage, Rates(input=1.0, output=10.0))

    assert isinstance(priced, UnpricedComponent) and priced.component == component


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

    assert chat_usage(
        prompt_tokens=4312, completion_tokens=5, cached_tokens=4000, cache_creation_tokens=None, reasoning_tokens=2
    ) == expected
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
