from datetime import datetime, timezone

import pytest

from litellm.cost.entry import CostCall, PricedCall, UnpricedCall, completion_cost, price_call
from litellm.cost.shared.logged_call import logged_call
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.utils import Choices, CostPerToken, Message, ModelResponse, Usage

MODEL = "price-call-test-model"
INPUT_RATE = 0.001
OUTPUT_RATE = 0.002
PROMPT_TOKENS = 10
COMPLETION_TOKENS = 5
EXPECTED_INPUT_COST = PROMPT_TOKENS * INPUT_RATE
EXPECTED_OUTPUT_COST = COMPLETION_TOKENS * OUTPUT_RATE


def _logging_obj() -> Logging:
    return Logging(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="price-call",
        function_id="f",
    )


def _response() -> ModelResponse:
    return ModelResponse(
        model=MODEL,
        choices=[Choices(index=0, message=Message(role="assistant", content="hi"), finish_reason="stop")],
        usage=Usage(
            prompt_tokens=PROMPT_TOKENS,
            completion_tokens=COMPLETION_TOKENS,
            total_tokens=PROMPT_TOKENS + COMPLETION_TOKENS,
        ),
    )


def _priced_at_custom_rates(logging_obj: Logging | None) -> CostCall:
    return CostCall(
        completion_response=_response(),
        model=MODEL,
        custom_llm_provider="openai",
        custom_cost_per_token=CostPerToken(input_cost_per_token=INPUT_RATE, output_cost_per_token=OUTPUT_RATE),
        logged_call=logged_call(logging_obj),
    )


def test_price_call_returns_the_cost_and_breakdown_without_writing_to_the_logging_object():
    logging_obj = _logging_obj()

    priced = price_call(_priced_at_custom_rates(logging_obj))

    assert isinstance(priced, PricedCall), priced
    assert priced.cost == pytest.approx(EXPECTED_INPUT_COST + EXPECTED_OUTPUT_COST)
    assert priced.breakdown is not None
    assert priced.breakdown.prompt_tokens_cost_usd_dollar == pytest.approx(EXPECTED_INPUT_COST)
    assert priced.breakdown.completion_tokens_cost_usd_dollar == pytest.approx(EXPECTED_OUTPUT_COST)
    assert priced.breakdown.total_cost_usd_dollar == priced.cost
    assert logging_obj.cost_breakdown is None


def test_price_call_builds_no_breakdown_for_a_call_with_no_logging_object():
    priced = price_call(_priced_at_custom_rates(None))

    assert priced == PricedCall(cost=pytest.approx(EXPECTED_INPUT_COST + EXPECTED_OUTPUT_COST), breakdown=None)


def test_completion_cost_bills_and_stores_what_price_call_returns():
    logging_obj = _logging_obj()
    priced = price_call(_priced_at_custom_rates(_logging_obj()))
    assert isinstance(priced, PricedCall), priced
    assert priced.breakdown is not None

    cost = completion_cost(
        completion_response=_response(),
        model=MODEL,
        custom_llm_provider="openai",
        custom_cost_per_token=CostPerToken(input_cost_per_token=INPUT_RATE, output_cost_per_token=OUTPUT_RATE),
        litellm_logging_obj=logging_obj,
    )

    assert cost == priced.cost
    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown["total_cost"] == priced.breakdown.total_cost_usd_dollar
    assert logging_obj.cost_breakdown["input_cost"] == priced.breakdown.prompt_tokens_cost_usd_dollar
    assert logging_obj.cost_breakdown["output_cost"] == priced.breakdown.completion_tokens_cost_usd_dollar
    assert logging_obj.billed_token_rates == priced.breakdown.billed_token_rates


def test_price_call_returns_the_error_for_a_model_with_no_price_and_completion_cost_raises_it():
    unpriced_call = CostCall(completion_response=_response(), model=MODEL, custom_llm_provider="openai")

    unpriced = price_call(unpriced_call)

    assert isinstance(unpriced, UnpricedCall), unpriced
    with pytest.raises(type(unpriced.error)) as raised:
        completion_cost(completion_response=_response(), model=MODEL, custom_llm_provider="openai")
    assert str(raised.value) == str(unpriced.error)


def test_a_cache_hit_costs_nothing_and_has_no_breakdown():
    call = _priced_at_custom_rates(_logging_obj())
    cached = CostCall(
        completion_response=call.completion_response,
        model=call.model,
        custom_llm_provider=call.custom_llm_provider,
        custom_cost_per_token=call.custom_cost_per_token,
        logged_call=call.logged_call,
        cache_hit=True,
    )

    assert price_call(cached) == PricedCall(cost=0.0, breakdown=None)
