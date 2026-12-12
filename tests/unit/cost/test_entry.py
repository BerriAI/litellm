from datetime import datetime, timezone

import pytest

from litellm.cost.entry import completion_cost
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.utils import Choices, CostPerToken, Message, ModelResponse, Usage

MODEL = "completion-cost-test-model"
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
        litellm_call_id="completion-cost",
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


def _cost_at_custom_rates(logging_obj: Logging | None, cache_hit: bool | None = None) -> float:
    return completion_cost(
        completion_response=_response(),
        model=MODEL,
        custom_llm_provider="openai",
        custom_cost_per_token=CostPerToken(input_cost_per_token=INPUT_RATE, output_cost_per_token=OUTPUT_RATE),
        litellm_logging_obj=logging_obj,
        cache_hit=cache_hit,
    )


def test_completion_cost_stores_the_breakdown_of_the_cost_it_returns_on_the_logging_object():
    logging_obj = _logging_obj()

    cost = _cost_at_custom_rates(logging_obj)

    assert cost == pytest.approx(EXPECTED_INPUT_COST + EXPECTED_OUTPUT_COST)
    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown["input_cost"] == pytest.approx(EXPECTED_INPUT_COST)
    assert logging_obj.cost_breakdown["output_cost"] == pytest.approx(EXPECTED_OUTPUT_COST)
    assert logging_obj.cost_breakdown["total_cost"] == cost


def test_completion_cost_returns_the_same_cost_with_no_logging_object():
    assert _cost_at_custom_rates(None) == _cost_at_custom_rates(_logging_obj())


def test_completion_cost_raises_for_a_model_with_no_price_and_stores_no_breakdown():
    logging_obj = _logging_obj()

    with pytest.raises(Exception, match=MODEL):
        completion_cost(
            completion_response=_response(), model=MODEL, custom_llm_provider="openai", litellm_logging_obj=logging_obj
        )

    assert logging_obj.cost_breakdown is None


def test_a_cache_hit_costs_nothing_and_stores_no_breakdown():
    logging_obj = _logging_obj()

    assert _cost_at_custom_rates(logging_obj, cache_hit=True) == 0.0
    assert logging_obj.cost_breakdown is None


@pytest.mark.parametrize("stored_breakdown", ["abc", 5, []])
def test_a_provider_stated_cost_is_not_returned_when_the_stored_breakdown_cannot_be_read(stored_breakdown: object):
    logging_obj = _logging_obj()
    logging_obj.cost_breakdown = stored_breakdown  # pyright: ignore[reportAttributeAccessIssue]  # malformed on purpose
    response = _response()
    response._hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": 0.5}}

    with pytest.raises(AttributeError):
        completion_cost(completion_response=response, model=MODEL, litellm_logging_obj=logging_obj)
