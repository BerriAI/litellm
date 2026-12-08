from collections.abc import Mapping, Sequence
from typing import Final

import pytest

from litellm import completion_cost
from litellm.cost.chat.providers.anthropic import cost_per_token
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.types.utils import ModelResponse, Usage

_EXECUTOR: Final = "claude-sonnet-5-5"
_ADVISOR: Final = "claude-opus-5-5"

_EXECUTOR_ITERATIONS: Final[Sequence[Mapping[str, object]]] = (
    {
        "type": "message",
        "input_tokens": 1_000,
        "output_tokens": 30,
        "cache_read_input_tokens": 400,
        "cache_creation_input_tokens": 300,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
    },
    {"type": "message", "input_tokens": 2_000, "output_tokens": 700},
)


def _advisor_iteration(model: object) -> Mapping[str, object]:
    return {
        "type": "advisor_message",
        "model": model,
        "input_tokens": 2_600,
        "output_tokens": 1_100,
        "output_tokens_details": {"thinking_tokens": 500},
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 800,
        "cache_creation": {"ephemeral_5m_input_tokens": 500, "ephemeral_1h_input_tokens": 300},
    }


def _usage(iterations: Sequence[Mapping[str, object]]) -> Usage:
    return AnthropicConfig().calculate_usage({"iterations": list(iterations)}, reasoning_content=None)


def test_advisor_iteration_bills_at_the_advisor_models_rates() -> None:
    advisor: Final = _advisor_iteration(_ADVISOR)
    executor_cost: Final = cost_per_token(_EXECUTOR, _usage(_EXECUTOR_ITERATIONS))
    advisor_cost: Final = cost_per_token(_ADVISOR, _usage(({**advisor, "type": "message"},)))
    advisor_cost_at_executor_rates: Final = cost_per_token(_EXECUTOR, _usage(({**advisor, "type": "message"},)))

    assert advisor_cost != pytest.approx(advisor_cost_at_executor_rates)
    assert cost_per_token(_EXECUTOR, _usage((_EXECUTOR_ITERATIONS[0], advisor, _EXECUTOR_ITERATIONS[1]))) == (
        pytest.approx((executor_cost[0] + advisor_cost[0], executor_cost[1] + advisor_cost[1]))
    )


@pytest.mark.parametrize("advisor_model", ["claude-not-in-the-cost-map", None, 7, _EXECUTOR])
def test_advisor_iteration_unpriced_or_on_the_executor_model_bills_at_the_executors_rates(
    advisor_model: object,
) -> None:
    advisor: Final = _advisor_iteration(advisor_model)

    assert cost_per_token(_EXECUTOR, _usage((*_EXECUTOR_ITERATIONS, advisor))) == pytest.approx(
        cost_per_token(_EXECUTOR, _usage((*_EXECUTOR_ITERATIONS, {**advisor, "type": "message"})))
    )


def test_completion_cost_bills_an_advisor_iteration_at_the_advisor_models_rates() -> None:
    advisor: Final = _advisor_iteration(_ADVISOR)
    usage: Final = _usage((*_EXECUTOR_ITERATIONS, advisor))
    executor_cost: Final = sum(cost_per_token(_EXECUTOR, _usage(_EXECUTOR_ITERATIONS)))
    advisor_cost: Final = sum(cost_per_token(_ADVISOR, _usage(({**advisor, "type": "message"},))))

    cost: Final = completion_cost(
        completion_response=ModelResponse(model=_EXECUTOR, usage=usage),
        model=_EXECUTOR,
        custom_llm_provider="anthropic",
    )

    assert cost == pytest.approx(executor_cost + advisor_cost), usage
