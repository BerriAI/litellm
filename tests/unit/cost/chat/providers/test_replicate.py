import pytest

import litellm
from litellm.constants import DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND
from litellm.cost.chat.providers.replicate import get_replicate_completion_pricing
from litellm.types.utils import ModelResponse, Usage

SIXTY_SECOND_RUN_COST = 60 * DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND


@pytest.mark.parametrize(
    "completion_response",
    [{"created": 100, "ended": 160}, ModelResponse(created=100, ended=160)],
    ids=["dict", "ModelResponse"],
)
def test_replicate_runtime_from_timestamps_is_priced_like_the_same_runtime_in_milliseconds(completion_response):
    from_timestamps = get_replicate_completion_pricing(completion_response)

    assert from_timestamps == pytest.approx(SIXTY_SECOND_RUN_COST)
    assert from_timestamps == pytest.approx(get_replicate_completion_pricing(completion_response, total_time=60_000))


def test_completion_cost_prices_an_unmapped_replicate_model_by_its_timestamps():
    model = "replicate/some-owner/unmapped-model"
    response = ModelResponse(
        model=model,
        created=100,
        ended=160,
        usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
    )

    cost = litellm.completion_cost(completion_response=response, model=model, custom_llm_provider="replicate")

    assert cost == pytest.approx(SIXTY_SECOND_RUN_COST)
