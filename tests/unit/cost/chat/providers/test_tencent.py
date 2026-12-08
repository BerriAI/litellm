import math
from collections.abc import Iterator

import pytest

import litellm
from litellm.types.utils import Usage

SINGAPORE_INPUT_RATE = 4e-07
GUANGZHOU_INPUT_RATE = 3e-07


@pytest.fixture
def regional_models() -> Iterator[None]:
    rows = {
        "tencent/region-test": {
            "litellm_provider": "tencent",
            "mode": "chat",
            "input_cost_per_token": SINGAPORE_INPUT_RATE,
            "output_cost_per_token": SINGAPORE_INPUT_RATE * 4,
        },
        "tencent/ap-guangzhou/region-test": {
            "litellm_provider": "tencent",
            "mode": "chat",
            "input_cost_per_token": GUANGZHOU_INPUT_RATE,
            "output_cost_per_token": GUANGZHOU_INPUT_RATE * 4,
        },
        "tencent/singapore-only-test": {
            "litellm_provider": "tencent",
            "mode": "chat",
            "input_cost_per_token": SINGAPORE_INPUT_RATE,
            "output_cost_per_token": SINGAPORE_INPUT_RATE * 4,
        },
    }
    litellm.model_cost.update(rows)
    yield
    for key in rows:
        litellm.model_cost.pop(key, None)


def _cost(model: str, api_base: str | None) -> float:
    response = litellm.ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
    )
    response._hidden_params = {"custom_llm_provider": "tencent", "api_base": api_base}
    return litellm.completion_cost(
        completion_response=response, model=f"tencent/{model}", custom_llm_provider="tencent"
    )


@pytest.mark.parametrize(
    ("api_base", "expected_input_rate"),
    [
        ("https://tokenhub.tencentcloudmaas.com/v1", GUANGZHOU_INPUT_RATE),
        ("https://tokenhub.tencentmaas.com/v1", GUANGZHOU_INPUT_RATE),
        ("https://tokenhub.tencentcloudmaas.tech/v1", GUANGZHOU_INPUT_RATE),
        ("https://tokenhub-intl.tencentcloudmaas.tech/v1", SINGAPORE_INPUT_RATE),
        ("https://tokenhub-intl.tencentmaas.com/v1", SINGAPORE_INPUT_RATE),
        ("https://tokenhub-intl.tencentcloudmaas.com/v1", SINGAPORE_INPUT_RATE),
        (None, SINGAPORE_INPUT_RATE),
        ("http://[malformed", SINGAPORE_INPUT_RATE),
    ],
)
@pytest.mark.usefixtures("regional_models")
def test_completion_cost_bills_the_region_of_the_tokenhub_host(api_base: str | None, expected_input_rate: float):
    cost = _cost("region-test", api_base)

    assert math.isclose(cost, (1000 * expected_input_rate) + (100 * expected_input_rate * 4), rel_tol=1e-10)


@pytest.mark.usefixtures("regional_models")
def test_guangzhou_host_keeps_the_default_price_when_guangzhou_lists_no_own_price():
    cost = _cost("singapore-only-test", "https://tokenhub.tencentcloudmaas.com/v1")

    assert math.isclose(cost, (1000 * SINGAPORE_INPUT_RATE) + (100 * SINGAPORE_INPUT_RATE * 4), rel_tol=1e-10)
