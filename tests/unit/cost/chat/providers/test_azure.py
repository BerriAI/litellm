"""
Test Azure OpenAI cost calculator — service_tier pricing.
"""

from datetime import datetime
from typing import Final

import pytest

import litellm
from litellm.cost.chat.providers.azure import cost_per_token
from litellm.cost.entry import response_cost_calculator
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CompletionTokensDetailsWrapper,
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)

# Register a test model with tier-specific pricing
TEST_MODEL = "test-azure-gpt-4.1"
TEST_MODEL_COST = {
    TEST_MODEL: {
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
        "input_cost_per_token_priority": 0.01,
        "output_cost_per_token_priority": 0.02,
        "input_cost_per_token_flex": 0.0005,
        "output_cost_per_token_flex": 0.001,
        "litellm_provider": "azure",
        "max_tokens": 8192,
    }
}


class TestAzureServiceTierCostCalculation:
    """Test that service_tier is passed through Azure cost calculation."""

    @pytest.fixture(autouse=True)
    def register_test_model(self):
        litellm.register_model(model_cost=TEST_MODEL_COST)

    def test_service_tier_priority_higher_cost(self):
        """Priority tier should cost more than standard."""
        usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

        standard_prompt, standard_completion = cost_per_token(model=TEST_MODEL, usage=usage)
        priority_prompt, priority_completion = cost_per_token(model=TEST_MODEL, usage=usage, service_tier="priority")

        assert priority_prompt > standard_prompt
        assert priority_completion > standard_completion

    def test_service_tier_flex_lower_cost(self):
        """Flex tier should cost less than standard."""
        usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

        standard_prompt, standard_completion = cost_per_token(model=TEST_MODEL, usage=usage)
        flex_prompt, flex_completion = cost_per_token(model=TEST_MODEL, usage=usage, service_tier="flex")

        assert flex_prompt < standard_prompt
        assert flex_completion < standard_completion

    def test_service_tier_none_returns_standard(self):
        """service_tier=None should return standard pricing."""
        usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

        none_prompt, none_completion = cost_per_token(model=TEST_MODEL, usage=usage, service_tier=None)
        standard_prompt, standard_completion = cost_per_token(model=TEST_MODEL, usage=usage, service_tier="standard")

        assert abs(none_prompt - standard_prompt) < 1e-10
        assert abs(none_completion - standard_completion) < 1e-10


def _azure_flex_request_cost(deployment: str, served_model: str, call_type: str, prompt_tokens: int) -> float:
    if call_type == "aresponses":
        response = ResponsesAPIResponse(
            id="resp_test",
            created_at=1700000000,
            output=[],
            model=deployment,
            service_tier="flex",
            usage=ResponseAPIUsage(input_tokens=prompt_tokens, output_tokens=100, total_tokens=prompt_tokens + 100),
        )
        response._hidden_params = {"headers": {"x-ms-served-model": served_model}}
    else:
        response = ModelResponse(
            model=served_model,
            service_tier="flex",
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100),
        )
    return response_cost_calculator(
        response_object=response,
        model=f"azure/{deployment}",
        custom_llm_provider="azure",
        call_type=call_type,
        optional_params={"service_tier": "flex"},
    )


@pytest.mark.parametrize("prompt_tokens", [1000, 300000])
@pytest.mark.parametrize("call_type", ["acompletion", "aresponses"])
@pytest.mark.parametrize(
    ("deployment", "served_model"),
    [
        ("gpt-6-astra", "gpt-6-astra-2026-09-03"),
        ("gpt-6.2-astra", "gpt-6.2-astra-2026-11-17"),
        ("gpt-6.2-sol", "gpt-6.2-sol-2026-11-17"),
    ],
)
def test_azure_flex_request_is_charged_the_flex_rate_of_its_deployment_row(
    deployment: str, served_model: str, call_type: str, prompt_tokens: int
):
    row: Final = litellm.model_cost[f"azure/{deployment}"]
    long_context: Final = "_above_272k_tokens" if prompt_tokens > 272000 else ""
    input_rate: Final = row[f"input_cost_per_token{long_context}_flex"]
    output_rate: Final = row[f"output_cost_per_token{long_context}_flex"]

    cost: Final = _azure_flex_request_cost(deployment, served_model, call_type, prompt_tokens)

    assert input_rate < row[f"input_cost_per_token{long_context}"], f"{deployment} flex input rate is not a discount"
    assert cost == pytest.approx(prompt_tokens * input_rate + 100 * output_rate), (
        f"{deployment} {call_type} flex request with {prompt_tokens} prompt tokens was not charged the flex rate"
    )


AZURE_GPT_6_FLEX_ROWS: Final = [
    "azure/gpt-6-astra",
    "azure/gpt-6.2-astra",
    "azure/gpt-6.2-sol",
    "azure_ai/gpt-6-astra",
    "azure_ai/gpt-6.2-astra",
    "azure_ai/gpt-6.2-sol",
]


@pytest.mark.parametrize("model", AZURE_GPT_6_FLEX_ROWS)
@pytest.mark.parametrize("prompt_tokens", [1_000, 300_000])
def test_flex_request_on_azure_gpt_6_row_costs_less_than_standard(model: str, prompt_tokens: int):
    usage: Final = Usage(prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100)

    standard: Final = litellm.cost_per_token(model=model, usage_object=usage)
    flex: Final = litellm.cost_per_token(model=model, usage_object=usage, service_tier="flex")

    assert flex[0] < standard[0], f"{model} bills Flex input at the Standard rate"
    assert flex[1] < standard[1], f"{model} bills Flex output at the Standard rate"


@pytest.mark.parametrize("model", AZURE_GPT_6_FLEX_ROWS)
@pytest.mark.parametrize("prompt_tokens", [10_000, 300_000])
@pytest.mark.parametrize("service_tier", [None, "flex"])
def test_12_hour_cache_write_on_azure_gpt_6_row_costs_more_than_default_ttl_write(
    model: str, prompt_tokens: int, service_tier: str | None
):
    def prompt_cost(write_details: CacheCreationTokenDetails) -> float:
        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cache_creation_tokens=5_000, cache_creation_token_details=write_details
            ),
        )
        return litellm.cost_per_token(model=model, usage_object=usage, service_tier=service_tier)[0]

    default_ttl: Final = prompt_cost(CacheCreationTokenDetails(ephemeral_30m_input_tokens=5_000))
    twelve_hour: Final = prompt_cost(CacheCreationTokenDetails(ephemeral_12h_input_tokens=5_000))

    assert twelve_hour > default_ttl, (
        f"{model} bills a 12 hour cache write at the default TTL write rate on tier {service_tier}"
    )


INPUT_RATE: Final = 2e-6
OUTPUT_RATE: Final = 6e-6
REASONING_RATE: Final = 9e-6


@pytest.fixture
def _azure_reasoning_deployment(monkeypatch: pytest.MonkeyPatch) -> str:
    row: Final = {
        "input_cost_per_token": INPUT_RATE,
        "output_cost_per_token": OUTPUT_RATE,
        "output_cost_per_reasoning_token": REASONING_RATE,
        "mode": "chat",
    }
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.register_model(
        {
            "azure/reasoning-deployment": {**row, "litellm_provider": "azure"},
            "azure_ai/reasoning-model": {**row, "litellm_provider": "azure_ai"},
        }
    )
    return "reasoning-deployment"


def _reasoning_usage(completion_tokens: int, reasoning_tokens: int, total_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=700,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=reasoning_tokens),
    )


@pytest.mark.parametrize(
    "total_tokens",
    [
        pytest.param(700 + 3000 + 18000, id="total-reported-by-azure"),
        pytest.param(700 + 3000, id="total-rebuilt-from-a-stream"),
    ],
)
@pytest.mark.parametrize(
    "pricing",
    [
        pytest.param({}, id="own-row"),
        pytest.param({"base_model": "azure_ai/reasoning-model"}, id="base-model-of-another-provider"),
        pytest.param(
            {"custom_cost_per_token": {"input_cost_per_token": INPUT_RATE, "output_cost_per_token": OUTPUT_RATE}},
            id="request-prices",
        ),
    ],
)
def test_reasoning_reported_outside_completion_tokens_is_not_billed_on_azure(
    _azure_reasoning_deployment: str, pricing: dict[str, object], total_tokens: int
):
    logging_obj: Final = Logging(
        model=_azure_reasoning_deployment,
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="test-123",
        function_id="test-function",
    )
    response: Final = ModelResponse(
        model=_azure_reasoning_deployment, usage=_reasoning_usage(3000, 18000, total_tokens)
    )

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=f"azure/{_azure_reasoning_deployment}",
        custom_llm_provider="azure",
        litellm_logging_obj=logging_obj,
        **pricing,
    )

    assert cost == pytest.approx(700 * INPUT_RATE + 3000 * OUTPUT_RATE)
    assert logging_obj.cost_breakdown["output_cost"] == pytest.approx(3000 * OUTPUT_RATE)
    assert not logging_obj.cost_breakdown.get("reasoning_cost")
    assert response.usage.completion_tokens_details.reasoning_tokens == 18000


def test_direct_cost_per_token_bills_only_azure_completion_tokens(_azure_reasoning_deployment: str):
    prompt_cost, completion_cost = litellm.cost_per_token(
        model=f"azure/{_azure_reasoning_deployment}", usage_object=_reasoning_usage(3000, 3001, 6701)
    )

    assert prompt_cost == pytest.approx(700 * INPUT_RATE)
    assert completion_cost == pytest.approx(3000 * OUTPUT_RATE)


@pytest.mark.parametrize("reasoning_tokens", [0, 1000, 3000])
def test_reasoning_inside_azure_completion_tokens_keeps_its_own_rate(
    _azure_reasoning_deployment: str, reasoning_tokens: int
):
    _, completion_cost = litellm.cost_per_token(
        model=f"azure/{_azure_reasoning_deployment}", usage_object=_reasoning_usage(3000, reasoning_tokens, 3700)
    )

    assert completion_cost == pytest.approx((3000 - reasoning_tokens) * OUTPUT_RATE + reasoning_tokens * REASONING_RATE)
