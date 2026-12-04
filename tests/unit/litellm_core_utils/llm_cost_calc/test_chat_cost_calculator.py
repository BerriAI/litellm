from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.llm_cost_calc.chat_cost_calculator import (
    ChatCostCalculator,
    ChatCostRequest,
    GenericChatCostCalculator,
    ProviderChatCostCalculator,
)
from litellm.types.utils import Usage


@pytest.mark.parametrize("provider", ["azure_ai", "openai", "openrouter"])
@pytest.mark.parametrize("service_tier,multiplier", [(None, 1), ("priority", 2)])
def test_chat_calculator_prices_cached_tokens_at_the_served_tier(
    monkeypatch: pytest.MonkeyPatch, provider: str, service_tier: str | None, multiplier: int
) -> None:
    model: Final = f"{provider}/test-chat"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            model: {
                "litellm_provider": provider,
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.004,
                "cache_read_input_token_cost": 0.0001,
                "input_cost_per_token_priority": 0.002,
                "output_cost_per_token_priority": 0.008,
                "cache_read_input_token_cost_priority": 0.0002,
            }
        },
    )
    calculator: Final[ChatCostCalculator] = ProviderChatCostCalculator(GenericChatCostCalculator())
    request: Final = ChatCostRequest(
        model=model,
        provider_model="test-chat",
        custom_llm_provider=provider,
        usage=Usage(prompt_tokens=200, completion_tokens=30, prompt_tokens_details={"cached_tokens": 50}),
        service_tier=service_tier,
    )

    cost: Final = calculator.calculate(request)

    assert cost == pytest.approx(((150 * 0.001 + 50 * 0.0001) * multiplier, 30 * 0.004 * multiplier))
