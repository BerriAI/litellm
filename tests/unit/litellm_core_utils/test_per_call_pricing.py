from datetime import datetime, timezone
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.llm_cost_calc.utils import generic_cost_per_token
from litellm.litellm_core_utils.per_call_pricing import per_call_model_info
from litellm.types.utils import Usage


def test_a_per_call_price_keeps_the_off_peak_rate_for_a_long_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "off-peak-band-per-call-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "input_cost_per_token": 0.01,
            "output_cost_per_token": 0.02,
            "litellm_provider": "openai",
            "mode": "chat",
            "off_peak_pricing": {
                "hours_utc": "00:00-00:00",
                "input_cost_per_token": 0.001,
                "input_cost_per_token_above_50_tokens": 0.003,
            },
        },
    )
    model_info: Final = per_call_model_info(model, "openai", {"output_cost_per_token": 0.05}, "chat")
    assert model_info is not None

    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
        custom_llm_provider="openai",
        model_info=model_info,
        current_time=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
    )

    assert prompt_cost + completion_cost == pytest.approx(100 * 0.003 + 10 * 0.05)
