import json
from importlib.resources import files
from typing import Final

import pytest

import litellm
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

CLAUDE_PLATFORM_PREFIX: Final = "bedrock/claude_platform/"
CLAUDE_PLATFORM_KEYS: Final = tuple(
    key
    for key in json.loads(files("litellm").joinpath("model_prices_and_context_window_backup.json").read_text())
    if key.startswith(CLAUDE_PLATFORM_PREFIX)
)


def test_claude_platform_rows_exist() -> None:
    assert CLAUDE_PLATFORM_KEYS


@pytest.mark.parametrize("inference_geo", ["global", "us"])
@pytest.mark.parametrize("key", CLAUDE_PLATFORM_KEYS)
def test_claude_platform_cost_matches_claude_api_cost(local_model_cost_map: None, key: str, inference_geo: str) -> None:
    usage: Final = Usage(
        prompt_tokens=1_000,
        completion_tokens=200,
        cache_read_input_tokens=300,
        cache_creation_input_tokens=250,
        inference_geo=inference_geo,
    )

    claude_platform_cost: Final = litellm.cost_per_token(
        model=key.removeprefix("bedrock/"), custom_llm_provider="bedrock", usage_object=usage
    )
    claude_api_cost: Final = litellm.cost_per_token(
        model=key.removeprefix(CLAUDE_PLATFORM_PREFIX), custom_llm_provider="anthropic", usage_object=usage
    )

    assert claude_platform_cost == pytest.approx(claude_api_cost)
    assert sum(claude_platform_cost) > 0


def test_an_unreadable_geo_multiplier_raises_as_on_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing catches the geo ``float()`` on Bedrock, so ``completion_cost`` moves on to its next candidate."""
    from litellm.cost.chat.providers.bedrock import cost_per_token

    row: Final = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 2.5e-05,
        "provider_specific_entry": {"us": "high"},
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, "anthropic.claude-probe-geo": row})

    with pytest.raises(ValueError, match="high"):
        cost_per_token(
            model="anthropic.claude-probe-geo",
            usage=Usage(prompt_tokens=1000, completion_tokens=1000, inference_geo="us"),
        )


AWS_TIER_PRICE_SOURCE: Final = (
    "AWS price list API, https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/index.json, "
    "published 2026-12-04T18:40:17Z"
)


@pytest.mark.parametrize(
    ("model", "service_tier", "input_rate", "output_rate"),
    [
        ("eu-west-2/deepseek.v3-v1:0", "flex", 4.49993e-07, 1.303427e-06),
        ("eu-west-2/deepseek.v3-v1:0", "priority", 1.574974e-06, 4.561993e-06),
        ("ap-northeast-1/qwen.qwen3-coder-480b-a35b-v1:0", "flex", 2.7e-07, 1.09e-06),
        ("ap-northeast-1/qwen.qwen3-coder-480b-a35b-v1:0", "priority", 9.45e-07, 3.815e-06),
        ("ap-northeast-1/qwen.qwen3-235b-a22b-2507-v1:0", "priority", 4.725e-07, 1.855e-06),
        ("amazon.nova-premier-v1:0", "flex", 1.25e-06, 6.25e-06),
        ("eu.amazon.nova-pro-v1:0", "priority", 1.8375e-06, 7.35e-06),
    ],
)
def test_a_bedrock_service_tier_request_is_billed_at_the_tier_rate_aws_publishes(
    local_model_cost_map: None, model: str, service_tier: str, input_rate: float, output_rate: float
) -> None:
    cost: Final = litellm.cost_per_token(
        model=model,
        custom_llm_provider="bedrock",
        usage_object=Usage(prompt_tokens=1_000, completion_tokens=200),
        service_tier=service_tier,
    )

    assert cost == pytest.approx((1_000 * input_rate, 200 * output_rate)), (
        f"{model} at service_tier={service_tier}, expected rates from the {AWS_TIER_PRICE_SOURCE}"
    )


@pytest.mark.parametrize("cached_tokens", [0, 300])
@pytest.mark.parametrize(
    ("key", "rate_suffix"),
    [
        pytest.param("us.amazon.nova-pro-v1:0", "_latency_optimized", id="nova-pro-profile"),
        pytest.param("us.meta.llama3-1-70b-instruct-v1:0", "_latency_optimized", id="llama-70b-profile"),
        pytest.param("amazon.nova-pro-v1:0", "_latency_optimized", id="nova-pro-base-model"),
        pytest.param("meta.llama3-1-70b-instruct-v1:0", "_latency_optimized", id="llama-70b-base-model"),
        pytest.param("us.amazon.nova-lite-v1:0", "", id="row-without-latency-prices"),
    ],
)
def test_both_bedrock_pricers_bill_the_latency_optimized_tier_at_the_row_rates(
    local_model_cost_map: None, key: str, rate_suffix: str, cached_tokens: int
) -> None:
    row: Final = litellm.model_cost[key]
    usage: Final = Usage(
        prompt_tokens=1_000,
        completion_tokens=200,
        total_tokens=1_200,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens) if cached_tokens else None,
    )
    expected: Final = (
        (1_000 - cached_tokens) * row[f"input_cost_per_token{rate_suffix}"]
        + cached_tokens * row.get("cache_read_input_token_cost", row[f"input_cost_per_token{rate_suffix}"]),
        200 * row[f"output_cost_per_token{rate_suffix}"],
    )

    rust_priced: Final = litellm.cost_per_token(
        model=key, custom_llm_provider="bedrock", usage_object=usage, service_tier="latency_optimized"
    )
    python_priced: Final = generic_cost_per_token(
        model=key, usage=usage, custom_llm_provider="bedrock", service_tier="latency_optimized"
    )

    assert rust_priced == pytest.approx(expected)
    assert python_priced == pytest.approx(expected)
