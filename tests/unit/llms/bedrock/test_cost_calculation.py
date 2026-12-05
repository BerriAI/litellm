import json
from importlib.resources import files
from typing import Final

import pytest

import litellm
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


AWS_TIER_PRICE_SOURCE: Final = (
    "AWS price list API, https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/index.json, "
    "published 2026-12-04T18:40:17Z"
)


@pytest.mark.parametrize(
    ("model", "service_tier", "input_rate", "output_rate"),
    [
        ("amazon.nova-premier-v1:0", "flex", 1.25e-06, 6.25e-06),
        ("eu.amazon.nova-pro-v1:0", "priority", 1.8375e-06, 7.35e-06),
        ("eu-south-1/minimax.minimax-m2.1", "priority", 6.3e-07, 2.52e-06),
        ("moonshot.kimi-k2-thinking", "flex", 3e-07, 1.25e-06),
        ("us-gov.openai.gpt-oss-120b-1:0", "priority", 3.15e-07, 1.26e-06),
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


@pytest.mark.parametrize(
    ("model", "service_tier", "input_rate", "cache_read_rate"),
    [
        ("amazon.nova-premier-v1:0", "flex", 1.25e-06, 3.125e-07),
        ("eu.amazon.nova-pro-v1:0", "priority", 1.8375e-06, 4.59375e-07),
    ],
)
def test_cached_tokens_on_a_bedrock_service_tier_request_are_billed_at_the_tier_cache_read_rate(
    local_model_cost_map: None, model: str, service_tier: str, input_rate: float, cache_read_rate: float
) -> None:
    prompt_cost, _ = litellm.cost_per_token(
        model=model,
        custom_llm_provider="bedrock",
        usage_object=Usage(
            prompt_tokens=1_000,
            completion_tokens=200,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
        ),
        service_tier=service_tier,
    )

    assert prompt_cost == pytest.approx(600 * input_rate + 400 * cache_read_rate), (
        f"{model} at service_tier={service_tier}, expected rates from the {AWS_TIER_PRICE_SOURCE}"
    )
