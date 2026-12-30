from types import SimpleNamespace
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.cost.shared.response_usage import ResponseTokenCounts, response_token_counts
from litellm.types.llms.openai import ResponseAPIUsage
from litellm.types.utils import ImageResponse, ModelResponse, PromptTokensDetailsWrapper, Usage


class _ProviderUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param(
            {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}},
            ResponseTokenCounts(100, 20, 0, 0),
            id="chat usage in a dict response",
        ),
        pytest.param(
            {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 60},
                }
            },
            ResponseTokenCounts(100, 20, 0, 60),
            id="cached tokens come from the prompt token details",
        ),
        pytest.param(
            {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {},
                    "cache_read_input_tokens": 7,
                }
            },
            ResponseTokenCounts(100, 20, 0, 7),
            id="empty prompt token details fall back to the top level cache read count",
        ),
        pytest.param(
            {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 30,
                    "cache_read_input_tokens": 40,
                }
            },
            ResponseTokenCounts(80, 5, 30, 40),
            id="anthropic usage folds cache tokens into the prompt count",
        ),
        pytest.param(
            {"usage": ResponseAPIUsage(input_tokens=11, output_tokens=4, total_tokens=15)},
            ResponseTokenCounts(11, 4, 0, 0),
            id="responses api usage is read as input and output tokens",
        ),
        pytest.param({"usage": None}, ResponseTokenCounts(0, 0, 0, 0), id="missing usage counts as zero"),
        pytest.param({}, ResponseTokenCounts(0, 0, 0, 0), id="response without a usage key counts as zero"),
        pytest.param(
            ModelResponse(usage=Usage(prompt_tokens=9, completion_tokens=3, total_tokens=12)),
            ResponseTokenCounts(9, 3, 0, 0),
            id="usage on a model response",
        ),
    ],
)
def test_response_token_counts_reads_each_usage_shape(response: object, expected: ResponseTokenCounts) -> None:
    counts: Final = response_token_counts(response)

    assert (counts.prompt_tokens, counts.completion_tokens) == (expected.prompt_tokens, expected.completion_tokens)
    assert (counts.cache_creation_input_tokens or 0, counts.cache_read_input_tokens or 0) == (
        expected.cache_creation_input_tokens,
        expected.cache_read_input_tokens,
    )


def test_response_token_counts_replaces_an_unknown_usage_model_with_litellm_usage() -> None:
    response: Final = SimpleNamespace(usage=_ProviderUsage(prompt_tokens=6, completion_tokens=2, total_tokens=8))

    counts: Final = response_token_counts(response)

    assert (counts.prompt_tokens, counts.completion_tokens) == (6, 2)
    assert isinstance(response.usage, Usage)


NOVA_PRO_PROFILE: Final = "us.amazon.nova-pro-v1:0"
LLAMA_70B_PROFILE: Final = "us.meta.llama3-1-70b-instruct-v1:0"
NOVA_LITE_PROFILE: Final = "us.amazon.nova-lite-v1:0"
PROMPT_TOKENS: Final = 1_000
CACHED_TOKENS: Final = 300
COMPLETION_TOKENS: Final = 200


def _bedrock_response(
    key: str, served_latency: str | None, served_tier: str | None, cached_tokens: int
) -> ModelResponse:
    response: Final = ModelResponse(
        model=key,
        usage=Usage(
            prompt_tokens=PROMPT_TOKENS,
            completion_tokens=COMPLETION_TOKENS,
            total_tokens=PROMPT_TOKENS + COMPLETION_TOKENS,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens) if cached_tokens else None,
        ),
        **({"service_tier": served_tier} if served_tier is not None else {}),
    )
    response.hidden_params = {
        "custom_llm_provider": "bedrock",
        **(
            {"provider_specific_fields": {"performance_config_latency": served_latency}}
            if served_latency is not None
            else {}
        ),
    }
    return response


def _row_cost(key: str, rate_suffix: str, cached_tokens: int) -> float:
    row: Final = litellm.model_cost[key]
    return (
        (PROMPT_TOKENS - cached_tokens) * row[f"input_cost_per_token{rate_suffix}"]
        + cached_tokens * row.get("cache_read_input_token_cost", 0.0)
        + COMPLETION_TOKENS * row[f"output_cost_per_token{rate_suffix}"]
    )


@pytest.mark.parametrize("call_type", ["completion", "pass_through_endpoint"])
@pytest.mark.parametrize(
    ("key", "served_latency", "served_tier", "requested_tier", "cached_tokens", "rate_suffix"),
    [
        pytest.param(NOVA_PRO_PROFILE, "optimized", None, None, 0, "_latency_optimized", id="nova-optimized"),
        pytest.param(LLAMA_70B_PROFILE, "optimized", None, None, 0, "_latency_optimized", id="llama-optimized"),
        pytest.param(NOVA_PRO_PROFILE, "OPTIMIZED", None, None, 0, "_latency_optimized", id="optimized-any-case"),
        pytest.param(NOVA_PRO_PROFILE, "optimized", "default", None, 0, "_latency_optimized", id="served-default"),
        pytest.param(
            NOVA_PRO_PROFILE, "optimized", None, None, CACHED_TOKENS, "_latency_optimized", id="cache-reads-standard"
        ),
        pytest.param(NOVA_PRO_PROFILE, "standard", None, None, 0, "", id="nova-standard"),
        pytest.param(NOVA_PRO_PROFILE, None, None, None, 0, "", id="latency-not-reported"),
        pytest.param(NOVA_PRO_PROFILE, "optimized", "priority", None, 0, "_priority", id="served-priority"),
        pytest.param(NOVA_PRO_PROFILE, "optimized", None, "flex", 0, "_flex", id="requested-flex"),
        pytest.param(NOVA_PRO_PROFILE, None, None, "latency_optimized", 0, "", id="requested-latency-not-served"),
        pytest.param(
            NOVA_PRO_PROFILE, "optimized", None, "latency_optimized", 0, "_latency_optimized", id="requested-and-served"
        ),
        pytest.param(NOVA_LITE_PROFILE, "optimized", None, None, 0, "", id="row-without-latency-prices"),
    ],
)
def test_completion_cost_bills_the_latency_bedrock_served(
    local_model_cost_map: None,
    call_type: str,
    key: str,
    served_latency: str | None,
    served_tier: str | None,
    requested_tier: str | None,
    cached_tokens: int,
    rate_suffix: str,
) -> None:
    cost: Final = litellm.completion_cost(
        completion_response=_bedrock_response(key, served_latency, served_tier, cached_tokens),
        model=f"bedrock/{key}",
        custom_llm_provider="bedrock",
        call_type=call_type,
        optional_params={} if requested_tier is None else {"service_tier": requested_tier},
    )

    assert cost == pytest.approx(_row_cost(key, rate_suffix, cached_tokens))


@pytest.mark.parametrize(
    "base_model", [NOVA_PRO_PROFILE, "amazon.nova-pro-v1:0", "meta.llama3-1-70b-instruct-v1:0"]
)
def test_an_application_inference_profile_bills_the_latency_price_of_its_base_model(
    local_model_cost_map: None, base_model: str
) -> None:
    profile: Final = "arn:aws:bedrock:us-east-2:000000000000:application-inference-profile/latency-probe"

    cost: Final = litellm.completion_cost(
        completion_response=_bedrock_response(profile, "optimized", None, 0),
        model=f"bedrock/{profile}",
        custom_llm_provider="bedrock",
        base_model=f"bedrock/{base_model}",
    )

    assert cost == pytest.approx(_row_cost(base_model, "_latency_optimized", 0))


@pytest.mark.parametrize(("service_tier", "rate_suffix"), [("default", ""), ("flex", "_flex")])
def test_completion_cost_keeps_an_explicit_service_tier_over_the_served_latency(
    local_model_cost_map: None, service_tier: str, rate_suffix: str
) -> None:
    cost: Final = litellm.completion_cost(
        completion_response=_bedrock_response(NOVA_PRO_PROFILE, "optimized", None, 0),
        model=f"bedrock/{NOVA_PRO_PROFILE}",
        custom_llm_provider="bedrock",
        service_tier=service_tier,
    )

    assert cost == pytest.approx(_row_cost(NOVA_PRO_PROFILE, rate_suffix, 0))


def _image_cost(requested_model: str, provider_model: dict[str, str]) -> float:
    return litellm.completion_cost(
        completion_response=ImageResponse(
            created=1788457009,
            data=[{"b64_json": "/9j/4AAQSkZJRg=="}],
            usage={
                "input_tokens": 9,
                "output_tokens": 196,
                "total_tokens": 205,
                "input_tokens_details": {"text_tokens": 9, "image_tokens": 0},
                "output_tokens_details": {"image_tokens": 196, "text_tokens": 0},
            },
            **provider_model,
        ),
        model=requested_model,
        custom_llm_provider="openai",
        call_type="image_generation",
    )


def test_image_cost_is_priced_by_the_requested_model_whatever_model_the_provider_reports() -> None:
    assert _image_cost("gpt-image-2", {"model": "gpt-image-1-mini"}) == _image_cost("gpt-image-2", {})


def test_image_model_with_no_price_row_is_not_priced_by_the_model_the_provider_reports() -> None:
    with pytest.raises(Exception, match="Model not found in cost map"):
        _image_cost("an-image-model-with-no-price-row", {"model": "gpt-image-1-mini"})
