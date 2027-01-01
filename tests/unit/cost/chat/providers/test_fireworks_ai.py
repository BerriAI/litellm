import math
import re
from collections.abc import Generator
from datetime import datetime, timezone
from typing import Final

import pytest

import litellm
from litellm.cost.shared.token_cost import (
    calculate_prompt_caching_savings,
    generic_cost_per_token,
    get_token_type_cost_breakdown,
)
from litellm.cost.chat.providers.fireworks_ai import cost_per_token
from litellm.cost.dispatch import cost_per_token as dispatch_cost_per_token
from litellm.cost.entry import response_cost_calculator
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import (
    CompletionTokensDetailsWrapper,
    ModelResponse,
    OffPeakPricing,
    PromptTokensDetailsWrapper,
    Usage,
)

MODEL = "accounts/fireworks/models/glm-5p2"
INPUT_COST = 1.4e-06
CACHE_READ_COST = litellm.get_model_info(model=MODEL, custom_llm_provider="fireworks_ai")["cache_read_input_token_cost"]
OUTPUT_COST = 4.4e-06


@pytest.fixture(autouse=True)
def restore_model_cost() -> Generator[None, None, None]:
    original: Final = litellm.model_cost
    litellm.get_model_info.cache_clear()
    yield
    litellm.model_cost = original
    litellm.get_model_info.cache_clear()


def _usage(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )


def test_warm_call_cheaper_than_cold_call():
    prompt_tokens = 7036
    completion_tokens = 8

    cold_prompt_cost, _ = cost_per_token(model=MODEL, usage=_usage(prompt_tokens, 16, completion_tokens))
    warm_prompt_cost, _ = cost_per_token(model=MODEL, usage=_usage(prompt_tokens, 7020, completion_tokens))

    assert warm_prompt_cost < cold_prompt_cost


PRIORITY_MODEL = "accounts/fireworks/models/priority-tier-test"


@pytest.mark.parametrize(
    ("service_tier", "input_cost", "cache_read_cost", "output_cost"),
    [
        (None, 1e-07, 1e-08, 4e-07),
        ("priority", 3e-07, 5e-08, 9e-07),
        ("Priority", 3e-07, 5e-08, 9e-07),
    ],
)
def test_a_priority_tier_call_is_billed_at_the_rows_priority_rates(
    service_tier: str | None, input_cost: float, cache_read_cost: float, output_cost: float
):
    """Regression: a Fireworks call served on the priority tier was billed at the standard rates."""
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test
        **litellm.model_cost,
        f"fireworks_ai/{PRIORITY_MODEL}": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 1e-07,
            "cache_read_input_token_cost": 1e-08,
            "output_cost_per_token": 4e-07,
            "input_cost_per_token_priority": 3e-07,
            "cache_read_input_token_cost_priority": 5e-08,
            "output_cost_per_token_priority": 9e-07,
        },
    }

    prompt_cost, completion_cost = dispatch_cost_per_token(
        model=PRIORITY_MODEL,
        custom_llm_provider="fireworks_ai",
        usage_object=_usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200),
        service_tier=service_tier,
    )

    assert math.isclose(prompt_cost, (700 * input_cost) + (300 * cache_read_cost), rel_tol=1e-10)
    assert math.isclose(completion_cost, 200 * output_cost, rel_tol=1e-10)


PRIORITY_TIER_ROW: Final = {
    "litellm_provider": "fireworks_ai",
    "mode": "chat",
    "input_cost_per_token": 1e-07,
    "output_cost_per_token": 4e-07,
    "input_cost_per_token_priority": 3e-07,
    "output_cost_per_token_priority": 9e-07,
}
STANDARD_COST: Final = (1000 * 1e-07) + (200 * 4e-07)
PRIORITY_COST: Final = (1000 * 3e-07) + (200 * 9e-07)


@pytest.mark.parametrize(
    ("call_type", "requested_tier", "served_tier", "expected_cost"),
    [
        ("aresponses", "priority", None, STANDARD_COST),
        ("responses", "priority", None, STANDARD_COST),
        ("aresponses", None, None, STANDARD_COST),
        ("aresponses", "priority", "priority", PRIORITY_COST),
        ("acompletion", "priority", None, PRIORITY_COST),
        ("acompletion", "priority", "priority", PRIORITY_COST),
        ("acompletion", None, None, STANDARD_COST),
    ],
)
def test_a_responses_call_that_only_requested_priority_is_billed_at_the_standard_rates(
    call_type: str, requested_tier: str | None, served_tier: str | None, expected_cost: float
):
    """Regression: Fireworks rates a Responses API call at the standard tier even when the request asks for
    priority, and its response names no tier, but the call was billed at the priority rates."""
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test
        **litellm.model_cost,
        f"fireworks_ai/{PRIORITY_MODEL}": PRIORITY_TIER_ROW,
    }
    response: Final = (
        ResponsesAPIResponse(
            id="resp_test",
            created_at=1700000000,
            output=[],
            model=PRIORITY_MODEL,
            service_tier=served_tier,
            usage=ResponseAPIUsage(input_tokens=1000, output_tokens=200, total_tokens=1200),
        )
        if call_type in ("responses", "aresponses")
        else ModelResponse(
            model=PRIORITY_MODEL,
            service_tier=served_tier,
            usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
        )
    )

    cost: Final = response_cost_calculator(
        response_object=response,
        model=f"fireworks_ai/{PRIORITY_MODEL}",
        custom_llm_provider="fireworks_ai",
        call_type=call_type,
        optional_params={} if requested_tier is None else {"service_tier": requested_tier},
    )

    assert math.isclose(cost, expected_cost, rel_tol=1e-10), f"{call_type} requested={requested_tier} served={served_tier}"


@pytest.mark.parametrize("hidden_provider", ["fireworks_ai", None])
def test_a_responses_call_priced_from_the_response_alone_is_billed_at_the_standard_rates(hidden_provider: str | None):
    """`completion_cost` given only the response and the request's priority tier finds Fireworks from the
    response, so it must not bill the requested tier either."""
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test
        **litellm.model_cost,
        f"fireworks_ai/{PRIORITY_MODEL}": PRIORITY_TIER_ROW,
    }
    response: Final = ResponsesAPIResponse(
        id="resp_test",
        created_at=1700000000,
        output=[],
        model=f"fireworks_ai/{PRIORITY_MODEL}",
        usage=ResponseAPIUsage(input_tokens=1000, output_tokens=200, total_tokens=1200),
    )
    response._hidden_params = {} if hidden_provider is None else {"custom_llm_provider": hidden_provider}

    cost: Final = litellm.completion_cost(completion_response=response, optional_params={"service_tier": "priority"})

    assert math.isclose(cost, STANDARD_COST, rel_tol=1e-10), f"hidden provider {hidden_provider}"


OFF_PEAK_MODEL = "accounts/fireworks/models/off-peak-test"
OFF_PEAK_WINDOW = "14:00-00:00"
INSIDE_WINDOW = datetime(2026, 9, 3, 17, 25, tzinfo=timezone.utc)
OUTSIDE_WINDOW = datetime(2026, 9, 3, 9, 0, tzinfo=timezone.utc)
STANDARD_INPUT_COST = 1.5e-07
STANDARD_OUTPUT_COST = 6e-07
STANDARD_CACHE_READ_COST = 1.5e-08


def _register_off_peak_model(
    off_peak_pricing: OffPeakPricing,
    cache_read_cost: float | None = STANDARD_CACHE_READ_COST,
    model: str = OFF_PEAK_MODEL,
) -> None:
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test
        **litellm.model_cost,
        f"fireworks_ai/{model}": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": STANDARD_INPUT_COST,
            "output_cost_per_token": STANDARD_OUTPUT_COST,
            "off_peak_pricing": off_peak_pricing,
            **({} if cache_read_cost is None else {"cache_read_input_token_cost": cache_read_cost}),
        },
    }


def test_off_peak_window_swaps_in_the_off_peak_rates():
    """
    Regression (LIT-6874): a deployment configured with off_peak_pricing kept billing the
    standard fireworks_ai rates inside its window, while the same block on a deepseek
    deployment billed the off-peak rates.
    """
    _register_off_peak_model(
        {
            "hours_utc": OFF_PEAK_WINDOW,
            "input_cost_per_token": 1e-08,
            "output_cost_per_token": 2e-08,
            "cache_read_input_token_cost": 1e-09,
        }
    )
    usage = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)

    prompt_cost, completion_cost = cost_per_token(model=OFF_PEAK_MODEL, usage=usage, current_time=INSIDE_WINDOW)

    assert math.isclose(prompt_cost, (700 * 1e-08) + (300 * 1e-09), rel_tol=1e-10)
    assert math.isclose(completion_cost, 200 * 2e-08, rel_tol=1e-10)

    peak_prompt_cost, peak_completion_cost = cost_per_token(
        model=OFF_PEAK_MODEL, usage=usage, current_time=OUTSIDE_WINDOW
    )

    assert math.isclose(peak_prompt_cost, (700 * STANDARD_INPUT_COST) + (300 * STANDARD_CACHE_READ_COST), rel_tol=1e-10)
    assert math.isclose(peak_completion_cost, 200 * STANDARD_OUTPUT_COST, rel_tol=1e-10)


def test_off_peak_rates_left_unset_keep_the_standard_rates():
    """A block that only overrides the input rate leaves output and cache reads on the standard rates."""
    _register_off_peak_model({"hours_utc": OFF_PEAK_WINDOW, "input_cost_per_token": 1e-08})
    usage = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)

    prompt_cost, completion_cost = cost_per_token(model=OFF_PEAK_MODEL, usage=usage, current_time=INSIDE_WINDOW)

    assert math.isclose(prompt_cost, (700 * 1e-08) + (300 * STANDARD_CACHE_READ_COST), rel_tol=1e-10)
    assert math.isclose(completion_cost, 200 * STANDARD_OUTPUT_COST, rel_tol=1e-10)


def test_off_peak_window_bills_cached_tokens_at_the_discounted_off_peak_input_rate_without_a_cache_read_rate():
    """Entries without a cache-read rate use Fireworks' documented 50% cached-token discount."""
    _register_off_peak_model(
        {"hours_utc": OFF_PEAK_WINDOW, "input_cost_per_token": 1e-08, "output_cost_per_token": 2e-08},
        cache_read_cost=None,
    )
    usage = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)

    prompt_cost, completion_cost = cost_per_token(model=OFF_PEAK_MODEL, usage=usage, current_time=INSIDE_WINDOW)

    assert math.isclose(prompt_cost, (700 * 1e-08) + (300 * 1e-08 * 0.5), rel_tol=1e-10)
    assert math.isclose(completion_cost, 200 * 2e-08, rel_tol=1e-10)

    peak_prompt_cost, _ = cost_per_token(model=OFF_PEAK_MODEL, usage=usage, current_time=OUTSIDE_WINDOW)

    assert math.isclose(
        peak_prompt_cost,
        (700 * STANDARD_INPUT_COST) + (300 * STANDARD_INPUT_COST * 0.5),
        rel_tol=1e-10,
    )

    no_input_rate_model = "accounts/fireworks/models/off-peak-no-input-rate-test"
    _register_off_peak_model(
        {"hours_utc": OFF_PEAK_WINDOW, "output_cost_per_token": 2e-08},
        cache_read_cost=None,
        model=no_input_rate_model,
    )

    standard_cache_prompt_cost, _ = cost_per_token(model=no_input_rate_model, usage=usage, current_time=INSIDE_WINDOW)

    assert math.isclose(
        standard_cache_prompt_cost,
        (700 * STANDARD_INPUT_COST) + (300 * STANDARD_INPUT_COST * 0.5),
        rel_tol=1e-10,
    )


def test_an_entry_without_a_cache_read_rate_bills_cached_tokens_at_the_documented_default_discount():
    """Fireworks documents a default 50% cached-token discount for serverless models:
    https://docs.fireworks.ai/guides/prompt-caching, accessed 2026-09-19."""
    model = "accounts/fireworks/models/default-cache-read-test"
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test
        **litellm.model_cost,
        f"fireworks_ai/{model}": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": INPUT_COST,
            "output_cost_per_token": OUTPUT_COST,
        },
    }
    usage = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)

    prompt_cost, completion_cost = cost_per_token(model=model, usage=usage)

    assert math.isclose(prompt_cost, (700 * INPUT_COST) + (300 * INPUT_COST * 0.5), rel_tol=1e-10)
    assert prompt_cost < 1000 * INPUT_COST
    assert math.isclose(completion_cost, 200 * OUTPUT_COST, rel_tol=1e-10)


def test_fireworks_cache_read_rates_match_breakdown_and_caching_savings():
    model = "accounts/fireworks/models/breakdown-cache-read-test"
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test, so replacing the map for this entry leaks nothing
        **litellm.model_cost,
        f"fireworks_ai/{model}": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": INPUT_COST,
            "output_cost_per_token": OUTPUT_COST,
        },
    }
    usage = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)

    breakdown = get_token_type_cost_breakdown(
        model=model,
        custom_llm_provider="fireworks_ai",
        usage=usage,
    )
    prompt_cost, _ = cost_per_token(model=model, usage=usage)
    savings = calculate_prompt_caching_savings(
        model_info=litellm.get_model_info(model=model, custom_llm_provider="fireworks_ai"),
        usage=usage,
        custom_llm_provider="fireworks_ai",
    )

    assert math.isclose(breakdown.cache_read_cost, 300 * INPUT_COST * 0.5, rel_tol=1e-10)
    assert math.isclose(breakdown.rates.cache_read_input_token_cost, INPUT_COST * 0.5, rel_tol=1e-10)
    assert math.isclose(
        (700 * breakdown.rates.input_cost_per_token) + breakdown.cache_read_cost, prompt_cost, rel_tol=1e-10
    )
    assert math.isclose(savings, 300 * INPUT_COST * 0.5, rel_tol=1e-10)


def test_generic_cost_per_token_applies_fireworks_cache_read_default_with_or_without_model_info():
    model = "accounts/fireworks/models/generic-cache-read-test"
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test
        **litellm.model_cost,
        f"fireworks_ai/{model}": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": INPUT_COST,
            "output_cost_per_token": OUTPUT_COST,
        },
    }
    usage = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)
    expected_prompt_cost = (700 * INPUT_COST) + (300 * INPUT_COST * 0.5)

    implicit_model_info_cost, _ = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="fireworks_ai",
    )
    explicit_model_info_cost, _ = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="fireworks_ai",
        model_info=litellm.get_model_info(model=model, custom_llm_provider="fireworks_ai"),
    )

    assert math.isclose(implicit_model_info_cost, expected_prompt_cost, rel_tol=1e-10)
    assert math.isclose(explicit_model_info_cost, expected_prompt_cost, rel_tol=1e-10)


def test_off_peak_defaults_to_the_current_time():
    """The proxy's cost dispatch passes no clock, so an all-day window has to apply on the
    default current time."""
    _register_off_peak_model(
        {"hours_utc": "00:00-00:00", "input_cost_per_token": 1e-08, "output_cost_per_token": 2e-08}
    )
    usage = _usage(prompt_tokens=1000, cached_tokens=0, completion_tokens=200)

    prompt_cost, completion_cost = cost_per_token(model=OFF_PEAK_MODEL, usage=usage)

    assert math.isclose(prompt_cost, 1000 * 1e-08, rel_tol=1e-10)
    assert math.isclose(completion_cost, 200 * 2e-08, rel_tol=1e-10)


COMPONENT_MODEL = "accounts/fireworks/models/cost-components-test"
COMPONENT_INPUT_COST = 1e-06
COMPONENT_OUTPUT_COST = 2e-06
COMPONENT_CACHE_READ_COST = 1e-07
COMPONENT_CACHE_CREATION_COST = 3e-06
COMPONENT_REASONING_COST = 4e-06
COMPONENT_AUDIO_IN_COST = 5e-06
COMPONENT_AUDIO_OUT_COST = 6e-06


def test_cache_write_reasoning_and_audio_tokens_are_billed_at_their_component_rates():
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test, so replacing the map for this entry leaks nothing
        **litellm.model_cost,
        f"fireworks_ai/{COMPONENT_MODEL}": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": COMPONENT_INPUT_COST,
            "output_cost_per_token": COMPONENT_OUTPUT_COST,
            "cache_read_input_token_cost": COMPONENT_CACHE_READ_COST,
            "cache_creation_input_token_cost": COMPONENT_CACHE_CREATION_COST,
            "output_cost_per_reasoning_token": COMPONENT_REASONING_COST,
            "input_cost_per_audio_token": COMPONENT_AUDIO_IN_COST,
            "output_cost_per_audio_token": COMPONENT_AUDIO_OUT_COST,
        },
    }
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=300,
            cache_creation_tokens=200,
            audio_tokens=100,
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(
            reasoning_tokens=200,
            audio_tokens=50,
        ),
    )

    prompt_cost, completion_cost = cost_per_token(model=COMPONENT_MODEL, usage=usage)

    expected_prompt_cost = (
        400 * COMPONENT_INPUT_COST
        + 300 * COMPONENT_CACHE_READ_COST
        + 200 * COMPONENT_CACHE_CREATION_COST
        + 100 * COMPONENT_AUDIO_IN_COST
    )
    expected_completion_cost = (
        250 * COMPONENT_OUTPUT_COST + 200 * COMPONENT_REASONING_COST + 50 * COMPONENT_AUDIO_OUT_COST
    )
    assert prompt_cost == pytest.approx(expected_prompt_cost)
    assert completion_cost == pytest.approx(expected_completion_cost)


def test_an_entry_without_an_input_rate_gets_no_cache_read_fallback():
    litellm.model_cost = {  # test-quality-ok: the restore_model_cost fixture returns litellm.model_cost to the original object after each test, so replacing the map for this entry leaks nothing
        **litellm.model_cost,  # pyright: ignore[reportUnknownMemberType]  # the SDK types model_cost as dict[Unknown, Unknown]
        "fireworks_ai/accounts/fireworks/models/no-input-rate-test": {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "output_cost_per_token": 2e-06,
        },
    }
    usage: Final = _usage(prompt_tokens=1000, cached_tokens=300, completion_tokens=200)

    prompt_cost, completion_cost = cost_per_token(model="accounts/fireworks/models/no-input-rate-test", usage=usage)

    assert prompt_cost == 0
    assert completion_cost == 200 * 2e-06


ROUTED_MODEL: Final = next(
    key
    for key, info in litellm.model_cost.items()
    if "/" not in key
    and info.get("litellm_provider") == "anthropic"
    and (info.get("input_cost_per_token") or 0) > 0
    and (info.get("output_cost_per_token") or 0) > 0
    and f"fireworks_ai/{key}" not in litellm.model_cost
)


@pytest.mark.parametrize("model", [ROUTED_MODEL, f"fireworks_ai/{ROUTED_MODEL}"])
def test_a_model_routed_to_another_provider_is_billed_at_that_models_own_rates(model: str):
    own_rates: Final = litellm.get_model_info(model=ROUTED_MODEL, custom_llm_provider="anthropic")
    usage: Final = _usage(prompt_tokens=23, cached_tokens=0, completion_tokens=41)

    prompt_cost, completion_cost = cost_per_token(model=model, usage=usage)

    assert prompt_cost == pytest.approx(23 * own_rates["input_cost_per_token"])
    assert completion_cost == pytest.approx(41 * own_rates["output_cost_per_token"])
    assert prompt_cost > 0 and completion_cost > 0


def test_an_unknown_fireworks_model_still_falls_back_to_the_parameter_size_bucket():
    prompt_cost, completion_cost = cost_per_token(
        model="accounts/fireworks/models/not-in-the-map-13b",
        usage=_usage(prompt_tokens=100, cached_tokens=0, completion_tokens=10),
    )
    bucket_prompt_cost, bucket_completion_cost = cost_per_token(
        model="fireworks-ai-4.1b-to-16b", usage=_usage(prompt_tokens=100, cached_tokens=0, completion_tokens=10)
    )

    assert (prompt_cost, completion_cost) == (bucket_prompt_cost, bucket_completion_cost)
    assert prompt_cost > 0


@pytest.mark.parametrize("size", ["0p6b", "1p5b", "3p8b"])
def test_an_unknown_fireworks_model_with_a_fractional_size_falls_back_to_its_own_size_bucket(size: str):
    usage: Final = _usage(prompt_tokens=100, cached_tokens=0, completion_tokens=10)

    fractional_cost: Final = cost_per_token(model=f"accounts/acme/models/not-in-the-map-{size}", usage=usage)
    whole_cost: Final = cost_per_token(model="accounts/acme/models/not-in-the-map-1b", usage=usage)

    assert fractional_cost == whole_cost
    assert fractional_cost[0] > 0


_TIERED_INPUT_PATTERN: Final = re.compile(r"^input_cost_per_token_above_(\d+)k_tokens$")


def _threshold_tokens(field: str) -> int:
    match: Final = _TIERED_INPUT_PATTERN.match(field)
    assert match is not None, field
    return int(match.group(1)) * 1000


def test_a_routed_xai_model_keeps_xais_inclusive_token_threshold():
    candidate: Final = next(
        (
            (key, field)
            for key, info in litellm.model_cost.items()
            if info.get("litellm_provider") == "xai" and f"fireworks_ai/{key}" not in litellm.model_cost
            for field in info
            if _TIERED_INPUT_PATTERN.match(field)
        ),
        None,
    )
    if candidate is None:
        pytest.skip("cost map has no xai entry with a tiered input rate")
    key, field = candidate
    usage: Final = _usage(prompt_tokens=_threshold_tokens(field), cached_tokens=0, completion_tokens=10)

    routed_prompt_cost, routed_completion_cost = cost_per_token(model=f"fireworks_ai/{key}", usage=usage)

    assert (routed_prompt_cost, routed_completion_cost) == generic_cost_per_token(
        model=key, usage=usage, custom_llm_provider="xai"
    )
