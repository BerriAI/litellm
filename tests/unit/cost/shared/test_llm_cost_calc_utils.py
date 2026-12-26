import json
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final, cast

import pytest

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.shared.image_token_cost import calculate_image_response_cost_from_usage
from litellm.cost.shared.token_cost import (
    BilledTokenRates,
    calculate_cache_writing_cost,
    generic_cost_per_token,
    get_billed_token_rates,
    get_token_type_cost_breakdown,
    resolve_token_rates,
)
from litellm.cost.shared.uplifts import get_regional_uplift_multiplier
from litellm.cost.image.providers.gemini import (
    cost_calculator as gemini_image_generation_cost_calculator,
)
from litellm.llms.gemini.image_usage_transformation import transform_gemini_image_usage
from litellm.cost.image.providers.vertex_ai import (
    cost_calculator as vertex_image_generation_cost_calculator,
)
from litellm.types.llms.base import CachedTokensDetails
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CompletionTokensDetailsWrapper,
    DataResidency,
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
    ModelInfo,
    PromptTokensDetailsWrapper,
    Usage,
)


def _billed_rates(
    model_info: ModelInfo,
    usage: Usage,
    service_tier: str | None = None,
    current_time: datetime | None = None,
    *,
    threshold_is_inclusive: bool = False,
) -> BilledTokenRates:
    rates: Final = get_billed_token_rates(
        model="rate-fixture",
        custom_llm_provider="xai" if threshold_is_inclusive else "openai",
        usage=usage,
        service_tier=service_tier,
        current_time=current_time,
        model_info=model_info,
    )
    assert rates is not None
    return rates


def test_generic_cost_per_token_prices_a_row_holding_string_prices_and_values_json_cannot_hold() -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": "1e-6",
            "output_cost_per_token": " 0.000002 ",
            "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "db_model": object(),
            "cache_read_input_token_cost": "not-a-price",
        },
    )
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
    )

    assert generic_cost_per_token("row-fixture", usage, "openai", model_info=model_info) == (
        pytest.approx(1000 * 1e-6),
        pytest.approx(100 * 2e-6),
    )


def test_generic_cost_per_token_prices_a_read_only_row() -> None:
    from types import MappingProxyType

    model_info: Final = cast(ModelInfo, MappingProxyType({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}))
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)

    assert generic_cost_per_token("row-fixture", usage, "openai", model_info=model_info) == (
        pytest.approx(1000 * 1e-6),
        pytest.approx(100 * 2e-6),
    )


@pytest.mark.parametrize(
    ("custom_llm_provider", "expected_input_rate", "expected_cache_read_rate"),
    (
        pytest.param("openai", 1e-6, 1e-6, id="the-rows-own-provider"),
        pytest.param("xai", 3e-6, 3e-6, id="xai-bills-the-band-from-its-floor"),
        pytest.param("fireworks_ai", 1e-6, 5e-7, id="fireworks-reads-an-unpriced-cache-at-half-input"),
    ),
)
def test_generic_cost_per_token_reads_provider_rules_from_the_calls_provider_not_the_rows(
    custom_llm_provider: str, expected_input_rate: float, expected_cache_read_rate: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "litellm_provider": "openai",
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_200k_tokens": 3e-6,
            "output_cost_per_token": 2e-6,
        },
    )
    usage: Final = Usage(
        prompt_tokens=200_000,
        completion_tokens=0,
        total_tokens=200_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=50_000),
    )

    prompt_cost, _ = generic_cost_per_token("row-fixture", usage, custom_llm_provider, model_info=model_info)

    assert prompt_cost == pytest.approx(150_000 * expected_input_rate + 50_000 * expected_cache_read_rate)


@pytest.mark.parametrize(
    ("current_time", "expected_input_rate"),
    (
        pytest.param(datetime(2026, 8, 28, 16, 30), 5e-7, id="naive-friday-inside-the-window"),
        pytest.param(datetime(2026, 8, 29, 16, 30), 1e-6, id="naive-saturday"),
        pytest.param(
            datetime(2026, 8, 29, 0, 30, tzinfo=timezone(timedelta(hours=8))), 5e-7, id="aware-time-is-converted-to-utc"
        ),
    ),
)
def test_generic_cost_per_token_reads_the_billing_time_in_utc(
    current_time: datetime, expected_input_rate: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "off_peak_pricing": {
                "windows": [{"hours_utc": "16:00-17:00", "weekdays": [5]}],
                "input_cost_per_token": 5e-7,
            },
        },
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000)

    prompt_cost, _ = generic_cost_per_token(
        "row-fixture", usage, "openai", model_info=model_info, current_time=current_time
    )

    assert prompt_cost == pytest.approx(1000 * expected_input_rate)


_TWO_TIERS: Final = (
    {"range": [0, 128000], "input_cost_per_token": 4e-7, "output_cost_per_token": 1.6e-6},
    {"range": [128000, 1000000], "input_cost_per_token": 1.2e-6, "output_cost_per_token": 4.8e-6},
)


def test_a_tier_only_row_bills_an_empty_prompt_nothing() -> None:
    model_info: Final = cast(ModelInfo, {"tiered_pricing": list(_TWO_TIERS)})
    usage: Final = Usage(prompt_tokens=0, completion_tokens=100, total_tokens=100)

    assert generic_cost_per_token("tier-fixture", usage, "openai", model_info=model_info) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("prompt_tokens", "expected_input_rate"),
    (
        pytest.param(128_000, 4e-7, id="the-last-token-of-the-first-tier"),
        pytest.param(128_001, 1.2e-6, id="the-first-token-of-a-tier-that-starts-one-past-the-last"),
        pytest.param(500_000, 1.2e-6, id="inside-the-second-tier"),
    ),
)
def test_a_tier_that_starts_one_token_past_the_previous_end_bills_from_that_token(
    prompt_tokens: int, expected_input_rate: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "tiered_pricing": [
                {"range": [0, 128000], "input_cost_per_token": 4e-7, "output_cost_per_token": 1.6e-6},
                {"range": [128001, 1000000], "input_cost_per_token": 1.2e-6, "output_cost_per_token": 4.8e-6},
            ]
        },
    )
    usage: Final = Usage(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens)

    assert _billed_rates(model_info, usage).input_cost_per_token == expected_input_rate


def test_a_tiered_row_in_an_off_peak_window_borrows_the_tiers_standard_rates() -> None:
    """Main resolves a tier's missing cache rates and reasoning rate from the tier before the
    off-peak swap, so only the rates off_peak_pricing spells out change inside the window."""
    model_info: Final = cast(
        ModelInfo,
        {
            "tiered_pricing": list(_TWO_TIERS),
            "off_peak_pricing": {
                "hours_utc": "00:00-00:00",
                "input_cost_per_token": 1e-7,
                "output_cost_per_token": 2e-7,
            },
        },
    )
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=40),
    )

    rates: Final = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 12, tzinfo=timezone.utc))

    assert (rates.input_cost_per_token, rates.output_cost_per_token) == (1e-7, 2e-7)
    assert rates.cache_read_input_token_cost == 4e-7
    assert rates.cache_creation_input_token_cost == 4e-7
    assert rates.cache_creation_input_token_cost_by_ttl["1hr"] == pytest.approx(1.6 * 4e-7)
    assert rates.output_cost_per_reasoning_token == 1.6e-6


def test_a_tiered_fireworks_row_reads_an_unpriced_cache_at_the_tiers_input_rate() -> None:
    rates: Final = get_billed_token_rates(
        model="tier-fixture",
        custom_llm_provider="fireworks_ai",
        usage=Usage(prompt_tokens=1000, completion_tokens=1, total_tokens=1001),
        model_info=cast(ModelInfo, {"input_cost_per_token": 9e-7, "tiered_pricing": list(_TWO_TIERS)}),
    )

    assert rates is not None
    assert rates.cache_read_input_token_cost == 4e-7


@pytest.mark.parametrize(
    ("off_peak_pricing", "current_time", "expected_input_rate"),
    (
        pytest.param(
            {"hours_utc": ["bad", "13:00-16:00"]},
            datetime(2026, 1, 1, 14, tzinfo=timezone.utc),
            5e-7,
            id="a-malformed-window-leaves-the-valid-one-open",
        ),
        pytest.param(
            {"hours_utc": ["25:00-26:00", "13:00-16:00"]},
            datetime(2026, 1, 1, 9, tzinfo=timezone.utc),
            1e-6,
            id="a-malformed-window-opens-nothing-itself",
        ),
        pytest.param(
            {"windows": [{"hours_utc": 1630}, {"hours_utc": "00:00-00:00", "weekdays": [6]}]},
            datetime(2026, 8, 29, 12, tzinfo=timezone.utc),
            5e-7,
            id="a-rule-with-malformed-hours-leaves-the-other-rules",
        ),
        pytest.param(
            {"windows": ["00:00-00:00", {"hours_utc": "00:00-00:00", "weekdays": ["Sat", "sunday"]}]},
            datetime(2026, 8, 29, 12, tzinfo=timezone.utc),
            5e-7,
            id="a-rule-that-is-not-a-mapping-leaves-the-other-rules",
        ),
        pytest.param(
            {"windows": [{"hours_utc": "00:00-00:00", "weekdays": [0, 8, "noday", True, 6]}]},
            datetime(2026, 8, 29, 12, tzinfo=timezone.utc),
            5e-7,
            id="malformed-weekdays-are-dropped-and-the-valid-one-counts",
        ),
        pytest.param(
            {"windows": [{"hours_utc": "00:00-00:00", "weekdays": [0, 8, "noday", True]}]},
            datetime(2026, 8, 29, 12, tzinfo=timezone.utc),
            1e-6,
            id="a-rule-with-only-malformed-weekdays-never-opens",
        ),
        pytest.param(
            {"windows": [{"hours_utc": "00:00-00:00", "weekdays": "sat"}]},
            datetime(2026, 8, 29, 12, tzinfo=timezone.utc),
            1e-6,
            id="weekdays-that-are-not-a-list-never-open",
        ),
        pytest.param(
            {"windows": [{"weekdays": [6]}]},
            datetime(2026, 8, 29, 12, tzinfo=timezone.utc),
            1e-6,
            id="a-rule-without-hours-never-opens",
        ),
    ),
)
def test_off_peak_reads_every_well_formed_window_and_skips_the_rest(
    off_peak_pricing: Mapping[str, object], current_time: datetime, expected_input_rate: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "off_peak_pricing": {**off_peak_pricing, "input_cost_per_token": 5e-7},
        },
    )
    usage: Final = Usage(prompt_tokens=100, completion_tokens=1, total_tokens=101)

    assert _billed_rates(model_info, usage, current_time=current_time).input_cost_per_token == expected_input_rate


def test_realtime_cached_modality_breakdown_matches_prompt_cost(_local_model_cost_map):
    model: Final = "gpt-realtime-2.1-mini"
    rates: Final = litellm.model_cost[model]
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=400,
            audio_tokens=400,
            image_tokens=200,
            cached_tokens=300,
            cached_tokens_details=CachedTokensDetails(text_tokens=100, audio_tokens=150, image_tokens=50),
        ),
    )

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    breakdown: Final = get_token_type_cost_breakdown(model=model, custom_llm_provider="openai", usage=usage)
    cached_cost: Final = (
        100 * rates["cache_read_input_token_cost"]
        + 150 * rates["cache_read_input_audio_token_cost"]
        + 50 * rates["cache_read_input_image_token_cost"]
    )
    uncached_cost: Final = (
        300 * rates["input_cost_per_token"]
        + 250 * rates["input_cost_per_audio_token"]
        + 150 * rates["input_cost_per_image_token"]
    )

    assert breakdown.cache_read_cost == pytest.approx(cached_cost)
    assert prompt_cost == pytest.approx(uncached_cost + cached_cost)


def test_image_model_bills_cached_image_tokens_at_its_cached_image_rate(_local_model_cost_map):
    model: Final = "gpt-image-2"
    rates: Final = litellm.model_cost[model]
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=200,
            image_tokens=800,
            cached_tokens=600,
            cached_tokens_details=CachedTokensDetails(text_tokens=100, image_tokens=500),
        ),
    )

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    cached_cost: Final = 100 * rates["cache_read_input_token_cost"] + 500 * rates["cache_read_input_image_token_cost"]
    uncached_cost: Final = 100 * rates["input_cost_per_token"] + 300 * rates["input_cost_per_image_token"]

    assert rates["cache_read_input_image_token_cost"] != rates["cache_read_input_token_cost"]
    assert prompt_cost == pytest.approx(uncached_cost + cached_cost)


@pytest.fixture
def _local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


@pytest.mark.parametrize("prompt_tokens", [100, 200000, 200001])
@pytest.mark.parametrize("read_rate", [None, 0.0, 0.25e-6])
@pytest.mark.parametrize("service_tier", [None, "priority"])
def test_missing_cache_read_rate_resolves_to_input_rate(prompt_tokens, read_rate, service_tier):
    info = {
        "input_cost_per_token": 3e-6,
        "input_cost_per_token_priority": 4e-6,
        "input_cost_per_token_above_200k_tokens": 6e-6,
        "input_cost_per_token_above_200k_tokens_priority": 8e-6,
        "output_cost_per_token": 1e-6,
        "cache_read_input_token_cost": read_rate,
    }
    usage = Usage(prompt_tokens=prompt_tokens, prompt_tokens_details={"cached_tokens": 100})
    billed = _billed_rates(info, usage, service_tier=service_tier)
    prompt_cost, _ = generic_cost_per_token(
        "policy-fixture", usage, "openai", service_tier=service_tier, model_info=info
    )
    assert billed.cache_read_input_token_cost == pytest.approx(
        read_rate if read_rate is not None else billed.input_cost_per_token
    )
    assert prompt_cost == pytest.approx(
        (prompt_tokens - 100) * billed.input_cost_per_token + 100 * billed.cache_read_input_token_cost
    )


def test_generic_cost_per_token_bills_cache_reads_at_input_rate_when_no_cache_read_rate() -> None:
    model_info: ModelInfo = {
        "key": "bare-model",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 2.4e-7,
        "output_cost_per_token": 9.7e-7,
        "litellm_provider": "bedrock",
        "mode": "chat",
        "supported_openai_params": None,
    }
    usage = Usage(
        prompt_tokens=12928,
        completion_tokens=380,
        total_tokens=13308,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=12288),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model="bare-model",
        usage=usage,
        custom_llm_provider="bedrock",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(12928 * 2.4e-7)
    assert completion_cost == pytest.approx(380 * 9.7e-7)


@pytest.mark.parametrize(
    ("model_info", "expected_prompt_cost"),
    [
        ({"input_cost_per_token": 1e-7, "input_cost_per_character": 2.5e-8, "output_cost_per_token": 0.0}, 35 * 2.5e-8),
        ({"input_cost_per_token": 1.5e-7, "output_cost_per_token": 0.0}, 11 * 1.5e-7),
    ],
    ids=["character_priced_model_bills_characters_instead_of_tokens", "token_priced_model_ignores_the_character_count"],
)
def test_generic_cost_per_token_bills_a_character_counted_prompt_under_one_unit(
    model_info: ModelInfo, expected_prompt_cost: float
) -> None:
    usage = Usage(
        prompt_tokens=11,
        completion_tokens=0,
        total_tokens=11,
        prompt_tokens_details=PromptTokensDetailsWrapper(character_count=35),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model="embedding-fixture", usage=usage, custom_llm_provider="vertex_ai", model_info=model_info
    )

    assert (prompt_cost, completion_cost) == (pytest.approx(expected_prompt_cost), 0.0)


@pytest.mark.parametrize(
    ("custom_llm_provider", "model_info", "current_time", "expected_cache_read_rate"),
    (
        pytest.param("openai", {"input_cost_per_token": 2e-6}, None, 2e-6, id="other-providers-read-at-the-input-rate"),
        pytest.param(None, {"input_cost_per_token": 2e-6}, None, 2e-6, id="no-provider-reads-at-the-input-rate"),
        pytest.param("fireworks_ai", {"input_cost_per_token": 2e-6}, None, 1e-6, id="fireworks-reads-at-half-input"),
        pytest.param(
            "fireworks_ai",
            {"input_cost_per_token": 2e-6, "cache_read_input_token_cost": 3e-7},
            None,
            3e-7,
            id="fireworks-keeps-its-own-cache-read-price",
        ),
        pytest.param(
            "fireworks_ai",
            {
                "input_cost_per_token": "2e-6",
                "off_peak_pricing": {"hours_utc": "14:00-00:00", "input_cost_per_token": "1e-6"},
            },
            datetime(2026, 1, 1, 18, tzinfo=timezone.utc),
            5e-7,
            id="fireworks-reads-at-half-the-off-peak-input-from-string-rates",
        ),
        pytest.param(
            "fireworks_ai",
            {
                "input_cost_per_token": 2e-6,
                "off_peak_pricing": {"hours_utc": "14:00-00:00", "output_cost_per_token": 3e-6},
            },
            datetime(2026, 1, 1, 18, tzinfo=timezone.utc),
            1e-6,
            id="fireworks-off-peak-without-an-input-price-reads-at-half-the-standard-input",
        ),
    ),
)
def test_only_fireworks_reads_an_unpriced_cache_at_half_the_input_rate(
    custom_llm_provider: str | None,
    model_info: ModelInfo,
    current_time: datetime | None,
    expected_cache_read_rate: float,
) -> None:
    rates = get_billed_token_rates(
        model="cache-read-fixture",
        custom_llm_provider=custom_llm_provider,
        usage=Usage(prompt_tokens=100, completion_tokens=1, total_tokens=101),
        current_time=current_time,
        model_info=model_info,
    )

    assert rates is not None
    assert rates.cache_read_input_token_cost == pytest.approx(expected_cache_read_rate)


def test_generic_cost_per_token_prefers_audio_per_second_rate() -> None:
    model_info: ModelInfo = {
        "key": "gemini-embedding-2",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 2e-7,
        "input_cost_per_audio_token": 6.5e-6,
        "input_cost_per_audio_per_second": 0.00016,
        "output_cost_per_token": 0.0,
        "litellm_provider": "vertex_ai",
        "mode": "embedding",
        "supported_openai_params": None,
    }
    usage = Usage(
        prompt_tokens=64,
        completion_tokens=0,
        total_tokens=64,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=64,
            audio_length_seconds=2,
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="gemini-embedding-2",
        usage=usage,
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(2 * 0.00016)


def test_generic_cost_per_token_prefers_image_per_image_rate() -> None:
    model_info: ModelInfo = {
        "key": "gemini-embedding-2",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 2e-7,
        "input_cost_per_image_token": 4.5e-7,
        "input_cost_per_image": 0.00012,
        "output_cost_per_token": 0.0,
        "litellm_provider": "vertex_ai",
        "mode": "embedding",
        "supported_openai_params": None,
    }
    usage = Usage(
        prompt_tokens=258,
        completion_tokens=0,
        total_tokens=258,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            image_tokens=258,
            image_count=1,
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="gemini-embedding-2",
        usage=usage,
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(0.00012)


def test_generic_cost_per_token_prefers_video_per_second_rate() -> None:
    model_info: ModelInfo = {
        "key": "gemini-embedding-2",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 2e-7,
        "input_cost_per_video_token": 1.2e-5,
        "input_cost_per_video_per_second": 0.00079,
        "output_cost_per_token": 0.0,
        "litellm_provider": "vertex_ai",
        "mode": "embedding",
        "supported_openai_params": None,
    }
    usage = Usage(
        prompt_tokens=516,
        completion_tokens=0,
        total_tokens=516,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            video_tokens=516,
            video_length_seconds=2,
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="gemini-embedding-2",
        usage=usage,
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(2 * 0.00079)


def test_missing_cache_read_uses_off_peak_input_rate():
    from datetime import datetime, timezone

    info = {
        "input_cost_per_token": 3e-6,
        "off_peak_pricing": {"hours_utc": "00:00-23:59", "input_cost_per_token": 5e-6},
    }
    when = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    billed = _billed_rates(info, Usage(prompt_tokens=100), current_time=when)
    assert billed.input_cost_per_token == billed.cache_read_input_token_cost == 5e-6


def test_reasoning_tokens_no_price_set(_local_model_cost_map):
    # Use o1 - o1-mini was deprecated/renamed; o1 has same reasoning-token semantics
    # (no separate output_cost_per_reasoning_token, so all completion tokens use output_cost_per_token)
    model = "o1"
    model_cost_map = litellm.model_cost[model]
    usage = Usage(
        completion_tokens=1578,
        prompt_tokens=17,
        total_tokens=1595,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=952,
            rejected_prediction_tokens=None,
            text_tokens=626,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=17, image_tokens=None
        ),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="openai",
    )
    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token"] * usage.prompt_tokens,
        10,
    )
    expected_completion_cost = model_cost_map["output_cost_per_token"] * usage.completion_tokens
    assert round(completion_cost, 10) == round(
        expected_completion_cost,
        10,
    )


def test_reasoning_tokens_gemini(_local_model_cost_map):
    model = "gemini-2.5-flash"
    custom_llm_provider = "gemini"

    usage = Usage(
        completion_tokens=1578,
        prompt_tokens=17,
        total_tokens=1595,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=952,
            rejected_prediction_tokens=None,
            text_tokens=626,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=17, image_tokens=None
        ),
    )
    model_cost_map = litellm.model_cost[model]
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )

    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token"] * usage.prompt_tokens,
        10,
    )
    assert round(completion_cost, 10) == round(
        (model_cost_map["output_cost_per_token"] * usage.completion_tokens_details.text_tokens)
        + (model_cost_map["output_cost_per_reasoning_token"] * usage.completion_tokens_details.reasoning_tokens),
        10,
    )


def test_image_tokens_with_custom_pricing():
    """Test that image_tokens in completion are properly costed with output_cost_per_image_token."""
    from unittest.mock import patch

    # Mock model info with image token pricing
    mock_model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "output_cost_per_image_token": 5e-6,  # Custom pricing for image tokens in output
    }

    usage = Usage(
        completion_tokens=1720,  # text_tokens (600) + image_tokens (1120)
        prompt_tokens=14,
        total_tokens=1734,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=600,
            image_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=14, image_tokens=None
        ),
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="gemini"
        )

    # Expected costs:
    # Prompt: 14 * 1e-6
    # Completion: (600 * 2e-6) + (1120 * 5e-6)
    expected_prompt_cost = 14 * 1e-6
    expected_completion_cost = (600 * 2e-6) + (1120 * 5e-6)

    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_image_tokens_fallback_to_base_cost():
    """Test that image_tokens fall back to base cost when output_cost_per_image_token is not set."""
    from unittest.mock import patch

    # Mock model info without image token pricing
    mock_model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        # No output_cost_per_image_token defined
    }

    usage = Usage(
        completion_tokens=1720,
        prompt_tokens=14,
        total_tokens=1734,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=600,
            image_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=14, image_tokens=None
        ),
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="gemini"
        )

    # Expected costs:
    # Prompt: 14 * 1e-6
    # Completion: (600 * 2e-6) + (1120 * 2e-6)  # image_tokens use base cost
    expected_prompt_cost = 14 * 1e-6
    expected_completion_cost = (600 * 2e-6) + (1120 * 2e-6)

    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_video_input_tokens_gemini_omni_flash_preview(_local_model_cost_map):
    """Video input tokens are billed at the standard input rate instead of being dropped."""
    model = "gemini-omni-flash-preview"

    usage = Usage(
        completion_tokens=10,
        prompt_tokens=10050,
        total_tokens=10060,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=10),
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=50, video_tokens=10000),
    )
    model_cost_map = litellm.model_cost[f"gemini/{model}"]

    prompt_cost, _ = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="gemini",
    )

    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token"] * usage.prompt_tokens,
        10,
    )


def test_video_tokens_fallback_to_base_cost():
    """Video output tokens fall back to the base output rate when output_cost_per_video_token is not set."""
    from unittest.mock import patch

    mock_model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
    }

    usage = Usage(
        completion_tokens=1720,
        prompt_tokens=14,
        total_tokens=1734,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            text_tokens=600,
            video_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=14),
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="gemini"
        )

    assert round(prompt_cost, 12) == round(14 * 1e-6, 12)
    assert round(completion_cost, 12) == round((600 + 1120) * 2e-6, 12)


def test_prompt_audio_and_video_tokens_without_modality_rates_bill_at_tiered_input_rate():
    """Prompt audio/video tokens with no modality rate are prompt tokens, so a >200k prompt bills them above-200k."""
    from unittest.mock import patch

    mock_model_info = {
        "input_cost_per_token": 2e-6,
        "input_cost_per_token_above_200k_tokens": 4e-6,
        "output_cost_per_token": 1.2e-5,
        "output_cost_per_token_above_200k_tokens": 1.8e-5,
    }

    usage = Usage(
        prompt_tokens=816032,
        completion_tokens=4559,
        total_tokens=820591,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=9033, audio_tokens=14999, video_tokens=792000),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=4559),
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="vertex_ai"
        )

    assert round(prompt_cost, 9) == round(816032 * 4e-6, 9)
    assert round(completion_cost, 9) == round(4559 * 1.8e-5, 9)


def test_prompt_modality_rates_still_win_over_tiered_input_rate():
    """An explicit input_cost_per_audio_token / input_cost_per_video_token beats the fallback, even above 200k."""
    from unittest.mock import patch

    mock_model_info = {
        "input_cost_per_token": 2e-6,
        "input_cost_per_token_above_200k_tokens": 4e-6,
        "input_cost_per_audio_token": 3e-6,
        "input_cost_per_video_token": 1e-6,
        "output_cost_per_token": 1.2e-5,
    }

    usage = Usage(
        prompt_tokens=300000,
        completion_tokens=10,
        total_tokens=300010,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=100000, audio_tokens=100000, video_tokens=100000),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=10),
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, _ = generic_cost_per_token(model="test-model", usage=usage, custom_llm_provider="vertex_ai")

    assert round(prompt_cost, 9) == round(100000 * 4e-6 + 100000 * 3e-6 + 100000 * 1e-6, 9)


def test_generic_cost_per_token_above_200k_tokens(_local_model_cost_map):
    # gemini-2.5-pro-exp-03-25 was removed; gemini-2.5-pro has same above-200k pricing
    model = "gemini-2.5-pro"
    custom_llm_provider = "vertex_ai"

    model_cost_map = litellm.model_cost[model]
    prompt_tokens = 220 * 1e6
    completion_tokens = 150
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )
    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token_above_200k_tokens"] * usage.prompt_tokens,
        10,
    )
    assert round(completion_cost, 10) == round(
        model_cost_map["output_cost_per_token_above_200k_tokens"] * usage.completion_tokens,
        10,
    )


def test_get_token_base_cost_picks_highest_crossed_tier():
    """Regression test for #30345.

    With graduated tiers at 90k and 128k whose keys have different digit lengths, a request
    crossing both must be billed at the highest tier it crosses (128k), not the lower one that
    happens to sort first lexicographically.
    """
    model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_above_90k_tokens": 5e-6,
        "input_cost_per_token_above_128k_tokens": 9e-6,
    }
    usage = Usage(prompt_tokens=150_000, completion_tokens=10, total_tokens=150_010)

    prompt_base_cost = _billed_rates(model_info, usage).input_cost_per_token

    assert prompt_base_cost == 9e-6


def test_resolve_token_rates_prices_prompt_past_threshold_at_the_above_rates():
    """Rates resolved from the token counts alone must follow the same threshold rules the
    billed cost does: base rates below the threshold, the *_above_Nk_tokens rates past it,
    and the reasoning rate falling back to the billed output rate when none is declared."""
    model_info = {
        "input_cost_per_token": 5e-06,
        "input_cost_per_token_above_272k_tokens": 1e-05,
        "output_cost_per_token": 3e-05,
        "output_cost_per_token_above_272k_tokens": 4.5e-05,
    }

    below = resolve_token_rates(
        model_info=model_info,
        usage=Usage(prompt_tokens=272_000, completion_tokens=10, total_tokens=272_010),
        custom_llm_provider="openai",
    )
    above = resolve_token_rates(
        model_info=model_info,
        usage=Usage(prompt_tokens=272_001, completion_tokens=10, total_tokens=272_011),
        custom_llm_provider="openai",
    )
    inclusive = resolve_token_rates(
        model_info=model_info,
        usage=Usage(prompt_tokens=272_000, completion_tokens=10, total_tokens=272_010),
        custom_llm_provider="xai",
    )

    assert (below.input_rate, below.output_rate, below.billed_reasoning_rate) == (5e-06, 3e-05, 3e-05)
    assert (above.input_rate, above.output_rate, above.billed_reasoning_rate) == (1e-05, 4.5e-05, 4.5e-05)
    assert (inclusive.input_rate, inclusive.output_rate) == (1e-05, 4.5e-05)


def test_resolve_token_rates_covers_the_service_tier_and_the_regional_uplift():
    """The bill reads the service tier off the request, so a request that asks for one is priced
    at that tier's own rates: priority above the standard ones and flex below them. Falling back
    to the dearer standard rates for flex reserves above anything the request can bill. A regional
    host multiplies whatever that leaves by the model's uplift, the same way the billed cost does."""
    model_info = {
        "input_cost_per_token": 5e-06,
        "input_cost_per_token_priority": 1.25e-05,
        "output_cost_per_token": 3e-05,
        "output_cost_per_token_priority": 7.5e-05,
        "input_cost_per_token_flex": 2.5e-06,
        "output_cost_per_token_flex": 1.5e-05,
        "regional_processing_uplift_multiplier_eu": 1.1,
    }
    usage = Usage(prompt_tokens=10_000, completion_tokens=100, total_tokens=10_100)

    standard = resolve_token_rates(model_info=model_info, usage=usage, custom_llm_provider="openai")
    priority = resolve_token_rates(
        model_info=model_info, usage=usage, custom_llm_provider="openai", service_tier="priority"
    )
    flex = resolve_token_rates(model_info=model_info, usage=usage, custom_llm_provider="openai", service_tier="flex")
    regional = resolve_token_rates(
        model_info=model_info, usage=usage, custom_llm_provider="openai", data_residency="eu"
    )

    assert (standard.input_rate, standard.output_rate) == (5e-06, 3e-05)
    assert (priority.input_rate, priority.output_rate) == (1.25e-05, 7.5e-05)
    assert (flex.input_rate, flex.output_rate) == (2.5e-06, 1.5e-05)
    assert regional.input_rate == pytest.approx(5e-06 * 1.1)
    assert regional.output_rate == pytest.approx(3e-05 * 1.1)


def test_resolve_token_rates_reserves_what_a_fedramp_request_bills():
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 3e-05,
        "fedramp_uplift_multiplier": 1.1,
    }
    usage: Final = Usage(prompt_tokens=10_000, completion_tokens=100, total_tokens=10_100)

    rates: Final = resolve_token_rates(
        model_info=model_info, usage=usage, custom_llm_provider="openai", data_residency="fedramp"
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model="fedramp-fixture",
        usage=usage,
        custom_llm_provider="openai",
        data_residency="fedramp",
        model_info=model_info,
    )

    assert rates.input_rate * usage.prompt_tokens == pytest.approx(prompt_cost)
    assert rates.output_rate * usage.completion_tokens == pytest.approx(completion_cost)
    assert rates.input_rate > model_info["input_cost_per_token"]


def test_get_token_base_cost_weekend_only_off_peak_rate():
    from datetime import datetime, timezone
    from typing import cast

    from litellm.types.utils import ModelInfo

    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "off_peak_pricing": {
                "windows": [
                    {"hours_utc": ["00:00-01:00", "04:00-06:00", "10:00-00:00"], "weekdays": [1, 2, 3, 4, 5]},
                    {"hours_utc": "00:00-00:00", "weekdays": [6, 7]},
                ],
                "input_cost_per_token": 5e-7,
                "output_cost_per_token": 1e-6,
            },
        },
    )
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)

    saturday_peak_hours = _billed_rates(
        model_info, usage, current_time=datetime(2026, 8, 29, 2, 0, tzinfo=timezone.utc)
    )
    assert (saturday_peak_hours.input_cost_per_token, saturday_peak_hours.output_cost_per_token) == (5e-7, 1e-6)

    monday_same_hours = _billed_rates(model_info, usage, current_time=datetime(2026, 8, 24, 2, 0, tzinfo=timezone.utc))
    assert (monday_same_hours.input_cost_per_token, monday_same_hours.output_cost_per_token) == (1e-6, 2e-6)


def test_get_token_base_cost_applies_off_peak_pricing():
    from datetime import datetime, timezone
    from typing import cast

    from litellm.types.utils import ModelInfo

    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "cache_read_input_token_cost": 1e-7,
            "off_peak_pricing": {
                "hours_utc": "16:30-00:30",
                "input_cost_per_token": 5e-7,
                "output_cost_per_token": 1e-6,
                "cache_read_input_token_cost": 5e-8,
            },
        },
    )
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)

    off_peak = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc))
    assert off_peak.input_cost_per_token == 5e-7
    assert off_peak.output_cost_per_token == 1e-6
    assert off_peak.cache_read_input_token_cost == 5e-8

    peak = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    assert peak.input_cost_per_token == 1e-6
    assert peak.output_cost_per_token == 2e-6
    assert peak.cache_read_input_token_cost == 1e-7


def test_get_token_base_cost_non_mapping_off_peak_block_bills_standard_rates():
    """A truthy non-mapping off_peak_pricing value (a bare string or a list in
    YAML) must bill standard rates rather than raising, matching how every
    other malformed piece of the block behaves.
    """
    from datetime import datetime, timezone
    from typing import cast

    from litellm.types.utils import ModelInfo

    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    when = datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc)

    for malformed_block in ("16:00-19:00", ["16:00-19:00"], 5e-7, True):
        model_info = cast(
            ModelInfo,
            {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "off_peak_pricing": malformed_block,
            },
        )
        result = _billed_rates(model_info, usage, current_time=when)
        assert result.input_cost_per_token == 1e-6
        assert result.output_cost_per_token == 2e-6


def test_get_token_base_cost_off_peak_falls_back_to_standard_when_unset():
    from datetime import datetime, timezone
    from typing import cast

    from litellm.types.utils import ModelInfo

    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "off_peak_pricing": {"hours_utc": "16:30-00:30", "input_cost_per_token": 5e-7},
        },
    )
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)

    result = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc))
    assert result.input_cost_per_token == 5e-7
    assert result.output_cost_per_token == 2e-6


def test_get_token_base_cost_off_peak_wins_over_threshold():
    from datetime import datetime, timezone
    from typing import cast

    from litellm.types.utils import ModelInfo

    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "input_cost_per_token_above_200k_tokens": 3e-6,
            "output_cost_per_token_above_200k_tokens": 4e-6,
            "off_peak_pricing": {
                "hours_utc": "16:30-00:30",
                "input_cost_per_token": 5e-7,
                "output_cost_per_token": 1e-6,
            },
        },
    )
    usage = Usage(prompt_tokens=250000, completion_tokens=250000, total_tokens=500000)

    off_peak = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc))
    assert off_peak.input_cost_per_token == 5e-7
    assert off_peak.output_cost_per_token == 1e-6

    peak = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    assert peak.input_cost_per_token == 3e-6
    assert peak.output_cost_per_token == 4e-6


def test_get_model_info_propagates_off_peak_fields():
    model_name = "test-off-peak-model"
    off_peak_pricing = {
        "hours_utc": "16:30-00:30",
        "input_cost_per_token": 5e-7,
        "output_cost_per_token": 1e-6,
        "cache_read_input_token_cost": 5e-8,
    }
    litellm.register_model(
        {
            model_name: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "off_peak_pricing": off_peak_pricing,
            }
        }
    )
    info = litellm.get_model_info(model=model_name)
    assert info["off_peak_pricing"] == off_peak_pricing


def test_get_token_base_cost_off_peak_wins_over_tiered_pricing():
    """Tiered pricing resolves base rates on its own path and returns early, so off-peak has to
    be applied there too or a model carrying both would silently bill the tier rate all day."""
    from datetime import datetime, timezone

    model_name = "litellm-test-off-peak-tiered"
    litellm.register_model(
        {
            model_name: {
                "litellm_provider": "openai",
                "mode": "chat",
                "tiered_pricing": [
                    {"range": [0, 128000], "input_cost_per_token": 3e-6, "output_cost_per_token": 6e-6},
                ],
                "off_peak_pricing": {
                    "hours_utc": "16:30-00:30",
                    "input_cost_per_token": 5e-7,
                    "output_cost_per_token": 1e-6,
                },
            }
        }
    )
    info = litellm.get_model_info(model=model_name)
    usage = Usage(prompt_tokens=1_000, completion_tokens=100, total_tokens=1_100)

    inside = _billed_rates(info, usage, current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc))
    assert (inside.input_cost_per_token, inside.output_cost_per_token) == (5e-7, 1e-6)

    outside = _billed_rates(info, usage, current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    assert (outside.input_cost_per_token, outside.output_cost_per_token) == (3e-6, 6e-6)


def _register_off_peak_reasoning_model(
    model_name: str, off_peak_pricing: dict, reasoning_rate: float | None = 4e-6, **service_tier_rates: float
) -> None:
    reasoning_entry = {} if reasoning_rate is None else {"output_cost_per_reasoning_token": reasoning_rate}
    litellm.register_model(
        {
            model_name: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 1.25e-6,
                "off_peak_pricing": off_peak_pricing,
                **reasoning_entry,
                **service_tier_rates,
            }
        }
    )


def _off_peak_reasoning_usage() -> Usage:
    return Usage(
        prompt_tokens=100,
        completion_tokens=80,
        total_tokens=180,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=30, text_tokens=50),
    )


def test_generic_cost_per_token_off_peak_reasoning_rate():
    from datetime import datetime, timezone

    model_name = "litellm-test-off-peak-reasoning"
    _register_off_peak_reasoning_model(
        model_name,
        {"hours_utc": "16:30-00:30", "output_cost_per_token": 1e-6, "output_cost_per_reasoning_token": 5e-7},
    )

    _, inside = generic_cost_per_token(
        model=model_name,
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc),
    )
    assert inside == pytest.approx(50 * 1e-6 + 30 * 5e-7)

    _, outside = generic_cost_per_token(
        model=model_name,
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
    )
    assert outside == pytest.approx(50 * 2e-6 + 30 * 4e-6)


def test_generic_cost_per_token_off_peak_block_without_reasoning_rate():
    from datetime import datetime, timezone

    inside_window = datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc)
    block = {"hours_utc": "16:30-00:30", "output_cost_per_token": 1e-6}

    _register_off_peak_reasoning_model("litellm-test-off-peak-model-reasoning-rate", block)
    _, with_model_rate = generic_cost_per_token(
        model="litellm-test-off-peak-model-reasoning-rate",
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        current_time=inside_window,
    )
    assert with_model_rate == pytest.approx(50 * 1e-6 + 30 * 4e-6)

    _register_off_peak_reasoning_model("litellm-test-off-peak-no-reasoning-rate", block, reasoning_rate=None)
    _, without_model_rate = generic_cost_per_token(
        model="litellm-test-off-peak-no-reasoning-rate",
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        current_time=inside_window,
    )
    assert without_model_rate == pytest.approx(80 * 1e-6)


def test_generic_cost_per_token_off_peak_reasoning_rate_wins_over_the_tier():
    from datetime import datetime, timezone

    model_name = "litellm-test-off-peak-tiered-reasoning"
    litellm.register_model(
        {
            model_name: {
                "litellm_provider": "openai",
                "mode": "chat",
                "tiered_pricing": [
                    {
                        "range": [0, 128000],
                        "input_cost_per_token": 3e-6,
                        "output_cost_per_token": 6e-6,
                        "output_cost_per_reasoning_token": 8e-6,
                    },
                ],
                "off_peak_pricing": {
                    "hours_utc": "16:30-00:30",
                    "output_cost_per_token": 1e-6,
                    "output_cost_per_reasoning_token": 5e-7,
                },
            }
        }
    )

    _, inside = generic_cost_per_token(
        model=model_name,
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc),
    )
    assert inside == pytest.approx(50 * 1e-6 + 30 * 5e-7)

    _, outside = generic_cost_per_token(
        model=model_name,
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
    )
    assert outside == pytest.approx(50 * 6e-6 + 30 * 8e-6)


def test_generic_cost_per_token_off_peak_reasoning_rate_wins_over_the_service_tier():
    from datetime import datetime, timezone

    model_name = "litellm-test-off-peak-reasoning-service-tier"
    _register_off_peak_reasoning_model(
        model_name,
        {"hours_utc": "16:30-00:30", "output_cost_per_token": 1e-6, "output_cost_per_reasoning_token": 5e-7},
        output_cost_per_token_priority=3e-6,
        output_cost_per_reasoning_token_priority=6e-6,
    )

    _, inside = generic_cost_per_token(
        model=model_name,
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        service_tier="priority",
        current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc),
    )
    assert inside == pytest.approx(50 * 1e-6 + 30 * 5e-7)

    _, outside = generic_cost_per_token(
        model=model_name,
        usage=_off_peak_reasoning_usage(),
        custom_llm_provider="openai",
        service_tier="priority",
        current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
    )
    assert outside == pytest.approx(50 * 3e-6 + 30 * 6e-6)


def test_off_peak_pricing_treats_bool_as_unset_and_parses_strings():
    from datetime import datetime, timezone

    model_name = "litellm-test-off-peak-odd-values"
    _register_off_peak_reasoning_model(
        model_name,
        {
            "hours_utc": "16:30-00:30",
            "cache_creation_input_token_cost": True,
            "output_cost_per_reasoning_token": "5e-7",
        },
    )

    rates = _billed_rates(
        litellm.get_model_info(model_name, custom_llm_provider="openai"),
        _off_peak_reasoning_usage(),
        current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc),
    )
    assert rates.cache_creation_input_token_cost == 1.25e-6
    assert rates.output_cost_per_reasoning_token == 5e-7


def test_get_token_base_cost_off_peak_cache_creation_rate():
    from datetime import datetime, timezone
    from typing import cast

    from litellm.types.utils import ModelInfo

    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "cache_creation_input_token_cost": 1.25e-6,
            "cache_creation_input_token_cost_above_1hr": 2e-6,
            "off_peak_pricing": {"hours_utc": "16:30-00:30", "cache_creation_input_token_cost": 5e-7},
        },
    )
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    inside_window = datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc)

    inside = _billed_rates(model_info, usage, current_time=inside_window)
    assert inside.cache_creation_input_token_cost == 5e-7
    assert inside.cache_creation_input_token_cost_by_ttl["1hr"] == 2e-6

    outside = _billed_rates(model_info, usage, current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    assert outside.cache_creation_input_token_cost == 1.25e-6

    without_key = cast(
        ModelInfo,
        {**model_info, "off_peak_pricing": {"hours_utc": "16:30-00:30", "input_cost_per_token": 5e-7}},
    )
    assert _billed_rates(without_key, usage, current_time=inside_window).cache_creation_input_token_cost == 1.25e-6


def test_get_token_type_cost_breakdown_reflects_off_peak_reasoning_and_cache_creation_rates():
    from datetime import datetime, timezone

    model_name = "litellm-test-off-peak-breakdown"
    _register_off_peak_reasoning_model(
        model_name,
        {
            "hours_utc": "16:30-00:30",
            "output_cost_per_reasoning_token": 5e-7,
            "cache_creation_input_token_cost": 5e-7,
        },
    )
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=80,
        total_tokens=1080,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=30, text_tokens=50),
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=100, cache_creation_tokens=400, text_tokens=500),
    )

    inside = get_token_type_cost_breakdown(
        model=model_name,
        custom_llm_provider="openai",
        usage=usage,
        current_time=datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc),
    )
    assert inside.reasoning_cost == pytest.approx(30 * 5e-7)
    assert inside.cache_creation_cost == pytest.approx(400 * 5e-7)
    assert inside.cache_read_cost == pytest.approx(100 * 1e-7)

    outside = get_token_type_cost_breakdown(
        model=model_name,
        custom_llm_provider="openai",
        usage=usage,
        current_time=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
    )
    assert outside.reasoning_cost == pytest.approx(30 * 4e-6)
    assert outside.cache_creation_cost == pytest.approx(400 * 1.25e-6)


def test_generic_cost_per_token_gpt54_above_272k_tokens(_local_model_cost_map):
    """GPT-5.4/5.4-pro: prompts >272K input tokens priced at 2x input, 1.5x output."""
    model = "gpt-5.4"
    custom_llm_provider = "openai"

    model_cost_map = litellm.model_cost[model]
    prompt_tokens = 273000  # Above 272K threshold
    completion_tokens = 1000
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )
    expected_prompt = model_cost_map["input_cost_per_token_above_272k_tokens"] * prompt_tokens
    expected_completion = model_cost_map["output_cost_per_token_above_272k_tokens"] * completion_tokens
    assert round(prompt_cost, 10) == round(expected_prompt, 10)
    assert round(completion_cost, 10) == round(expected_completion, 10)


@pytest.mark.parametrize(
    ("prompt_tokens", "input_rate", "cache_read_rate", "output_rate"),
    [
        (100_000, 1.2e-05, 1.2e-06, 6e-05),
        (300_000, 2.4e-05, 2.4e-06, 9e-05),
    ],
)
def test_generic_cost_per_token_azure_eu_gpt_6_astra_tiers(
    _local_model_cost_map, prompt_tokens, input_rate, cache_read_rate, output_rate
):
    """azure/eu/gpt-6-astra bills Azure's Data Zone rates, doubling input and cache read past 272K."""
    cached_tokens = 20_000
    completion_tokens = 1_000
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model="azure/eu/gpt-6-astra",
        usage=usage,
        custom_llm_provider="azure",
    )
    expected_prompt = (prompt_tokens - cached_tokens) * input_rate + cached_tokens * cache_read_rate
    assert prompt_cost == pytest.approx(expected_prompt)
    assert completion_cost == pytest.approx(completion_tokens * output_rate)


def test_generic_cost_per_token_minimax_m3_above_512k_tokens(_local_model_cost_map):
    """MiniMax-M3: prompts >512K input tokens priced at 2x input, output, and cache read."""
    model = "minimax/MiniMax-M3"
    custom_llm_provider = "minimax"

    model_cost_map = litellm.model_cost[model]
    prompt_tokens = 600000
    cached_tokens = 100000
    completion_tokens = 1000
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )
    expected_prompt = (
        model_cost_map["input_cost_per_token_above_512k_tokens"] * (prompt_tokens - cached_tokens)
        + model_cost_map["cache_read_input_token_cost_above_512k_tokens"] * cached_tokens
    )
    expected_completion = model_cost_map["output_cost_per_token_above_512k_tokens"] * completion_tokens
    assert round(prompt_cost, 10) == round(expected_prompt, 10)
    assert round(completion_cost, 10) == round(expected_completion, 10)


def test_generic_cost_per_token_honors_non_standard_above_threshold():
    """Regression for #30344: get_model_info must keep arbitrary
    input/output_cost_per_token_above_<N>_tokens thresholds, not only the hard-coded
    128k/200k/272k/512k set, so a custom tier boundary is applied past its limit."""
    model = "litellm-test-non-standard-tier"
    custom_llm_provider = "openai"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "input_cost_per_token_above_500k_tokens": 9e-6,
                "output_cost_per_token_above_500k_tokens": 18e-6,
            }
        }
    )

    try:
        prompt_tokens = 600000
        completion_tokens = 1000
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert round(prompt_cost, 10) == round(9e-6 * prompt_tokens, 10)
        assert round(completion_cost, 10) == round(18e-6 * completion_tokens, 10)
    finally:
        litellm.model_cost.pop(model, None)


def test_generic_cost_per_token_tiered_pricing_charges_cache_creation_at_tier_rate():
    """Regression for LIT-4375: a tier's cache_creation_input_token_cost must be billed
    on the generic (provider-agnostic) path, not silently dropped."""
    model = "litellm-test-tiered-cache-creation"
    custom_llm_provider = "openrouter"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "tiered_pricing": [
                    {
                        "range": [0, 256000],
                        "input_cost_per_token": 3.25e-07,
                        "output_cost_per_token": 1.95e-06,
                        "cache_creation_input_token_cost": 4.063e-07,
                        "cache_read_input_token_cost": 3.25e-08,
                    },
                    {
                        "range": [256000, 1000000],
                        "input_cost_per_token": 6.5e-07,
                        "output_cost_per_token": 3.9e-06,
                        "cache_creation_input_token_cost": 8.125e-07,
                        "cache_read_input_token_cost": 6.5e-08,
                    },
                ],
            }
        }
    )

    try:
        usage = Usage(
            prompt_tokens=300000,  # 200k new + 60k cache creation + 40k cache read
            completion_tokens=1000,
            total_tokens=301000,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=40000, cache_creation_tokens=60000),
        )
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
        )

        expected_prompt = (200000 * 6.5e-07) + (60000 * 8.125e-07) + (40000 * 6.5e-08)
        assert round(prompt_cost, 10) == round(expected_prompt, 10)
        assert round(completion_cost, 10) == round(1000 * 3.9e-06, 10)
    finally:
        litellm.model_cost.pop(model, None)


def test_generic_cost_per_token_tiered_pricing_is_all_or_nothing():
    """Tiered pricing bills the whole request at the tier picked from its input tokens,
    for any provider, and falls back to flat pricing when no tier matches."""
    model = "litellm-test-tiered-all-or-nothing"
    custom_llm_provider = "openrouter"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
                "tiered_pricing": [
                    {
                        "range": [0, 32000],
                        "input_cost_per_token": 4.6e-07,
                        "output_cost_per_token": 2.3e-06,
                    },
                    {
                        "range": [32000, 128000],
                        "input_cost_per_token": 7e-07,
                        "output_cost_per_token": 3.5e-06,
                    },
                ],
            }
        }
    )

    try:
        usage = Usage(prompt_tokens=40000, completion_tokens=1000, total_tokens=41000)
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert round(prompt_cost, 10) == round(40000 * 7e-07, 10)
        assert round(completion_cost, 10) == round(1000 * 3.5e-06, 10)

        boundary_usage = Usage(prompt_tokens=32000, completion_tokens=10, total_tokens=32010)
        boundary_prompt_cost, _ = generic_cost_per_token(
            model=model,
            usage=boundary_usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert round(boundary_prompt_cost, 10) == round(32000 * 4.6e-07, 10)

        empty_prompt_usage = Usage(prompt_tokens=0, completion_tokens=100, total_tokens=100)
        empty_prompt_cost, empty_completion_cost = generic_cost_per_token(
            model=model,
            usage=empty_prompt_usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert empty_prompt_cost == 0.0
        assert round(empty_completion_cost, 10) == round(100 * 2e-06, 10)
    finally:
        litellm.model_cost.pop(model, None)


def test_generic_cost_per_token_tier_without_an_output_rate_bills_the_model_rate():
    """Regression: a tier table that spells out only input rates served every completion for
    free, since a tier's missing output rate has no tier-level fallback to stand in for it."""
    model = "litellm-test-tiered-input-only"
    custom_llm_provider = "openrouter"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "output_cost_per_token": 2e-06,
                "output_cost_per_reasoning_token": 5e-06,
                "tiered_pricing": [{"range": [0, 128000], "input_cost_per_token": 1e-03}],
            }
        }
    )

    try:
        usage = Usage(
            prompt_tokens=13,
            completion_tokens=182,
            total_tokens=195,
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=100),
        )
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert round(prompt_cost, 12) == round(13 * 1e-03, 12)
        assert round(completion_cost, 12) == round((82 * 2e-06) + (100 * 5e-06), 12)
    finally:
        litellm.model_cost.pop(model, None)


def test_generic_cost_per_token_tier_without_cache_rates_bills_cache_at_the_tier_input_rate():
    model = "litellm-test-tiered-no-cache-rates"
    custom_llm_provider = "openrouter"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "cache_read_input_token_cost": 9e-09,
                "cache_creation_input_token_cost": 9e-06,
                "tiered_pricing": [
                    {
                        "range": [0, 32000],
                        "input_cost_per_token": 4.6e-07,
                        "output_cost_per_token": 2.3e-06,
                    },
                    {
                        "range": [32000, 128000],
                        "input_cost_per_token": 7e-07,
                        "output_cost_per_token": 3.5e-06,
                    },
                ],
            }
        }
    )

    try:
        uncached = Usage(prompt_tokens=40000, completion_tokens=100, total_tokens=40100)
        cached = Usage(
            prompt_tokens=40000,
            completion_tokens=100,
            total_tokens=40100,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=5000, cache_creation_tokens=15000),
        )
        uncached_prompt_cost, _ = generic_cost_per_token(
            model=model,
            usage=uncached,
            custom_llm_provider=custom_llm_provider,
        )
        cached_prompt_cost, cached_completion_cost = generic_cost_per_token(
            model=model,
            usage=cached,
            custom_llm_provider=custom_llm_provider,
        )

        tier_input_rate = 7e-07
        assert round(cached_prompt_cost, 12) == round(40000 * tier_input_rate, 12)
        assert round(cached_prompt_cost, 12) == round(uncached_prompt_cost, 12)
        assert round(cached_completion_cost, 12) == round(100 * 3.5e-06, 12)
    finally:
        litellm.model_cost.pop(model, None)


@pytest.mark.parametrize(
    ("cache_rates", "expected_write_rate"),
    [
        pytest.param({"cache_creation_input_token_cost": 3.0}, 1.6 * 3.0, id="missing-hourly"),
        pytest.param(
            {"cache_creation_input_token_cost": 3.0, "cache_creation_input_token_cost_above_1hr": None},
            1.6 * 3.0,
            id="null-hourly",
        ),
        pytest.param(
            {"cache_creation_input_token_cost": 3.0, "cache_creation_input_token_cost_above_1hr": 0.0},
            0.0,
            id="free-hourly",
        ),
        pytest.param(
            {"cache_creation_input_token_cost": 3.0, "cache_creation_input_token_cost_above_1hr": 5.0},
            5.0,
            id="priced-hourly",
        ),
        pytest.param({"cache_creation_input_token_cost": 0.0}, 0.0, id="free-ordinary"),
        pytest.param({}, 2.0, id="missing-both"),
    ],
)
@pytest.mark.parametrize("one_hour_tokens", [10, 20])
def test_generic_cost_per_token_tier_1hr_cache_rate_preserves_zero_and_fallback(
    cache_rates: Mapping[str, float | None], expected_write_rate: float, one_hour_tokens: int
) -> None:
    model: Final = "litellm-test-tiered-1hr-cache-rate"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openrouter",
                "mode": "chat",
                "cache_creation_input_token_cost_above_1hr": 9.0,
                "tiered_pricing": [
                    {
                        "range": [0, 128000],
                        "input_cost_per_token": 1.0,
                        "output_cost_per_token": 2.0,
                        "cache_read_input_token_cost": 0.1,
                        **cache_rates,
                    }
                ],
            }
        }
    )

    try:
        usage: Final = Usage(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=40,
                cache_creation_tokens=20,
                cache_creation_token_details=CacheCreationTokenDetails(
                    ephemeral_5m_input_tokens=20 - one_hour_tokens, ephemeral_1h_input_tokens=one_hour_tokens
                ),
            ),
        )
        costs: Final = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openrouter")
        breakdown: Final = get_token_type_cost_breakdown(model=model, usage=usage, custom_llm_provider="openrouter")

        ordinary_rate: Final = cache_rates.get("cache_creation_input_token_cost")
        expected_write_cost: Final = (20 - one_hour_tokens) * (
            ordinary_rate if ordinary_rate is not None else 1.0
        ) + one_hour_tokens * expected_write_rate
        assert costs == pytest.approx((40 * 1.0 + 40 * 0.1 + expected_write_cost, 10 * 2.0))
        assert breakdown.cache_creation_cost == pytest.approx(expected_write_cost)
    finally:
        litellm.model_cost.pop(model, None)


def test_generic_cost_per_token_tier_without_an_input_rate_is_not_a_priced_tier():
    model = "litellm-test-tiered-no-input-rate"
    custom_llm_provider = "openrouter"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
                "tiered_pricing": [{"range": [0, 128000], "output_cost_per_token": 3.5e-06}],
            }
        }
    )

    try:
        usage = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert round(prompt_cost, 12) == round(1000 * 1e-06, 12)
        assert round(completion_cost, 12) == round(100 * 2e-06, 12)
    finally:
        litellm.model_cost.pop(model, None)


def test_router_deployment_with_input_only_tiers_bills_completions_at_the_backend_rate():
    """Regression: the router registers a deployment's custom pricing as a standalone
    model_cost entry holding only the supplied fields, so an input-only tier table left
    the output-rate fallback nothing to read and billed every completion at 0."""
    from litellm import Router

    model_id = "litellm-test-router-tiered-input-only"
    backend_model = "anthropic/claude-haiku-4-5"
    backend_output_rate = litellm.get_model_info(backend_model)["output_cost_per_token"]
    Router(
        model_list=[
            {
                "model_name": "tiered-input-only",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "sk-test",
                    "tiered_pricing": [
                        {"range": [0, 3000], "input_cost_per_token": 3.25e-07},
                        {"range": [3000, 128000], "input_cost_per_token": 8.125e-07},
                    ],
                },
                "model_info": {"id": model_id},
            }
        ]
    )

    try:
        usage = Usage(prompt_tokens=21, completion_tokens=4, total_tokens=25)
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model_id,
            usage=usage,
            custom_llm_provider="anthropic",
        )
        assert round(prompt_cost, 12) == round(21 * 3.25e-07, 12)
        assert round(completion_cost, 12) == round(4 * backend_output_rate, 12)
        assert backend_output_rate > 0
    finally:
        litellm.model_cost.pop(model_id, None)


def test_generic_cost_per_token_tiered_pricing_bills_reasoning_at_tier_rate():
    """Regression: a tier's output_cost_per_reasoning_token must price reasoning tokens
    on the generic path and in the logged breakdown, not the tier's plain output rate."""
    model = "litellm-test-tiered-reasoning"
    custom_llm_provider = "openrouter"
    litellm.register_model(
        {
            model: {
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
                "tiered_pricing": [
                    {
                        "range": [0, 256000],
                        "input_cost_per_token": 4e-07,
                        "output_cost_per_token": 1.2e-06,
                        "output_cost_per_reasoning_token": 4e-06,
                    },
                    {
                        "range": [256000, 1000000],
                        "input_cost_per_token": 1.2e-06,
                        "output_cost_per_token": 3.6e-06,
                        "output_cost_per_reasoning_token": 1.2e-05,
                    },
                ],
            }
        }
    )

    try:
        usage = Usage(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=400),
        )
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
        )
        assert round(prompt_cost, 12) == round(1000 * 4e-07, 12)
        assert round(completion_cost, 12) == round((100 * 1.2e-06) + (400 * 4e-06), 12)

        breakdown = get_token_type_cost_breakdown(
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
        )
        assert round(breakdown.reasoning_cost, 12) == round(400 * 4e-06, 12)
    finally:
        litellm.model_cost.pop(model, None)


@pytest.mark.parametrize(
    "base_model,dated_model",
    [
        ("gpt-5.5", "gpt-5.5-2026-04-23"),
        ("gpt-5.5-pro", "gpt-5.5-pro-2026-04-23"),
    ],
)
def test_gpt55_dated_variants_match_base_reasoning_effort_capabilities(_local_model_cost_map, base_model, dated_model):
    """Dated snapshots must carry the same reasoning_effort capability flags as
    their non-dated counterparts.

    Regression guard: ``supports_{none,minimal,xhigh}_reasoning_effort`` gate
    downstream routing in ``OpenAIGPT5Config`` — a missing flag is treated as
    ``False`` for opt-in levels (e.g. ``xhigh``), which silently diverges
    behavior between ``gpt-5.5`` and ``gpt-5.5-2026-04-23``. Pinning to a
    dated variant must never lose capabilities relative to the base alias.
    """

    base = litellm.model_cost[base_model]
    dated = litellm.model_cost[dated_model]

    for flag in (
        "supports_none_reasoning_effort",
        "supports_minimal_reasoning_effort",
        "supports_xhigh_reasoning_effort",
    ):
        assert dated.get(flag) == base.get(flag), (
            f"{dated_model} has {flag}={dated.get(flag)!r}, "
            f"but {base_model} has {flag}={base.get(flag)!r}. "
            f"Dated snapshots must inherit the base model's reasoning_effort "
            f"capability profile."
        )


def test_string_cost_values():
    """Test that cost values defined as strings are properly converted to floats."""
    from unittest.mock import patch

    # Mock model info with string cost values (as might be read from config.yaml)
    mock_model_info = {
        "input_cost_per_token": "3e-7",  # String representation of scientific notation
        "output_cost_per_token": "6e-7",  # String representation of scientific notation
        "input_cost_per_audio_token": "0.000001",  # String representation of decimal
        "output_cost_per_audio_token": "0.000002",  # String representation of decimal
        "cache_read_input_token_cost": "1.5e-8",  # String representation of scientific notation
        "cache_creation_input_token_cost": "2.5e-8",  # String representation of scientific notation
    }

    # Test usage with various token types
    # Note: prompt_tokens must equal sum of details to avoid double-counting adjustment
    # text_tokens(700) + audio_tokens(100) + cached_tokens(200) + cache_creation_tokens(150) = 1150
    usage = Usage(
        prompt_tokens=1150,
        completion_tokens=500,
        total_tokens=1650,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=100,
            cached_tokens=200,
            text_tokens=700,
            image_tokens=None,
            cache_creation_tokens=150,
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(
            audio_tokens=50,
            reasoning_tokens=None,
            text_tokens=450,
            accepted_prediction_tokens=None,
            rejected_prediction_tokens=None,
        ),
    )

    # Mock get_model_info to return our mock model info
    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="test-provider"
        )

    # Calculate expected costs manually
    # Prompt cost = text_tokens * input_cost + audio_tokens * audio_cost + cached_tokens * cache_read_cost + cache_creation_tokens * cache_creation_cost
    expected_prompt_cost = (
        700 * 3e-7  # text tokens
        + 100 * 1e-6  # audio tokens
        + 200 * 1.5e-8  # cached tokens
        + 150 * 2.5e-8  # cache creation tokens
    )

    # Completion cost = text_tokens * output_cost + audio_tokens * audio_output_cost
    expected_completion_cost = 450 * 6e-7 + 50 * 2e-6  # text tokens  # audio tokens

    # Assert costs are calculated correctly
    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_generic_cost_per_token_overlapping_cached_and_image_tokens():
    """Some providers report cached_tokens and image_tokens as overlapping subsets of
    prompt_tokens. Billing each in full charged the overlap twice, once at the cache rate
    and again at the input rate."""
    model = "litellm-test-overlapping-cached-image"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-6,
                "cache_read_input_token_cost": 1e-7,
                "output_cost_per_token": 2e-6,
            }
        }
    )
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=None, cached_tokens=90, image_tokens=80),
    )

    prompt_cost, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    # 90 cached at 1e-7, the remaining 10 uncached tokens once at 1e-6
    assert prompt_cost == pytest.approx(90 * 1e-7 + 10 * 1e-6)
    assert completion_cost == pytest.approx(10 * 2e-6)


def test_generic_cost_per_token_warm_prefix_cache_spanning_text_and_image_tokens():
    """xAI reports text_tokens + image_tokens = prompt_tokens with cached_tokens overlapping
    both, so a warm prefix cache covering the whole image exceeds the text-only count.
    Observed live on grok-4.6 (issue #37281): the image tokens were billed a second time at
    the full input rate on top of the cache-read bucket, 0.003500 in vs the provider's own
    0.001274 bill."""
    model = "litellm-test-warm-prefix-cache-overlap"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 5e-7,
                "output_cost_per_token": 6e-6,
            }
        }
    )
    usage = Usage(
        prompt_tokens=2461,
        completion_tokens=440,
        total_tokens=2901,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=1319, cached_tokens=2432, image_tokens=1142),
    )

    prompt_cost, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    # 2432 cached at the cache-read rate, the 29 uncached tokens once at the input rate
    assert prompt_cost == pytest.approx(2432 * 5e-7 + 29 * 2e-6)
    assert completion_cost == pytest.approx(440 * 6e-6)


def test_string_cost_values_edge_cases():
    """Test edge cases for string cost value handling."""
    from unittest.mock import patch

    # Test with mixed string and float cost values
    mock_model_info = {
        "input_cost_per_token": "1e-6",  # String
        "output_cost_per_token": 2e-6,  # Float
        "input_cost_per_audio_token": "invalid",  # Invalid string
        "output_cost_per_audio_token": None,  # None value
    }

    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=100, cached_tokens=0, text_tokens=1000, image_tokens=None
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(
            audio_tokens=50,
            reasoning_tokens=None,
            text_tokens=500,
            accepted_prediction_tokens=None,
            rejected_prediction_tokens=None,
        ),
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="test-provider"
        )

    # Expected costs:
    # Prompt: 1000 * 1e-6 + 100 * 0 (invalid string becomes 0)
    # Completion: 500 * 2e-6 + 50 * 2e-6 (audio tokens fall back to base cost when output_cost_per_audio_token is None)
    expected_prompt_cost = 1000 * 1e-6
    expected_completion_cost = 500 * 2e-6 + 50 * 2e-6

    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_string_cost_values_with_threshold():
    """Test that string cost values work correctly with threshold pricing."""
    from unittest.mock import patch

    # Mock model info with string cost values including threshold pricing
    mock_model_info = {
        "input_cost_per_token": "1e-6",  # String base cost
        "output_cost_per_token": "2e-6",  # String base cost
        "input_cost_per_token_above_200k_tokens": "5e-7",  # String threshold cost (lower)
        "output_cost_per_token_above_200k_tokens": "1e-6",  # String threshold cost (lower)
    }

    # Test usage above threshold
    usage = Usage(
        prompt_tokens=250000,  # Above 200k threshold
        completion_tokens=1000,
        total_tokens=251000,
    )

    with patch(
        "litellm.cost.shared.token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="test-provider"
        )

    # Expected costs using threshold pricing (string values converted to float)
    expected_prompt_cost = 250000 * 5e-7  # threshold cost
    expected_completion_cost = 1000 * 1e-6  # threshold cost

    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_calculate_cache_writing_cost():
    """Test the calculate_cache_writing_cost function with detailed cache creation token breakdown."""

    # Test case 1: With cache creation token details (matching the provided input)
    cache_creation_tokens = 14055
    cache_creation_token_details = CacheCreationTokenDetails(
        ephemeral_5m_input_tokens=56, ephemeral_1h_input_tokens=13999
    )
    cache_creation_cost_above_1hr = 6e-06
    cache_creation_cost = 3.75e-06

    result = calculate_cache_writing_cost(
        cache_creation_tokens=cache_creation_tokens,
        cache_creation_token_details=cache_creation_token_details,
        cache_creation_cost=cache_creation_cost,
        cache_creation_cost_by_ttl={"1hr": cache_creation_cost_above_1hr, "12hr": cache_creation_cost_above_1hr},
    )

    # Expected calculation:
    # 5m tokens: 56 * 3.75e-06 = 0.00021
    # 1h tokens: 13999 * 6e-06 = 0.083994
    # Total: 0.00021 + 0.083994 = 0.084204
    expected_cost = (56 * 3.75e-06) + (13999 * 6e-06)

    assert round(result, 6) == round(expected_cost, 6)
    assert round(result, 6) == 0.084204

    # Test case 2: Without cache creation token details (fallback behavior)
    cache_creation_tokens_no_details = 1000
    cache_creation_token_details_none = None
    cache_creation_cost_fallback = 5e-06

    result_no_details = calculate_cache_writing_cost(
        cache_creation_tokens=cache_creation_tokens_no_details,
        cache_creation_token_details=cache_creation_token_details_none,
        cache_creation_cost=cache_creation_cost_fallback,
        cache_creation_cost_by_ttl={"1hr": cache_creation_cost_above_1hr, "12hr": cache_creation_cost_above_1hr},
    )

    # Expected calculation when no details: 1000 * 5e-06 = 0.005
    expected_cost_no_details = 1000 * 5e-06

    assert round(result_no_details, 6) == round(expected_cost_no_details, 6)
    assert result_no_details == 0.005

    # Test case 3: With cache creation token details but None values
    cache_creation_token_details_partial = CacheCreationTokenDetails(
        ephemeral_5m_input_tokens=None, ephemeral_1h_input_tokens=100
    )

    result_partial = calculate_cache_writing_cost(
        cache_creation_tokens=500,
        cache_creation_token_details=cache_creation_token_details_partial,
        cache_creation_cost=3e-06,
        cache_creation_cost_by_ttl={"1hr": 6e-06, "12hr": 6e-06},
    )

    expected_cost_partial = (400 * 3e-06) + (100 * 6e-06)

    assert round(result_partial, 6) == round(expected_cost_partial, 6)

    # Test case 4: Zero costs
    result_zero = calculate_cache_writing_cost(
        cache_creation_tokens=1000,
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=50, ephemeral_1h_input_tokens=950
        ),
        cache_creation_cost=0.0,
        cache_creation_cost_by_ttl={"1hr": 0.0, "12hr": 0.0},
    )

    assert result_zero == 0.0


@pytest.mark.parametrize("field", CacheCreationTokenDetails.model_fields)
def test_calculate_cache_writing_cost_bills_every_reported_lifetime(field: str) -> None:
    cost = calculate_cache_writing_cost(
        cache_creation_tokens=10,
        cache_creation_token_details=CacheCreationTokenDetails(**{field: 10}),
        cache_creation_cost=2.0,
        cache_creation_cost_by_ttl={"1hr": 2.0, "12hr": 2.0},
    )
    assert cost == 20.0


def test_calculate_cache_writing_cost_bills_writes_of_an_unknown_lifetime_at_the_base_rate() -> None:
    cost = calculate_cache_writing_cost(
        cache_creation_tokens=10,
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_30m_input_tokens=2, ephemeral_12h_input_tokens=3
        ),
        cache_creation_cost=1.0,
        cache_creation_cost_by_ttl={"1hr": 4.0, "12hr": 4.0},
    )
    assert cost == 2 * 1.0 + 3 * 4.0 + 5 * 1.0


@pytest.mark.parametrize(
    ("prompt_tokens", "service_tier", "write_rate", "twelve_hour_rate"),
    [
        (10_000, "default", 2e-6, 4e-6),
        (10_000, "flex", 1e-6, 2e-6),
        (10_000, "priority", 3e-6, 6e-6),
        (300_000, "default", 4e-6, 8e-6),
        (300_000, "flex", 2e-6, 4e-6),
        (300_000, "priority", 6e-6, 12e-6),
    ],
)
def test_generic_cost_per_token_prices_12h_cache_writes_at_prompt_threshold(
    prompt_tokens: int, service_tier: str, write_rate: float, twelve_hour_rate: float
) -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_creation_input_token_cost": 2e-6,
        "cache_creation_input_token_cost_flex": 1e-6,
        "cache_creation_input_token_cost_priority": 3e-6,
        "cache_creation_input_token_cost_above_272k_tokens": 4e-6,
        "cache_creation_input_token_cost_above_272k_tokens_flex": 2e-6,
        "cache_creation_input_token_cost_above_272k_tokens_priority": 6e-6,
        "cache_creation_input_token_cost_above_12hr": 4e-6,
        "cache_creation_input_token_cost_above_12hr_flex": 2e-6,
        "cache_creation_input_token_cost_above_12hr_priority": 6e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens": 8e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex": 4e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority": 12e-6,
    }
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=5_000,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_30m_input_tokens=3_000, ephemeral_12h_input_tokens=2_000
            ),
        ),
    )

    result: Final = generic_cost_per_token(
        model="test-12h-cache-write",
        usage=usage,
        custom_llm_provider="openai",
        service_tier=None if service_tier == "default" else service_tier,
        model_info=model_info,
    )

    assert result[0] == pytest.approx(
        (usage.prompt_tokens - usage.prompt_tokens_details.cache_creation_tokens) * model_info["input_cost_per_token"]
        + 3_000 * write_rate
        + 2_000 * twelve_hour_rate
    )


def test_generic_cost_per_token_falls_back_to_default_for_missing_12h_rate() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_creation_input_token_cost": 3e-6,
    }
    usage: Final = Usage(
        prompt_tokens=100,
        completion_tokens=0,
        total_tokens=100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=100,
            cache_creation_token_details=CacheCreationTokenDetails(ephemeral_12h_input_tokens=100),
        ),
    )

    result: Final = generic_cost_per_token(
        model="test-12h-cache-write-fallback",
        usage=usage,
        custom_llm_provider="openai",
        model_info=model_info,
    )

    assert result[0] == pytest.approx(100 * model_info["cache_creation_input_token_cost"])


@pytest.mark.parametrize(("prompt_tokens", "twelve_hour_rate"), [(10_000, 7e-6), (300_000, 14e-6)])
def test_generic_cost_per_token_prices_ultrafast_12h_cache_writes_at_the_ultrafast_rate(
    prompt_tokens: int, twelve_hour_rate: float
) -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_ultrafast": 5e-6,
        "cache_creation_input_token_cost": 2e-6,
        "cache_creation_input_token_cost_ultrafast": 3e-6,
        "cache_creation_input_token_cost_above_12hr": 4e-6,
        "cache_creation_input_token_cost_above_12hr_ultrafast": 7e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens": 8e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast": 14e-6,
    }
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=5_000,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_30m_input_tokens=3_000, ephemeral_12h_input_tokens=2_000
            ),
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="test-ultrafast-12h-cache-write",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="ultrafast",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(
        (prompt_tokens - 5_000) * model_info["input_cost_per_token_ultrafast"]
        + 3_000 * model_info["cache_creation_input_token_cost_ultrafast"]
        + 2_000 * twelve_hour_rate
    )


def test_cache_writing_cost_with_zero_creation_tokens_and_ephemeral_details():
    """
    Regression test: when cache_creation_tokens is 0 but cache_creation_token_details
    has non-zero ephemeral tokens, the cost must still be calculated.
    """
    cache_creation_cost = 3.75e-06
    cache_creation_cost_above_1hr = 6e-06
    model_info: ModelInfo = {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "cache_creation_input_token_cost": cache_creation_cost,
        "cache_creation_input_token_cost_above_1hr": cache_creation_cost_above_1hr,
    }
    details = PromptTokensDetailsWrapper(
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=100,
            ephemeral_1h_input_tokens=200,
        ),
    )
    details.cache_creation_tokens = 0
    usage = Usage(prompt_tokens=300, completion_tokens=0, total_tokens=300, prompt_tokens_details=details)

    prompt_cost, _ = generic_cost_per_token(
        model="cache-write-fixture", usage=usage, custom_llm_provider="anthropic", model_info=model_info
    )

    assert usage.prompt_tokens_details.cache_creation_tokens == 0
    assert prompt_cost == pytest.approx((100 * cache_creation_cost) + (200 * cache_creation_cost_above_1hr))


def test_service_tier_ultrafast_pricing():
    """An ultrafast request bills the *_ultrafast rates for all token types.

    Regression for the ultrafast service tier being absent from ServiceTier:
    the cost-key lookup silently returned the standard keys, undercounting
    every ultrafast request.
    """
    cached_tokens = 200
    cache_write_tokens = 300
    text_tokens = 500
    usage = Usage(
        prompt_tokens=text_tokens + cached_tokens + cache_write_tokens,
        completion_tokens=400,
        total_tokens=text_tokens + cached_tokens + cache_write_tokens + 400,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens
        ),
    )
    model_info: ModelInfo = {
        "key": "gpt-5.6-sol",
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 3e-05,
        "cache_creation_input_token_cost": 6.25e-06,
        "cache_read_input_token_cost": 5e-07,
        "input_cost_per_token_ultrafast": 5e-05,
        "output_cost_per_token_ultrafast": 3e-04,
        "cache_creation_input_token_cost_ultrafast": 6.25e-05,
        "cache_read_input_token_cost_ultrafast": 5e-06,
    }

    prompt_cost, completion_cost = generic_cost_per_token(
        model="gpt-5.6-sol",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="ultrafast",
        model_info=model_info,
    )

    expected_prompt_cost = text_tokens * 5e-05 + cached_tokens * 5e-06 + cache_write_tokens * 6.25e-05
    assert prompt_cost == pytest.approx(expected_prompt_cost)
    assert completion_cost == pytest.approx(400 * 3e-04)


def test_service_tier_ultrafast_fallback_pricing(_local_model_cost_map):
    """Without *_ultrafast keys an ultrafast request bills the standard rate, not zero.

    Guards the suffix fallback in _get_cost_per_unit: "_fast" is a substring of
    "_ultrafast", so a shortest-first suffix match would strip the wrong suffix
    and price the request at 0.
    """

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    std_prompt_cost, std_completion_cost = generic_cost_per_token(
        model="gpt-5.6-sol",
        usage=usage,
        custom_llm_provider="openai",
        service_tier=None,
    )
    ultrafast_prompt_cost, ultrafast_completion_cost = generic_cost_per_token(
        model="gpt-5.6-sol",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="ultrafast",
    )

    assert std_prompt_cost + std_completion_cost > 0
    assert ultrafast_prompt_cost == pytest.approx(std_prompt_cost)
    assert ultrafast_completion_cost == pytest.approx(std_completion_cost)


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3-pro-image-preview",
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-lite-image",
    ],
)
def test_gemini_image_generation_cost_with_zero_text_tokens(_local_model_cost_map, model: str):
    """
    Test that image_tokens are correctly costed when text_tokens=0.

    Reproduces issue #17410: completion_cost calculates incorrectly for
    Gemini-3-pro-image model - image_tokens were treated as text tokens
    when text_tokens=0.

    https://github.com/BerriAI/litellm/issues/17410
    """

    custom_llm_provider = "vertex_ai"

    # Usage from the issue: text_tokens=0, image_tokens=1120, reasoning_tokens=225
    usage = Usage(
        completion_tokens=1345,
        prompt_tokens=10,
        total_tokens=1355,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=225,
            rejected_prediction_tokens=None,
            text_tokens=0,  # This is the key: text_tokens=0
            image_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=10, image_tokens=None
        ),
    )

    model_cost_map = litellm.model_cost[model]
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )

    # Expected costs:
    # - text_tokens: 0 * output_cost_per_token = 0
    # - image_tokens: 1120 * output_cost_per_image_token
    # - reasoning_tokens: 225 * output_cost_per_token
    # Total completion should include both image + reasoning costs.

    output_cost_per_image_token = model_cost_map.get("output_cost_per_image_token", 0)
    output_cost_per_token = model_cost_map.get("output_cost_per_token", 0)

    expected_image_cost = 1120 * output_cost_per_image_token
    expected_reasoning_cost = 225 * output_cost_per_token  # reasoning uses base token cost
    expected_completion_cost = expected_image_cost + expected_reasoning_cost

    # The bug was: all completion tokens were treated as text tokens only.
    bugged_text_only_cost = 1345 * output_cost_per_token
    assert completion_cost > bugged_text_only_cost * 2, (
        f"Completion cost should be significantly larger than text-only bugged path. "
        f"Expected > {bugged_text_only_cost * 2:.6f}, got {completion_cost:.6f}"
    )
    assert round(completion_cost, 4) == round(expected_completion_cost, 4), (
        f"Expected completion cost ${expected_completion_cost:.6f}, got ${completion_cost:.6f}"
    )


def test_vertex_image_generation_cost_prefers_token_usage_metadata(_local_model_cost_map):
    """
    When usage metadata exists on image responses, Vertex image generation cost
    should be calculated from token pricing, not flat output_cost_per_image.
    """

    model = "gemini-3.1-flash-image-preview"
    model_info = litellm.get_model_info(model=model, custom_llm_provider="vertex_ai")

    input_text_tokens = 50
    input_image_tokens = 1120
    output_image_tokens = 1120
    prompt_tokens = input_text_tokens + input_image_tokens

    image_response = ImageResponse(
        data=[ImageObject(b64_json="img1"), ImageObject(b64_json="img2")],
        usage=ImageUsage(
            input_tokens=prompt_tokens,
            input_tokens_details=ImageUsageInputTokensDetails(
                text_tokens=input_text_tokens,
                image_tokens=input_image_tokens,
            ),
            output_tokens=output_image_tokens,
            total_tokens=prompt_tokens + output_image_tokens,
        ),
    )

    cost = vertex_image_generation_cost_calculator(
        model=model,
        image_response=image_response,
    )

    expected_prompt_cost = prompt_tokens * model_info["input_cost_per_token"]
    expected_completion_cost = output_image_tokens * model_info["output_cost_per_image_token"]
    expected_total_cost = expected_prompt_cost + expected_completion_cost

    assert round(cost, 10) == round(expected_total_cost, 10)
    # Ensure this is not falling back to flat per-image pricing.
    assert cost != len(image_response.data) * model_info["output_cost_per_image"]


def test_vertex_image_generation_cost_falls_back_to_flat_image_pricing(_local_model_cost_map):
    """
    Without usage metadata, Vertex image generation cost should fall back to
    output_cost_per_image * number_of_images.
    """

    model = "gemini-3.1-flash-image-preview"
    model_info = litellm.get_model_info(model=model, custom_llm_provider="vertex_ai")

    image_response = ImageResponse(data=[ImageObject(b64_json="img1"), ImageObject(b64_json="img2")])

    cost = vertex_image_generation_cost_calculator(
        model=model,
        image_response=image_response,
    )

    expected_cost = len(image_response.data) * model_info["output_cost_per_image"]
    assert round(cost, 10) == round(expected_cost, 10)


def test_query_count_is_free_without_a_per_query_price(_local_model_cost_map):
    usage = Usage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        prompt_tokens_details=PromptTokensDetailsWrapper(query_count=1),
    )

    prompt_cost, _ = generic_cost_per_token(model="text-embedding-3-small", usage=usage, custom_llm_provider="openai")

    assert prompt_cost == 0.0


# ---------------------------------------------------------------------------
# Data-residency (OpenAI regional processing) tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-realtime-2.1", "gpt-realtime-2.1-mini"])
@pytest.mark.parametrize("data_residency", ["eu", "us"])
def test_data_residency_applies_uplift(data_residency, model, _local_model_cost_map):
    """Models released on/after 2026-03-05 (gpt-5.4/5.5 and gpt-realtime-2.1
    series) apply the 10% regional processing uplift multiplier when
    data_residency is set; gpt-5 and older models do not."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    base = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="openai",
    )
    regional = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="openai",
        data_residency=data_residency,
    )

    base_total = base[0] + base[1]
    regional_total = regional[0] + regional[1]

    assert base_total > 0
    assert regional_total == pytest.approx(base_total * 1.10, rel=1e-9)
    assert regional[0] == pytest.approx(base[0] * 1.10, rel=1e-9)
    assert regional[1] == pytest.approx(base[1] * 1.10, rel=1e-9)


def test_fedramp_data_residency_applies_configured_uplift() -> None:
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    model_info: Final[ModelInfo] = {
        "key": "fedramp-fixture",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "litellm_provider": "openai",
        "mode": "chat",
        "supported_openai_params": None,
        "regional_processing_uplift_multiplier_us": 1.5,
        "fedramp_uplift_multiplier": 1.1,
    }

    base: Final = generic_cost_per_token(
        model="fedramp-fixture",
        usage=usage,
        custom_llm_provider="openai",
        model_info=model_info,
    )
    fedramp: Final = generic_cost_per_token(
        model="fedramp-fixture",
        usage=usage,
        custom_llm_provider="openai",
        data_residency=DataResidency.FEDRAMP.value,
        model_info=model_info,
    )

    us: Final = generic_cost_per_token(
        model="fedramp-fixture",
        usage=usage,
        custom_llm_provider="openai",
        data_residency=DataResidency.US.value,
        model_info=model_info,
    )

    assert sum(base) > 0
    assert fedramp[0] == pytest.approx(base[0] * 1.1)
    assert fedramp[1] == pytest.approx(base[1] * 1.1)
    assert us[0] == pytest.approx(base[0] * 1.5)
    assert us[1] == pytest.approx(base[1] * 1.5)


@pytest.mark.parametrize("model", ["gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-pro", "gpt-4o", "gpt-4.1"])
def test_data_residency_no_uplift_for_pre_march_2026_models(model, _local_model_cost_map):
    """Models released before 2026-03-05 must not have the regional uplift."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    base = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    regional = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai", data_residency="eu")

    assert base == regional, f"{model} should not have a regional uplift, but cost changed with data_residency"


def test_data_residency_no_uplift_for_unmarked_model(_local_model_cost_map):
    """A model without a regional_processing_uplift_multiplier_* entry should
    fall back to base pricing, not error."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    base = generic_cost_per_token(
        model="gpt-3.5-turbo",
        usage=usage,
        custom_llm_provider="openai",
    )
    with_residency = generic_cost_per_token(
        model="gpt-3.5-turbo",
        usage=usage,
        custom_llm_provider="openai",
        data_residency="eu",
    )

    assert base == with_residency


def test_data_residency_none_no_uplift(_local_model_cost_map):
    """data_residency=None should be a no-op even for models with a multiplier."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    base = generic_cost_per_token(
        model="gpt-5.4",
        usage=usage,
        custom_llm_provider="openai",
    )
    explicit_none = generic_cost_per_token(
        model="gpt-5.4",
        usage=usage,
        custom_llm_provider="openai",
        data_residency=None,
    )

    assert base == explicit_none


def test_data_residency_composes_with_service_tier(_local_model_cost_map):
    """The uplift multiplies the priority-tier cost, not the standard one."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    priority_base = generic_cost_per_token(
        model="gpt-5.4",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
    )
    priority_eu = generic_cost_per_token(
        model="gpt-5.4",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        data_residency="eu",
    )

    priority_base_total = priority_base[0] + priority_base[1]
    priority_eu_total = priority_eu[0] + priority_eu[1]

    assert priority_base_total > 0
    assert priority_eu_total == pytest.approx(priority_base_total * 1.10, rel=1e-9)


@pytest.mark.parametrize("model", ["gemini-3.5-flash", "claude-haiku-4-5@20251001"])
@pytest.mark.parametrize("vertex_location", ["us-central1", "us-east5", "europe-west1", "asia-southeast1"])
def test_vertex_regional_location_applies_uplift(vertex_location, model, _local_model_cost_map):
    """Google bills every non-global Vertex endpoint at 1.1x the global rate for GA
    Gemini 3+ and regional-pricing Claude models, so a request served from a regional
    location must cost 1.1x what the same usage costs on the global endpoint."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    base = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="vertex_ai")
    regional = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="vertex_ai",
        vertex_location=vertex_location,
    )

    base_total = base[0] + base[1]
    regional_total = regional[0] + regional[1]

    assert base_total > 0
    assert regional_total == pytest.approx(base_total * 1.10, rel=1e-9)
    assert regional[0] == pytest.approx(base[0] * 1.10, rel=1e-9)
    assert regional[1] == pytest.approx(base[1] * 1.10, rel=1e-9)


@pytest.mark.parametrize("vertex_location", [None, "global", "GLOBAL"])
def test_vertex_global_or_absent_location_no_uplift(vertex_location, _local_model_cost_map):
    """The global endpoint prices at the base rate, whatever the casing, and an
    unresolved location must never uplift."""
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    base = generic_cost_per_token(model="claude-haiku-4-5@20251001", usage=usage, custom_llm_provider="vertex_ai")
    located = generic_cost_per_token(
        model="claude-haiku-4-5@20251001",
        usage=usage,
        custom_llm_provider="vertex_ai",
        vertex_location=vertex_location,
    )

    assert base == located


def test_vertex_uplift_invalid_multiplier_defaults_to_one():
    """A malformed multiplier in the cost map degrades to base pricing, never raises."""
    from litellm.cost.shared.uplifts import get_vertex_regional_endpoint_uplift

    assert (
        get_vertex_regional_endpoint_uplift({"regional_endpoint_uplift_multiplier": "not-a-number"}, "us-east5") == 1.0
    )


@pytest.mark.parametrize(
    "model_info, data_residency",
    [
        ({"fedramp_uplift_multiplier": "not-a-number"}, "fedramp"),
        ({}, "fedramp"),
        ({"fedramp_uplift_multiplier": 1.1}, "us"),
        ({"fedramp_uplift_multiplier": 1.1}, None),
    ],
)
def test_fedramp_uplift_defaults_to_one(model_info: ModelInfo, data_residency: str | None):
    """A malformed or missing FedRAMP multiplier, or a non-FedRAMP host, bills base pricing and never raises."""
    from litellm.cost.shared.uplifts import get_fedramp_uplift_multiplier

    assert get_fedramp_uplift_multiplier(model_info, data_residency) == 1.0


@pytest.mark.parametrize(
    "model_info, data_residency",
    [({f"regional_processing_uplift_multiplier_{r.value}": "1.25"}, r.value.upper()) for r in DataResidency],
)
def test_regional_uplift_reads_the_multiplier_named_by_each_residency(model_info: ModelInfo, data_residency: str):
    assert get_regional_uplift_multiplier(model_info, data_residency) == 1.25


@pytest.mark.parametrize(
    "model_info",
    [{"regional_processing_uplift_multiplier_us": value} for value in (1.25, "1.25", b"1.25", bytearray(b"1.25"))],
)
def test_regional_uplift_accepts_every_value_float_converts(model_info: ModelInfo):
    assert get_regional_uplift_multiplier(model_info, "us") == 1.25


class _IndexOnly:
    def __index__(self) -> int:
        return 2


@pytest.mark.parametrize("model_info", [{"regional_processing_uplift_multiplier_us": _IndexOnly()}])
def test_regional_uplift_accepts_an_index_only_value(model_info: ModelInfo):
    assert get_regional_uplift_multiplier(model_info, "us") == 2.0


@pytest.mark.parametrize(
    "model_info, data_residency",
    [
        ({"regional_processing_uplift_multiplier_eu": "not-a-number"}, "eu"),
        ({"regional_processing_uplift_multiplier_eu": [1.25]}, "eu"),
        ({"regional_processing_uplift_multiplier_apac": 1.25}, "apac"),
        ({"regional_processing_uplift_multiplier_eu": 1.25}, None),
    ],
)
def test_regional_uplift_defaults_to_one(model_info: ModelInfo, data_residency: str | None):
    assert get_regional_uplift_multiplier(model_info, data_residency) == 1.0


def test_service_tier_suffixes_constant_in_sync_with_enum():
    from litellm.cost.shared.rate_keys import _SERVICE_TIER_SUFFIXES
    from litellm.types.utils import ServiceTier

    assert set(_SERVICE_TIER_SUFFIXES) == {f"_{st.value}" for st in ServiceTier}
    # longest-first so a substring match resolves "_ultrafast" before "_fast"
    assert list(_SERVICE_TIER_SUFFIXES) == sorted(_SERVICE_TIER_SUFFIXES, key=len, reverse=True)


def test_get_cost_per_unit_falls_back_from_service_tier_key_to_base():
    from litellm.cost.shared.rate_keys import get_cost_per_unit

    model_info = {"input_cost_per_token": 2e-6}
    # service-tier key is absent -> falls back to the base key
    assert get_cost_per_unit(model_info, "input_cost_per_token_priority") == 2e-6
    # service-tier key present -> used directly, no fallback
    model_info_direct = {
        "input_cost_per_token_priority": 5e-6,
        "input_cost_per_token": 2e-6,
    }
    assert get_cost_per_unit(model_info_direct, "input_cost_per_token_priority") == 5e-6


@pytest.mark.parametrize(
    "field", ("output_cost_per_token", "cache_read_input_token_cost", "cache_creation_input_token_cost")
)
def test_flat_input_price_keeps_other_token_thresholds(field: str) -> None:
    from typing import Final, cast

    info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "cache_read_input_token_cost": 0.003,
            "cache_creation_input_token_cost": 0.004,
            f"{field}_above_300k_tokens": 0.005,
        },
    )
    rates: Final = _billed_rates(
        model_info=info,
        usage=Usage(prompt_tokens=300_001, completion_tokens=3, total_tokens=300_004),
    )
    assert rates.input_cost_per_token == 0.001
    assert rates.output_cost_per_token == (0.005 if field == "output_cost_per_token" else 0.002)
    assert rates.cache_creation_input_token_cost == (0.005 if field == "cache_creation_input_token_cost" else 0.004)
    assert rates.cache_read_input_token_cost == (0.005 if field == "cache_read_input_token_cost" else 0.003)


@pytest.mark.parametrize("prompt_tokens", (200_000, 200_001, 512_000, 512_001))
@pytest.mark.parametrize("higher_rate", (0.0, 0.009))
def test_mixed_token_thresholds_preserve_each_crossed_rate(prompt_tokens: int, higher_rate: float) -> None:
    from typing import Final, cast

    info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "cache_read_input_token_cost": 0.003,
            "cache_creation_input_token_cost": 0.004,
            "input_cost_per_token_above_200k_tokens": 0.005,
            "output_cost_per_token_above_200k_tokens": 0.006,
            "cache_creation_input_token_cost_above_200k_tokens": 0.007,
            "cache_read_input_token_cost_above_512k_tokens": higher_rate,
            "output_cost_per_token_above_512k_tokens": higher_rate,
        },
    )
    rates: Final = _billed_rates(
        model_info=info,
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=3, total_tokens=prompt_tokens + 3),
    )
    assert rates.input_cost_per_token == (0.005 if prompt_tokens > 200_000 else 0.001)
    assert rates.output_cost_per_token == (
        higher_rate if prompt_tokens > 512_000 else 0.006 if prompt_tokens > 200_000 else 0.002
    )
    assert rates.cache_creation_input_token_cost == (0.007 if prompt_tokens > 200_000 else 0.004)
    assert rates.cache_read_input_token_cost == (higher_rate if prompt_tokens > 512_000 else 0.003)


def test_threshold_keys_exclude_service_tier_variants():
    from typing import cast

    from litellm.types.utils import ModelInfo, Usage

    # The service-tier-suffixed above-threshold key must be excluded from
    # threshold detection. The _priority variant has a higher threshold (300k),
    # so if it were not excluded it would sort first and drive a 9e-6 rate for
    # this non-tier request. With the exclusion only the standard 200k key
    # applies, giving 3e-6.
    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_200k_tokens": 3e-6,
            "input_cost_per_token_above_300k_tokens_priority": 9e-6,
            "output_cost_per_token": 2e-6,
        },
    )
    usage = Usage(prompt_tokens=350_000, completion_tokens=1_000, total_tokens=351_000)
    assert _billed_rates(model_info=model_info, usage=usage).input_cost_per_token == 3e-6


@pytest.mark.parametrize(
    "model,custom_llm_provider,reasoning_tokens,cached_tokens",
    [
        ("gemini-2.5-flash", "vertex_ai", 3114, 100),
        ("o3", "openai", 500, 200),
        ("azure/gpt-5", "azure", 300, 150),
        ("us.amazon.nova-2-lite-v1:0", "bedrock", 120, 80),
        ("perplexity/sonar-reasoning", "perplexity", 400, 0),
        ("cerebras/qwen-3-32b", "cerebras", 250, 0),
    ],
)
def test_token_type_cost_breakdown_is_provider_agnostic(
    _local_model_cost_map, model, custom_llm_provider, reasoning_tokens, cached_tokens
):
    """
    Reasoning and cache-read costs must be surfaced for every provider that reports
    those tokens, regardless of which cost calculator the provider routes through
    (Perplexity, Cerebras, Dashscope bypass generic_cost_per_token entirely).

    Cache tokens always land in prompt_tokens_details.cached_tokens, so reading from
    there - not the top-level cache_read_input_tokens attribute the old breakdown code
    relied on - is what makes Vertex/OpenAI/Azure cache costs show up at all.
    """

    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=2000,
        total_tokens=3000,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            reasoning_tokens=reasoning_tokens, text_tokens=2000 - reasoning_tokens
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens, text_tokens=1000 - cached_tokens),
    )

    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider=custom_llm_provider, usage=usage)

    model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    reasoning_rate = model_info.get("output_cost_per_reasoning_token") or model_info["output_cost_per_token"]
    cache_read_rate = model_info.get("cache_read_input_token_cost") or 0.0

    assert breakdown.reasoning_cost == pytest.approx(reasoning_tokens * reasoning_rate)
    assert breakdown.cache_read_cost == pytest.approx(cached_tokens * cache_read_rate)


def test_token_type_cost_breakdown_includes_cache_creation_from_top_level_usage(_local_model_cost_map):
    """
    Bedrock/Anthropic report cache tokens as top-level usage fields; the Usage
    constructor maps them onto prompt_tokens_details, so the breakdown must still
    pick up both cache-read and cache-creation costs.
    """

    model = "anthropic.claude-3-5-haiku-20241022-v1:0"
    usage = Usage(
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550,
        cache_creation_input_tokens=300,
        cache_read_input_tokens=120,
    )

    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider="bedrock", usage=usage)

    model_info = litellm.get_model_info(model=model, custom_llm_provider="bedrock")
    assert breakdown.cache_creation_cost == pytest.approx(300 * model_info["cache_creation_input_token_cost"])
    assert breakdown.cache_read_cost == pytest.approx(120 * model_info["cache_read_input_token_cost"])


def test_token_type_cost_breakdown_reads_cache_write_tokens(_local_model_cost_map):
    """
    Some OpenAI-compatible providers (e.g. kimi-k2) report cache-write tokens under
    `cache_write_tokens` rather than `cache_creation_tokens`. The breakdown must read
    it the same way the total-cost normalization does, so the two agree.
    """

    model = "anthropic.claude-3-5-haiku-20241022-v1:0"
    usage = Usage(
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=300),
    )

    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider="bedrock", usage=usage)
    model_info = litellm.get_model_info(model=model, custom_llm_provider="bedrock")
    assert breakdown.cache_creation_cost == pytest.approx(300 * model_info["cache_creation_input_token_cost"])


def test_generic_cost_per_token_openai_cache_write_tokens_gpt_5_6(_local_model_cost_map):
    """
    Regression: OpenAI gpt-5.6 reports cache-write tokens under
    prompt_tokens_details.cache_write_tokens (not the Anthropic cache_creation_tokens
    name). Those tokens must be billed at the cache-write rate rather than the plain
    input rate. Customer report: cache creation tokens were never counted for the
    GPT-5.6 series, so cost was undercounted on cache-write requests.
    """

    model = "gpt-5.6"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=10,
        total_tokens=1010,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=800),
    )

    assert usage.prompt_tokens_details.cache_write_tokens == 800
    assert usage.prompt_tokens_details.cache_creation_tokens == 800

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    expected_prompt = (1000 - 800) * info["input_cost_per_token"] + 800 * info["cache_creation_input_token_cost"]
    assert prompt_cost == pytest.approx(expected_prompt)
    assert info["cache_creation_input_token_cost"] > info["input_cost_per_token"]
    assert prompt_cost > 1000 * info["input_cost_per_token"]


def test_generic_cost_per_token_backs_out_cache_write_tokens_from_text_tokens(_local_model_cost_map):
    """
    Regression for #34801: when a provider reports text_tokens covering the whole
    prompt alongside cache-write tokens (and no cache reads), the cache-write tokens
    must be backed out of the text total instead of being billed twice.
    """

    model = "gpt-5.6"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=10,
        total_tokens=1010,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=800, text_tokens=1000),
    )

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    expected_prompt = 200 * info["input_cost_per_token"] + 800 * info["cache_creation_input_token_cost"]
    assert prompt_cost == pytest.approx(expected_prompt)


def test_token_type_cost_breakdown_reconciles_with_generic_total(_local_model_cost_map):
    """
    Both-ways check: the reasoning subset must sum with the remaining (text) output
    cost to exactly the completion total, and the cache-read subset with the remaining
    input cost to exactly the prompt total, as computed by generic_cost_per_token.
    A mismatch here would mean the breakdown misrepresents what was actually billed.
    """

    model = "gemini-2.5-flash"
    custom_llm_provider = "vertex_ai"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=2000,
        total_tokens=3000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=1200, text_tokens=800),
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=300, text_tokens=700),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model=model, usage=usage, custom_llm_provider=custom_llm_provider
    )
    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider=custom_llm_provider, usage=usage)

    model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    text_output_cost = 800 * model_info["output_cost_per_token"]
    text_input_cost = 700 * model_info["input_cost_per_token"]

    assert text_output_cost + breakdown.reasoning_cost == pytest.approx(completion_cost)
    assert text_input_cost + breakdown.cache_read_cost == pytest.approx(prompt_cost)


def _custom_priced_usage() -> Usage:
    return Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=800, cache_creation_tokens=100),
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200),
    )


def test_token_type_cost_breakdown_prices_custom_pricing_from_its_flat_rates():
    """
    A custom-priced deployment, usually absent from the cost map, used to get zero cache and
    reasoning lines while its total already billed cache tokens at the custom cache rates.
    The lines must come from the same flat rates: a configured cache rate, else the input
    rate for cache tokens and the output rate for reasoning tokens.
    """
    from litellm.types.utils import CostPerToken

    breakdown = get_token_type_cost_breakdown(
        model="openai/onprem-model",
        custom_llm_provider="openai",
        usage=_custom_priced_usage(),
        custom_cost_per_token=CostPerToken(
            input_cost_per_token=1e-6, output_cost_per_token=2e-6, cache_read_input_token_cost=1e-7
        ),
    )

    assert breakdown.cache_read_cost == pytest.approx(800 * 1e-7)
    assert breakdown.cache_creation_cost == pytest.approx(100 * 1e-6)
    assert breakdown.reasoning_cost == pytest.approx(200 * 2e-6)


def test_token_type_cost_breakdown_reconciles_with_custom_pricing_totals():
    from litellm.cost.dispatch import cost_per_token
    from litellm.types.utils import CostPerToken

    usage = _custom_priced_usage()
    custom_cost_per_token = CostPerToken(
        input_cost_per_token=1e-6,
        output_cost_per_token=2e-6,
        cache_read_input_token_cost=1e-7,
        cache_creation_input_token_cost=1.25e-6,
    )

    prompt_cost, completion_cost = cost_per_token(
        model="openai/onprem-model",
        custom_llm_provider="openai",
        prompt_tokens=1000,
        completion_tokens=500,
        usage_object=usage,
        custom_cost_per_token=custom_cost_per_token,
    )
    breakdown = get_token_type_cost_breakdown(
        model="openai/onprem-model",
        custom_llm_provider="openai",
        usage=usage,
        custom_cost_per_token=custom_cost_per_token,
    )

    assert 100 * 1e-6 + breakdown.cache_read_cost + breakdown.cache_creation_cost == pytest.approx(prompt_cost)
    assert 300 * 2e-6 + breakdown.reasoning_cost == pytest.approx(completion_cost)


def test_billed_token_rates_follow_the_token_tier_the_breakdown_bills_at(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "tiered-cache-model",
        {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 15e-6,
            "cache_read_input_token_cost": 3e-7,
            "cache_creation_input_token_cost": 3.75e-6,
            "input_cost_per_token_above_200k_tokens": 6e-6,
            "output_cost_per_token_above_200k_tokens": 3e-5,
            "cache_read_input_token_cost_above_200k_tokens": 6e-7,
            "cache_creation_input_token_cost_above_200k_tokens": 7.5e-6,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    usage = Usage(
        prompt_tokens=250_000,
        completion_tokens=1_000,
        total_tokens=251_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=200_000, cache_creation_tokens=10_000),
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200),
    )

    rates = get_billed_token_rates(model="tiered-cache-model", custom_llm_provider="openai", usage=usage)
    breakdown = get_token_type_cost_breakdown(model="tiered-cache-model", custom_llm_provider="openai", usage=usage)

    assert rates == BilledTokenRates(
        input_cost_per_token=6e-6,
        output_cost_per_token=3e-5,
        cache_read_input_token_cost=6e-7,
        cache_read_input_audio_token_cost=6e-7,
        cache_creation_input_token_cost=7.5e-6,
        cache_creation_input_token_cost_by_ttl={"1hr": 1.2e-5, "12hr": 7.5e-6},
        output_cost_per_reasoning_token=3e-5,
    )
    assert breakdown.cache_read_cost == pytest.approx(200_000 * rates.cache_read_input_token_cost)
    assert breakdown.cache_creation_cost == pytest.approx(10_000 * rates.cache_creation_input_token_cost)
    assert breakdown.reasoning_cost == pytest.approx(200 * rates.output_cost_per_reasoning_token)


def test_a_pinned_billing_time_prices_the_totals_and_the_reported_rates_at_one_moment(monkeypatch):
    """Totals and reported rates resolve off-peak pricing on separate paths that each read the
    clock, so a window opening between the two reads used to leave them describing one request
    at two different prices. Pinned, both must answer for the pinned moment."""
    monkeypatch.setitem(
        litellm.model_cost,
        "off-peak-model",
        {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 15e-6,
            "off_peak_pricing": {
                "hours_utc": "02:00-03:00",
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 5e-6,
            },
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    with pinned_billing_time(datetime(2026, 1, 1, 2, 30, tzinfo=timezone.utc)):
        off_peak_prompt_cost, off_peak_completion_cost = generic_cost_per_token(
            model="off-peak-model", usage=usage, custom_llm_provider="openai"
        )
        off_peak_rates = get_billed_token_rates(model="off-peak-model", custom_llm_provider="openai", usage=usage)
    with pinned_billing_time(datetime(2026, 1, 1, 12, 30, tzinfo=timezone.utc)):
        peak_prompt_cost, peak_completion_cost = generic_cost_per_token(
            model="off-peak-model", usage=usage, custom_llm_provider="openai"
        )
        peak_rates = get_billed_token_rates(model="off-peak-model", custom_llm_provider="openai", usage=usage)

    assert off_peak_rates.input_cost_per_token == pytest.approx(1e-6)
    assert peak_rates.input_cost_per_token == pytest.approx(3e-6)
    assert off_peak_prompt_cost == pytest.approx(1000 * off_peak_rates.input_cost_per_token)
    assert off_peak_completion_cost == pytest.approx(500 * off_peak_rates.output_cost_per_token)
    assert peak_prompt_cost == pytest.approx(1000 * peak_rates.input_cost_per_token)
    assert peak_completion_cost == pytest.approx(500 * peak_rates.output_cost_per_token)


def test_the_token_type_breakdown_carries_the_rates_it_billed_at(monkeypatch):
    """Callers that report both the lines and the rates read the rates off the breakdown rather than
    resolving them a second time, so the breakdown has to hand back exactly what it billed at."""
    monkeypatch.setitem(
        litellm.model_cost,
        "xai/tiered-model",
        {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 15e-6,
            "cache_read_input_token_cost": 3e-7,
            "input_cost_per_token_above_200k_tokens": 6e-6,
            "output_cost_per_token_above_200k_tokens": 3e-5,
            "cache_read_input_token_cost_above_200k_tokens": 6e-7,
            "litellm_provider": "xai",
            "mode": "chat",
        },
    )
    usage = Usage(
        prompt_tokens=200_000,
        completion_tokens=1_000,
        total_tokens=201_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=100_000),
    )

    breakdown = get_token_type_cost_breakdown(model="xai/tiered-model", custom_llm_provider="xai", usage=usage)

    assert breakdown.rates == get_billed_token_rates(model="xai/tiered-model", custom_llm_provider="xai", usage=usage)
    assert breakdown.rates.cache_read_input_token_cost == pytest.approx(6e-7)
    assert breakdown.cache_read_cost == pytest.approx(100_000 * breakdown.rates.cache_read_input_token_cost)


def test_the_token_type_breakdown_reports_no_rates_for_an_unpriced_model():
    usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    breakdown = get_token_type_cost_breakdown(model="no-such-model-anywhere", custom_llm_provider="openai", usage=usage)

    assert breakdown.rates is None


def test_billed_token_rates_are_none_for_an_unpriced_model():
    usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    assert get_billed_token_rates(model="no-such-model-anywhere", custom_llm_provider="openai", usage=usage) is None


def test_token_type_cost_breakdown_zero_without_special_tokens(_local_model_cost_map):

    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    breakdown = get_token_type_cost_breakdown(model="gpt-4o", custom_llm_provider="openai", usage=usage)

    assert (breakdown.reasoning_cost, breakdown.cache_read_cost, breakdown.cache_creation_cost) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "raw_usage, expect_read, expect_write",
    [
        (
            {
                "input_tokens": 5000,
                "output_tokens": 10,
                "total_tokens": 5010,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4012},
            },
            False,
            True,
        ),
        (
            {
                "input_tokens": 5000,
                "output_tokens": 10,
                "total_tokens": 5010,
                "input_tokens_details": {"cached_tokens": 4012, "cache_write_tokens": 0},
            },
            True,
            False,
        ),
    ],
)
def test_token_type_cost_breakdown_openai_responses_api_cache_write_read(
    _local_model_cost_map, raw_usage, expect_read, expect_write
):
    """Regression for #34309: OpenAI Responses API reports cache tokens under
    input_tokens_details.{cached_tokens, cache_write_tokens}, not the Anthropic-style
    top-level cache_creation_input_tokens. The itemized breakdown must still populate
    cache_read_cost / cache_creation_cost from the transformed usage."""
    from litellm.responses.utils import ResponseAPILoggingUtils

    model = "gpt-5.6"
    usage = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(raw_usage)

    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider="openai", usage=usage)

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    if expect_write:
        assert breakdown.cache_creation_cost == pytest.approx(4012 * info["cache_creation_input_token_cost"])
        assert breakdown.cache_creation_cost > 0
        assert breakdown.cache_read_cost == 0.0
    if expect_read:
        assert breakdown.cache_read_cost == pytest.approx(4012 * info["cache_read_input_token_cost"])
        assert breakdown.cache_read_cost > 0
        assert breakdown.cache_creation_cost == 0.0


def test_token_type_cost_breakdown_handles_unknown_model_gracefully():
    """A model with no pricing must yield zeros, never raise."""
    breakdown = get_token_type_cost_breakdown(
        model="this-model-does-not-exist-anywhere",
        custom_llm_provider="openai",
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=5),
        ),
    )
    assert (breakdown.reasoning_cost, breakdown.cache_read_cost, breakdown.cache_creation_cost) == (0.0, 0.0, 0.0)


def test_token_type_cost_breakdown_applies_regional_uplift(_local_model_cost_map):
    """
    Regional OpenAI hosts (eu./us.) apply a flat uplift to every token cost. The
    per-type breakdown must apply the same uplift via data_residency so it stays
    reconciled with the uplifted input_cost/output_cost totals, instead of being
    logged at the base rate.
    """

    model = "gpt-5.4"
    custom_llm_provider = "openai"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200, text_tokens=300),
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400, text_tokens=600),
    )

    model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    uplift = model_info["regional_processing_uplift_multiplier_eu"]
    assert uplift > 1.0

    base = get_token_type_cost_breakdown(model=model, custom_llm_provider=custom_llm_provider, usage=usage)
    eu = get_token_type_cost_breakdown(
        model=model,
        custom_llm_provider=custom_llm_provider,
        usage=usage,
        data_residency="eu",
    )

    assert eu.reasoning_cost == pytest.approx(base.reasoning_cost * uplift)
    assert eu.cache_read_cost == pytest.approx(base.cache_read_cost * uplift)

    # The uplifted breakdown must still reconcile with the uplifted totals.
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        data_residency="eu",
    )
    text_output_cost = 300 * model_info["output_cost_per_token"] * uplift
    text_input_cost = 600 * model_info["input_cost_per_token"] * uplift
    assert text_output_cost + eu.reasoning_cost == pytest.approx(completion_cost)
    assert text_input_cost + eu.cache_read_cost == pytest.approx(prompt_cost)


def test_token_type_cost_breakdown_applies_vertex_regional_uplift(_local_model_cost_map):
    """
    Non-global Vertex endpoints apply a flat 1.1x uplift to every token cost. The
    per-type breakdown must apply the same uplift via vertex_location so it stays
    reconciled with the uplifted input_cost/output_cost totals, instead of being
    logged at the global rate.
    """

    model = "claude-haiku-4-5@20251001"
    custom_llm_provider = "vertex_ai"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400, text_tokens=600),
    )

    model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    uplift = model_info["regional_endpoint_uplift_multiplier"]
    assert uplift > 1.0

    base = get_token_type_cost_breakdown(model=model, custom_llm_provider=custom_llm_provider, usage=usage)
    regional = get_token_type_cost_breakdown(
        model=model,
        custom_llm_provider=custom_llm_provider,
        usage=usage,
        vertex_location="us-east5",
    )

    assert base.cache_read_cost > 0
    assert regional.cache_read_cost == pytest.approx(base.cache_read_cost * uplift)

    # The uplifted breakdown must still reconcile with the uplifted totals.
    prompt_cost, _completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        vertex_location="us-east5",
    )
    text_input_cost = 600 * model_info["input_cost_per_token"] * uplift
    assert text_input_cost + regional.cache_read_cost == pytest.approx(prompt_cost)


def test_token_type_cost_breakdown_applies_anthropic_geo_multiplier(_local_model_cost_map, monkeypatch):
    """
    Anthropic's regional (geo) uplift lives in provider_specific_entry and is
    applied to every token type in the totals, so the per-type breakdown must
    scale its cache and reasoning line items by it too. Otherwise the logged
    cache costs stay at the base rate and the cache uplift is misattributed to
    plain input for exactly the cache-heavy regional traffic the uplift targets.
    """
    from litellm.cost.chat.providers.anthropic import (
        cost_per_token as anthropic_cost_per_token,
    )

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    model = "claude-test-geo-breakdown-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 5e-6,
                "output_cost_per_token": 25e-6,
                "cache_creation_input_token_cost": 6.25e-6,
                "cache_read_input_token_cost": 0.5e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
                "provider_specific_entry": {"us": 1.1},
            }
        }
    )

    def make_usage() -> Usage:
        return Usage(
            prompt_tokens=10_000,
            completion_tokens=500,
            total_tokens=10_500,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=2_000,
                cache_creation_tokens=6_000,
            ),
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200, text_tokens=300),
        )

    base_usage = make_usage()
    geo_usage = make_usage()
    geo_usage.inference_geo = "us"

    base = get_token_type_cost_breakdown(model=model, custom_llm_provider="anthropic", usage=base_usage)
    geo = get_token_type_cost_breakdown(model=model, custom_llm_provider="anthropic", usage=geo_usage)

    assert base.cache_read_cost == pytest.approx(2_000 * 0.5e-6)
    assert base.cache_creation_cost == pytest.approx(6_000 * 6.25e-6)
    assert geo.cache_read_cost == pytest.approx(base.cache_read_cost * 1.1)
    assert geo.cache_creation_cost == pytest.approx(base.cache_creation_cost * 1.1)
    assert geo.reasoning_cost == pytest.approx(base.reasoning_cost * 1.1)

    # The uplifted breakdown must still reconcile with the uplifted totals.
    prompt_cost, completion_cost = anthropic_cost_per_token(model=model, usage=geo_usage)
    text_input_cost = 2_000 * 5e-6 * 1.1
    text_output_cost = 300 * 25e-6 * 1.1
    assert text_input_cost + geo.cache_read_cost + geo.cache_creation_cost == pytest.approx(prompt_cost)
    assert text_output_cost + geo.reasoning_cost == pytest.approx(completion_cost)


@pytest.mark.parametrize("has_image", [False, True])
@pytest.mark.parametrize("thoughts", [0, 40])
@pytest.mark.parametrize("gemini_usage", [False, True])
@pytest.mark.parametrize("explicit_breakdown", [False, True])
def test_image_response_unitemized_output_uses_returned_images(
    has_image: bool, thoughts: int, gemini_usage: bool, explicit_breakdown: bool
) -> None:
    prices: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 3e-6,
        "output_cost_per_image_token": 7e-5,
    }
    response: Final = ImageResponse(
        data=[ImageObject(b64_json="x")] if has_image else [],
        usage=transform_gemini_image_usage(
            {
                "promptTokenCount": 5,
                "candidatesTokenCount": 25,
                "thoughtsTokenCount": thoughts,
                "totalTokenCount": 30 + thoughts,
                **({"candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 25}]} if explicit_breakdown else {}),
            }
        )
        if gemini_usage
        else ImageUsage(
            input_tokens=5,
            input_tokens_details=ImageUsageInputTokensDetails(text_tokens=5, image_tokens=0),
            output_tokens=25 + thoughts,
            total_tokens=30 + thoughts,
            **(
                {"output_tokens_details": {"text_tokens": 25, "image_tokens": 0, "reasoning_tokens": thoughts}}
                if explicit_breakdown
                else {"output_tokens_details": {"reasoning_tokens": thoughts}}
            ),
        ),
    )
    expected_output_rate: Final = 7e-5 if has_image and not explicit_breakdown else 3e-6
    assert calculate_image_response_cost_from_usage(
        model="gemini-image-test", image_response=response, custom_llm_provider="gemini", model_info=prices
    ) == pytest.approx(5 * 2e-6 + 25 * expected_output_rate + thoughts * 3e-6)


@pytest.mark.parametrize("details_as_dict", [True, False])
def test_image_response_input_image_tokens_priced_at_image_rate(details_as_dict):
    """
    Image input tokens must be priced at input_cost_per_image_token even when
    input_tokens_details is a plain dict, as in OpenAI image edit responses.

    Regression test: dict-shaped input_tokens_details was read with getattr(),
    which returns None for dicts, so image input tokens silently fell back to
    the text input rate (e.g. $5/M instead of $8/M for gpt-image-2).
    """
    from unittest.mock import patch

    from litellm.cost.shared.image_token_cost import calculate_image_response_cost_from_usage
    from litellm.types.utils import Usage

    mock_model_info = {
        "input_cost_per_token": 5e-6,
        "input_cost_per_image_token": 8e-6,
        "output_cost_per_image_token": 3e-5,
    }

    input_details = {"text_tokens": 19, "image_tokens": 512}
    image_response = ImageResponse(data=[ImageObject(b64_json="x")])
    # Mirror the usage shape of a real OpenAI images.edit response:
    # a Usage object carrying input_tokens/output_tokens with detail dicts.
    image_response.usage = Usage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=689,
        input_tokens=531,
        input_tokens_details=(input_details if details_as_dict else ImageUsageInputTokensDetails(**input_details)),
        output_tokens=158,
        output_tokens_details={"image_tokens": 158, "text_tokens": 0},
    )

    with patch(
        "litellm.cost.shared.image_token_cost.get_model_info",
        return_value=mock_model_info,
    ):
        cost = calculate_image_response_cost_from_usage(
            model="gpt-image-2",
            image_response=image_response,
            custom_llm_provider="openai",
        )

    expected = 19 * 5e-6 + 512 * 8e-6 + 158 * 3e-5
    assert cost is not None
    assert round(cost, 12) == round(expected, 12)


_IMAGE_CACHE_TEXT_RATE: Final = 5e-6
_IMAGE_CACHE_IMAGE_RATE: Final = 8e-6
_IMAGE_CACHE_CACHED_TEXT_RATE: Final = 1.25e-6
_IMAGE_CACHE_CACHED_IMAGE_RATE: Final = 2e-6
_IMAGE_CACHE_OUTPUT_IMAGE_RATE: Final = 3e-5
_IMAGE_CACHE_PRICES: Final[ModelInfo] = {
    "input_cost_per_token": _IMAGE_CACHE_TEXT_RATE,
    "input_cost_per_image_token": _IMAGE_CACHE_IMAGE_RATE,
    "cache_read_input_token_cost": _IMAGE_CACHE_CACHED_TEXT_RATE,
    "cache_read_input_image_token_cost": _IMAGE_CACHE_CACHED_IMAGE_RATE,
    "output_cost_per_token": 1e-5,
    "output_cost_per_image_token": _IMAGE_CACHE_OUTPUT_IMAGE_RATE,
}
_UNSPLIT_PARTIAL_CACHE_INPUT: Final = 5 * _IMAGE_CACHE_IMAGE_RATE + 5 * _IMAGE_CACHE_CACHED_TEXT_RATE


@pytest.mark.parametrize("details_as_dict", [False, True])
@pytest.mark.parametrize(
    ("cached_tokens", "cached_details", "expected_input_cost"),
    (
        (0, None, 4 * _IMAGE_CACHE_TEXT_RATE + 6 * _IMAGE_CACHE_IMAGE_RATE),
        (10, None, 4 * _IMAGE_CACHE_CACHED_TEXT_RATE + 6 * _IMAGE_CACHE_CACHED_IMAGE_RATE),
        (
            5,
            {"text_tokens": 2, "image_tokens": 3},
            2 * _IMAGE_CACHE_TEXT_RATE
            + 3 * _IMAGE_CACHE_IMAGE_RATE
            + 2 * _IMAGE_CACHE_CACHED_TEXT_RATE
            + 3 * _IMAGE_CACHE_CACHED_IMAGE_RATE,
        ),
        (5, None, _UNSPLIT_PARTIAL_CACHE_INPUT),
        (5, {}, _UNSPLIT_PARTIAL_CACHE_INPUT),
        (5, {"text_tokens": 2}, _UNSPLIT_PARTIAL_CACHE_INPUT),
        (10, {}, 4 * _IMAGE_CACHE_CACHED_TEXT_RATE + 6 * _IMAGE_CACHE_CACHED_IMAGE_RATE),
        (10, {"text_tokens": 4}, 4 * _IMAGE_CACHE_CACHED_TEXT_RATE + 6 * _IMAGE_CACHE_CACHED_IMAGE_RATE),
    ),
    ids=(
        "uncached",
        "fully_cached",
        "partial_modality_cache",
        "partial_cache_without_split",
        "partial_cache_empty_split",
        "partial_cache_incomplete_split",
        "fully_cached_empty_split",
        "fully_cached_incomplete_split",
    ),
)
def test_image_response_bills_cached_input_at_its_modality_rate_and_an_unsplit_cache_at_the_text_rate(
    details_as_dict: bool,
    cached_tokens: int,
    cached_details: dict[str, int] | None,
    expected_input_cost: float,
) -> None:
    input_details: Final[dict[str, object]] = {
        "text_tokens": 4,
        "image_tokens": 6,
        "cached_tokens": cached_tokens,
        **({"cached_tokens_details": dict(cached_details)} if cached_details is not None else {}),
    }
    response: Final = ImageResponse(data=[ImageObject(b64_json="x")])
    response.usage = (
        Usage(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=20,
            input_tokens=10,
            output_tokens=10,
            input_tokens_details=input_details,
            output_tokens_details={"image_tokens": 10, "text_tokens": 0},
        )
        if details_as_dict
        else ImageUsage(
            input_tokens=10,
            output_tokens=10,
            total_tokens=20,
            input_tokens_details=ImageUsageInputTokensDetails.model_validate(input_details),
            output_tokens_details={"image_tokens": 10, "text_tokens": 0},
        )
    )

    cost: Final = calculate_image_response_cost_from_usage(
        model="gpt-image-cache-probe",
        image_response=response,
        custom_llm_provider="openai",
        model_info=_IMAGE_CACHE_PRICES,
        infer_full_cache_split=True,
    )

    assert cost == pytest.approx(expected_input_cost + 10 * _IMAGE_CACHE_OUTPUT_IMAGE_RATE)


def _image_cache_cost(input_details: dict[str, object]) -> float:
    response: Final = ImageResponse(data=[ImageObject(b64_json="x")])
    response.usage = Usage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=20,
        input_tokens=10,
        output_tokens=10,
        input_tokens_details=input_details,
        output_tokens_details={"image_tokens": 10, "text_tokens": 0},
    )
    cost: Final = calculate_image_response_cost_from_usage(
        model="gpt-image-cache-probe",
        image_response=response,
        custom_llm_provider="openai",
        model_info=_IMAGE_CACHE_PRICES,
        infer_full_cache_split=True,
    )
    assert cost is not None
    return cost


def test_image_response_bills_a_full_cache_at_the_text_rate_when_modality_counts_fall_short() -> None:
    cost: Final = _image_cache_cost(
        {"text_tokens": 3, "image_tokens": 3, "cached_tokens": 10},
    )
    assert cost == pytest.approx(10 * _IMAGE_CACHE_CACHED_TEXT_RATE + 10 * _IMAGE_CACHE_OUTPUT_IMAGE_RATE)


def test_image_response_discounts_a_complete_image_only_cache_split() -> None:
    cost: Final = _image_cache_cost(
        {
            "text_tokens": 4,
            "image_tokens": 6,
            "cached_tokens": 6,
            "cached_tokens_details": {"image_tokens": 6},
        },
    )
    assert cost == pytest.approx(
        4 * _IMAGE_CACHE_TEXT_RATE + 6 * _IMAGE_CACHE_CACHED_IMAGE_RATE + 10 * _IMAGE_CACHE_OUTPUT_IMAGE_RATE
    )


GEMINI_DAY0_LAUNCH_PRICING = [
    ("gemini-3.6-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini/gemini-3.6-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("vertex_ai/gemini-3.6-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini-3.5-flash-lite", 3e-07, 2.5e-06, 3e-08),
    ("gemini/gemini-3.5-flash-lite", 3e-07, 2.5e-06, 3e-08),
    ("vertex_ai/gemini-3.5-flash-lite", 3e-07, 2.5e-06, 3e-08),
]


GEMINI_36_FLASH_SERVICE_TIER_PRICING = [
    (None, 7.5e-07, 3.75e-06, 7.5e-08),
    ("flex", 3.75e-07, 1.875e-06, 3.75e-08),
    ("priority", 1.35e-06, 6.75e-06, 1.35e-07),
]


GEMINI_35_FLASH_LITE_TIER_RATES_BY_SURFACE = [
    ("gemini", None, 3e-07, 2.5e-06, 3e-08),
    ("gemini", "flex", 1.5e-07, 1.25e-06, 2e-08),
    ("gemini", "priority", 5.4e-07, 4.5e-06, 5e-08),
    ("vertex_ai", None, 3e-07, 2.5e-06, 3e-08),
    ("vertex_ai", "flex", 1.5e-07, 1.25e-06, 1.5e-08),
    ("vertex_ai", "priority", 5.4e-07, 4.5e-06, 5.4e-08),
]


def test_fast_service_tier_is_case_insensitive(_local_model_cost_map):
    from litellm.types.utils import Usage

    usage = Usage(prompt_tokens=1_000, completion_tokens=500)

    assert generic_cost_per_token(
        model="gpt-5.6-sol", usage=usage, custom_llm_provider="openai", service_tier="FAST"
    ) == generic_cost_per_token(model="gpt-5.6-sol", usage=usage, custom_llm_provider="openai", service_tier="fast")


def test_priority_reasoning_tokens_bill_at_the_priority_output_rate(_local_model_cost_map):
    """Regression: gemini-3.5-flash publishes priority output pricing but no priority
    reasoning key, so reasoning tokens under priority/fast were billed at the standard
    output_cost_per_reasoning_token instead of following the tier's output rate."""
    from litellm.types.utils import Usage

    usage = Usage(
        prompt_tokens=1_000,
        completion_tokens=5_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=4_000),
    )

    model_info = litellm.get_model_info(model="gemini-3.5-flash", custom_llm_provider="gemini")
    standard_output_rate = model_info["output_cost_per_token"]
    standard_reasoning_rate = model_info["output_cost_per_reasoning_token"]
    priority_output_rate = model_info["output_cost_per_token_priority"]
    assert priority_output_rate is not None
    assert priority_output_rate != standard_reasoning_rate

    standard = generic_cost_per_token(
        model="gemini-3.5-flash", usage=usage, custom_llm_provider="gemini", service_tier=None
    )
    priority = generic_cost_per_token(
        model="gemini-3.5-flash", usage=usage, custom_llm_provider="gemini", service_tier="priority"
    )
    fast = generic_cost_per_token(
        model="gemini-3.5-flash", usage=usage, custom_llm_provider="gemini", service_tier="fast"
    )

    assert standard[1] == pytest.approx(1_000 * standard_output_rate + 4_000 * standard_reasoning_rate, rel=1e-9)
    assert priority[1] == pytest.approx(5_000 * priority_output_rate, rel=1e-9)
    assert fast == priority


def test_explicit_tier_reasoning_key_wins_over_the_tier_output_rate():
    from litellm.types.utils import Usage

    model_info = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "output_cost_per_reasoning_token": 6e-06,
        "input_cost_per_token_priority": 2e-06,
        "output_cost_per_token_priority": 8e-06,
        "output_cost_per_reasoning_token_priority": 1.2e-05,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=600),
    )

    _, completion_cost = generic_cost_per_token(
        model="synthetic-model",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        model_info=model_info,
    )

    assert completion_cost == pytest.approx(400 * 8e-06 + 600 * 1.2e-05, rel=1e-9)


def test_null_tier_reasoning_key_falls_back_to_the_tier_output_rate():
    """get_model_info dumps every ModelInfo field, so an unpublished tier reasoning key
    arrives as an explicit None and must not shadow the tier output rate."""
    from litellm.types.utils import Usage

    model_info = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "output_cost_per_reasoning_token": 6e-06,
        "output_cost_per_reasoning_token_priority": None,
        "input_cost_per_token_priority": 2e-06,
        "output_cost_per_token_priority": 8e-06,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=600),
    )

    _, completion_cost = generic_cost_per_token(
        model="synthetic-model",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        model_info=model_info,
    )

    assert completion_cost == pytest.approx(1_000 * 8e-06, rel=1e-9)


def test_tier_request_without_tier_pricing_keeps_the_standard_reasoning_rate():
    from litellm.types.utils import Usage

    model_info = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "output_cost_per_reasoning_token": 6e-06,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=600),
    )

    _, completion_cost = generic_cost_per_token(
        model="synthetic-model",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        model_info=model_info,
    )

    assert completion_cost == pytest.approx(400 * 4e-06 + 600 * 6e-06, rel=1e-9)


GEMINI_37_FLASH_LAUNCH_PRICING = [
    ("gemini-3.7-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini/gemini-3.7-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("vertex_ai/gemini-3.7-flash", 7.5e-07, 3.75e-06, 7.5e-08),
]


GEMINI_38_FLASH_LAUNCH_PRICING = [
    ("gemini-3.8-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini/gemini-3.8-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("vertex_ai/gemini-3.8-flash", 7.5e-07, 3.75e-06, 7.5e-08),
]


GEMINI_38_FLASH_FIELDS_SHARED_WITH_37_FLASH = (
    "input_cost_per_token",
    "output_cost_per_token",
    "output_cost_per_reasoning_token",
    "cache_read_input_token_cost",
    "input_cost_per_token_batches",
    "output_cost_per_token_batches",
    "input_cost_per_token_flex",
    "output_cost_per_token_flex",
    "cache_read_input_token_cost_flex",
    "input_cost_per_token_priority",
    "output_cost_per_token_priority",
    "cache_read_input_token_cost_priority",
    "search_context_cost_per_query",
    "google_maps_grounding_cost_per_query",
    "prompt_cache_min_tokens",
    "max_input_tokens",
    "max_output_tokens",
    "supports_reasoning",
    "supports_function_calling",
    "supports_prompt_caching",
    "supports_vision",
    "supports_pdf_input",
    "supports_audio_input",
    "supports_video_input",
    "supports_response_schema",
    "supports_tool_choice",
    "supports_web_search",
    "supports_url_context",
)


@pytest.mark.parametrize(
    ("response_quality", "requested_quality", "expected_cost"),
    [
        (None, "low", 0.04),
        (None, None, 0.06),
        ("high", "low", 0.08),
    ],
)
def test_route_image_generation_cost_falls_back_to_requested_quality(
    monkeypatch, response_quality, requested_quality, expected_cost
):
    def tier(cost):
        return {"litellm_provider": "xai", "mode": "image_generation", "input_cost_per_image": cost}

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "xai/grok-imagine-image-2.0": tier(0.06),
            "low/1024-x-1024/grok-imagine-image-2.0": tier(0.04),
            "high/1024-x-1024/grok-imagine-image-2.0": tier(0.08),
        },
    )
    response = ImageResponse(data=[ImageObject(url="https://example.com/image.png")], quality=response_quality)
    optional_params = {} if requested_quality is None else {"quality": requested_quality}

    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="xai/grok-imagine-image-2.0",
        completion_response=response,
        custom_llm_provider="xai",
        optional_params=optional_params,
        call_type="image_generation",
    )

    assert cost == expected_cost


@pytest.mark.parametrize(
    ("requested_size", "expected_cost"),
    [
        ("1536x1024", 0.05),
        ("1536-x-1024", 0.05),
        ("auto", 0.04),
        (None, 0.04),
    ],
)
def test_route_image_generation_cost_falls_back_to_requested_size(monkeypatch, requested_size, expected_cost):
    def tier(cost):
        return {"litellm_provider": "xai", "mode": "image_generation", "input_cost_per_image": cost}

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "xai/grok-imagine-image-2.0": tier(0.06),
            "low/1024-x-1024/grok-imagine-image-2.0": tier(0.04),
            "low/1536-x-1024/grok-imagine-image-2.0": tier(0.05),
        },
    )
    response = ImageResponse(data=[ImageObject(url="https://example.com/image.png")])
    optional_params = {"quality": "low", **({} if requested_size is None else {"size": requested_size})}

    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="xai/grok-imagine-image-2.0",
        completion_response=response,
        custom_llm_provider="xai",
        optional_params=optional_params,
        call_type="image_generation",
    )

    assert cost == expected_cost


def test_generic_cost_per_token_bills_reasoning_nested_in_text_tokens_once(_local_model_cost_map: None) -> None:
    """
    Realtime usage (OpenAI and Azure) reports output_tokens == text_tokens + audio_tokens with
    reasoning_tokens already counted inside text_tokens, so reasoning must not be billed on top.
    """

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=346,
        completion_tokens=29,
        total_tokens=375,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=152, image_tokens=194, audio_tokens=0, cached_tokens=128
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=29, audio_tokens=0, reasoning_tokens=19),
    )

    prompt_cost, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider="openai", usage=usage)

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    assert completion_cost == pytest.approx(29 * info["output_cost_per_token"])
    assert completion_cost - breakdown.reasoning_cost == pytest.approx(10 * info["output_cost_per_token"])
    assert prompt_cost == pytest.approx(
        24 * info["input_cost_per_token"]
        + 128 * info["cache_read_input_token_cost"]
        + 194 * info["input_cost_per_image_token"]
    )


def test_generic_cost_per_token_keeps_billing_reasoning_reported_beside_text_tokens(
    _local_model_cost_map: None,
) -> None:
    """Providers whose text_tokens exclude reasoning (text + reasoning == completion) stay billed in full."""

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=44,
        total_tokens=144,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=25, audio_tokens=0, reasoning_tokens=19),
    )

    _, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    assert completion_cost == pytest.approx(44 * info["output_cost_per_token"])


def test_generic_cost_per_token_strips_only_the_reasoning_share_when_text_over_reports(
    _local_model_cost_map: None,
) -> None:
    """Text over-reported past the reasoning share keeps its extra tokens billed; only the nested reasoning is netted out."""

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=100,
        total_tokens=220,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=100, audio_tokens=70, reasoning_tokens=10),
    )

    _, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider="openai", usage=usage)

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    assert breakdown.reasoning_cost == pytest.approx(10 * info["output_cost_per_token"])
    assert completion_cost == pytest.approx(
        100 * info["output_cost_per_token"] + 70 * info["output_cost_per_audio_token"]
    )


def test_generic_cost_per_token_bills_nested_reasoning_once_beside_audio_output(_local_model_cost_map: None) -> None:
    """Audio-output realtime usage nests reasoning inside text_tokens next to audio_tokens; text is billed net of it."""

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=100,
        total_tokens=220,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=30, audio_tokens=70, reasoning_tokens=20),
    )

    _, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    breakdown = get_token_type_cost_breakdown(model=model, custom_llm_provider="openai", usage=usage)

    info = litellm.get_model_info(model=model, custom_llm_provider="openai")
    assert breakdown.reasoning_cost == pytest.approx(20 * info["output_cost_per_token"])
    assert completion_cost == pytest.approx(
        30 * info["output_cost_per_token"] + 70 * info["output_cost_per_audio_token"]
    )


def test_cached_audio_tokens_fall_back_to_cache_read_input_token_cost() -> None:
    model_info: ModelInfo = {
        "input_cost_per_token": 4e-6,
        "input_cost_per_audio_token": 32e-6,
        "cache_read_input_token_cost": 5e-7,
    }
    usage = Usage(
        prompt_tokens=283,
        completion_tokens=0,
        total_tokens=283,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=116,
            audio_tokens=167,
            cached_tokens=192,
            cached_tokens_details={"text_tokens": 64, "audio_tokens": 128},
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="some-realtime-model",
        usage=usage,
        custom_llm_provider="openai",
        model_info=model_info,
    )
    expected = 52 * 4e-6 + 64 * 5e-7 + 39 * 32e-6 + 128 * 5e-7
    assert prompt_cost == pytest.approx(expected)


def test_generic_cost_per_token_bills_cache_creation_at_the_input_rate_without_a_write_price():
    """Azure and OpenAI publish no cache-write price and bill cache writes as ordinary input.
    A deployment priced with only input, output, and cache-read rates must bill the creation
    tokens the provider reports at the input rate, never at 0. The numbers are a cold 7,336-token
    prompt on a deployment that reports all but 3 of them as cache creation."""
    model_info = {
        "input_cost_per_token": 2e-7,
        "output_cost_per_token": 1.25e-6,
        "cache_read_input_token_cost": 2e-8,
    }
    usage = Usage(
        prompt_tokens=7336,
        completion_tokens=23,
        total_tokens=7359,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_creation_tokens=7333),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model="custom-priced-deployment", usage=usage, custom_llm_provider="azure", model_info=model_info
    )

    assert prompt_cost == pytest.approx(7336 * 2e-7)
    assert completion_cost == pytest.approx(23 * 1.25e-6)


@pytest.mark.parametrize(
    ("cache_rates", "current_time", "expected_creation", "expected_creation_1h"),
    (
        pytest.param({}, None, 2e-7, 4e-7, id="no-write-price-uses-the-input-rate"),
        pytest.param(
            {"cache_creation_input_token_cost": 2.5e-7}, None, 2.5e-7, 4e-7, id="no-1h-price-is-twice-the-input-rate"
        ),
        pytest.param({"cache_creation_input_token_cost": 0.0}, None, 0.0, 0.0, id="explicit-zero-stays-zero"),
        pytest.param(
            {"off_peak_pricing": {"hours_utc": "00:00-23:59", "input_cost_per_token": 1e-7}},
            datetime(2026, 9, 14, 12, tzinfo=timezone.utc),
            1e-7,
            2e-7,
            id="no-write-price-uses-the-off-peak-input-rate",
        ),
        pytest.param(
            {
                "off_peak_pricing": {
                    "hours_utc": "00:00-23:59",
                    "input_cost_per_token": 1e-7,
                    "cache_creation_input_token_cost": 3e-7,
                }
            },
            datetime(2026, 9, 14, 12, tzinfo=timezone.utc),
            3e-7,
            1.6 * 3e-7,
            id="no-1h-price-scales-an-off-peak-write-rate-above-the-input-premium",
        ),
        pytest.param(
            {
                "tiered_pricing": [
                    {
                        "range": [0, 128000],
                        "input_cost_per_token": 2e-7,
                        "output_cost_per_token": 1.25e-6,
                        "cache_creation_input_token_cost": 2.5e-7,
                    }
                ],
                "off_peak_pricing": {"hours_utc": "00:00-23:59", "cache_creation_input_token_cost": 2e-7},
            },
            datetime(2026, 9, 14, 12, tzinfo=timezone.utc),
            2e-7,
            4e-7,
            id="tiered-no-1h-price-is-twice-the-tier-input-rate",
        ),
    ),
)
def test_get_token_base_cost_resolves_missing_cache_write_rates_like_the_tiered_path(
    cache_rates: Mapping[str, float | Mapping[str, float | str]],
    current_time: datetime | None,
    expected_creation: float,
    expected_creation_1h: float,
) -> None:
    model_info = {"input_cost_per_token": 2e-7, "output_cost_per_token": 1.25e-6, **cache_rates}
    usage = Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11)

    rates = _billed_rates(model_info, usage, current_time=current_time)

    assert rates.cache_creation_input_token_cost == pytest.approx(expected_creation)
    assert calculate_cache_writing_cost(
        cache_creation_tokens=3,
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_1h_input_tokens=1, ephemeral_12h_input_tokens=2
        ),
        cache_creation_cost=rates.cache_creation_input_token_cost,
        cache_creation_cost_by_ttl=rates.cache_creation_input_token_cost_by_ttl,
    ) == pytest.approx(expected_creation_1h + 2 * expected_creation)


def _image_response(num_images: int = 1, usage: ImageUsage | None = None) -> ImageResponse:
    return ImageResponse(
        data=[ImageObject(url="https://example.com/img.png") for _ in range(num_images)],
        usage=usage,
    )


_GPT_IMAGE_2_HIGH_1024: Final = {"quality": "high", "image_size": {"width": 1024, "height": 1024}}


@pytest.mark.parametrize(
    ("model", "optional_params", "model_info", "num_images", "expected_cost"),
    [
        ("fal-ai/unlisted-image-model", None, {"output_cost_per_image": 0.08}, 1, 0.08),
        ("fal-ai/unlisted-image-model", None, {"output_cost_per_image": 0.08}, 2, 0.16),
        ("fal-ai/unlisted-image-model", None, {"output_cost_per_image": "0.08"}, 1, 0.08),
        ("openai/gpt-image-2", _GPT_IMAGE_2_HIGH_1024, {"output_cost_per_image": 0.5}, 1, 0.5),
        ("openai/gpt-image-2", _GPT_IMAGE_2_HIGH_1024, {"mode": "image_generation"}, 1, 0.211),
        ("openai/gpt-image-2", _GPT_IMAGE_2_HIGH_1024, {"output_cost_per_image": "0.08 USD"}, 1, 0.211),
    ],
)
def test_route_image_generation_cost_honors_deployment_model_info(
    _local_model_cost_map: None,
    model: str,
    optional_params: dict[str, object] | None,
    model_info: ModelInfo,
    num_images: int,
    expected_cost: float,
) -> None:
    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        completion_response=_image_response(num_images),
        custom_llm_provider="fal_ai",
        optional_params=optional_params,
        call_type="image_generation",
        model_info=model_info,
    )

    assert cost == pytest.approx(expected_cost)


def test_route_image_generation_cost_openai_honors_deployment_input_cost_per_image(
    _local_model_cost_map: None,
) -> None:
    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="dall-e-3",
        completion_response=_image_response(),
        custom_llm_provider="openai",
        quality="standard",
        size="1024-x-1024",
        call_type="image_generation",
        model_info={"input_cost_per_image": 0.07},
    )

    assert cost == pytest.approx(0.07)


@pytest.mark.parametrize(
    ("custom_llm_provider", "model"),
    [
        ("gemini", "gemini/unlisted-image-model"),
        ("vertex_ai", "vertex_ai/unlisted-image-model"),
        ("azure_ai", "unlisted-image-model"),
        ("openai", "gpt-image-unlisted"),
    ],
)
def test_route_image_generation_cost_bills_deployment_image_price_when_unlisted_model_reports_tokens(
    _local_model_cost_map: None,
    custom_llm_provider: str,
    model: str,
) -> None:
    usage = ImageUsage(
        input_tokens=10,
        input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=10),
        output_tokens=1290,
        total_tokens=1300,
    )

    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        completion_response=_image_response(num_images=2, usage=usage),
        custom_llm_provider=custom_llm_provider,
        call_type="image_generation",
        model_info={"output_cost_per_image": 0.05},
    )

    assert cost == pytest.approx(0.10)


def _batch_rates_model_info(**rates: object) -> ModelInfo:
    return cast(ModelInfo, dict(rates))


def test_get_batch_cost_rates_parses_string_rates():
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches="1e-06",
            output_cost_per_token_batches="4e-06",
            cache_read_input_token_cost_batches="1e-07",
            input_cost_per_token_above_272k_tokens_batches="2e-06",
            output_cost_per_token_above_272k_tokens_batches="6e-06",
            cache_read_input_token_cost_above_272k_tokens_batches="2e-07",
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert (rates.input, rates.output, rates.cache_read) == (2e-6, 6e-6, 2e-7)


def test_get_batch_cost_rates_reads_the_batch_cached_image_rate_for_the_crossed_tier():
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=2.5e-6,
            cache_read_input_image_token_cost=2e-6,
            cache_read_input_image_token_cost_batches=1e-6,
            cache_read_input_image_token_cost_above_272k_tokens_batches=1.5e-6,
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert rates.cache_read_image == 1.5e-6


def test_get_batch_cost_rates_falls_back_to_the_flat_rates_when_tier_rates_are_unparsable():
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-6,
            output_cost_per_token_batches=4e-6,
            cache_read_input_token_cost_batches=1e-7,
            input_cost_per_token_above_272k_tokens_batches="two",
            output_cost_per_token_above_272k_tokens_batches="six",
            cache_read_input_token_cost_above_272k_tokens_batches="none",
            cache_creation_input_token_cost_batches=1.25e-7,
            cache_creation_input_token_cost_above_272k_tokens_batches="nope",
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert (rates.input, rates.output, rates.cache_read, rates.cache_creation) == (1e-6, 4e-6, 1e-7, 1.25e-7)


def test_get_batch_cost_rates_has_no_cached_rate_without_a_cached_batch_key():
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-6,
            output_cost_per_token_batches=4e-6,
            cache_read_input_token_cost=2e-7,
            input_cost_per_token_above_272k_tokens_batches=2e-6,
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert (rates.input, rates.output, rates.cache_read) == (2e-6, 4e-6, None)


@pytest.mark.parametrize(("prompt_tokens", "expected"), [(1_000, 1.25e-7), (272_000, 1.25e-7), (300_000, 2.5e-7)])
def test_get_batch_cost_rates_reads_the_batch_cache_write_rate_for_the_crossed_tier(prompt_tokens, expected):
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-7,
            input_cost_per_token_above_272k_tokens_batches=2e-7,
            cache_creation_input_token_cost_batches=1.25e-7,
            cache_creation_input_token_cost_above_272k_tokens_batches=2.5e-7,
        ),
        Usage(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1),
        "openai",
    )

    assert rates.cache_creation == expected


@pytest.mark.parametrize(
    ("tier_key", "attribute"),
    [
        ("output_cost_per_token_above_272k_tokens_batches", "output"),
        ("cache_read_input_token_cost_above_272k_tokens_batches", "cache_read"),
        ("cache_creation_input_token_cost_above_272k_tokens_batches", "cache_creation"),
    ],
)
def test_get_batch_cost_rates_crosses_a_tier_declared_without_an_input_tier_key(tier_key, attribute):
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-6,
            output_cost_per_token_batches=4e-6,
            cache_read_input_token_cost_batches=1e-7,
            cache_creation_input_token_cost_batches=1.25e-7,
            **{tier_key: 9e-6},
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert getattr(rates, attribute) == 9e-6
    assert rates.input == 1e-6


@pytest.mark.parametrize(
    ("prompt_tokens", "expected_input", "expected_output"),
    [(200_000, 1e-6, 4e-6), (250_000, 1e-6, 5e-6), (300_000, 2e-6, 5e-6)],
)
def test_get_batch_cost_rates_crosses_each_components_own_tier(prompt_tokens, expected_input, expected_output):
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-6,
            input_cost_per_token_above_272k_tokens_batches=2e-6,
            output_cost_per_token_batches=4e-6,
            output_cost_per_token_above_200k_tokens_batches=5e-6,
        ),
        Usage(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1),
        "openai",
    )

    assert (rates.input, rates.output) == (expected_input, expected_output)


def test_get_batch_cost_rates_has_no_cache_write_rate_without_a_cache_write_batch_key():
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-7,
            input_cost_per_token_above_272k_tokens_batches=2e-7,
            cache_creation_input_token_cost=2.5e-7,
            cache_creation_input_token_cost_above_272k_tokens=5e-7,
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert rates.cache_creation is None


@pytest.mark.parametrize(("prompt_tokens", "expected"), [(1_000, 2.5e-7), (272_000, 2.5e-7), (300_000, 5e-7)])
def test_get_batch_cost_rates_reads_the_12h_batch_cache_write_rate_for_the_crossed_tier(
    prompt_tokens: int, expected: float
) -> None:
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates: Final = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-7,
            cache_creation_input_token_cost_batches=1.25e-7,
            cache_creation_input_token_cost_above_12hr_batches=2.5e-7,
            cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches=5e-7,
        ),
        Usage(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1),
        "openai",
    )

    assert rates.cache_creation == 1.25e-7
    assert rates.cache_creation_rates_by_ttl == {"12hr": expected}


def test_get_batch_cost_rates_has_no_12h_cache_write_rate_without_a_12h_batch_key() -> None:
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates: Final = get_batch_cost_rates(
        _batch_rates_model_info(
            input_cost_per_token_batches=1e-7,
            cache_creation_input_token_cost_batches=1.25e-7,
            cache_creation_input_token_cost_above_12hr=2.5e-7,
            cache_creation_input_token_cost_above_12hr_ultrafast=5e-7,
        ),
        Usage(prompt_tokens=300_000, completion_tokens=1, total_tokens=300_001),
        "openai",
    )

    assert rates.cache_creation_rates_by_ttl == {}


@pytest.mark.parametrize("model_base", ["gpt-6-sol", "gpt-6-luna"])
def test_azure_gpt_6_foundry_price_sheet(_local_model_cost_map, model_base):
    """Azure Foundry hosts gpt-6-sol and gpt-6-luna at OpenAI's Global rates, with the
    US and EU data zones charging fixed uplifts on top of them."""
    price_fields = (
        "input_cost_per_token",
        "cache_read_input_token_cost",
        "cache_creation_input_token_cost",
        "output_cost_per_token",
        "input_cost_per_token_above_272k_tokens",
        "cache_read_input_token_cost_above_272k_tokens",
        "cache_creation_input_token_cost_above_272k_tokens",
        "output_cost_per_token_above_272k_tokens",
    )
    openai_info = litellm.get_model_info(model=model_base, custom_llm_provider="openai")
    azure_info = litellm.get_model_info(model=f"azure/{model_base}", custom_llm_provider="azure")
    azure_us_info = litellm.get_model_info(model=f"azure/us/{model_base}", custom_llm_provider="azure")
    azure_eu_info = litellm.get_model_info(model=f"azure/eu/{model_base}", custom_llm_provider="azure")
    azure_ai_info = litellm.get_model_info(model=f"azure_ai/{model_base}", custom_llm_provider="azure_ai")

    for field in price_fields:
        base = openai_info[field]
        assert azure_info[field] == base
        assert azure_ai_info[field] == base
        assert azure_us_info[field] == pytest.approx(1.1 * base)
        assert azure_eu_info[field] == pytest.approx(1.2 * base)


@pytest.mark.parametrize("model", ["azure/gpt-6-luna", "azure/gpt-6-luna-2026-09-22"])
@pytest.mark.parametrize(
    ("prompt_tokens", "cost_suffix"),
    [
        (100_000, ""),
        (300_000, "_above_272k_tokens"),
    ],
)
def test_generic_cost_per_token_azure_flex_uses_registered_tier_rates(
    _local_model_cost_map: None, model: str, prompt_tokens: int, cost_suffix: str
) -> None:
    model_info: Final = litellm.get_model_info(model=model, custom_llm_provider="azure")
    input_rate, cache_read_rate, output_rate = (
        rate if (rate := model_info.get(f"{key}{cost_suffix}_flex")) is not None else model_info[f"{key}{cost_suffix}"]
        for key in ("input_cost_per_token", "cache_read_input_token_cost", "output_cost_per_token")
    )
    cached_tokens: Final = 20_000
    completion_tokens: Final = 1_000
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="azure",
        service_tier="flex",
    )
    expected_prompt: Final = (prompt_tokens - cached_tokens) * input_rate + cached_tokens * cache_read_rate
    assert prompt_cost == pytest.approx(expected_prompt)
    assert completion_cost == pytest.approx(completion_tokens * output_rate)


@pytest.mark.parametrize("region_prefix", ["azure/", "azure/us/", "azure/eu/"])
def test_azure_gpt_5_6_alias_matches_sol_pricing(_local_model_cost_map, region_prefix):
    """The bare gpt-5.6 alias routes to GPT-5.6 Sol, so every Azure region must bill the
    alias exactly like the Sol entry (including the Sept 2026 $4/$20 promo)."""
    alias = litellm.model_cost[f"{region_prefix}gpt-5.6"]
    sol = litellm.model_cost[f"{region_prefix}gpt-5.6-sol"]
    shared_cost_fields = [f for f in alias if "cost" in f and f in sol and not isinstance(alias[f], dict)]
    assert shared_cost_fields
    for field in shared_cost_fields:
        assert alias[field] == sol[field], field


# Per-token rates read 2026-10-07 from https://platform.claude.com/docs/en/about-claude/pricing (direct and
# azure_ai, which Microsoft bills at Anthropic's rates per
# https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/claude-models-billing) and from the
# AmazonBedrockFoundationModels price list at
# https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/index.json (Bedrock)
@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "prompt_tokens", "input_rate", "cache_read_rate", "output_rate"),
    [
        ("claude-haiku-5-5", "anthropic", 100_000, 1e-07, 1e-08, 5e-07),
        ("claude-haiku-5-5", "anthropic", 100_001, 5e-07, 5e-08, 2.5e-06),
        ("azure_ai/claude-haiku-5-5", "azure_ai", 100_000, 1e-07, 1e-08, 5e-07),
        ("azure_ai/claude-haiku-5-5", "azure_ai", 100_001, 5e-07, 5e-08, 2.5e-06),
        ("global.anthropic.claude-haiku-5-5", "bedrock", 100_000, 1e-07, 1e-08, 5e-07),
        ("global.anthropic.claude-haiku-5-5", "bedrock", 100_001, 5e-07, 5e-08, 2.5e-06),
        ("us.anthropic.claude-haiku-5-5", "bedrock", 100_000, 1.1e-07, 1.1e-08, 5.5e-07),
        ("us.anthropic.claude-haiku-5-5", "bedrock", 100_001, 5.5e-07, 5.5e-08, 2.75e-06),
        ("us-gov.anthropic.claude-haiku-5-5", "bedrock", 100_000, 1.2e-07, 1.2e-08, 6e-07),
        ("us-gov.anthropic.claude-haiku-5-5", "bedrock", 100_001, 6e-07, 6e-08, 3e-06),
        ("bedrock_mantle/anthropic.claude-haiku-5-5", "bedrock_mantle", 100_001, 5.5e-07, 5.5e-08, 2.75e-06),
        ("bedrock/us-gov-west-1/anthropic.claude-haiku-5-5", "bedrock", 100_001, 6e-07, 6e-08, 3e-06),
        ("vertex_ai/claude-haiku-5-5", "vertex_ai", 100_000, 1e-07, 1e-08, 5e-07),
        ("vertex_ai/claude-haiku-5-5", "vertex_ai", 100_001, 5e-07, 5e-08, 2.5e-06),
    ],
)
def test_generic_cost_per_token_claude_haiku_5_5_prompt_length_tiers(
    _local_model_cost_map: None,
    model: str,
    custom_llm_provider: str,
    prompt_tokens: int,
    input_rate: float,
    cache_read_rate: float,
    output_rate: float,
) -> None:
    """Claude Haiku 5.5 bills every token at 5x the base rates once the prompt is over 100,000 tokens."""
    cached_tokens: Final = 10_000
    completion_tokens: Final = 1_000
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )

    assert prompt_cost == pytest.approx((prompt_tokens - cached_tokens) * input_rate + cached_tokens * cache_read_rate)
    assert completion_cost == pytest.approx(completion_tokens * output_rate)


def test_vertex_regional_endpoint_uplift_scales_claude_haiku_5_5_over_100k_rates(
    _local_model_cost_map: None,
) -> None:
    """Vertex regional endpoints bill 1.1x the global rate on all token types
    (https://cloud.google.com/vertex-ai/generative-ai/pricing, 2026-10-07: regional
    over-100K input is $0.55/MTok), so the uplift scales the over-100k rates too."""
    cached_tokens: Final = 10_000
    prompt_tokens: Final = 100_001
    completion_tokens: Final = 1_000
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model="vertex_ai/claude-haiku-5-5",
        usage=usage,
        custom_llm_provider="vertex_ai",
        vertex_location="us-east5",
    )

    assert prompt_cost == pytest.approx((prompt_tokens - cached_tokens) * 5.5e-07 + cached_tokens * 5.5e-08)
    assert completion_cost == pytest.approx(completion_tokens * 2.75e-06)


# Batch rates read 2026-10-07 from the Batch processing table at
# https://platform.claude.com/docs/en/about-claude/pricing: $0.05 / $0.25 per MTok input and $0.25 / $1.25 output,
# up to and over 100,000 prompt tokens
@pytest.mark.parametrize(
    ("prompt_tokens", "input_rate", "output_rate"),
    [(100_000, 5e-08, 2.5e-07), (100_001, 2.5e-07, 1.25e-06)],
)
def test_batch_cost_calculator_claude_haiku_5_5_prompt_length_tiers(
    _local_model_cost_map: None,
    prompt_tokens: int,
    input_rate: float,
    output_rate: float,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    completion_tokens: Final = 1_000

    prompt_cost, completion_cost = batch_cost_calculator(
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        model="claude-haiku-5-5",
        custom_llm_provider="anthropic",
    )

    assert prompt_cost == pytest.approx(prompt_tokens * input_rate)
    assert completion_cost == pytest.approx(completion_tokens * output_rate)


@pytest.mark.parametrize(
    ("prompt_tokens", "expected"),
    [
        (100_000, (5e-08, 2.5e-07, 5e-09, 6.25e-08)),
        (100_001, (2.5e-07, 1.25e-06, 2.5e-08, 3.125e-07)),
    ],
)
def test_get_batch_cost_rates_claude_haiku_5_5_prompt_length_tiers(
    _local_model_cost_map: None,
    prompt_tokens: int,
    expected: tuple[float, float, float, float],
) -> None:
    """Cache write and cache read batch rates are 50% of the standard rates; Anthropic's batch table omits them."""
    from litellm.cost.shared.rate_keys import get_batch_cost_rates

    rates: Final = get_batch_cost_rates(
        litellm.get_model_info(model="claude-haiku-5-5", custom_llm_provider="anthropic"),
        Usage(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1),
        "anthropic",
    )

    assert (rates.input, rates.output, rates.cache_read, rates.cache_creation) == expected


@pytest.mark.parametrize(("speed", "multiplier"), (("fast", 6.0), ("standard", 1.0), (None, 1.0)))
def test_token_type_cost_breakdown_bills_cache_tokens_at_the_provider_speed_multiplier(
    monkeypatch: pytest.MonkeyPatch, speed: str | None, multiplier: float
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fast-cache-model",
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "cache_read_input_token_cost": 1e-7,
            "cache_creation_input_token_cost": 1.25e-6,
            "litellm_provider": "anthropic",
            "mode": "chat",
            "provider_specific_entry": {"fast": 6.0},
        },
    )
    usage = Usage(
        prompt_tokens=800,
        completion_tokens=50,
        total_tokens=850,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400, cache_creation_tokens=300),
        speed=speed,
    )

    breakdown = get_token_type_cost_breakdown(model="fast-cache-model", custom_llm_provider="anthropic", usage=usage)

    assert breakdown.cache_read_cost == pytest.approx(multiplier * 400 * 1e-7)
    assert breakdown.cache_creation_cost == pytest.approx(multiplier * 300 * 1.25e-6)


GEMINI_4_ARGON_TOKEN_PRICE_KEYS: Final = (
    "input_cost_per_token",
    "input_cost_per_token_batches",
    "input_cost_per_token_priority",
    "output_cost_per_token",
    "output_cost_per_token_batches",
    "output_cost_per_token_priority",
    "output_cost_per_reasoning_token",
    "cache_read_input_token_cost",
    "cache_read_input_token_cost_batches",
    "cache_read_input_token_cost_priority",
)


def test_vertex_gemini_4_argon_matches_gemini_api_global_pricing(_local_model_cost_map: None) -> None:
    vertex_row: Final = litellm.model_cost["vertex_ai/gemini-4-argon"]
    gemini_row: Final = litellm.model_cost["gemini/gemini-4-argon"]
    assert {key: vertex_row[key] for key in GEMINI_4_ARGON_TOKEN_PRICE_KEYS} == {
        key: gemini_row[key] for key in GEMINI_4_ARGON_TOKEN_PRICE_KEYS
    }
    assert vertex_row["litellm_provider"].startswith("vertex_ai")


@pytest.mark.parametrize("rate", (0.0, 0.001))
def test_token_breakdown_uses_supplied_pricing_without_catalog_lookup(rate: float) -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 0.01,
        "output_cost_per_token": 0.02,
        "cache_read_input_token_cost": rate,
        "cache_creation_input_token_cost": rate,
    }
    usage: Final = Usage(
        prompt_tokens=20,
        completion_tokens=3,
        total_tokens=23,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=5),
        cache_creation_input_tokens=5,
    )
    prompt_cost, output_cost = generic_cost_per_token(
        model="supplied-pricing-test",
        usage=usage,
        custom_llm_provider="bedrock",
        model_info=model_info,
    )
    breakdown: Final = get_token_type_cost_breakdown(
        model="supplied-pricing-test",
        usage=usage,
        custom_llm_provider="bedrock",
        model_info=model_info,
    )
    assert breakdown.cache_read_cost == pytest.approx(5 * rate)
    assert breakdown.cache_creation_cost == pytest.approx(5 * rate)
    assert breakdown.rates is not None
    assert prompt_cost == pytest.approx(
        10 * breakdown.rates.input_cost_per_token + breakdown.cache_read_cost + breakdown.cache_creation_cost
    )
    assert output_cost == pytest.approx(3 * breakdown.rates.output_cost_per_token)
