from typing import Final

import pytest

import litellm
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.shared.batch_rates import BATCH_DISCOUNT, derived_batch_rates, with_batch_rates
from litellm.types.utils import ModelInfo, PromptTokensDetailsWrapper, Usage

INPUT: Final = 4e-6
OUTPUT: Final = 9e-6
CACHE_READ: Final = 1e-6


def _batch_usage() -> Usage:
    return Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
    )


def _billed_from_the_row(row: ModelInfo) -> float:
    return (
        600 * row["input_cost_per_token_batches"]
        + 400 * row["cache_read_input_token_cost_batches"]
        + 100 * row["output_cost_per_token_batches"]
    )


def test_a_row_with_no_batch_rate_carries_the_rates_a_batch_on_it_bills() -> None:
    row: Final = with_batch_rates(
        {"input_cost_per_token": INPUT, "output_cost_per_token": OUTPUT, "cache_read_input_token_cost": CACHE_READ}
    )

    billed: Final = sum(
        batch_cost_calculator(
            usage=_batch_usage(),
            model="acme-unlisted-model",
            custom_llm_provider="openai",
            model_info={
                "input_cost_per_token": INPUT,
                "output_cost_per_token": OUTPUT,
                "cache_read_input_token_cost": CACHE_READ,
            },
        )
    )

    assert billed == pytest.approx(_billed_from_the_row(row))
    assert billed == pytest.approx((600 * INPUT + 400 * CACHE_READ + 100 * OUTPUT) * BATCH_DISCOUNT)


def test_a_batch_bills_the_batch_rates_already_written_on_the_row() -> None:
    row: Final[ModelInfo] = {
        "input_cost_per_token": INPUT,
        "output_cost_per_token": OUTPUT,
        "input_cost_per_token_batches": INPUT * 0.8,
        "output_cost_per_token_batches": OUTPUT * 0.7,
        "cache_read_input_token_cost_batches": CACHE_READ * 0.6,
    }

    billed: Final = sum(
        batch_cost_calculator(
            usage=_batch_usage(), model="acme-unlisted-model", custom_llm_provider="openai", model_info=row
        )
    )

    assert billed == pytest.approx(_billed_from_the_row(row))
    assert with_batch_rates(row) is row


@pytest.mark.parametrize(
    ("row", "derived"),
    [
        pytest.param({"output_cost_per_token": OUTPUT}, {"output_cost_per_token_batches"}, id="output-only"),
        pytest.param(
            {
                "input_cost_per_token": INPUT,
                "input_cost_per_token_batches": INPUT * 0.8,
                "output_cost_per_token": OUTPUT,
            },
            {"output_cost_per_token_batches"},
            id="input-batch-rate-set",
        ),
        pytest.param(
            {"input_cost_per_token": INPUT, "output_cost_per_token": OUTPUT, "output_cost_per_token_batches": 0.0},
            {"input_cost_per_token_batches", "cache_read_input_token_cost_batches"},
            id="zero-output-batch-rate-set",
        ),
        pytest.param({"cache_read_input_token_cost": CACHE_READ}, set(), id="no-token-rate"),
    ],
)
def test_only_the_batch_rates_a_row_leaves_unset_are_derived(row: ModelInfo, derived: set[str]) -> None:
    assert set(derived_batch_rates(row)) == derived


def test_get_model_info_carries_the_batch_rates_of_a_registered_row_without_any() -> None:
    model: Final = "acme-batch-rates-on-the-row"
    litellm.register_model(
        model_cost={
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": INPUT,
                "output_cost_per_token": OUTPUT,
                "cache_read_input_token_cost": CACHE_READ,
            }
        },
        persist_across_reloads=False,
    )
    try:
        row: Final = litellm.get_model_info(model=model, custom_llm_provider="openai")
        billed: Final = sum(batch_cost_calculator(usage=_batch_usage(), model=model, custom_llm_provider="openai"))
    finally:
        litellm.model_cost.pop(model, None)

    assert billed == pytest.approx(_billed_from_the_row(row))
    assert row["input_cost_per_token_batches"] == pytest.approx(INPUT * BATCH_DISCOUNT)


def test_a_row_billed_at_its_long_context_batch_input_rate_keeps_its_standard_cache_rate() -> None:
    tier_batch_input: Final = 3e-6
    row: Final[ModelInfo] = {
        "input_cost_per_token": INPUT,
        "output_cost_per_token": OUTPUT,
        "cache_read_input_token_cost": CACHE_READ,
        "input_cost_per_token_above_200k_tokens_batches": tier_batch_input,
    }
    usage: Final = Usage(
        prompt_tokens=250_000,
        completion_tokens=0,
        total_tokens=250_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="acme-unlisted-model", custom_llm_provider="openai", model_info=row
    )

    assert prompt_cost == pytest.approx(249_600 * tier_batch_input + 400 * CACHE_READ)


def test_a_row_priced_at_zero_carries_no_batch_rates() -> None:
    row: Final[ModelInfo] = {"input_cost_per_token": 0, "output_cost_per_token": 0}

    assert with_batch_rates(row) == row


@pytest.mark.parametrize(
    ("batch_rates", "billed"),
    [
        pytest.param({"input_cost_per_token_batches": 0.001}, 700 * 0.001, id="free-audio-beside-a-batch-input-rate"),
        pytest.param({"input_cost_per_token_batches": "0.001"}, 700 * 0.001, id="batch-input-rate-read-as-a-string"),
        pytest.param({"input_cost_per_audio_token_batches": 0.002}, 300 * 0.002, id="batch-audio-rate-alone"),
    ],
)
def test_a_row_free_at_standard_rates_bills_the_batch_rates_it_sets(batch_rates: ModelInfo, billed: float) -> None:
    row: Final[ModelInfo] = {
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "input_cost_per_audio_token": 0,
        **batch_rates,
    }
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=300, text_tokens=700),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="acme-unlisted-model", custom_llm_provider="openai", model_info=row
    )

    assert prompt_cost == pytest.approx(billed)


def test_get_model_info_cache_info_counts_the_lookups_get_model_info_serves() -> None:
    litellm.get_model_info.cache_clear()

    litellm.get_model_info("gpt-4o-mini")
    litellm.get_model_info("gpt-4o-mini")

    info: Final = litellm.get_model_info.cache_info()
    assert (info.hits, info.misses) == (1, 1)
