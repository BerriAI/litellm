import json
from typing import Final

import pytest

import litellm
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.shared.batch_rates import (
    BATCH_DISCOUNT,
    derived_batch_rates,
    own_batch_rates,
    takes_batches,
    with_batch_rates,
    with_own_batch_rates,
)
from litellm.scripts.ci_cd.fill_cost_map_batch_rates import COST_MAP_PATHS, filled, missing_batch_rates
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


def _cost_map_rows() -> dict[str, dict[str, object]]:
    rows: Final = json.loads(COST_MAP_PATHS[0].read_text(encoding="utf-8"))
    return {key: row for key, row in rows.items() if isinstance(row, dict)}


def test_every_cost_map_row_that_takes_batches_carries_each_batch_rate_a_batch_on_it_bills() -> None:
    unfilled: Final = {
        key: sorted(missing) for key, row in _cost_map_rows().items() if (missing := missing_batch_rates(row))
    }

    assert not unfilled, "run litellm/scripts/ci_cd/fill_cost_map_batch_rates.py to write these batch rates"


def test_no_cost_map_row_bills_cached_batch_tokens_as_free_once_it_prices_cached_tokens() -> None:
    stale: Final = sorted(
        key
        for key, row in _cost_map_rows().items()
        if row.get("cache_read_input_token_cost_batches") == 0 and row.get("cache_read_input_token_cost")
    )

    assert not stale, "these rows price cached tokens, so their free batch cache read rate is out of date"


def test_a_batch_on_a_cost_map_row_bills_the_batch_rates_written_on_it() -> None:
    row: Final = _cost_map_rows()["gpt-3.5-turbo"]

    billed: Final = sum(
        batch_cost_calculator(usage=_batch_usage(), model="gpt-3.5-turbo", custom_llm_provider="openai")
    )

    assert row["input_cost_per_token_batches"] == pytest.approx(row["input_cost_per_token"] * BATCH_DISCOUNT)
    assert billed == pytest.approx(
        600 * row["input_cost_per_token_batches"]
        + 400 * row["cache_read_input_token_cost_batches"]
        + 100 * row["output_cost_per_token_batches"]
    )


@pytest.mark.parametrize(
    ("provider", "takes"),
    [
        ("openai", True),
        ("azure", True),
        ("bedrock_converse", True),
        ("vertex_ai-anthropic_models", True),
        ("fireworks_ai", False),
        ("azure_ai", False),
        (None, False),
    ],
)
def test_only_rows_of_providers_litellm_runs_batches_on_take_batches(provider: str | None, takes: bool) -> None:
    assert takes_batches({"litellm_provider": provider}) is takes


_LEFT_AS_WRITTEN: Final = ("acme-set", "acme-long-context", "acme-scheduled", "acme-elsewhere")
_UNFILLED: Final = """{
    "acme-chat": {
        "input_cost_per_token": 4e-06,
        "litellm_provider": "openai",
        "token_count_model": {"model":"acme","litellm_provider":"openai"},
        "output_cost_per_token": 8e-06
    },
    "acme-set": {
        "input_cost_per_token": 4e-06,
        "input_cost_per_token_batches": 3e-06,
        "litellm_provider": "openai",
        "output_cost_per_token": 8e-06,
        "output_cost_per_token_batches": 5e-06
    },
    "acme-long-context": {
        "input_cost_per_token": 4e-06,
        "input_cost_per_token_above_272k_tokens": 8e-06,
        "litellm_provider": "openai",
        "output_cost_per_token": 8e-06
    },
    "acme-scheduled": {
        "input_cost_per_token": 4e-06,
        "litellm_provider": "openai",
        "output_cost_per_token": 8e-06,
        "scheduled_pricing": [{"effective_at":"2099-01-01T00:00:00Z","input_cost_per_token":8e-06}]
    },
    "acme-elsewhere": {
        "input_cost_per_token": 4e-06,
        "litellm_provider": "fireworks_ai",
        "output_cost_per_token": 8e-06
    }
}
"""


def test_filling_a_cost_map_writes_only_the_batch_rates_its_batch_rows_leave_unset() -> None:
    once: Final = filled(_UNFILLED)
    rows: Final = json.loads(once)

    assert rows["acme-chat"] == {
        **json.loads(_UNFILLED)["acme-chat"],
        "input_cost_per_token_batches": 2e-06,
        "cache_read_input_token_cost_batches": 0.0,
        "output_cost_per_token_batches": 4e-06,
    }
    assert {key: rows[key] for key in _LEFT_AS_WRITTEN} == {key: json.loads(_UNFILLED)[key] for key in _LEFT_AS_WRITTEN}
    assert '"token_count_model": {"model":"acme","litellm_provider":"openai"},' in once
    assert filled(once) == once


_ROW_WITH_BATCH_RATES: Final = {
    "input_cost_per_token": INPUT,
    "input_cost_per_token_batches": INPUT * 0.4,
    "cache_read_input_token_cost": CACHE_READ,
    "cache_read_input_token_cost_batches": CACHE_READ * 0.4,
    "output_cost_per_token": OUTPUT,
    "output_cost_per_token_batches": OUTPUT * 0.4,
}


@pytest.mark.parametrize(
    ("entry", "written"),
    [
        pytest.param(
            {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002},
            {
                "input_cost_per_token_batches": 0.0005,
                "cache_read_input_token_cost_batches": CACHE_READ * BATCH_DISCOUNT,
                "output_cost_per_token_batches": 0.001,
            },
            id="both directions",
        ),
        pytest.param(
            {"input_cost_per_token": 0.001, "output_cost_per_token": None},
            {
                "input_cost_per_token_batches": 0.0005,
                "cache_read_input_token_cost_batches": CACHE_READ * BATCH_DISCOUNT,
            },
            id="input only keeps the row's output batch rate",
        ),
        pytest.param(
            {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
            {
                "input_cost_per_token_batches": 0.0,
                "cache_read_input_token_cost_batches": CACHE_READ * BATCH_DISCOUNT,
                "output_cost_per_token_batches": 0.0,
            },
            id="free",
        ),
        pytest.param(
            {"input_cost_per_token": 0.001, "input_cost_per_token_batches": 0.0007}, {}, id="sets its own batch rate"
        ),
        pytest.param(
            {"cache_read_input_token_cost": 0.0005},
            {"cache_read_input_token_cost_batches": 0.00025},
            id="a cache read price alone takes the row's batch cache read rate",
        ),
        pytest.param(
            {"input_cost_per_audio_token": 0.005},
            {},
            id="an audio price leaves a batch rate the row does not carry to be derived",
        ),
    ],
)
def test_a_registration_over_a_row_with_batch_rates_bills_a_batch_at_its_own_price(
    entry: dict[str, object], written: dict[str, float]
) -> None:
    assert with_own_batch_rates(entry, _ROW_WITH_BATCH_RATES) == {
        **entry,
        **{k: pytest.approx(v) for k, v in written.items()},
    }


@pytest.mark.parametrize("row", [None, {"input_cost_per_token": INPUT, "output_cost_per_token": OUTPUT}])
def test_a_registration_over_no_row_or_a_row_without_batch_rates_is_left_as_written(
    row: dict[str, object] | None,
) -> None:
    entry: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}

    assert with_own_batch_rates(entry, row) is entry


@pytest.mark.parametrize("registered_as", ["gpt-4o-mini", "openai/gpt-4o-mini"])
def test_register_model_over_a_cost_map_row_with_batch_rates_bills_a_batch_at_the_registered_price(
    registered_as: str,
) -> None:
    model: Final = "gpt-4o-mini"
    published: Final = litellm.model_cost[model]
    litellm.register_model(
        model_cost={
            registered_as: {"litellm_provider": "openai", "input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
        },
        persist_across_reloads=False,
    )
    try:
        billed: Final = batch_cost_calculator(
            usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
            model=model,
            custom_llm_provider="openai",
        )
    finally:
        litellm.model_cost[model] = published

    assert billed == (pytest.approx(0.5), pytest.approx(0.1))


def test_a_price_set_with_no_batch_rate_bills_a_batch_at_its_discount() -> None:
    own: Final = own_batch_rates(
        {
            "input_cost_per_token": 0.001,
            "cache_read_input_token_cost": 0.0004,
            "input_cost_per_audio_token": 0.005,
            "input_cost_per_audio_token_batches": 0.003,
            "output_cost_per_image_token": None,
            "cache_creation_input_token_cost": 0.0006,
        },
        {"cache_read_input_token_cost": 0.0001, "cache_creation_input_token_cost": 0.0006},
    )

    assert {field: rate.rate for field, rate in own.items()} == {
        "cache_read_input_token_cost_batches": pytest.approx(0.0004 * BATCH_DISCOUNT)
    }


def test_a_cache_read_price_passed_over_a_cost_map_row_bills_a_batch_at_its_discount() -> None:
    model: Final = "gpt-4o-mini"
    row: Final = litellm.get_model_info(model, custom_llm_provider="openai")
    cache_read: Final = 0.0004

    prompt_cost, _ = batch_cost_calculator(
        usage=_batch_usage(),
        model=model,
        custom_llm_provider="openai",
        model_info={"cache_read_input_token_cost": cache_read},
    )

    assert prompt_cost == pytest.approx(600 * row["input_cost_per_token_batches"] + 400 * cache_read * BATCH_DISCOUNT)
