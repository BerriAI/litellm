import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Final

import pytest
import time_machine

import litellm
from litellm.litellm_core_utils.get_model_cost_map import AliasedCostEntry
from litellm.cost.chat.providers.databricks import cost_per_token
from litellm.types.utils import CachedTokensDetails, ModelInfo, PromptTokensDetailsWrapper, Usage

REPO_ROOT: Final = Path(__file__).parents[5]
MAIN_PRICES: Final = REPO_ROOT / "model_prices_and_context_window.json"
BACKUP_PRICES: Final = REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"
NEW_MODELS: Final = (
    "databricks/databricks-claude-opus-4-7",
    "databricks/databricks-claude-opus-4-8",
    "databricks/databricks-claude-opus-5",
    "databricks/databricks-claude-opus-5-5",
    "databricks/databricks-claude-sonnet-5",
    "databricks/databricks-claude-fable-5",
    "databricks/databricks-claude-fable-5-1",
    "databricks/databricks-gpt-5-6-sol",
    "databricks/databricks-gpt-5-6-terra",
    "databricks/databricks-gpt-5-6-luna",
)

DOLLARS_PER_DBU: Final = Decimal("0.070")
PRICE_FIELDS: Final = (
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_creation_input_token_cost",
    "cache_read_input_token_cost",
)
PUBLISHED_DBU_PER_MILLION: Final = {
    "databricks/system.ai.gpt-6-2-astra": ("114.286", "571.429", "142.857", "5.714"),
    "databricks/system.ai.gpt-6-3-astra": ("114.286", "571.429", "142.857", "5.714"),
    "databricks/system.ai.gpt-6-2-sol": ("28.571", "142.857", "35.714", "1.429"),
    "databricks/system.ai.claude-opus-5-6": ("57.143", "285.714", "71.429", "2.857"),
    "databricks/system.ai.claude-sonnet-5-6": ("28.571", "142.857", "35.714", "1.429"),
    "databricks/databricks-claude-haiku-5-5": ("1.429", "7.143", "1.786", "0.143"),
    "databricks/databricks-claude-sonnet-5-5": ("28.571", "142.857", "35.714", "1.429"),
    "databricks/databricks-gpt-6-1-sol": ("28.571", "142.857", "35.714", "1.429"),
    "databricks/databricks-gpt-6-1-terra": ("14.286", "71.429", "17.857", "0.714"),
    "databricks/databricks-gpt-6-astra": ("142.857", "714.286", "178.571", "14.286"),
    "databricks/databricks-gpt-6-luna": ("1.429", "7.143", "1.786", "0.143"),
    "databricks/databricks-gpt-6-sol": ("28.571", "142.857", "35.714", "2.857"),
    "databricks/databricks-claude-opus-5-5": ("57.143", "285.714", "71.429", "2.857"),
    "databricks/databricks-claude-fable-5-1": ("142.858", "714.286", "178.572", "3.572"),
    "databricks/system.ai.claude-fable-5-1-pre-efs-zdr": ("142.857", "714.286", "178.571", "3.571"),
    "databricks/databricks-claude-fable-5": ("142.858", "714.286", "178.572", "14.286"),
    "databricks/databricks-claude-fable-5-2": ("114.286", "571.429", "142.857", "2.857"),
    "databricks/system.ai.claude-fable-5-2": ("114.286", "571.429", "142.857", "2.857"),
    "databricks/system.ai.claude-fable-5-2-pre-efs-zdr": ("114.286", "571.429", "142.857", "2.857"),
    "databricks/databricks-claude-opus-5": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/databricks-claude-opus-4-8": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/databricks-claude-opus-4-7": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/databricks-claude-opus-4-6": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/databricks-claude-opus-4-5": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/databricks-claude-opus-4-1": ("214.286", "1071.429", "267.857", "21.429"),
    "databricks/databricks-claude-opus-4": ("214.286", "1071.429", "267.857", "21.429"),
    "databricks/databricks-claude-sonnet-5": ("28.571", "142.857", "35.714", "2.857"),
    "databricks/databricks-claude-sonnet-4-6": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/databricks-claude-sonnet-4-5": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/databricks-claude-sonnet-4-1": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/databricks-claude-sonnet-4": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/databricks-claude-3-7-sonnet": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/databricks-claude-haiku-4-5": ("14.286", "71.429", "17.857", "1.429"),
    "databricks/databricks-gpt-5": ("17.857", "142.857", "17.857", "1.786"),
    "databricks/databricks-gpt-5-1": ("17.857", "142.857", "17.857", "1.786"),
    "databricks/databricks-gpt-5-1-codex-max": ("17.857", "142.857", "17.857", "1.786"),
    "databricks/databricks-gpt-5-1-codex-mini": ("3.571", "28.571", "3.571", "0.357"),
    "databricks/databricks-gpt-5-mini": ("3.571", "28.571", "3.571", "0.357"),
    "databricks/databricks-gpt-5-nano": ("0.714", "5.714", "0.714", "0.071"),
    "databricks/databricks-gpt-5-2": ("25.000", "200.000", "25.000", "2.500"),
    "databricks/databricks-gpt-5-2-codex": ("25.000", "200.000", "25.000", "2.500"),
    "databricks/databricks-gpt-5-3-codex": ("25.000", "200.000", "25.000", "2.500"),
    "databricks/databricks-gpt-5-6-sol": ("57.143", "285.714", "71.429", "5.714"),
    "databricks/databricks-gpt-5-6-terra": ("35.714", "214.286", "44.643", "3.571"),
    "databricks/databricks-gpt-5-6-luna": ("14.286", "85.714", "17.857", "1.429"),
    "databricks/databricks-gpt-5-5": ("71.429", "428.571", "71.429", "7.143"),
    "databricks/databricks-gpt-5-5-pro": ("428.571", "2571.429", "428.571", "428.571"),
    "databricks/databricks-gpt-5-4": ("35.714", "214.286", "35.714", "3.571"),
    "databricks/databricks-gpt-5-4-mini": ("10.714", "64.286", "10.714", "1.071"),
    "databricks/databricks-gpt-5-4-nano": ("2.857", "17.857", "2.857", "0.286"),
    "databricks/databricks-gemini-3-6-flash": ("26.786", "133.929", "26.786", "2.679"),
    "databricks/databricks-gemini-3-5-flash": ("26.786", "160.714", "26.786", "2.679"),
    "databricks/databricks-gemini-3-5-flash-lite": ("5.357", "44.643", "5.357", "0.536"),
    "databricks/databricks-gemini-3-1-pro": ("35.714", "214.286", "35.714", "3.571"),
    "databricks/databricks-gemini-3-pro": ("35.714", "214.286", "35.714", "3.571"),
    "databricks/databricks-gemini-3-flash": ("8.929", "53.571", "8.929", "0.893"),
    "databricks/databricks-gemini-3-1-flash-lite": ("4.464", "26.786", "4.464", "0.446"),
    "databricks/databricks-gemini-2-5-pro": ("22.321", "178.571", "22.321", "2.232"),
    "databricks/databricks-gemini-2-5-flash": ("5.357", "44.643", "5.357", "0.536"),
    "databricks/databricks-kimi-k3": ("42.857", "214.286", "42.857", "4.286"),
    "databricks/databricks-deepseek-v4-flash-0731": ("2.000", "4.000", "2.000", "0.400"),
    "databricks/databricks-deepseek-v4-pro-0813": ("18.857", "56.571", "18.857", "1.886"),
    "databricks/databricks-glm-5-2": ("20.000", "62.857", "20.000", "3.714"),
    "databricks/databricks-glm-5-3": ("20.000", "62.857", "20.000", "3.714"),
    "databricks/databricks-glm-5-3-flash": ("2.143", "7.143", "2.143", "0.429"),
    "databricks/databricks-inkling": ("14.286", "57.857", "14.286", "2.429"),
    "databricks/databricks-grok-4-6": ("35.714", "107.143", "35.714", "8.929"),
    "databricks/databricks-qwen35-122b-a10b": ("3.143", "31.429", "3.143", "3.143"),
    "databricks/databricks-qwen3-next-80b-a3b-instruct": ("2.143", "17.143", "2.143", "2.143"),
    "databricks/databricks-qwen3-embedding-0-6b": ("0.286", "0", "0.286", "0.286"),
    "databricks/system.ai.claude-fable-5": ("142.858", "714.286", "178.572", "14.286"),
    "databricks/system.ai.claude-fable-5-1": ("142.858", "714.286", "178.572", "3.572"),
    "databricks/system.ai.claude-haiku-4-5": ("14.286", "71.429", "17.857", "1.429"),
    "databricks/system.ai.claude-haiku-5-5": ("1.429", "7.143", "1.786", "0.143"),
    "databricks/system.ai.claude-opus-4-1": ("214.286", "1071.429", "267.857", "21.429"),
    "databricks/system.ai.claude-opus-4-5": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/system.ai.claude-opus-4-6": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/system.ai.claude-opus-4-7": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/system.ai.claude-opus-4-8": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/system.ai.claude-opus-5": ("71.429", "357.143", "89.286", "7.143"),
    "databricks/system.ai.claude-opus-5-5": ("57.143", "285.714", "71.429", "2.857"),
    "databricks/system.ai.claude-sonnet-4-5": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/system.ai.claude-sonnet-4-6": ("42.857", "214.286", "53.571", "4.286"),
    "databricks/system.ai.claude-sonnet-5": ("28.571", "142.857", "35.714", "2.857"),
    "databricks/system.ai.claude-sonnet-5-5": ("28.571", "142.857", "35.714", "1.429"),
    "databricks/system.ai.gemini-3-1-flash-lite": ("4.464", "26.786", "4.464", "0.446"),
    "databricks/system.ai.gemini-3-1-pro": ("35.714", "214.286", "35.714", "3.571"),
    "databricks/system.ai.gemini-3-5-flash": ("26.786", "160.714", "26.786", "2.679"),
    "databricks/system.ai.gemini-3-5-flash-lite": ("5.357", "44.643", "5.357", "0.536"),
    "databricks/system.ai.gemini-3-flash": ("8.929", "53.571", "8.929", "0.893"),
    "databricks/system.ai.glm-5-2": ("20.000", "62.857", "20.000", "3.714"),
    "databricks/system.ai.glm-5-3": ("20.000", "62.857", "20.000", "3.714"),
    "databricks/system.ai.glm-5-3-flash": ("2.143", "7.143", "2.143", "0.429"),
    "databricks/system.ai.gpt-5-1": ("17.857", "142.857", "17.857", "1.786"),
    "databricks/system.ai.gpt-5-2": ("25.000", "200.000", "25.000", "2.500"),
    "databricks/system.ai.gpt-5-4": ("35.714", "214.286", "35.714", "3.571"),
    "databricks/system.ai.gpt-5-4-mini": ("10.714", "64.286", "10.714", "1.071"),
    "databricks/system.ai.gpt-5-4-nano": ("2.857", "17.857", "2.857", "0.286"),
    "databricks/system.ai.gpt-5-6-luna": ("14.286", "85.714", "17.857", "1.429"),
    "databricks/system.ai.gpt-5-6-sol": ("57.143", "285.714", "71.429", "5.714"),
    "databricks/system.ai.gpt-5-6-terra": ("35.714", "214.286", "44.643", "3.571"),
    "databricks/system.ai.gpt-6-1-terra": ("14.286", "71.429", "17.857", "0.714"),
    "databricks/system.ai.gpt-6-astra": ("142.857", "714.286", "178.571", "14.286"),
    "databricks/system.ai.grok-4-6": ("35.714", "107.143", "35.714", "8.929"),
    "databricks/system.ai.qwen3-embedding-0-6b": ("0.286", "0", "0.286", "0.286"),
    "databricks/system.ai.qwen3-next-80b-a3b-instruct": ("2.143", "17.143", "2.143", "2.143"),
    "databricks/system.ai.qwen35-122b-a10b": ("3.143", "31.429", "3.143", "3.143"),
}
PROMOTIONAL_DISCOUNT: Final = 0.80
PROMOTION_EXPIRES: Final = "2027-01-31"
ENTRIES_STORING_PROMOTIONAL_RATE: Final = (
    "databricks/databricks-gemini-2-5-pro",
    "databricks/databricks-gemini-2-5-flash",
)
ENTRIES_STORING_LIST_RATE_DESPITE_PROMOTION: Final = (
    "databricks/databricks-gemini-3-6-flash",
    "databricks/databricks-gemini-3-5-flash",
    "databricks/databricks-gemini-3-5-flash-lite",
    "databricks/databricks-grok-4-6",
    "databricks/databricks-gemini-3-1-pro",
    "databricks/databricks-gemini-3-pro",
    "databricks/databricks-gemini-3-flash",
    "databricks/databricks-gemini-3-1-flash-lite",
)
CACHE_FIELDS: Final = ("cache_creation_input_token_cost", "cache_read_input_token_cost")
# https://www.databricks.com/product/pricing/proprietary-foundation-model-serving, read 2026-12-23: input and
# cache write DBUs per 1M tokens, with "Cache write pricing for Gemini 4 Hydrogen and Gemini 4 Neon is effective as
# of January 12, 2027". Helium shares the Hydrogen row and its 20% promotion "expires on Jan 31, 2027"
CACHE_WRITE_DBU_EFFECTIVE_LATER: Final = {
    "databricks/system.ai.gemini-4-hydrogen": ("26.786", "33.482"),
    "databricks/system.ai.gemini-4-neon": ("53.571", "66.964"),
    "databricks/system.ai.gemini-helium": ("26.786", "33.482"),
}
PRICES_READ: Final = datetime(2026, 12, 23, tzinfo=timezone.utc)
GEMINI_FLASH_PROMOTION_ENDED: Final = datetime(2027, 1, 1, 8, tzinfo=timezone.utc)
CACHE_WRITE_RATE_EFFECTIVE: Final = datetime(2027, 1, 12, 8, tzinfo=timezone.utc)
GEMINI_HELIUM_PROMOTION_ENDED: Final = datetime(2027, 2, 1, 8, tzinfo=timezone.utc)


def _model_info(model: str) -> ModelInfo:
    return litellm.get_model_info(model=model, custom_llm_provider="databricks")


def _dollars_per_token(dbu_per_million: str) -> float:
    return float(Decimal(dbu_per_million) * DOLLARS_PER_DBU / Decimal(10) ** 6)


@pytest.mark.parametrize(
    "model",
    [
        "databricks/databricks-claude-opus-4-8",
        "databricks/databricks-claude-opus-5",
        "databricks/databricks-claude-opus-5-5",
        "databricks/databricks-claude-sonnet-5",
    ],
)
def test_cached_tokens_bill_at_cache_rates(local_model_cost_map: None, model: str) -> None:
    info: Final = _model_info(model)
    usage: Final = Usage(
        prompt_tokens=11000,
        completion_tokens=500,
        total_tokens=11500,
        cache_creation_input_tokens=2000,
        cache_read_input_tokens=8000,
    )

    prompt_cost, completion_cost = cost_per_token(model=model, usage=usage)

    assert prompt_cost == pytest.approx(
        1000 * info["input_cost_per_token"]
        + 2000 * info["cache_creation_input_token_cost"]
        + 8000 * info["cache_read_input_token_cost"]
    )
    assert completion_cost == pytest.approx(500 * info["output_cost_per_token"])
    assert prompt_cost < 11000 * info["input_cost_per_token"]


def test_uncached_request_bills_every_prompt_token_at_the_input_rate(local_model_cost_map: None) -> None:
    model: Final = "databricks/databricks-claude-sonnet-5"
    info: Final = _model_info(model)
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)

    prompt_cost, completion_cost = cost_per_token(model=model, usage=usage)

    assert prompt_cost == pytest.approx(1000 * info["input_cost_per_token"])
    assert completion_cost == pytest.approx(200 * info["output_cost_per_token"])


@pytest.mark.parametrize("model", NEW_MODELS)
def test_new_models_carry_cache_pricing(local_model_cost_map: None, model: str) -> None:
    info: Final = _model_info(model)

    assert info["input_cost_per_token"] > 0
    assert info["output_cost_per_token"] > 0
    assert info["cache_creation_input_token_cost"] > info["input_cost_per_token"]
    assert info["cache_read_input_token_cost"] < info["input_cost_per_token"]
    assert info["supports_prompt_caching"] is True


def test_every_priced_databricks_model_declares_cache_rates(local_model_cost_map: None) -> None:
    undeclared: Final = [
        model
        for model, info in litellm.model_cost.items()
        if model.startswith("databricks/")
        and info.get("input_cost_per_token") is not None
        and any(info.get(field) is None for field in CACHE_FIELDS)
    ]

    assert undeclared == []


def test_models_without_a_cache_discount_bill_cache_tokens_at_the_input_rate(
    local_model_cost_map: None,
) -> None:
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    info: Final = _model_info(model)
    usage: Final = Usage(
        prompt_tokens=10000,
        completion_tokens=100,
        total_tokens=10100,
        cache_read_input_tokens=8000,
    )

    prompt_cost, _ = cost_per_token(model=model, usage=usage)

    assert prompt_cost == pytest.approx(10000 * info["input_cost_per_token"])
    assert prompt_cost > 8000 * info["input_cost_per_token"]


@pytest.mark.parametrize(
    "moment", (PRICES_READ, GEMINI_FLASH_PROMOTION_ENDED, CACHE_WRITE_RATE_EFFECTIVE, GEMINI_HELIUM_PROMOTION_ENDED)
)
def test_every_model_without_published_cache_dbu_bills_cache_writes_at_its_own_input_rate(
    local_model_cost_map: None, moment: datetime
) -> None:
    without_published_rates: Final = [
        model
        for model, info in litellm.model_cost.items()
        if model.startswith("databricks/")
        and info.get("input_cost_per_token")
        and model not in PUBLISHED_DBU_PER_MILLION
        and model not in CACHE_WRITE_DBU_EFFECTIVE_LATER
        and not (isinstance(info, AliasedCostEntry) and info.names[0] != model)
    ]

    with time_machine.travel(moment, tick=False):
        for model in without_published_rates:
            info = _model_info(model)
            assert info["cache_creation_input_token_cost"] == pytest.approx(info["input_cost_per_token"]), model


@pytest.mark.parametrize(
    ("model", "moment", "discount"),
    [
        ("databricks/system.ai.gemini-4-hydrogen", CACHE_WRITE_RATE_EFFECTIVE, 1.0),
        ("databricks/system.ai.gemini-4-hydrogen", GEMINI_HELIUM_PROMOTION_ENDED, 1.0),
        ("databricks/system.ai.gemini-4-neon", CACHE_WRITE_RATE_EFFECTIVE, 1.0),
        ("databricks/system.ai.gemini-4-neon", GEMINI_HELIUM_PROMOTION_ENDED, 1.0),
        ("databricks/system.ai.gemini-helium", CACHE_WRITE_RATE_EFFECTIVE, PROMOTIONAL_DISCOUNT),
        ("databricks/system.ai.gemini-helium", GEMINI_HELIUM_PROMOTION_ENDED, 1.0),
    ],
)
def test_a_cache_write_rate_effective_later_bills_at_the_input_rate_before_and_the_published_rate_after(
    local_model_cost_map: None, model: str, moment: datetime, discount: float
) -> None:
    input_rate, write_rate = (_dollars_per_token(rate) * discount for rate in CACHE_WRITE_DBU_EFFECTIVE_LATER[model])

    with time_machine.travel(CACHE_WRITE_RATE_EFFECTIVE - timedelta(hours=1), tick=False):
        before: Final = _model_info(model)
        assert before["cache_creation_input_token_cost"] == pytest.approx(before["input_cost_per_token"])
    litellm.get_model_info.cache_clear()
    with time_machine.travel(moment, tick=False):
        after: Final = _model_info(model)
        assert (after["input_cost_per_token"], after["cache_creation_input_token_cost"]) == pytest.approx(
            (input_rate, write_rate), rel=1e-5
        )


@pytest.mark.parametrize(
    "model",
    (
        "databricks/system.ai.gpt-6-2-astra",
        "databricks/system.ai.gpt-6-3-astra",
        "databricks/system.ai.gpt-6-2-sol",
        "databricks/system.ai.claude-opus-5-6",
        "databricks/system.ai.claude-sonnet-5-6",
        "databricks/system.ai.claude-fable-5-1-pre-efs-zdr",
        "databricks/system.ai.claude-fable-5-2-pre-efs-zdr",
    ),
)
def test_unity_gateway_cache_billing_uses_published_dbu_rates(local_model_cost_map: None, model: str) -> None:
    """Standard short-context DBUs from
    https://www.databricks.com/product/pricing/proprietary-foundation-model-serving,
    read 2026-12-19, 2026-12-23, and 2026-12-29; cache writes have a published rate, not an input-rate fallback."""
    input_rate, output_rate, write_rate, read_rate = tuple(
        _dollars_per_token(rate) for rate in PUBLISHED_DBU_PER_MILLION[model]
    )
    info: Final = _model_info(model)
    assert tuple(info[field] for field in PRICE_FIELDS) == pytest.approx(
        (input_rate, output_rate, write_rate, read_rate)
    )
    usage: Final = Usage(
        prompt_tokens=11000,
        completion_tokens=500,
        total_tokens=11500,
        cache_creation_input_tokens=2000,
        cache_read_input_tokens=8000,
    )

    prompt_cost, completion_cost = cost_per_token(model=model, usage=usage)

    assert prompt_cost == pytest.approx(1000 * input_rate + 2000 * write_rate + 8000 * read_rate)
    assert completion_cost == pytest.approx(500 * output_rate)


@pytest.mark.parametrize("model", NEW_MODELS)
def test_backup_price_map_matches_main(model: str) -> None:
    main_cost: Final = json.loads(MAIN_PRICES.read_text())
    backup_cost: Final = json.loads(BACKUP_PRICES.read_text())

    assert model in main_cost
    assert model in backup_cost
    assert backup_cost[model] == main_cost[model]


MODEL_SERVICE_PREFIX: Final = "databricks/system.ai."


def _is_billing_field(field: str) -> bool:
    return "_cost_per_" in field or field.endswith("_token_cost") or field == "scheduled_pricing"


def _endpoint_row_name(model_service_row: str) -> str:
    name: Final = model_service_row.removeprefix(MODEL_SERVICE_PREFIX)
    return f"databricks/{name}" if name.startswith("databricks-") else f"databricks/databricks-{name}"


def _priced_model_service_rows_with_an_endpoint_row(cost_map: dict[str, dict[str, object]]) -> dict[str, str]:
    return {
        row: _endpoint_row_name(row)
        for row, info in cost_map.items()
        if row.startswith(MODEL_SERVICE_PREFIX)
        and info.get("input_cost_per_token") is not None
        and _endpoint_row_name(row) in cost_map
    }


@pytest.mark.parametrize("prices", (MAIN_PRICES, BACKUP_PRICES), ids=("main", "backup"))
def test_every_priced_model_service_row_carries_the_billing_fields_of_its_endpoint_row(prices: Path) -> None:
    cost_map: Final = json.loads(prices.read_text())
    pairs: Final = _priced_model_service_rows_with_an_endpoint_row(cost_map)

    assert pairs
    for model_service_row, endpoint_row in pairs.items():
        service, endpoint = cost_map[model_service_row], cost_map[endpoint_row]
        differing = sorted(
            field
            for field in service.keys() | endpoint.keys()
            if _is_billing_field(field) and service.get(field) != endpoint.get(field)
        )
        assert not differing, f"{model_service_row} and {endpoint_row} disagree on {differing}"


def test_every_priced_chat_model_service_row_bills_a_cached_request_like_its_endpoint_row(
    local_model_cost_map: None,
) -> None:
    pairs: Final = {
        row: endpoint
        for row, endpoint in _priced_model_service_rows_with_an_endpoint_row(litellm.model_cost).items()
        if litellm.model_cost[row].get("mode") == "chat"
    }
    usage: Final = Usage(
        prompt_tokens=11000,
        completion_tokens=500,
        total_tokens=11500,
        cache_creation_input_tokens=2000,
        cache_read_input_tokens=8000,
    )

    assert pairs
    for model_service_row, endpoint_row in pairs.items():
        billed = cost_per_token(model=model_service_row, usage=usage)
        assert sum(billed) > 0, model_service_row
        assert billed == cost_per_token(model=endpoint_row, usage=usage), model_service_row


def test_cost_per_token_bills_the_served_priority_tier(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rates: Final = {
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
        "input_cost_per_token_priority": 0.01,
        "output_cost_per_token_priority": 0.02,
        "litellm_provider": "databricks",
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, "databricks/dbrx-tiered-test", rates)
    usage: Final = Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70)

    prompt_cost, completion_cost = cost_per_token(
        model="databricks/dbrx-tiered-test", usage=usage, service_tier="priority"
    )
    assert prompt_cost == pytest.approx(30 * 0.01)
    assert completion_cost == pytest.approx(40 * 0.02)

    prompt_cost, completion_cost = cost_per_token(model="databricks/dbrx-tiered-test", usage=usage)
    assert prompt_cost == pytest.approx(30 * 0.001)
    assert completion_cost == pytest.approx(40 * 0.002)


def test_nano_banana_priority_bills_image_inputs_at_the_published_tier(local_model_cost_map: None) -> None:
    model: Final = "databricks/databricks-gemini-nano-banana-2-1"
    info: Final = _model_info(model)
    input_rate: Final = info["input_cost_per_image_token_priority"]
    cache_read_rate: Final = info["cache_read_input_image_token_cost_priority"]
    assert input_rate is not None and cache_read_rate is not None
    usage: Final = Usage(
        prompt_tokens=100,
        completion_tokens=0,
        total_tokens=100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            image_tokens=100, cached_tokens=40, cached_tokens_details=CachedTokensDetails(image_tokens=40)
        ),
    )

    prompt_cost, _ = cost_per_token(model=model, usage=usage, service_tier="priority")

    assert prompt_cost == pytest.approx(60 * input_rate + 40 * cache_read_rate)


RATES_WITHOUT_A_PRIORITY_FIELD: Final = frozenset({"input_cost_per_image_token"})


def _is_standard_rate_key(key: str) -> bool:
    return (
        ("_cost_per_" in key or key.endswith("_token_cost"))
        and "dbu" not in key
        and key not in RATES_WITHOUT_A_PRIORITY_FIELD
        and not key.endswith(("_priority", "_flex", "_batches"))
    )


def test_every_databricks_priority_row_prices_every_standard_rate_at_the_priority_tier() -> None:
    cost_map: Final = json.loads(MAIN_PRICES.read_text())
    priority_rows: Final = {
        key: row
        for key, row in cost_map.items()
        if key.startswith("databricks/") and "input_cost_per_token_priority" in row
    }

    assert priority_rows
    for key, row in priority_rows.items():
        missing = sorted(f for f in row if _is_standard_rate_key(f) and f"{f}_priority" not in row)
        assert not missing, f"{key} bills these at the standard rate on priority requests: {missing}"
