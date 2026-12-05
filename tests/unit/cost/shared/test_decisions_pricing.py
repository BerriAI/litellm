from typing import Final, cast

import pytest

import litellm
from litellm.cost import dispatch as cost_calculator
from litellm.cost.shared.decisions_pricing import (
    apply_decisions_pricing,
    decisions_pricing_fields,
    is_decisions_call_type,
)
from litellm.types.utils import CallTypesLiteral, PromptTokensDetailsWrapper, Usage

_ROW: Final[dict[str, object]] = {
    "input_cost_per_token": 1e-07,
    "input_cost_per_token_above_272k_tokens": 2e-07,
    "output_cost_per_token": 5e-07,
    "output_cost_per_token_decisions": 0.0,
    "cache_read_input_token_cost": 1e-08,
    "cache_read_input_token_cost_decisions": 1e-07,
    "litellm_provider": "openai",
    "mode": "chat",
}


def test_is_decisions_call_type_covers_decisions_and_systemone_only() -> None:
    assert all(
        is_decisions_call_type(call_type) for call_type in ("decisions", "adecisions", "systemone", "asystemone")
    )
    assert not any(is_decisions_call_type(call_type) for call_type in ("completion", "acompletion", "aresponses"))


def test_decisions_pricing_fields_maps_suffixed_fields_onto_plain_names() -> None:
    assert decisions_pricing_fields(_ROW) == {
        "output_cost_per_token": 0.0,
        "cache_read_input_token_cost": 1e-07,
    }
    assert decisions_pricing_fields({"input_cost_per_token": 1e-07, "mode": "evaluation"}) == {}


def test_apply_decisions_pricing_overrides_plain_fields_and_keeps_the_rest() -> None:
    priced: Final = apply_decisions_pricing(_ROW)

    assert priced == {
        "input_cost_per_token": 1e-07,
        "input_cost_per_token_above_272k_tokens": 2e-07,
        "output_cost_per_token": 0.0,
        "cache_read_input_token_cost": 1e-07,
        "litellm_provider": "openai",
        "mode": "chat",
    }
    assert _ROW["output_cost_per_token"] == 5e-07


def test_apply_decisions_pricing_leaves_rows_without_decisions_fields_unchanged() -> None:
    plain_row: Final[dict[str, object]] = {
        "input_cost_per_token": 4e-08,
        "output_cost_per_token": 0.0,
        "mode": "evaluation",
    }

    assert apply_decisions_pricing(plain_row) == plain_row


@pytest.mark.parametrize("rate", [0.0, 0.002])
def test_flat_decisions_rate_overrides_catalog_without_changing_chat(
    monkeypatch: pytest.MonkeyPatch, rate: float
) -> None:
    model: Final = "parallel_ai/decision"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {**_ROW, "litellm_provider": "parallel_ai", "input_cost_per_query_decisions": rate},
    )
    assert cost_calculator.cost_per_token(model=model, prompt_tokens=100, call_type="decisions") == (rate, 0.0)
    assert cost_calculator.cost_per_token(model=model, prompt_tokens=100, call_type="completion") == pytest.approx(
        (100 * 1e-07, 0.0)
    )


@pytest.mark.parametrize("query_field", ["input_cost_per_query", "input_cost_per_query_decisions"])
def test_query_price_on_a_provider_that_bills_tokens_stays_unbilled(
    monkeypatch: pytest.MonkeyPatch, query_field: str
) -> None:
    model: Final = "fireworks_ai/accounts/example/models/query-priced"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {query_field: 0.5, "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
        | {"litellm_provider": "fireworks_ai", "mode": "evaluation"},
    )
    assert cost_calculator.cost_per_token(model=model, prompt_tokens=100, call_type="decisions") == (0.0, 0.0)


@pytest.mark.parametrize("call_type", ["adecisions", "asystemone"])
@pytest.mark.parametrize(
    ("token_rates", "expected_costs"),
    [
        ({"input_cost_per_token": 1e-05, "output_cost_per_token": 0.0}, (100 * 1e-05, 0.0)),
        ({"input_cost_per_token": 0.0, "output_cost_per_token": 1e-05}, (0.0, 10 * 1e-05)),
    ],
)
def test_plain_query_price_leaves_a_token_priced_row_billing_tokens(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    token_rates: dict[str, float],
    expected_costs: tuple[float, float],
) -> None:
    model: Final = "fireworks_ai/accounts/example/models/priced-both"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_query": 0.5, **token_rates, "litellm_provider": "fireworks_ai", "mode": "evaluation"},
    )

    assert cost_calculator.cost_per_token(
        model=model,
        custom_llm_provider="fireworks_ai",
        prompt_tokens=100,
        completion_tokens=10,
        call_type=cast(CallTypesLiteral, call_type),
    ) == pytest.approx(expected_costs)


@pytest.mark.parametrize("call_type", ["decisions", "adecisions", "systemone", "asystemone"])
def test_nadir_bucket_bills_its_per_request_fee_from_the_catalog(call_type: str) -> None:
    assert cost_calculator.cost_per_token(
        model="nadir/bucket",
        custom_llm_provider="nadir",
        prompt_tokens=100,
        completion_tokens=10,
        call_type=cast(CallTypesLiteral, call_type),
    ) == (0.002, 0.0)


_LUNA_USAGE: Final = Usage(
    prompt_tokens=100,
    completion_tokens=10,
    total_tokens=110,
    prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=50),
)


@pytest.fixture
def luna_with_decisions_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(litellm.model_cost, "gpt-6-luna", {**litellm.model_cost["gpt-6-luna"], **_ROW})


@pytest.mark.parametrize("call_type", ["decisions", "adecisions", "systemone", "asystemone"])
def test_cost_per_token_bills_decisions_call_types_from_decisions_fields(
    luna_with_decisions_fields: None, call_type: str
) -> None:
    prompt_cost, completion_cost = cost_calculator.cost_per_token(
        model="gpt-6-luna",
        custom_llm_provider="openai",
        usage_object=_LUNA_USAGE,
        call_type=cast(CallTypesLiteral, call_type),
    )

    assert prompt_cost == pytest.approx(50 * 1e-07 + 50 * 1e-07)
    assert completion_cost == 0.0


def test_cost_per_token_keeps_chat_on_plain_fields(luna_with_decisions_fields: None) -> None:
    prompt_cost, completion_cost = cost_calculator.cost_per_token(
        model="gpt-6-luna",
        custom_llm_provider="openai",
        usage_object=_LUNA_USAGE,
        call_type="completion",
    )

    assert prompt_cost == pytest.approx(50 * 1e-07 + 50 * 1e-08)
    assert completion_cost == pytest.approx(10 * 5e-07)


def test_cost_per_token_falls_back_to_plain_fields_without_decisions_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    plain_row: Final[dict[str, object]] = {
        "input_cost_per_token": 4e-08,
        "output_cost_per_token": 0.0,
        "litellm_provider": "perplexity",
        "mode": "evaluation",
    }
    monkeypatch.setitem(litellm.model_cost, "perplexity/pplx-decider-v1-27b", plain_row)

    prompt_cost, completion_cost = cost_calculator.cost_per_token(
        model="pplx-decider-v1-27b",
        custom_llm_provider="perplexity",
        usage_object=_LUNA_USAGE,
        call_type="adecisions",
    )

    assert prompt_cost == pytest.approx(100 * 4e-08)
    assert completion_cost == 0.0
