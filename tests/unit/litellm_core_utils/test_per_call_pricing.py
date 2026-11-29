from collections.abc import Callable
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.per_call_pricing import held_price_model_info, per_call_model_info

_DEPLOYMENT_ID: Final = "override-priced-deployment"


def _without_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(litellm.model_cost, _DEPLOYMENT_ID, raising=False)


def _with_unreadable_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(litellm.model_cost, _DEPLOYMENT_ID, "not a price row")


@pytest.mark.parametrize(
    "register",
    [_without_registration, _with_unreadable_registration],
    ids=["unregistered-deployment", "unreadable-registration"],
)
def test_a_request_price_override_prices_a_call_whose_deployment_registration_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, register: Callable[[pytest.MonkeyPatch], None]
):
    register(monkeypatch)

    entry: Final = per_call_model_info(
        "on-prem-model",
        "openai",
        {"input_cost_per_token": 3e-06, "metadata": {"model_info": {"id": _DEPLOYMENT_ID}}},
        "chat",
    )

    assert entry is not None
    assert entry["input_cost_per_token"] == 3e-06


_HELD_WITH_DECISIONS_RATE: Final = {
    "litellm_provider": "openai",
    "mode": "chat",
    "input_cost_per_token": 3e-06,
    "output_cost_per_token": 4e-06,
    "output_cost_per_token_decisions": 5e-06,
}


def _held_call(**request_prices: float) -> dict[str, object]:
    return {
        **request_prices,
        "metadata": {"model_info": {"id": _DEPLOYMENT_ID}, "deployment_price_entry": _HELD_WITH_DECISIONS_RATE},
    }


@pytest.mark.parametrize(
    ("decisions_call", "output_rate"), [(True, 5e-06), (False, 4e-06)], ids=["decisions-call", "other-call"]
)
def test_only_a_decisions_call_prices_from_the_held_maintained_decisions_rate(decisions_call: bool, output_rate: float):
    entry: Final = held_price_model_info("on-prem-model", "openai", _held_call(), "chat", decisions_call=decisions_call)

    assert entry is not None
    assert (entry["input_cost_per_token"], entry["output_cost_per_token"]) == (3e-06, output_rate)


def test_a_request_price_override_outranks_the_held_maintained_decisions_rate():
    entry: Final = held_price_model_info(
        "on-prem-model", "openai", _held_call(output_cost_per_token=9e-06), "chat", decisions_call=True
    )

    assert entry is not None
    assert entry["output_cost_per_token"] == 9e-06


@pytest.mark.parametrize(
    ("mode", "provider", "price_field", "price"),
    [
        ("rerank", "cohere", "input_cost_per_query", 0.002),
        ("vector_store", "vertex_ai", "input_cost_per_query", 0.0015),
        ("search", "exa_ai", "input_cost_per_query", 0.005),
        ("video_generation", "openai", "output_cost_per_second", 0.1),
        ("image_edit", "black_forest_labs", "output_cost_per_image", 0.04),
        ("moderation", "mistral", "input_cost_per_token", 1e-07),
    ],
)
def test_held_prices_of_a_deployment_in_any_priced_catalog_mode_keep_their_mode_and_price(
    mode: str, provider: str, price_field: str, price: float
):
    held: Final = {"litellm_provider": provider, "mode": mode, price_field: price}
    kwargs: Final = {"metadata": {"model_info": {"id": _DEPLOYMENT_ID}, "deployment_price_entry": held}}

    entry: Final = held_price_model_info("on-prem-model", provider, kwargs, "chat")

    assert entry is not None
    assert (entry["mode"], entry[price_field]) == (mode, price)


_PRIORITY_THRESHOLD: Final = "input_cost_per_token_above_272k_tokens_priority"


@pytest.mark.parametrize(
    ("call_threshold", "priced_threshold"),
    [(7e-05, 9e-06), (8e-05, 8e-05)],
    ids=["repeated-deployment-price", "request-override"],
)
def test_a_deployment_price_repeated_in_the_call_params_is_no_request_override_of_the_held_prices(
    call_threshold: float, priced_threshold: float
):
    held: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 3e-06,
        _PRIORITY_THRESHOLD: 9e-06,
    }
    kwargs: Final = {
        _PRIORITY_THRESHOLD: call_threshold,
        "metadata": {
            "model_info": {"id": _DEPLOYMENT_ID, _PRIORITY_THRESHOLD: 7e-05},
            "deployment_price_entry": held,
        },
    }

    entry: Final = held_price_model_info("held-chat", "openai", kwargs, "chat")

    assert entry is not None
    assert entry[_PRIORITY_THRESHOLD] == priced_threshold
