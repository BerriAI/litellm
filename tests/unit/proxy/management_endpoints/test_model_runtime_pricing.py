import pytest

import litellm
from litellm import Router
from litellm.proxy.management_endpoints.model_runtime_pricing import runtime_pricing


def _runtime_pricing(litellm_params: dict[str, object], model_info: dict[str, object]):
    router = Router(
        model_list=[
            {
                "model_name": "priced",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "unused", **litellm_params},
                "model_info": {"id": "priced-deployment", **model_info},
            }
        ]
    )
    deployment = router.registry().deployment("priced-deployment")
    assert deployment is not None
    return runtime_pricing("priced-deployment", deployment)


def _sources(pricing) -> dict[str, tuple[object, str]]:
    return {price.field: (price.value, price.source) for price in pricing.prices}


def test_each_price_reports_the_source_that_wins_for_its_field():
    pricing = _runtime_pricing(
        {"input_cost_per_token": 0.001},
        {"input_cost_per_token": 0.005, "output_cost_per_token": 0.002},
    )
    sources = _sources(pricing)
    assert pricing.billed_from == "deployment"
    assert sources["input_cost_per_token"] == (0.001, "litellm_params")
    assert sources["output_cost_per_token"] == (0.002, "model_info")
    assert sources["cache_read_input_token_cost"] == (
        litellm.model_cost["gpt-4o-mini"]["cache_read_input_token_cost"],
        "cost_map",
    )
    assert pricing.entry == litellm.model_cost["priced-deployment"]


def test_an_input_only_price_does_not_inherit_the_cost_map_output_rate():
    pricing = _runtime_pricing({"input_cost_per_token": 0.001}, {})
    assert "output_cost_per_token" not in _sources(pricing)


def test_base_model_selects_the_cost_map_row_that_bills():
    pricing = _runtime_pricing({}, {"base_model": "gpt-4o"})
    sources = _sources(pricing)
    assert (pricing.billed_from, pricing.cost_map_key, pricing.request_dependent) == ("cost_map", "gpt-4o", False)
    assert sources["input_cost_per_token"] == (litellm.model_cost["gpt-4o"]["input_cost_per_token"], "cost_map")


def test_an_explicit_price_beats_base_model():
    pricing = _runtime_pricing(
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.003}, {"base_model": "gpt-4o"}
    )
    sources = _sources(pricing)
    assert (pricing.billed_from, pricing.inherits_from) == ("deployment", "gpt-4o")
    assert sources["input_cost_per_token"] == (0.001, "litellm_params")
    assert sources["output_cost_per_token"] == (0.003, "litellm_params")


def test_a_model_without_prices_bills_from_its_cost_map_row_and_is_request_dependent():
    pricing = _runtime_pricing({}, {})
    assert (pricing.billed_from, pricing.cost_map_key, pricing.request_dependent) == ("cost_map", "gpt-4o-mini", True)
    assert all(price.source == "cost_map" for price in pricing.prices)


def test_the_reported_prices_are_what_completion_cost_bills():
    pricing = _runtime_pricing({"input_cost_per_token": 0.001}, {"output_cost_per_token": 0.002})
    sources = _sources(pricing)
    response = litellm.ModelResponse(
        model="gpt-4o-mini",
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )
    billed = litellm.completion_cost(
        completion_response=response,
        model="openai/gpt-4o-mini",
        custom_pricing=True,
        router_model_id="priced-deployment",
    )
    assert billed == pytest.approx(10 * sources["input_cost_per_token"][0] + 20 * sources["output_cost_per_token"][0])
    assert billed == pytest.approx(10 * 0.001 + 20 * 0.002)


@pytest.mark.parametrize(
    ("litellm_params", "custom_price_wins", "provider_cost_beats_custom_price"),
    [
        ({"input_cost_per_token": 0.001}, False, True),
        ({"input_cost_per_token": 0.001}, True, False),
        ({}, False, False),
    ],
)
def test_reports_whether_a_provider_returned_total_is_billed_over_the_models_own_price(
    monkeypatch: pytest.MonkeyPatch,
    litellm_params: dict[str, object],
    custom_price_wins: bool,
    provider_cost_beats_custom_price: bool,
):
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", custom_price_wins)
    assert _runtime_pricing(litellm_params, {}).provider_cost_beats_custom_price is provider_cost_beats_custom_price


_PTU_MODEL_INFO = {
    "ptu_count": 15,
    "cost_per_ptu_per_hour": 2,
    "ptu_effective_from": "2026-07-01T00:00:00+00:00",
    "team_id": "team-a",
}


def test_a_model_without_ptu_config_reports_no_ptu():
    assert _runtime_pricing({}, {}).ptu is None


def test_ptu_config_is_reported_and_bills_flat_cost_when_attribution_is_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "true")
    ptu = _runtime_pricing({}, _PTU_MODEL_INFO).ptu
    assert ptu is not None
    assert ptu.model_dump(mode="json") == {
        "ptu_count": 15,
        "cost_per_ptu_per_hour": 2,
        "ptu_effective_from": "2026-07-01T00:00:00Z",
        "ptu_effective_to": None,
        "bills_flat_cost": True,
    }


def test_ptu_config_does_not_bill_flat_cost_while_attribution_is_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", raising=False)
    ptu = _runtime_pricing({}, _PTU_MODEL_INFO).ptu
    assert ptu is not None
    assert ptu.bills_flat_cost is False
