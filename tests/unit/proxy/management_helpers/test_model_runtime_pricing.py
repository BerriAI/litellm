import copy
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.proxy import proxy_server

CATALOG_INPUT: Final = 3e-06
CATALOG_OUTPUT: Final = 9e-06
CATALOG_CACHE_READ: Final = 1e-06
OTHER_INPUT: Final = 5e-06
OTHER_OUTPUT: Final = 7e-06


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch):
    rows: Final = {
        "acme-chat": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": CATALOG_INPUT,
            "output_cost_per_token": CATALOG_OUTPUT,
            "cache_read_input_token_cost": CATALOG_CACHE_READ,
        },
        "acme-image": {"litellm_provider": "openai", "mode": "image_generation", "output_cost_per_image": 0.01},
        "acme-other": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": OTHER_INPUT,
            "output_cost_per_token": OTHER_OUTPUT,
        },
    }
    previous: Final = litellm.model_cost
    monkeypatch.setattr(litellm, "model_cost", {**copy.deepcopy(litellm.model_cost), **rows})
    publish(litellm.model_cost)
    yield
    publish(previous)


def _listed(
    litellm_params: Mapping[str, object], model_info: Mapping[str, object], model: str = "openai/acme-chat"
) -> Mapping[str, object]:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "listed",
                "litellm_params": {"model": model, "api_key": "x", **litellm_params},
                "model_info": dict(model_info),
            }
        ]
    )
    deployment: Final = router.get_model_list(model_name="listed")[0]
    return proxy_server._enrich_model_info_with_litellm_data(
        {**deployment, "model_info": dict(deployment["model_info"])}, llm_router=router
    )


def _sources(row: Mapping[str, object]) -> dict[str, tuple[object, str]]:
    return {price["field"]: (price["value"], price["source"]) for price in row["runtime_pricing"]["prices"]}


def test_a_cost_map_priced_row_lists_the_cost_map_rates_with_their_key(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-cost-map"})

    assert _sources(row) == {
        "input_cost_per_token": (CATALOG_INPUT, "cost_map"),
        "output_cost_per_token": (CATALOG_OUTPUT, "cost_map"),
        "cache_read_input_token_cost": (CATALOG_CACHE_READ, "cost_map"),
    }
    pricing: Final = row["runtime_pricing"]
    assert (pricing["billed_from"], pricing["cost_map_key"]) == ("cost_map", "acme-chat")
    assert pricing["request_dependent"] is True
    assert pricing["provider_cost_beats_custom_price"] is False
    assert row["model_info"]["input_cost_per_token"] == CATALOG_INPUT
    assert row["model_info"]["output_cost_per_token"] == CATALOG_OUTPUT


def test_each_price_names_the_place_it_was_set_and_litellm_params_wins_a_conflict(catalog: None) -> None:
    row: Final = _listed(
        {"input_cost_per_token": 0.001},
        {"id": "rp-mixed", "input_cost_per_token": 0.5, "output_cost_per_token": 0.002},
    )

    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (0.001, "litellm_params")
    assert sources["output_cost_per_token"] == (0.002, "model_info")
    assert row["runtime_pricing"]["billed_from"] == "deployment"
    assert row["runtime_pricing"]["request_dependent"] is False
    assert row["model_info"]["input_cost_per_token"] == 0.001
    assert row["model_info"]["output_cost_per_token"] == 0.002


def test_model_info_lists_the_registered_deployment_entry_for_a_custom_priced_row(catalog: None) -> None:
    row: Final = _listed({"input_cost_per_token": 0.001}, {"id": "rp-input-only"})

    registered: Final = litellm.model_cost["rp-input-only"]
    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (0.001, "litellm_params")
    assert {field: value for field, (value, _) in sources.items()} == {field: registered[field] for field in sources}, (
        "every listed price must be the one in the entry billing reads"
    )
    assert {source for field, (_, source) in sources.items() if field != "input_cost_per_token"} <= {"cost_map"}
    assert row["model_info"]["input_cost_per_token"] == 0.001
    assert row["model_info"].get("output_cost_per_token") == registered.get("output_cost_per_token")


def test_an_explicit_zero_is_a_custom_price_and_keeps_its_source(catalog: None) -> None:
    row: Final = _listed({"input_cost_per_token": 0}, {"id": "rp-zero", "output_cost_per_token": 0})

    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (0, "litellm_params")
    assert sources["output_cost_per_token"] == (0, "model_info")


def test_base_model_picks_the_cost_map_row_and_makes_the_price_request_independent(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-base-model", "base_model": "acme-other"})

    assert _sources(row) == {
        "input_cost_per_token": (OTHER_INPUT, "cost_map"),
        "output_cost_per_token": (OTHER_OUTPUT, "cost_map"),
    }
    assert row["runtime_pricing"]["base_model"] == "acme-other"
    assert row["runtime_pricing"]["request_dependent"] is False
    assert row["model_info"]["input_cost_per_token"] == OTHER_INPUT


@pytest.mark.parametrize(("custom_price_overrides", "provider_total_wins"), [(False, True), (True, False)])
def test_provider_total_flag_follows_the_setting_billing_reads(
    catalog: None, monkeypatch: pytest.MonkeyPatch, custom_price_overrides: bool, provider_total_wins: bool
) -> None:
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", custom_price_overrides)

    row: Final = _listed({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, {"id": "rp-provider-total"})

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is provider_total_wins


def test_provider_total_still_beats_a_custom_price_on_a_deployment_with_a_base_model(catalog: None) -> None:
    row: Final = _listed(
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, {"id": "rp-base", "base_model": "acme-other"}
    )

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is True


@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("openai/acme-image", {"id": "rp-image"}),
        ("openai/acme-chat", {"id": "rp-video", "mode": "video_generation"}),
    ],
)
def test_provider_total_never_beats_a_custom_price_billing_keeps(
    catalog: None, model: str, model_info: Mapping[str, object]
) -> None:
    row: Final = _listed({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, model_info, model=model)

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is False


def test_a_row_with_no_cost_map_entry_is_unresolved_and_lists_no_prices(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-unknown"}, model="openai/acme-not-in-the-map")

    pricing: Final = row["runtime_pricing"]
    assert (pricing["billed_from"], pricing["cost_map_key"], pricing["prices"]) == ("unresolved", None, ())
    assert row["model_info"].get("input_cost_per_token") is None


def test_declared_ptu_terms_ride_with_the_per_token_prices(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-ptu", "ptu_count": 10, "cost_per_ptu_per_hour": 1.5})

    ptu: Final = row["runtime_pricing"]["ptu"]
    assert (ptu["ptu_count"], ptu["cost_per_ptu_per_hour"]) == (10, 1.5)
    assert _sources(row)["input_cost_per_token"] == (CATALOG_INPUT, "cost_map")


def test_a_row_without_ptu_terms_reports_no_ptu(catalog: None) -> None:
    assert _listed({}, {"id": "rp-no-ptu"})["runtime_pricing"]["ptu"] is None
